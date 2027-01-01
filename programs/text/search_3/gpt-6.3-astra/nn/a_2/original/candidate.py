import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import HashingVectorizer


_WORD_TRANS = str.maketrans({
    chr(i): " " for i in range(128)
    if not (48 <= i <= 57 or 97 <= i <= 122)
})
_DIGIT_TRANS = str.maketrans("123456789", "000000000")
_RAW_TRANS = str.maketrans({
    chr(i): " " for i in range(128)
    if not (48 <= i <= 57 or 65 <= i <= 90 or 97 <= i <= 122)
})
_SHAPE_TRANS = str.maketrans({
    **{chr(i): "A" for i in range(65, 91)},
    **{chr(i): "a" for i in range(97, 123)},
    **{chr(i): "0" for i in range(48, 58)},
})


def _clean(text):
    text = text.replace("&amp;", " and ").replace("&quot;", '"')
    text = text.replace("&lt;", " ").replace("&gt;", " ")
    text = text.replace("&#39;", "'").replace("&apos;", "'")
    text = text.replace("#39;", "'").replace("quot;", '"')
    return " ".join(text.split())


def _words(text):
    return text.lower().translate(_WORD_TRANS).translate(_DIGIT_TRANS).split()


def _grams(word):
    word = "<" + word[:36] + ">"
    return [
        word[i:i + k]
        for k in (3, 4, 5)
        for i in range(len(word) - k + 1)
    ]


def _style_tokens(text):
    pieces = text.split()[:105]
    result = []
    shapes = []
    for i, piece in enumerate(pieces):
        shape = piece[:24].translate(_SHAPE_TRANS)
        shape = " ".join(shape.split())
        shape = "".join(
            c for j, c in enumerate(shape)
            if j < 2 or c != shape[j - 1] or c != shape[j - 2]
        )
        shapes.append(shape)
        low = piece.lower().translate(_DIGIT_TRANS)
        if i < 12:
            result.append("h=" + low)
            result.append("c=" + piece.translate(_DIGIT_TRANS))
        if i < 5:
            result.append(str(i) + "=" + shape)
        if i >= len(pieces) - 4:
            result.append("e=" + low)
        if (
            "(" in piece or ")" in piece or "\\" in piece
            or ":" in piece or "/" in piece
            or piece.isupper()
        ):
            result.append("p=" + low)
        if i and i < 20:
            result.append("b=" + pieces[i - 1].lower() + "_" + low)
    for k in (2, 3, 4):
        result.extend(
            "s=" + "_".join(shapes[i:i + k])
            for i in range(min(28, len(shapes) - k + 1))
        )
    result.append("start=" + "_".join(shapes[:4]))
    result.append("end=" + "_".join(shapes[-3:]))
    result.append("len=" + str(min(len(pieces) // 5, 20)))
    return result or ["empty"]


class _SparseFeatures:
    def __init__(self):
        self.widths = (208, 1024, 192)
        self.minimums = (2, 3, 3)
        self.vectorizers = [
            HashingVectorizer(
                n_features=1 << 24,
                analyzer="word",
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 3),
                alternate_sign=False,
                binary=True,
                norm=None,
                dtype=np.float32,
            ),
            HashingVectorizer(
                n_features=1 << 25,
                analyzer="char",
                lowercase=False,
                ngram_range=(3, 5),
                alternate_sign=False,
                binary=True,
                norm=None,
                dtype=np.float32,
            ),
            HashingVectorizer(
                n_features=1 << 22,
                analyzer=_style_tokens,
                lowercase=False,
                alternate_sign=False,
                binary=True,
                norm=None,
                dtype=np.float32,
            ),
        ]
        self.maps = []
        self.width = sum(self.widths)
        self.boundaries = [0]

    @staticmethod
    def _documents(texts, kind):
        if kind == 0:
            return [" ".join(_words(t)[:120]) or "empty" for t in texts]
        if kind == 1:
            return [" " + t.lower()[:600] + " " for t in texts]
        return texts

    @staticmethod
    def _pack(matrix, mapping, width):
        ids = mapping[matrix.indices]
        valid = ids != 0
        rows = np.repeat(
            np.arange(matrix.shape[0], dtype=np.int32),
            np.diff(matrix.indptr),
        )[valid]
        ids = ids[valid]
        counts = np.bincount(rows, minlength=matrix.shape[0])
        starts = np.cumsum(counts) - counts
        positions = np.arange(len(ids), dtype=np.int64) - starts[rows]
        keep = positions < width
        result = np.zeros((matrix.shape[0], width), dtype=np.int32)
        result[rows[keep], positions[keep]] = ids[keep]
        return result

    def fit_transform(self, texts):
        n = len(texts)
        result = np.zeros((n, self.width), dtype=np.int32)
        weights = [np.zeros(1, dtype=np.float32)]
        frequencies = [np.zeros(1, dtype=np.int32)]
        offset = 1
        col = 0
        for kind, vectorizer in enumerate(self.vectorizers):
            width = self.widths[kind]
            df = np.zeros(vectorizer.n_features, dtype=np.int32)
            matrices = []
            for start in range(0, n, 2048):
                docs = self._documents(texts[start:start + 2048], kind)
                matrix = vectorizer.transform(docs)
                matrix.sum_duplicates()
                matrix.sort_indices()
                np.add.at(df, matrix.indices, 1)
                matrices.append(matrix)
            selected = np.flatnonzero(df >= self.minimums[kind])
            mapping = np.zeros(vectorizer.n_features, dtype=np.int32)
            mapping[selected] = np.arange(
                offset, offset + len(selected), dtype=np.int32
            )
            freq = df[selected]
            frequencies.append(freq.copy())
            idf = np.log(
                (n + 1.0) / (freq.astype(np.float32) + 1.0)
            ) + 1.0
            weights.append(idf.astype(np.float32))
            self.maps.append(mapping)
            offset += len(selected)
            self.boundaries.append(offset)
            for j, matrix in enumerate(matrices):
                start = j * 2048
                result[start:start + matrix.shape[0], col:col + width] = (
                    self._pack(matrix, mapping, width)
                )
            col += width
            del matrices, df, selected, matrix
        self.size = offset
        self.idf = np.concatenate(weights)
        self.df = np.concatenate(frequencies)
        return result

    def transform(self, texts):
        result = np.zeros((len(texts), self.width), dtype=np.int32)
        col = 0
        for kind, vectorizer in enumerate(self.vectorizers):
            width = self.widths[kind]
            docs = self._documents(texts, kind)
            matrix = vectorizer.transform(docs)
            matrix.sum_duplicates()
            matrix.sort_indices()
            result[:, col:col + width] = self._pack(
                matrix, self.maps[kind], width
            )
            col += width
        return result


class _Retrieval:
    def __init__(self, sparse):
        self.width = sparse.widths[0] + sparse.widths[1]
        self.word_width = sparse.widths[0]
        self.size = sparse.boundaries[2]
        self.weight = np.zeros(self.size, dtype=np.float32)
        boundary = sparse.boundaries[1]
        df = sparse.df[:self.size]
        idf = sparse.idf[:self.size]
        word = np.arange(self.size) < boundary
        valid = (df > 0) & (
            (word & (df <= 6000)) | (~word & (df <= 1100))
        )
        self.weight[valid] = np.power(idf[valid] / 5.0, 1.28)
        self.index = None
        self.labels = None

    def _matrix(self, x):
        blocks = []
        for start in range(0, len(x), 1024):
            ids = x[start:start + 1024, :self.width]
            vals = self.weight[ids]
            for lo, hi, coefficient in (
                (0, self.word_width, 0.78),
                (self.word_width, self.width, 0.625),
            ):
                v = vals[:, lo:hi]
                scale = np.sqrt(np.sum(v * v, axis=1, keepdims=True))
                v *= coefficient / np.maximum(scale, 1e-6)
            valid = vals > 0
            counts = valid.sum(1, dtype=np.int32)
            indptr = np.empty(len(ids) + 1, dtype=np.int32)
            indptr[0] = 0
            np.cumsum(counts, out=indptr[1:])
            block = sp.csr_matrix(
                (vals[valid], ids[valid], indptr),
                shape=(len(ids), self.size),
                dtype=np.float32,
            )
            block.sort_indices()
            blocks.append(block)
        return sp.vstack(blocks, format="csr")

    def fit(self, x, labels):
        matrix = self._matrix(x)
        self.index = matrix.transpose().tocsr()
        self.index.sort_indices()
        self.labels = np.asarray(labels, dtype=np.int64)
        return self

    def features(self, x):
        outputs = []
        k = min(48, len(self.labels))
        for start in range(0, len(x), 64):
            query = self._matrix(x[start:start + 64])
            sim = (query @ self.index).toarray()
            idx = np.argpartition(sim, -k, axis=1)[:, -k:]
            scores = np.take_along_axis(sim, idx, axis=1)
            order = np.argsort(-scores, axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, axis=1)
            scores = np.take_along_axis(scores, order, axis=1)
            labels = self.labels[idx]
            indicator = (
                labels[:, :, None] == np.arange(4)[None, None, :]
            ).astype(np.float32)
            s = scores[:, :, None]
            maximum = (indicator * s).max(1)
            features = [maximum]
            for count, power in ((5, 2.0), (24, 3.5), (48, 7.0)):
                ws = np.power(s[:, :count], power)
                result = (indicator[:, :count] * ws).sum(1)
                result /= np.maximum(ws.sum(1), 1e-12)
                features.append(result)
            features.append(
                indicator[:, 0] * np.maximum(scores[:, :1], 0.0)
            )
            features.append(
                (indicator * np.maximum(s - 0.32, 0.0)).sum(1)
                / (1.0 + np.maximum(s - 0.32, 0.0).sum(1))
            )
            outputs.append(np.stack(features, axis=2))
        return np.concatenate(outputs, axis=0).astype(np.float32)


class _BagNet(nn.Module):
    def __init__(self, size, idf, widths, hidden, mix, dropout, power):
        super().__init__()
        self.widths = widths
        self.mix = mix
        self.hidden = hidden
        self.dropout = dropout
        self.register_buffer("idf", (idf / 5.0).pow(power))
        self.emb = nn.Embedding(size, hidden or 4, padding_idx=0)
        if hidden:
            nn.init.normal_(self.emb.weight, std=0.026)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.32),
                nn.Linear(hidden, 4),
            )
        else:
            nn.init.zeros_(self.emb.weight)
            self.bias = nn.Parameter(torch.zeros(4))
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def forward(self, ids):
        weights = self.idf[ids.long()]
        groups = []
        for w, coefficient in zip(weights.split(self.widths, 1), self.mix):
            groups.append(
                w * (coefficient / w.square().sum(
                    1, keepdim=True
                ).clamp_min(1.0).sqrt())
            )
        weights = F.dropout(
            torch.cat(groups, 1), self.dropout, self.training
        )
        h = F.embedding_bag(
            ids,
            self.emb.weight,
            mode="sum",
            per_sample_weights=weights,
            padding_idx=0,
        )
        if self.hidden:
            return self.head(h)
        return h + self.bias


class _Vocabulary:
    def __init__(self, texts, length=88, gram_count=18):
        self.length = length
        self.gram_count = gram_count
        count = Counter()
        for text in texts:
            count.update(_words(text)[:length])
        self.words = ["<pad>", "<unk>"] + [
            word for word, _ in count.most_common()
        ]
        self.lookup = {w: i for i, w in enumerate(self.words[2:], 2)}
        self.freq = np.array(
            [0, 1] + [count[w] for w in self.words[2:]],
            dtype=np.float32,
        )
        gc = Counter()
        for word in self.words[2:]:
            gc.update(_grams(word))
        self.grams = {
            g: i + 1 for i, (g, _) in enumerate(gc.most_common(145000))
        }
        self.table = np.zeros(
            (len(self.words), gram_count), dtype=np.int32
        )
        for i, word in enumerate(self.words[2:], 2):
            self.table[i] = self.encode_grams(word)

    def encode_grams(self, word):
        ids = [self.grams.get(g, 0) for g in _grams(word)]
        ids = [i for i in ids if i]
        if len(ids) > self.gram_count:
            step = len(ids) / self.gram_count
            ids = [
                ids[int((j + 0.5) * step)]
                for j in range(self.gram_count)
            ]
        return ids + [0] * (self.gram_count - len(ids))

    def encode(self, texts, include_oov=False):
        x = np.zeros((len(texts), self.length), dtype=np.int32)
        shape = np.zeros_like(x)
        extra = None
        if include_oov:
            extra = np.zeros(
                (len(texts), self.length, self.gram_count),
                dtype=np.int32,
            )
        for j, text in enumerate(texts):
            raw = text.translate(_RAW_TRANS).split()[:self.length]
            if not raw:
                x[j, 0] = 1
                shape[j, 0] = 1
                continue
            for k, token in enumerate(raw):
                word = token.lower().translate(_DIGIT_TRANS)
                idx = self.lookup.get(word, 1)
                x[j, k] = idx
                if token.isdigit():
                    code = 5 + min(len(token), 5)
                elif token.isupper():
                    code = 3
                elif token.istitle():
                    code = 2
                elif token.islower():
                    code = 1
                else:
                    code = 4
                shape[j, k] = code
                if include_oov and idx == 1:
                    extra[j, k] = self.encode_grams(word)
        return x, shape, extra


def _subword_sum(table, grams):
    shape = grams.shape
    flat = grams.reshape(-1, shape[-1])
    value = F.embedding_bag(
        flat, table.weight, mode="sum", padding_idx=0
    )
    norm = flat.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
    return (value / norm).reshape(*shape[:-1], -1)


class _SkipGram(nn.Module):
    def __init__(self, nwords, ngrams, dim):
        super().__init__()
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        self.context = nn.Embedding(nwords, dim, padding_idx=0)
        for table in (self.word, self.sub, self.context):
            nn.init.normal_(table.weight, std=0.052)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, centers, targets, gram_table):
        h = self.word(centers)
        h = h + _subword_sum(self.sub, gram_table[centers.long()])
        c = self.context(targets)
        group = 256
        h = h.reshape(-1, group, h.shape[-1])
        c = c.reshape(-1, group, c.shape[-1])
        scores = torch.bmm(h, c.transpose(1, 2))
        labels = torch.arange(group, device=h.device)
        labels = labels.unsqueeze(0).expand(h.shape[0], -1).reshape(-1)
        return F.cross_entropy(scores.reshape(-1, group), labels)


class _ConvBlock(nn.Module):
    def __init__(self, dim, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim, dim * 2, 3, padding=dilation, dilation=dilation
        )
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, valid):
        z = self.norm(h) * valid
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        z = F.glu(z, dim=-1)
        return (h + self.drop(self.out(z))) * valid


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, h, valid):
        batch, length, dim = h.shape
        qkv = self.qkv(self.norm(h)).reshape(
            batch, length, 3, self.heads, dim // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        mask = valid.squeeze(-1)[:, None, None, :]
        z = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        z = z.transpose(1, 2).reshape(batch, length, dim)
        h = h + self.drop(self.out(z))
        return (h + self.ff(h)) * valid


class _RecurrentBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.rnn = nn.GRU(
            dim, dim // 2, batch_first=True, bidirectional=True
        )
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(0.18)

    def forward(self, h, valid):
        z, _ = self.rnn(self.norm(h) * valid)
        return (h + self.drop(self.out(z))) * valid


class _SequenceNet(nn.Module):
    def __init__(
        self, nwords, ngrams, dim, length, architecture,
        initial=None, word_dropout=0.12,
    ):
        super().__init__()
        self.word_dropout = word_dropout
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        self.shape = nn.Embedding(12, dim, padding_idx=0)
        nn.init.normal_(self.shape.weight, std=0.015)
        if initial is None:
            nn.init.normal_(self.word.weight, std=0.10)
            nn.init.normal_(self.sub.weight, std=0.075)
        else:
            with torch.no_grad():
                self.word.weight.copy_(initial[0])
                self.sub.weight.copy_(initial[1])
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.sub.weight[0].zero_()
            self.word.weight[1].zero_()
            self.shape.weight[0].zero_()
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Parameter(torch.randn(1, length, dim) * 0.025)
        self.input_dropout = nn.Dropout(0.30)
        self.blocks = nn.ModuleList()
        for kind in architecture:
            if kind == "a":
                self.blocks.append(_AttentionBlock(dim, 4, 0.15))
            elif kind == "r":
                self.blocks.append(_RecurrentBlock(dim))
            else:
                self.blocks.append(_ConvBlock(dim, int(kind), 0.18))
        self.norm = nn.LayerNorm(dim)
        self.pool_score = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 2, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Dropout(0.36),
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(dim, 4),
        )
        self.direct = nn.Linear(dim, 4)

    def forward(self, x, shapes, grams):
        valid = x.ne(0)
        if self.training and self.word_dropout:
            keep = torch.rand(x.shape, device=x.device) >= self.word_dropout
            keep[:, 0] = True
            valid = valid & keep
        mask = valid.unsqueeze(-1)
        sub = _subword_sum(self.sub, grams)
        h = self.input_norm(self.word(x) + sub + self.shape(shapes))
        h = self.input_dropout(h + self.pos) * mask
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        mean = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        maximum = h.masked_fill(~mask, -1e4).amax(1)
        score = self.pool_score(h).masked_fill(~mask, -1e4)
        attention = torch.softmax(score, dim=1)
        attended = torch.bmm(
            attention.transpose(1, 2), h
        ).flatten(1)
        pooled = torch.cat((mean, maximum, attended), dim=1)
        return self.head(pooled) + self.direct(mean)


def _lr_factor(step, total, warmup=0.08):
    progress = min(1.0, step / max(1, total))
    if progress < warmup:
        return 0.08 + 0.92 * progress / warmup
    phase = (progress - warmup) / (1.0 - warmup)
    return 0.055 + 0.945 * (0.5 + 0.5 * math.cos(math.pi * phase))


def _center(scores):
    return scores - scores.mean(1, keepdim=True)


class _StackNet(nn.Module):
    def __init__(self, channels, models):
        super().__init__()
        self.models = models
        self.coefficients = nn.Parameter(torch.zeros(models))
        self.temperature = nn.Parameter(torch.tensor(0.70))
        self.bias = nn.Parameter(torch.zeros(4))
        self.local = nn.Sequential(
            nn.Linear(channels, 32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 12),
            nn.SiLU(),
            nn.Linear(12, 1, bias=False),
        )
        self.cross = nn.Sequential(
            nn.Linear(channels * 4, 40),
            nn.SiLU(),
            nn.Dropout(0.32),
            nn.Linear(40, 4, bias=False),
        )
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.cross[-1].weight)

    def forward(self, features):
        base = features[:, :, :self.models]
        weights = self.coefficients.softmax(0)
        combined = (base * weights).sum(-1)
        local = self.local(features).squeeze(-1)
        cross = self.cross(features.flatten(1))
        return (
            combined * self.temperature.exp()
            + self.bias + local + 0.55 * cross
        )


class Classifier:
    def __init__(self):
        self.batch_size = 32

    def _optimizer(self, params, lr, decay):
        return torch.optim.AdamW(
            params,
            lr=lr,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=decay,
            fused=self.device.type == "cuda",
        )

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _train_bag(self, x, y, indices, config, reserve):
        hidden, mix, dropout, power, lr, epochs = config
        model = _BagNet(
            self.sparse.size, self.idf, self.sparse.widths,
            hidden, mix, dropout, power,
        ).to(self.device)
        opt = self._optimizer(model.parameters(), lr, 0.012)
        batch = 512 if hidden else 768
        total = epochs * math.ceil(len(indices) / batch)
        step = 0
        completed = 0
        for epoch in range(epochs):
            model.train()
            order = indices[
                torch.randperm(len(indices), device=self.device)
            ]
            for idx in order.split(batch):
                opt.param_groups[0]["lr"] = lr * _lr_factor(
                    step, total, 0.045
                )
                opt.zero_grad(set_to_none=True)
                logits = model(x[idx])
                loss = F.cross_entropy(
                    logits, y[idx],
                    label_smoothing=0.012 if hidden else 0.004,
                )
                loss.backward()
                opt.step()
                step += 1
                if step % 96 == 0:
                    self._sync()
                    if self._remaining() < reserve:
                        break
            self._sync()
            completed += 1
            if self._remaining() < reserve:
                break
        opt.zero_grad(set_to_none=True)
        del opt
        model.eval()
        return model, completed

    def _pretrain(self, x_np, dim, epochs, window, seed, reserve):
        rng = np.random.default_rng(seed)
        model = _SkipGram(
            len(self.vocab.words), len(self.vocab.grams) + 1, dim
        ).to(self.device)
        opt = self._optimizer(model.parameters(), 0.0042, 0.002)
        freq = self.vocab.freq / max(1.0, self.vocab.freq.sum())
        freq = np.maximum(freq, 1e-12)
        keep_prob = np.minimum(
            1.0, np.sqrt(0.0013 / freq) + 0.0013 / freq
        )
        keep_prob[0] = 0.0
        batch = 8192
        repeats = 3
        for epoch in range(epochs):
            keep = rng.random(x_np.shape, dtype=np.float32) < keep_prob[x_np]
            lengths = keep.sum(1, dtype=np.int32)
            flat_np = x_np[keep]
            if len(flat_np) < batch:
                break
            ends = np.cumsum(lengths, dtype=np.int32)
            starts = ends - lengths
            flat = torch.as_tensor(flat_np, device=self.device)
            left = torch.as_tensor(
                np.repeat(starts, lengths), device=self.device
            )
            right = torch.as_tensor(
                np.repeat(ends, lengths), device=self.device
            )
            positions = torch.arange(
                len(flat), device=self.device, dtype=torch.int32
            )
            lo = torch.maximum(left, positions - window)
            hi = torch.minimum(right, positions + window + 1)
            eligible = torch.nonzero(hi - lo > 1).flatten()
            if len(eligible) < batch:
                break
            for repetition in range(repeats):
                order = eligible[
                    torch.randperm(len(eligible), device=self.device)
                ]
                nb = len(order) // batch
                for j in range(nb):
                    idx = order[j * batch:(j + 1) * batch]
                    lower = lo[idx]
                    span = hi[idx] - lower - 1
                    target_idx = lower + (
                        torch.rand(batch, device=self.device) * span
                    ).to(torch.int32)
                    target_idx = target_idx + (
                        target_idx >= idx
                    ).to(torch.int32)
                    progress = (
                        epoch + (repetition + j / nb) / repeats
                    ) / epochs
                    opt.param_groups[0]["lr"] = 0.0042 * _lr_factor(
                        progress, 1.0, 0.06
                    )
                    opt.zero_grad(set_to_none=True)
                    loss = model(
                        flat[idx], flat[target_idx.long()], self.gram_table
                    )
                    loss.backward()
                    opt.step()
                    if j % 128 == 127:
                        self._sync()
                        if self._remaining() < reserve:
                            break
                self._sync()
                if self._remaining() < reserve:
                    break
            if self._remaining() < reserve:
                break
        with torch.no_grad():
            word = (
                model.word.weight.detach()
                + 0.45 * model.context.weight.detach()
            )
            sub = model.sub.weight.detach().clone()
            word[0].zero_()
            word[1].zero_()
            sub[0].zero_()
        del opt, model
        return word, sub

    def _train_sequence(
        self, x, shapes, y, indices, config, initial, reserve
    ):
        architecture, dim, epochs, dropout, lr = config
        model = _SequenceNet(
            len(self.vocab.words),
            len(self.vocab.grams) + 1,
            dim, self.vocab.length, architecture,
            initial, dropout,
        ).to(self.device)
        embeddings = [model.word.weight, model.sub.weight]
        embedding_ids = {id(p) for p in embeddings}
        rest = [
            p for p in model.parameters() if id(p) not in embedding_ids
        ]
        embedding_lr = lr * (0.46 if initial is not None else 1.65)
        opt = self._optimizer([
            {"params": embeddings, "lr": embedding_lr,
             "weight_decay": 0.003},
            {"params": rest, "lr": lr, "weight_decay": 0.025},
        ], lr, 0.025)
        batch = 256
        total = epochs * math.ceil(len(indices) / batch)
        step = 0
        average = None
        average_count = 0
        completed = 0
        use_amp = self.device.type == "cuda" and "r" not in architecture
        for epoch in range(epochs):
            model.train()
            order = indices[
                torch.randperm(len(indices), device=self.device)
            ]
            for idx in order.split(batch):
                factor = _lr_factor(step, total, 0.09)
                opt.param_groups[0]["lr"] = embedding_lr * factor
                opt.param_groups[1]["lr"] = lr * factor
                xb = x[idx]
                grams = self.gram_table[xb.long()]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    logits = model(xb, shapes[idx], grams)
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=0.021
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                step += 1
                if step % 96 == 0:
                    self._sync()
                    if self._remaining() < reserve:
                        break
            self._sync()
            completed += 1
            if epoch >= max(2, epochs // 2):
                with torch.no_grad():
                    if average is None:
                        average = [
                            p.detach().clone() for p in model.parameters()
                        ]
                    else:
                        for a, p in zip(average, model.parameters()):
                            a.lerp_(p.detach(), 1.0 / (average_count + 1))
                    average_count += 1
            if self._remaining() < reserve:
                break
        if average is not None:
            with torch.no_grad():
                for p, a in zip(model.parameters(), average):
                    p.copy_(a)
        opt.zero_grad(set_to_none=True)
        del opt, average
        model.eval()
        return model, completed

    @torch.no_grad()
    def _evaluate_model(self, model, kind, indices):
        result = []
        for idx in indices.split(192):
            if kind == "bag":
                score = model(self._sparse_x[idx])
            else:
                xb = self._x[idx]
                score = model(
                    xb, self._shapes[idx], self.gram_table[xb.long()]
                )
            result.append(_center(score.float()))
        return torch.cat(result)

    def _fit_pair(self, kind, config, initial=None):
        start = time.monotonic()
        if kind == "bag":
            model, completed = self._train_bag(
                self._sparse_x, self._y, self._train_idx, config, 125
            )
            epochs = config[-1]
        else:
            model, completed = self._train_sequence(
                self._x, self._shapes, self._y,
                self._train_idx, config, initial, 125,
            )
            epochs = config[2]
        if completed < min(3, epochs) and self.models:
            del model
            return False
        validation = self._evaluate_model(
            model, kind, self._validation_idx
        )
        reference = self._evaluate_model(
            model, kind, self._train_idx[:3072]
        )
        scale = float(reference.square().mean().sqrt().clamp_min(0.25))
        validation = validation / scale
        self._sync()
        elapsed = time.monotonic() - start
        if completed == epochs and self._remaining() > 1.42 * elapsed + 110:
            if kind == "bag":
                full, full_epochs = self._train_bag(
                    self._sparse_x, self._y, self._all_idx, config, 90
                )
            else:
                full, full_epochs = self._train_sequence(
                    self._x, self._shapes, self._y,
                    self._all_idx, config, initial, 90,
                )
            if full_epochs >= max(3, epochs - 1):
                del model
                model = full
                reference = self._evaluate_model(
                    model, kind, self._all_idx[:3072]
                )
                scale = float(
                    reference.square().mean().sqrt().clamp_min(0.25)
                )
            del full
        self.models.append((kind, model, scale))
        self._validation_scores.append(validation)
        self._sync()
        return completed == epochs

    @staticmethod
    def _meta_features(scores, retrieval):
        raw = torch.stack(scores, dim=2)
        probability = torch.softmax(raw * 2.15, dim=1)
        mean = raw.mean(2, keepdim=True)
        spread = (raw - mean).square().mean(2, keepdim=True).sqrt()
        pmean = probability.mean(2, keepdim=True)
        vote = (
            raw == raw.amax(1, keepdim=True)
        ).float().mean(2, keepdim=True)
        gap = mean - mean.amax(1, keepdim=True)
        confidence = pmean.amax(1, keepdim=True).expand_as(pmean)
        retrieval = retrieval.float()
        similarity = retrieval[:, :, :1].amax(1, keepdim=True)
        similarity = similarity.expand_as(mean)
        return torch.cat(
            (
                raw, probability, mean, spread, pmean, vote, gap,
                confidence, retrieval, similarity,
                retrieval[:, :, 1:4] * similarity,
                retrieval[:, :, :1] * pmean,
            ),
            dim=2,
        )

    def _train_stack(self, retrieval):
        features = self._meta_features(
            self._validation_scores, retrieval
        ).detach()
        labels = self._y[self._validation_idx]
        n = len(labels)
        self.stack = []
        self.stack_scale = None
        if n < 128 or self._remaining() < 12:
            return
        for run in range(5):
            if self._remaining() < 12:
                break
            net = _StackNet(
                features.shape[2], len(self.models)
            ).to(self.device)
            opt = self._optimizer(net.parameters(), 0.009, 0.055)
            epochs = (15, 20, 24, 17, 22)[run]
            batch = 384
            total = epochs * math.ceil(n / batch)
            step = 0
            for epoch in range(epochs):
                net.train()
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    opt.param_groups[0]["lr"] = (
                        0.009 * _lr_factor(step, total, 0.08)
                    )
                    opt.zero_grad(set_to_none=True)
                    z = net(features[idx])
                    loss = F.cross_entropy(
                        z, labels[idx],
                        label_smoothing=0.002 if run % 2 else 0.0,
                    )
                    loss = loss + 0.0015 * (
                        net.coefficients.square().mean()
                        + net.bias.square().mean()
                    )
                    loss.backward()
                    opt.step()
                    step += 1
                if epoch % 5 == 4:
                    self._sync()
                    if self._remaining() < 10:
                        break
            net.eval()
            self.stack.append(net)
            del opt
        self._sync()

    def fit(self, X_train, y_train, seed):
        self.deadline = time.monotonic() + 4100
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(0).total_memory
            fraction = min(
                0.85, (total_memory - 5.0 * 1024 ** 3) / total_memory
            )
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.models = []
        self.stack = []
        self.retrieval = None
        self._validation_scores = []
        texts = [_clean(t) for t in X_train]
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        rng = np.random.default_rng(int(seed) + 137)
        validation_parts = []
        train_parts = []
        for c in range(4):
            ids = rng.permutation(np.flatnonzero(labels == c))
            count = min(max(1, int(round(len(ids) * 0.18))), max(0, len(ids) - 1))
            validation_parts.append(ids[:count])
            train_parts.append(ids[count:])
        train_np = rng.permutation(np.concatenate(train_parts))
        validation_np = rng.permutation(np.concatenate(validation_parts))
        if not len(validation_np):
            validation_np = train_np.copy()
        self._train_idx = torch.as_tensor(
            train_np, dtype=torch.long, device=self.device
        )
        self._validation_idx = torch.as_tensor(
            validation_np, dtype=torch.long, device=self.device
        )
        self._all_idx = torch.as_tensor(
            rng.permutation(n), dtype=torch.long, device=self.device
        )
        self._y = torch.as_tensor(labels, device=self.device)

        self.sparse = _SparseFeatures()
        sparse_np = self.sparse.fit_transform(texts)
        self._sparse_x = torch.as_tensor(sparse_np, device=self.device)
        self.idf = torch.as_tensor(self.sparse.idf, device=self.device)

        self._fit_pair(
            "bag", (0, (0.56, 0.34, 0.10), 0.35, 0.65, 0.075, 15)
        )

        retrieval_features = torch.zeros(
            (len(validation_np), 4, 6),
            dtype=torch.float32, device=self.device,
        )
        if self._remaining() > 350:
            retriever = _Retrieval(self.sparse)
            retriever.fit(sparse_np[train_np], labels[train_np])
            validation_retrieval = retriever.features(
                sparse_np[validation_np]
            )
            retrieval_features = torch.as_tensor(
                validation_retrieval, device=self.device
            )
            retriever.index = None
            retriever.fit(sparse_np, labels)
            self.retrieval = retriever
            del validation_retrieval
        del sparse_np

        if self._remaining() > 400:
            self._fit_pair(
                "bag", (64, (0.48, 0.40, 0.12), 0.48, 0.65, 0.009, 9)
            )
        if self._remaining() > 500:
            self._fit_pair(
                "bag", (48, (0.30, 0.52, 0.18), 0.43, 0.42, 0.007, 9)
            )
        if self._remaining() > 600:
            self._fit_pair(
                "bag", (0, (0.68, 0.19, 0.13), 0.24, 0.95, 0.060, 12)
            )
        del self._sparse_x
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        if self._remaining() > 300:
            self.vocab = _Vocabulary(texts)
            sequence_np, shapes_np, _ = self.vocab.encode(texts)
            self._x = torch.as_tensor(sequence_np, device=self.device)
            self._shapes = torch.as_tensor(shapes_np, device=self.device)
            self.gram_table = torch.as_tensor(
                self.vocab.table, device=self.device
            )
            if self._remaining() > 320:
                self._fit_pair(
                    "seq", ("112", 128, 9, 0.115, 0.0020)
                )
            if self._remaining() > 650:
                initial = self._pretrain(
                    sequence_np, 128, 9, 7, int(seed) + 107, 490
                )
                for config, minimum in (
                    (("11a", 128, 8, 0.125, 0.0016), 205),
                    (("12", 128, 8, 0.10, 0.0018), 220),
                    (("1r", 128, 8, 0.115, 0.00155), 270),
                    (("1aa", 128, 8, 0.15, 0.0014), 260),
                ):
                    if self._remaining() > minimum:
                        if not self._fit_pair("seq", config, initial):
                            break
                del initial
            if self._remaining() > 720:
                initial = self._pretrain(
                    sequence_np, 128, 8, 19, int(seed) + 311, 440
                )
                for config, minimum in (
                    (("121", 128, 8, 0.14, 0.0017), 220),
                    (("1a", 128, 8, 0.10, 0.00155), 220),
                    (("r1", 128, 8, 0.13, 0.0016), 280),
                ):
                    if self._remaining() > minimum:
                        if not self._fit_pair("seq", config, initial):
                            break
                del initial
            del self._x, self._shapes, sequence_np, shapes_np

        self._train_stack(retrieval_features)
        del self._validation_scores, self._train_idx
        del self._validation_idx, self._all_idx, self._y
        del retrieval_features
        self._sync()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.has_sequence = any(kind == "seq" for kind, _, _ in self.models)
        for _, model, _ in self.models:
            model.eval()
        if len(X_train):
            self.predict(X_train[:1])
        return self

    def _combine(self, scores, retrieval):
        raw = torch.stack(scores, dim=2)
        mean = raw.mean(2)
        probability = torch.softmax(raw * 2.0, dim=1).mean(2)
        base = 1.80 * mean + 1.05 * probability
        if not self.stack:
            return base
        features = self._meta_features(scores, retrieval)
        stacked = torch.stack(
            [net(features) for net in self.stack], dim=0
        ).mean(0)
        return 0.90 * stacked + 0.10 * base

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        answers = []
        batch = self.batch_size
        for start in range(0, n, 512):
            texts = [_clean(t) for t in X[start:start + 512]]
            size = len(texts)
            sparse_np = self.sparse.transform(texts)
            if self.retrieval is not None:
                retrieval_np = self.retrieval.features(sparse_np)
            else:
                retrieval_np = np.zeros((size, 4, 6), dtype=np.float32)
            if self.has_sequence:
                seq_np, shapes_np, extra_np = self.vocab.encode(
                    texts, include_oov=True
                )
            for j in range(0, size, batch):
                count = min(batch, size - j)
                sparse_batch = np.zeros(
                    (batch, self.sparse.width), dtype=np.int32
                )
                sparse_batch[:count] = sparse_np[j:j + count]
                sparse_x = torch.as_tensor(
                    sparse_batch, device=self.device
                )
                retrieval_batch = np.zeros(
                    (batch, 4, 6), dtype=np.float32
                )
                retrieval_batch[:count] = retrieval_np[j:j + count]
                retrieval = torch.as_tensor(
                    retrieval_batch, device=self.device
                )
                if self.has_sequence:
                    seq_batch = np.zeros(
                        (batch, self.vocab.length), dtype=np.int32
                    )
                    seq_batch[:, 0] = 1
                    seq_batch[:count] = seq_np[j:j + count]
                    shape_batch = np.zeros_like(seq_batch)
                    shape_batch[:, 0] = 1
                    shape_batch[:count] = shapes_np[j:j + count]
                    extra_batch = np.zeros(
                        (batch, self.vocab.length, self.vocab.gram_count),
                        dtype=np.int32,
                    )
                    extra_batch[:count] = extra_np[j:j + count]
                    seq_x = torch.as_tensor(seq_batch, device=self.device)
                    shapes = torch.as_tensor(
                        shape_batch, device=self.device
                    )
                    extra = torch.as_tensor(
                        extra_batch, device=self.device
                    )
                    grams = self.gram_table[seq_x.long()] + extra
                scores = []
                for kind, model, scale in self.models:
                    if kind == "bag":
                        logits = model(sparse_x)
                    else:
                        logits = model(seq_x, shapes, grams)
                    scores.append(_center(logits.float()) / scale)
                score = self._combine(scores, retrieval)
                answers.append(score[:count].argmax(dim=1))
        return torch.cat(answers).cpu().numpy().astype(np.int64, copy=False)
