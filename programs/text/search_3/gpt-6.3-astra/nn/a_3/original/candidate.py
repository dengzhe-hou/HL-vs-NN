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
    chr(i): " " + chr(i) + " " for i in range(33, 127)
    if not (
        48 <= i <= 57 or 65 <= i <= 90 or 97 <= i <= 122
    )
})
_SHAPE_TRANS = str.maketrans({
    **{chr(i): "a" for i in range(97, 123)},
    **{chr(i): "A" for i in range(65, 91)},
    **{chr(i): "0" for i in range(48, 58)},
})


def _clean(text):
    text = text.lower()
    text = text.replace("&amp;", " and ").replace("&quot;", " ")
    text = text.replace("&lt;", " ").replace("&gt;", " ")
    text = text.replace("&#39;", "'").replace("&apos;", "'")
    text = text.replace("#39;", "'").replace("quot;", " ")
    text = text.replace("\\", " ").replace("\n", " ")
    return " ".join(text.split())


def _words(text):
    return text.translate(_WORD_TRANS).translate(_DIGIT_TRANS).split()


def _raw_tokens(text):
    text = text[:1000].replace("  ", " ¦ ")
    return text.translate(_RAW_TRANS).split()


def _shape(text):
    s = text[:650].translate(_SHAPE_TRANS)
    for ch in ("a", "A", "0"):
        for length in (32, 16, 8, 6, 5):
            s = s.replace(ch * length, ch * 4)
    return "^" + s + "$"


def _grams(word):
    word = "<" + word[:36] + ">"
    return [
        word[i:i + k]
        for k in (3, 4, 5)
        for i in range(len(word) - k + 1)
    ]


def _lr_factor(step, total, warmup=0.08):
    p = step / max(1, total)
    if p < warmup:
        return 0.08 + 0.92 * p / warmup
    p = min(1.0, (p - warmup) / (1.0 - warmup))
    return 0.045 + 0.955 * (0.5 + 0.5 * math.cos(math.pi * p))


class _SparseFeatures:
    def __init__(self):
        self.specs = [
            (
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
                192,
                2,
            ),
            (
                HashingVectorizer(
                    n_features=1 << 24,
                    analyzer="char",
                    lowercase=False,
                    ngram_range=(3, 5),
                    alternate_sign=False,
                    binary=True,
                    norm=None,
                    dtype=np.float32,
                ),
                1024,
                3,
            ),
            (
                HashingVectorizer(
                    n_features=1 << 21,
                    analyzer="char",
                    lowercase=False,
                    ngram_range=(3, 6),
                    alternate_sign=False,
                    binary=True,
                    norm=None,
                    dtype=np.float32,
                ),
                512,
                5,
            ),
        ]
        self.maps = []
        self.widths = [s[1] for s in self.specs]
        self.width = sum(self.widths)
        self.offsets = [1]

    def _documents(self, raw, clean, kind):
        if kind == 0:
            return [" ".join(_words(t)[:120]) or "empty" for t in clean]
        if kind == 1:
            return [" " + t[:650] + " " for t in clean]
        return [_shape(t) for t in raw]

    @staticmethod
    def _pack(matrix, mapping, width):
        n = matrix.shape[0]
        ids = mapping[matrix.indices]
        valid = ids != 0
        rows = np.repeat(
            np.arange(n, dtype=np.int32), np.diff(matrix.indptr)
        )[valid]
        ids = ids[valid]
        counts = np.bincount(rows, minlength=n)
        starts = np.cumsum(counts) - counts
        positions = np.arange(len(ids), dtype=np.int64) - starts[rows]
        keep = positions < width
        result = np.zeros((n, width), dtype=np.int32)
        result[rows[keep], positions[keep]] = ids[keep]
        return result

    def fit_transform(self, raw, clean):
        n = len(raw)
        result = np.zeros((n, self.width), dtype=np.int32)
        weights = [np.zeros(1, dtype=np.float32)]
        frequencies = [np.zeros(1, dtype=np.int32)]
        offset = 1
        col = 0
        for kind, (vectorizer, width, minimum) in enumerate(self.specs):
            df = np.zeros(vectorizer.n_features, dtype=np.int32)
            matrices = []
            for start in range(0, n, 1536):
                docs = self._documents(
                    raw[start:start + 1536],
                    clean[start:start + 1536],
                    kind,
                )
                matrix = vectorizer.transform(docs)
                matrix.sum_duplicates()
                matrix.sort_indices()
                np.add.at(df, matrix.indices, 1)
                matrices.append(matrix)
            selected = np.flatnonzero(df >= minimum)
            mapping = np.zeros(vectorizer.n_features, dtype=np.int32)
            mapping[selected] = np.arange(
                offset, offset + len(selected), dtype=np.int32
            )
            freq = df[selected]
            idf = np.log(
                (n + 1.0) / (freq.astype(np.float32) + 1.0)
            ) + 1.0
            weights.append(np.power(idf / 5.0, 0.72).astype(np.float32))
            frequencies.append(freq.copy())
            self.maps.append(mapping)
            offset += len(selected)
            self.offsets.append(offset)
            for j, matrix in enumerate(matrices):
                start = j * 1536
                result[start:start + matrix.shape[0], col:col + width] = (
                    self._pack(matrix, mapping, width)
                )
            col += width
            del matrices, matrix, df, selected, freq, idf
        self.size = offset
        self.idf = np.concatenate(weights)
        self.df = np.concatenate(frequencies)
        return result

    def transform(self, raw, clean):
        result = np.zeros((len(raw), self.width), dtype=np.int32)
        col = 0
        for kind, (vectorizer, width, _) in enumerate(self.specs):
            docs = self._documents(raw, clean, kind)
            matrix = vectorizer.transform(docs)
            matrix.sum_duplicates()
            matrix.sort_indices()
            result[:, col:col + width] = self._pack(
                matrix, self.maps[kind], width
            )
            col += width
        return result


class _BagNet(nn.Module):
    def __init__(self, size, idf, hidden, proportions, dropout, power):
        super().__init__()
        self.hidden = hidden
        self.proportions = proportions
        self.dropout = dropout
        self.register_buffer("idf", idf.pow(power))
        self.emb = nn.Embedding(size, hidden or 4, padding_idx=0)
        if hidden:
            nn.init.normal_(self.emb.weight, std=0.022)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.32),
                nn.Linear(hidden, 4),
            )
            self.direct = nn.Linear(hidden, 4, bias=False)
        else:
            nn.init.zeros_(self.emb.weight)
            self.bias = nn.Parameter(torch.zeros(4))
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def forward(self, ids):
        weights = self.idf[ids.long()]
        parts = weights.split((192, 1024, 512), dim=1)
        normalized = []
        for part, proportion in zip(parts, self.proportions):
            normalized.append(
                part * (
                    proportion /
                    part.square().sum(1, keepdim=True).clamp_min(1.0).sqrt()
                )
            )
        weights = F.dropout(
            torch.cat(normalized, dim=1), self.dropout, self.training
        )
        h = torch.bmm(
            weights.unsqueeze(1), self.emb(ids)
        ).squeeze(1)
        if self.hidden:
            return self.head(h) + self.direct(h)
        return h + self.bias


class _Vocabulary:
    def __init__(self, texts, raw, gram_count=18):
        self.length = 88
        self.raw_length = 112
        self.gram_count = gram_count
        count = Counter()
        for text in texts:
            count.update(_words(text)[:self.length])
        for symbol in (
            ".", ",", "!", "?", "'", '"', ":", ";", "-", "/", "\\",
            "(", ")", "[", "]", "&", "#", "%", "$", "+", "=", "@",
            "*", "_", "<", ">", "|", "¦", "{", "}", "~", "^", "`",
        ):
            count[symbol] += 1
        self.words = ["<pad>", "<unk>"] + [
            word for word, _ in count.most_common()
        ]
        self.lookup = {w: i for i, w in enumerate(self.words[2:], 2)}
        self.freq = np.asarray(
            [0, 1] + [count[w] for w in self.words[2:]],
            dtype=np.float32,
        )
        gc = Counter()
        for word in self.words[2:]:
            gc.update(_grams(word))
        self.grams = {
            g: i + 1
            for i, (g, _) in enumerate(gc.most_common(145000))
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

    @staticmethod
    def _case(token):
        if token.isdigit():
            return 5 + min(len(token), 5)
        if token.isupper():
            return 2 if len(token) > 1 else 3
        if token.istitle():
            return 4
        if token.islower():
            return 1
        if token.isalnum():
            return 5
        return 11

    def encode(self, texts, raw_mode=False, include_oov=False):
        length = self.raw_length if raw_mode else self.length
        x = np.zeros((len(texts), length), dtype=np.int32)
        case = np.zeros((len(texts), length), dtype=np.int32)
        extra = None
        if include_oov:
            extra = np.zeros(
                (len(texts), length, self.gram_count), dtype=np.int32
            )
        for j, text in enumerate(texts):
            if raw_mode:
                tokens = _raw_tokens(text)[:length]
                words = [
                    w.lower().translate(_DIGIT_TRANS) for w in tokens
                ]
                case[j, :len(tokens)] = [self._case(w) for w in tokens]
            else:
                words = _words(text)[:length]
            if not words:
                x[j, 0] = 1
                continue
            ids = [self.lookup.get(w, 1) for w in words]
            x[j, :len(ids)] = ids
            if include_oov:
                for k, idx in enumerate(ids):
                    if idx == 1:
                        extra[j, k] = self.encode_grams(words[k])
        return x, case, extra


class _SkipGram(nn.Module):
    def __init__(self, nwords, ngrams, dim):
        super().__init__()
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        self.context = nn.Embedding(nwords, dim, padding_idx=0)
        for table in (self.word, self.sub, self.context):
            nn.init.normal_(table.weight, std=0.055)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, centers, targets, gram_table):
        grams = gram_table[centers.long()]
        norm = grams.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        h = self.word(centers) + self.sub(grams).sum(1) / norm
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
        qkv = self.qkv(self.norm(h))
        qkv = qkv.reshape(
            batch, length, 3, self.heads, dim // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        mask = valid.squeeze(-1).bool()[:, None, None, :]
        z = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        z = z.transpose(1, 2).reshape(batch, length, dim)
        h = h + self.drop(self.out(z))
        return (h + self.ff(h)) * valid


class _SequenceNet(nn.Module):
    def __init__(
        self, nwords, ngrams, dim, length, architecture,
        initial=None, word_dropout=0.12, raw_mode=False,
    ):
        super().__init__()
        self.raw_mode = raw_mode
        self.word_dropout = word_dropout
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        if initial is None:
            nn.init.normal_(self.word.weight, std=0.10)
            nn.init.normal_(self.sub.weight, std=0.08)
        else:
            with torch.no_grad():
                self.word.weight.copy_(initial[0])
                self.sub.weight.copy_(initial[1])
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.word.weight[1].zero_()
            self.sub.weight[0].zero_()
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Parameter(torch.randn(1, length, dim) * 0.045)
        if raw_mode:
            self.case = nn.Embedding(12, dim, padding_idx=0)
            nn.init.normal_(self.case.weight, std=0.10)
            with torch.no_grad():
                self.case.weight[0].zero_()
        self.input_dropout = nn.Dropout(0.28)
        self.blocks = nn.ModuleList()
        for kind in architecture:
            if kind == "a":
                self.blocks.append(_AttentionBlock(dim, 4, 0.14))
            else:
                self.blocks.append(_ConvBlock(dim, int(kind), 0.17))
        self.norm = nn.LayerNorm(dim)
        self.pool_score = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 2, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Dropout(0.34),
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(0.29),
            nn.Linear(dim, 4),
        )
        self.direct = nn.Linear(dim, 4)

    def forward(self, x, grams, case):
        valid = x.ne(0)
        if self.training and self.word_dropout:
            keep = torch.rand(x.shape, device=x.device) >= self.word_dropout
            keep[:, 0] = True
            valid = valid & keep
        mask = valid.unsqueeze(-1)
        norm = grams.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        sub = self.sub(grams).sum(2) / norm
        word = self.word(x)
        if self.training:
            word = word * F.dropout(
                torch.ones_like(word[:, :, :1]), 0.075, True
            )
        h = self.input_norm(word + sub)
        h = h + self.pos
        if self.raw_mode:
            h = h + self.case(case)
        h = self.input_dropout(h) * mask
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        count = mask.sum(1).clamp_min(1)
        mean = (h * mask).sum(1) / count
        maximum = h.masked_fill(~mask, -1e4).amax(1)
        score = self.pool_score(h).masked_fill(~mask, -1e4)
        attention = torch.softmax(score.float(), dim=1)
        attended = torch.bmm(
            attention.transpose(1, 2), h.float()
        ).flatten(1)
        pooled = torch.cat((mean, maximum, attended), dim=1)
        return self.head(pooled) + self.direct(mean)


class _Neighbors:
    def __init__(self, sparse, kind):
        self.kind = kind
        self.begin = sparse.offsets[kind]
        self.end = sparse.offsets[kind + 1]
        self.start_col = sum(sparse.widths[:kind])
        self.stop_col = self.start_col + sparse.widths[kind]
        self.size = self.end - self.begin
        freq = sparse.df[self.begin:self.end].astype(np.float32)
        cutoff = 2600 if kind == 0 else 240
        self.weight = np.zeros(self.size + 1, dtype=np.float32)
        self.weight[1:] = np.where(
            freq <= cutoff,
            np.log((1.0 + cutoff) / (1.0 + freq)) ** 0.55
            if np.all(freq <= cutoff) else
            np.maximum(
                np.log((1.0 + cutoff) / (1.0 + freq)), 0.0
            ) ** 0.55,
            0.0,
        )
        self.weight[1:] += (freq <= cutoff).astype(np.float32) * 0.55

    def _matrix(self, packed):
        ids = packed[:, self.start_col:self.stop_col]
        n = len(ids)
        columns = []
        values = []
        counts = []
        for start in range(0, n, 2048):
            z = ids[start:start + 2048]
            local = np.where(z != 0, z - self.begin + 1, 0)
            w = self.weight[local]
            valid = w > 0
            norm = np.sqrt(
                np.maximum(np.sum(w * w, axis=1, keepdims=True), 1e-8)
            )
            w = w / norm
            columns.append((local[valid] - 1).astype(np.int32, copy=False))
            values.append(w[valid].astype(np.float32, copy=False))
            counts.append(valid.sum(1, dtype=np.int32))
        indptr = np.empty(n + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(np.concatenate(counts), out=indptr[1:])
        return sp.csr_matrix(
            (np.concatenate(values), np.concatenate(columns), indptr),
            shape=(n, self.size),
            dtype=np.float32,
        )

    def fit(self, packed, labels):
        matrix = self._matrix(packed)
        self.index = matrix.T.tocsr()
        self.labels = np.asarray(labels, dtype=np.int64).copy()
        return self

    def query(self, packed, exclude=None):
        n = len(packed)
        result = np.zeros((n, 4, 3), dtype=np.float32)
        for start in range(0, n, 128):
            query = self._matrix(packed[start:start + 128])
            similarities = (query @ self.index).tocsr()
            for j in range(query.shape[0]):
                a, b = similarities.indptr[j:j + 2]
                if a == b:
                    continue
                scores = similarities.data[a:b]
                indices = similarities.indices[a:b]
                if exclude is not None:
                    scores[exclude[indices]] = 0.0
                if len(scores) > 48:
                    top = np.argpartition(scores, -48)[-48:]
                    scores = scores[top]
                    indices = indices[top]
                valid = scores > 0
                if not valid.any():
                    continue
                scores = scores[valid]
                labels = self.labels[indices[valid]]
                row = result[start + j]
                np.maximum.at(row[:, 0], labels, scores)
                w = scores.astype(np.float64) ** 3
                mass = np.bincount(labels, weights=w, minlength=4)
                row[:, 1] = mass / (mass.sum() + 0.012)
                w = scores.astype(np.float64) ** 8
                mass = np.bincount(labels, weights=w, minlength=4)
                row[:, 2] = mass / (mass.sum() + 0.00004)
        return result


class _Stacker(nn.Module):
    def __init__(self, groups, nonlinear):
        super().__init__()
        self.groups = groups
        self.nonlinear = nonlinear
        self.base = nn.Parameter(torch.full((groups,), 2.8 / groups))
        self.prob = nn.Parameter(torch.full((groups,), 0.65 / groups))
        self.neighbor = nn.Parameter(
            torch.tensor([0.25, 0.2, 0.3, 0.25, 0.2, 0.3])
        )
        self.bias = nn.Parameter(torch.zeros(4))
        self.adjust = nn.Parameter(torch.zeros(4, groups))
        if nonlinear:
            self.net = nn.Sequential(
                nn.Linear(groups * 2 + 6 + 4, 24),
                nn.SiLU(),
                nn.Dropout(0.18),
                nn.Linear(24, 12),
                nn.SiLU(),
                nn.Linear(12, 1, bias=False),
            )
            nn.init.zeros_(self.net[-1].weight)

    def forward(self, scores, neighbors):
        p = torch.softmax(scores * 2.1, dim=1)
        p = p - 0.25
        z = (
            (scores * self.base).sum(2)
            + (p * self.prob).sum(2)
            + (neighbors * self.neighbor).sum(2)
            + (scores * self.adjust).sum(2)
            + self.bias
        )
        if self.nonlinear:
            mean = scores.mean(2, keepdim=True)
            spread = (scores - mean).square().mean(2, keepdim=True).sqrt()
            confidence = mean.amax(1, keepdim=True).expand_as(mean)
            agreement = p.mean(2, keepdim=True)
            features = torch.cat(
                (scores, p, neighbors, mean, spread, confidence, agreement),
                dim=2,
            )
            z = z + self.net(features).squeeze(-1)
        return z


class Classifier:
    def __init__(self):
        self.batch_size = 32

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _optimizer(self, params, lr, decay):
        return torch.optim.AdamW(
            params,
            lr=lr,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=decay,
            fused=self.device.type == "cuda",
        )

    def _train_bag(self, x, y, train_ids, config, stop):
        hidden, proportions, dropout, power, lr, epochs = config
        model = _BagNet(
            self.sparse.size, self.idf, hidden,
            proportions, dropout, power,
        ).to(self.device)
        opt = self._optimizer(model.parameters(), lr, 0.012)
        batch = 512 if hidden else 768
        total = epochs * math.ceil(len(train_ids) / batch)
        step = 0
        for epoch in range(epochs):
            model.train()
            order = train_ids[
                torch.randperm(len(train_ids), device=self.device)
            ]
            for idx in order.split(batch):
                opt.param_groups[0]["lr"] = lr * _lr_factor(step, total, 0.045)
                opt.zero_grad(set_to_none=True)
                logits = model(x[idx])
                loss = F.cross_entropy(
                    logits, y[idx],
                    label_smoothing=0.012 if hidden else 0.005,
                )
                loss.backward()
                opt.step()
                step += 1
                if step % 96 == 0:
                    self._sync()
                    if time.monotonic() >= stop:
                        break
            self._sync()
            if time.monotonic() >= stop:
                break
        del opt
        model.eval()
        return model

    def _pretrain(self, x_np, dim, epochs, window, seed, stop):
        rng = np.random.default_rng(seed)
        model = _SkipGram(
            len(self.vocab.words), len(self.vocab.grams) + 1, dim
        ).to(self.device)
        opt = self._optimizer(model.parameters(), 0.004, 0.002)
        freq = self.vocab.freq / max(1.0, self.vocab.freq.sum())
        freq = np.maximum(freq, 1e-12)
        keep_prob = np.minimum(
            1.0, np.sqrt(0.0014 / freq) + 0.0014 / freq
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
            eligible = torch.nonzero(hi - lo > 1, as_tuple=False).flatten()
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
                    opt.param_groups[0]["lr"] = 0.004 * _lr_factor(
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
                        if time.monotonic() >= stop:
                            break
                self._sync()
                if time.monotonic() >= stop:
                    break
            if time.monotonic() >= stop:
                break
        with torch.no_grad():
            word = (
                model.word.weight.detach()
                + 0.42 * model.context.weight.detach()
            )
            sub = model.sub.weight.detach().clone()
            word[0].zero_()
            word[1].zero_()
            sub[0].zero_()
        del opt, model
        return word, sub

    def _train_sequence(
        self, x, case, y, train_ids, config, initial, stop
    ):
        architecture, raw_mode, use_initial, epochs, dropout, lr = config
        dim = 128
        model = _SequenceNet(
            len(self.vocab.words),
            len(self.vocab.grams) + 1,
            dim,
            x.shape[1],
            architecture,
            initial if use_initial else None,
            dropout,
            raw_mode,
        ).to(self.device)
        embedding_params = [
            model.word.weight,
            model.sub.weight,
        ]
        embedding_ids = {id(p) for p in embedding_params}
        rest = [
            p for p in model.parameters() if id(p) not in embedding_ids
        ]
        embedding_lr = lr * (0.52 if use_initial else 1.65)
        opt = self._optimizer([
            {
                "params": embedding_params,
                "lr": embedding_lr,
                "weight_decay": 0.003,
            },
            {"params": rest, "lr": lr, "weight_decay": 0.025},
        ], lr, 0.025)
        batch = 256
        total = epochs * math.ceil(len(train_ids) / batch)
        step = 0
        average = None
        average_count = 0
        use_amp = self.device.type == "cuda"
        for epoch in range(epochs):
            model.train()
            order = train_ids[
                torch.randperm(len(train_ids), device=self.device)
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
                    logits = model(xb, grams, case[idx])
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=0.021
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                step += 1
                if step % 96 == 0:
                    self._sync()
                    if time.monotonic() >= stop:
                        break
            self._sync()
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
            if time.monotonic() >= stop:
                break
        if average is not None:
            with torch.no_grad():
                for p, a in zip(model.parameters(), average):
                    p.copy_(a)
        del opt, average
        model.eval()
        return model

    @torch.no_grad()
    def _evaluate_model(self, model, kind, data, ids):
        result = []
        for idx in ids.split(128):
            if kind == 0:
                scores = model(data[0][idx])
            else:
                x, case = data[kind]
                xb = x[idx]
                scores = model(
                    xb, self.gram_table[xb.long()], case[idx]
                )
            result.append(scores.float())
        return torch.cat(result, dim=0)

    @staticmethod
    def _center(scores):
        return scores - scores.mean(1, keepdim=True)

    def _fit_stack(self, scores, neighbors, labels):
        self.stackers = []
        groups = scores.shape[2]
        for nonlinear, epochs, weight in (
            (False, 110, 0.60),
            (True, 65, 0.40),
        ):
            model = _Stacker(groups, nonlinear).to(self.device)
            opt = torch.optim.AdamW(
                model.parameters(), lr=0.018, weight_decay=0.025
            )
            total = epochs * math.ceil(len(labels) / 512)
            step = 0
            for epoch in range(epochs):
                model.train()
                order = torch.randperm(len(labels), device=self.device)
                for idx in order.split(512):
                    opt.param_groups[0]["lr"] = (
                        0.018 * _lr_factor(step, total, 0.04)
                    )
                    opt.zero_grad(set_to_none=True)
                    s = scores[idx]
                    noise = 0.035 * torch.randn_like(s)
                    z = model(s + noise, neighbors[idx])
                    loss = F.cross_entropy(
                        z, labels[idx], label_smoothing=0.001
                    )
                    loss = (
                        loss
                        + 0.018 * model.adjust.square().sum()
                        + 0.0015 * model.bias.square().sum()
                        + 0.0007 * model.base.square().sum()
                        + 0.0004 * model.neighbor.square().sum()
                    )
                    loss.backward()
                    opt.step()
                    step += 1
                if epoch % 10 == 9:
                    self._sync()
                    if self._remaining() < 45:
                        break
            model.eval()
            self.stackers.append((model, weight))
            del opt

    def _build_model(
        self, spec, data, y, train_ids, initial, stop
    ):
        kind, config = spec
        if kind == 0:
            return self._train_bag(
                data[0], y, train_ids, config, stop
            )
        x, case = data[kind]
        return self._train_sequence(
            x, case, y, train_ids, config, initial, stop
        )

    def fit(self, X_train, y_train, seed):
        self.deadline = time.monotonic() + 4070
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        rng = np.random.default_rng(int(seed) + 7951)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(0).total_memory
            fraction = min(
                0.855, (total_memory - 4.75 * 1024 ** 3) / total_memory
            )
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        raw = [str(t) for t in X_train]
        clean = [_clean(t) for t in raw]
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        y = torch.as_tensor(labels, device=self.device)
        self.models = []
        self.stackers = []
        self.neighbors = []

        validation_parts = []
        for k in range(4):
            indices = np.flatnonzero(labels == k)
            rng.shuffle(indices)
            validation_parts.append(indices[:max(1, len(indices) // 6)])
        val_np = np.concatenate(validation_parts)
        rng.shuffle(val_np)
        excluded = np.zeros(n, dtype=bool)
        excluded[val_np] = True
        train_np = np.flatnonzero(~excluded)
        val_ids = torch.as_tensor(val_np, device=self.device)
        train_ids = torch.as_tensor(train_np, device=self.device)
        all_ids = torch.arange(n, device=self.device)

        self.sparse = _SparseFeatures()
        packed = self.sparse.fit_transform(raw, clean)
        sparse_x = torch.as_tensor(packed, device=self.device)
        self.idf = torch.as_tensor(
            self.sparse.idf, device=self.device
        )

        self.vocab = _Vocabulary(clean, raw)
        seq_np, case_np, _ = self.vocab.encode(clean)
        raw_np, raw_case_np, _ = self.vocab.encode(raw, raw_mode=True)
        self.gram_table = torch.as_tensor(
            self.vocab.table, device=self.device
        )
        data = [
            sparse_x,
            (
                torch.as_tensor(seq_np, device=self.device),
                torch.as_tensor(case_np, device=self.device),
            ),
            (
                torch.as_tensor(raw_np, device=self.device),
                torch.as_tensor(raw_case_np, device=self.device),
            ),
        ]
        del case_np, raw_np, raw_case_np

        neighbor_features = []
        for kind in (0, 1):
            neighbor = _Neighbors(self.sparse, kind)
            neighbor.fit(packed, labels)
            self.neighbors.append(neighbor)
            features = []
            for start in range(0, len(val_np), 1024):
                idx = val_np[start:start + 1024]
                features.append(neighbor.query(packed[idx], excluded))
            neighbor_features.append(np.concatenate(features))
        validation_neighbors = torch.as_tensor(
            np.concatenate(neighbor_features, axis=2),
            device=self.device,
        )
        del neighbor_features, features, packed

        initial = None
        if self._remaining() > 850:
            initial = self._pretrain(
                seq_np, 128, 10, 10, int(seed) + 107,
                min(
                    self.deadline - 700,
                    time.monotonic() + 0.24 * self._remaining(),
                ),
            )
        del seq_np

        specs = [
            (0, (0, (0.60, 0.37, 0.10), 0.34, 1.0, 0.073, 15)),
            (1, ("11a", False, True, 8, 0.12, 0.00165)),
            (2, ("12a", True, True, 8, 0.095, 0.00165)),
            (0, (64, (0.52, 0.43, 0.14), 0.47, 1.0, 0.0085, 9)),
            (1, ("112", False, False, 9, 0.115, 0.0020)),
            (1, ("12", False, True, 8, 0.10, 0.0018)),
            (2, ("112", True, False, 9, 0.085, 0.00195)),
            (0, (48, (0.29, 0.60, 0.18), 0.42, 0.66, 0.007, 9)),
            (1, ("1aa", False, True, 8, 0.145, 0.00145)),
        ]
        if initial is None:
            specs = [
                (kind, config if kind == 0 else (
                    config[0], config[1], False,
                    config[3], config[4], config[5],
                ))
                for kind, config in specs
            ]

        validation_scores = []
        durations = []
        completed = []
        reserve = 135.0
        for i, spec in enumerate(specs):
            estimated_refit = 1.36 * sum(durations)
            if i and self._remaining() < estimated_refit + reserve + 100:
                break
            start = time.monotonic()
            stop = self.deadline - estimated_refit - reserve
            if i == 0:
                stop = max(stop, start + 10.0)
            model = self._build_model(
                spec, data, y, train_ids, initial, stop
            )
            kind = spec[0]
            val_score = self._evaluate_model(
                model, kind, data, val_ids
            )
            train_score = self._evaluate_model(
                model, kind, data, train_ids[:3072]
            )
            calibration = self._center(
                train_score
            ).square().mean().sqrt().clamp_min(0.25)
            validation_scores.append(
                self._center(val_score) / calibration
            )
            self._sync()
            durations.append(time.monotonic() - start)
            completed.append(spec)
            del model, val_score, train_score
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if self._remaining() < 1.35 * sum(durations) + reserve:
                break

        for i, spec in enumerate(completed):
            if i and self._remaining() < 100:
                break
            stop = self.deadline - 75
            model = self._build_model(
                spec, data, y, all_ids, initial, stop
            )
            kind = spec[0]
            train_score = self._evaluate_model(
                model, kind, data, all_ids[:3072]
            )
            calibration = float(
                self._center(train_score)
                .square().mean().sqrt().clamp_min(0.25)
            )
            self.models.append((model, kind, calibration))
            del train_score
            self._sync()

        del data, sparse_x, initial
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        validation_scores = torch.stack(
            validation_scores[:len(self.models)], dim=2
        )
        if self._remaining() > 30:
            self._fit_stack(
                validation_scores, validation_neighbors, y[val_ids]
            )

        for model, _, _ in self.models:
            model.eval()
        self._sync()
        if n:
            self.predict(X_train[:1])
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        answers = []
        batch = self.batch_size
        active_kinds = {kind for _, kind, _ in self.models}
        for start in range(0, n, 512):
            raw = [str(t) for t in X[start:start + 512]]
            clean = [_clean(t) for t in raw]
            size = len(raw)
            packed = self.sparse.transform(raw, clean)
            neighbor_np = np.concatenate(
                [neighbor.query(packed) for neighbor in self.neighbors],
                axis=2,
            )
            encoded = {}
            if 1 in active_kinds:
                encoded[1] = self.vocab.encode(
                    clean, raw_mode=False, include_oov=True
                )
            if 2 in active_kinds:
                encoded[2] = self.vocab.encode(
                    raw, raw_mode=True, include_oov=True
                )
            for j in range(0, size, batch):
                count = min(batch, size - j)
                sparse_batch = np.zeros(
                    (batch, self.sparse.width), dtype=np.int32
                )
                sparse_batch[:count] = packed[j:j + count]
                sparse_x = torch.as_tensor(
                    sparse_batch, device=self.device
                )
                neighbor_batch = np.zeros(
                    (batch, 4, 6), dtype=np.float32
                )
                neighbor_batch[:count] = neighbor_np[j:j + count]
                neighbor_x = torch.as_tensor(
                    neighbor_batch, device=self.device
                )
                sequence_data = {}
                for kind, (ids, cases, extras) in encoded.items():
                    length = ids.shape[1]
                    xb = np.zeros((batch, length), dtype=np.int32)
                    xb[:, 0] = 1
                    xb[:count] = ids[j:j + count]
                    cb = np.zeros((batch, length), dtype=np.int32)
                    cb[:count] = cases[j:j + count]
                    eb = np.zeros(
                        (batch, length, self.vocab.gram_count),
                        dtype=np.int32,
                    )
                    eb[:count] = extras[j:j + count]
                    xt = torch.as_tensor(xb, device=self.device)
                    ct = torch.as_tensor(cb, device=self.device)
                    et = torch.as_tensor(eb, device=self.device)
                    grams = self.gram_table[xt.long()] + et
                    sequence_data[kind] = (xt, grams, ct)
                outputs = []
                for model, kind, calibration in self.models:
                    if kind == 0:
                        logits = model(sparse_x)
                    else:
                        logits = model(*sequence_data[kind])
                    outputs.append(
                        self._center(logits.float()) / calibration
                    )
                scores = torch.stack(outputs, dim=2)
                if self.stackers:
                    prediction = sum(
                        weight * model(scores, neighbor_x)
                        for model, weight in self.stackers
                    )
                else:
                    prediction = (
                        scores.mean(2)
                        + 0.30 * torch.softmax(scores * 2.0, dim=1).mean(2)
                        + 0.12 * neighbor_x.mean(2)
                    )
                answers.append(prediction[:count].argmax(1))
        return torch.cat(answers).cpu().numpy().astype(np.int64, copy=False)
