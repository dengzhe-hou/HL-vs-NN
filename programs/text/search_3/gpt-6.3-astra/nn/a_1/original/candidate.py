import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


_WORD_TRANS = str.maketrans({
    chr(i): " " for i in range(128)
    if not (48 <= i <= 57 or 97 <= i <= 122)
})
_CASE_TRANS = str.maketrans({
    chr(i): " " for i in range(128)
    if not (48 <= i <= 57 or 65 <= i <= 90 or 97 <= i <= 122)
})
_DIGIT_TRANS = str.maketrans("123456789", "000000000")
_PUNCT = ".,:;!?$%&@+-=/()[]'\""
_SURFACE_TRANS = str.maketrans({
    chr(i): (
        " " + chr(i) + " " if chr(i) in _PUNCT else " "
    )
    for i in range(128)
    if not (48 <= i <= 57 or 65 <= i <= 90 or 97 <= i <= 122)
})


def _clean(text):
    text = text.replace("&amp;", " & ").replace("&quot;", '"')
    text = text.replace("&lt;", " < ").replace("&gt;", " > ")
    text = text.replace("&#39;", "'").replace("&apos;", "'")
    text = text.replace("#39;", "'").replace("quot;", '"')
    text = text.replace("\\", " ").replace("\n", " ")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    return " ".join(text.split())


def _words(text):
    return text.lower().translate(_WORD_TRANS).translate(
        _DIGIT_TRANS
    ).split()


def _shape(word):
    if len(word) == 1 and word in _PUNCT:
        return 7
    if word.isdigit():
        return 5
    if word.islower():
        return 1
    if word.isupper():
        return 3 if len(word) > 1 else 2
    if word.istitle():
        return 2
    if any(c.isdigit() for c in word):
        return 6
    return 4


def _grams(word):
    word = "<" + word[:36] + ">"
    return [
        word[i:i + k]
        for k in (3, 4, 5)
        for i in range(len(word) - k + 1)
    ]


def _style_document(text):
    raw = text.translate(_SURFACE_TRANS).split()[:120]
    words = [w.lower().translate(_DIGIT_TRANS) for w in raw]
    shapes = [str(_shape(w)) for w in raw]
    result = []
    for i, (word, shape) in enumerate(zip(words, shapes)):
        if i < 10:
            result.append("h_" + word)
            if i < 4:
                result.append("p" + str(i) + "_" + word)
        if i >= len(words) - 6:
            result.append("e_" + word)
        if shape != "1":
            result.append("c" + shape + "_" + word)
        if i + 1 < len(words):
            other = words[i + 1]
            if shape == "7" or shapes[i + 1] == "7":
                result.append("s_" + word + "_" + other)
            if i < 12:
                result.append("b_" + word + "_" + other)
        if i + 3 < len(words):
            result.append("t_" + "".join(shapes[i:i + 4]))
    return " ".join(result) or "empty"


class _SparseFeatures:
    def __init__(self):
        self.specs = [
            (
                HashingVectorizer(
                    n_features=1 << 23,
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
                192, 2,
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
                960, 3,
            ),
            (
                HashingVectorizer(
                    n_features=1 << 21,
                    analyzer="word",
                    tokenizer=str.split,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=(1, 1),
                    alternate_sign=False,
                    binary=True,
                    norm=None,
                    dtype=np.float32,
                ),
                160, 3,
            ),
        ]
        self.maps = []
        self.widths = tuple(s[1] for s in self.specs)
        self.width = sum(self.widths)

    @staticmethod
    def _documents(texts, kind):
        if kind == 0:
            return [
                " ".join(_words(t)[:120]) or "empty"
                for t in texts
            ]
        if kind == 1:
            return [" " + t.lower()[:600] + " " for t in texts]
        return [_style_document(t) for t in texts]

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

    def fit_transform(self, texts):
        n = len(texts)
        result = np.zeros((n, self.width), dtype=np.int32)
        weights = [np.zeros(1, dtype=np.float32)]
        offset = 1
        col = 0
        for kind, (vectorizer, width, minimum) in enumerate(self.specs):
            df = np.zeros(vectorizer.n_features, dtype=np.int32)
            matrices = []
            for start in range(0, n, 2048):
                docs = self._documents(texts[start:start + 2048], kind)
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
            freq = df[selected].astype(np.float32)
            idf = np.log((n + 1.0) / (freq + 1.0)) + 1.0
            weights.append(np.power(idf / 5.0, 0.65).astype(np.float32))
            self.maps.append(mapping)
            offset += len(selected)
            for j, matrix in enumerate(matrices):
                start = j * 2048
                result[start:start + matrix.shape[0], col:col + width] = (
                    self._pack(matrix, mapping, width)
                )
            col += width
            del matrices, matrix, df, selected, freq, idf
        self.size = offset
        self.idf = np.concatenate(weights)
        return result

    def transform(self, texts):
        result = np.zeros((len(texts), self.width), dtype=np.int32)
        col = 0
        for kind, (vectorizer, width, _) in enumerate(self.specs):
            docs = self._documents(texts, kind)
            matrix = vectorizer.transform(docs)
            matrix.sum_duplicates()
            matrix.sort_indices()
            result[:, col:col + width] = self._pack(
                matrix, self.maps[kind], width
            )
            col += width
        return result


class _BagNet(nn.Module):
    def __init__(self, size, idf, widths, hidden, ratios, dropout, power):
        super().__init__()
        self.widths = widths
        self.ratios = ratios
        self.hidden = hidden
        self.dropout = dropout
        self.register_buffer("idf", idf.pow(power))
        self.emb = nn.Embedding(size, hidden or 4, padding_idx=0)
        if hidden:
            nn.init.normal_(self.emb.weight, std=0.025)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.35),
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
        pieces = []
        for part, ratio in zip(weights.split(self.widths, dim=1), self.ratios):
            part = part * (
                ratio / part.square().sum(1, keepdim=True).clamp_min(1).sqrt()
            )
            pieces.append(part)
        weights = F.dropout(
            torch.cat(pieces, dim=1), self.dropout, self.training
        )
        h = torch.bmm(weights.unsqueeze(1), self.emb(ids)).squeeze(1)
        if self.hidden:
            return self.head(h) + self.direct(h)
        return h + self.bias


class _LexicalKernel:
    def __init__(self):
        self.vectorizer = HashingVectorizer(
            n_features=1 << 22,
            analyzer="word",
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            binary=False,
            alternate_sign=False,
            norm=None,
            dtype=np.float32,
        )

    @staticmethod
    def _docs(texts):
        return [
            " ".join(t.lower().translate(_WORD_TRANS).split()[:110])
            or "empty"
            for t in texts
        ]

    def _weight(self, matrix):
        matrix.sum_duplicates()
        matrix.data = (
            (1.0 + np.log(matrix.data)) * self.idf[matrix.indices]
        ).astype(np.float32)
        matrix.eliminate_zeros()
        matrix = normalize(matrix, norm="l2", copy=False)
        matrix.sort_indices()
        return matrix

    def fit_transform(self, texts):
        matrix = self.vectorizer.transform(self._docs(texts))
        matrix.sum_duplicates()
        df = np.bincount(
            matrix.indices, minlength=self.vectorizer.n_features
        ).astype(np.float32)
        self.idf = np.log((len(texts) + 1.0) / (df + 1.0)).astype(
            np.float32
        )
        self.idf[df > max(400, len(texts) * 0.045)] = 0.0
        self.idf[df == 0] = 0.0
        return self._weight(matrix)

    def set_reference(self, matrix, labels):
        self.reference = matrix.transpose().tocsr()
        self.reference.sort_indices()
        self.labels = np.asarray(labels, dtype=np.int64)

    def transform(self, texts):
        return self._weight(self.vectorizer.transform(self._docs(texts)))

    def scores(self, matrix):
        n = matrix.shape[0]
        out = np.zeros((n, 16), dtype=np.float32)
        for start in range(0, n, 128):
            similarities = matrix[start:start + 128] @ self.reference
            for i in range(similarities.shape[0]):
                a = similarities.indptr[i]
                b = similarities.indptr[i + 1]
                if a == b:
                    continue
                values = similarities.data[a:b]
                indices = similarities.indices[a:b]
                if len(values) > 48:
                    take = np.argpartition(values, -48)[-48:]
                    values = values[take]
                    indices = indices[take]
                order = np.lexsort((indices, -values))
                values = values[order]
                labels = self.labels[indices[order]]
                row = out[start + i]
                np.maximum.at(row[:4], labels, values)
                w = values ** 3
                row[4:8] = np.bincount(
                    labels, weights=w, minlength=4
                ) / (w.sum() + 0.005)
                w = np.exp((values - values[0]) * 19.0)
                row[8:12] = np.bincount(
                    labels, weights=w, minlength=4
                ) / (w.sum() + 0.001)
                w = np.maximum(values - 0.24, 0.0) ** 2
                row[12:16] = np.bincount(
                    labels, weights=w, minlength=4
                ) / (w.sum() + 0.055)
        return out


class _Vocabulary:
    def __init__(self, texts, length=80, gram_count=12):
        self.length = length
        self.gram_count = gram_count
        count = Counter()
        for text in texts:
            count.update(_words(text)[:length])
        self.words = ["<pad>", "<unk>", "<mask>"] + [
            word for word, _ in count.most_common()
        ]
        self.lookup = {w: i for i, w in enumerate(self.words[3:], 3)}
        self.freq = np.array(
            [0, 1, 0] + [count[w] for w in self.words[3:]],
            dtype=np.float32,
        )
        gc = Counter()
        for word in self.words[3:]:
            gc.update(_grams(word))
        self.grams = {
            g: i + 1
            for i, (g, _) in enumerate(gc.most_common(135000))
        }
        self.table = np.zeros(
            (len(self.words), gram_count), dtype=np.int32
        )
        for i, word in enumerate(self.words[3:], 3):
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
        shapes = np.zeros_like(x)
        extra = None
        if include_oov:
            extra = np.zeros(
                (len(texts), self.length, self.gram_count),
                dtype=np.int32,
            )
        for j, text in enumerate(texts):
            original = text.translate(_CASE_TRANS).split()[:self.length]
            if not original:
                x[j, 0] = 1
                continue
            words = [w.lower().translate(_DIGIT_TRANS) for w in original]
            ids = [self.lookup.get(w, 1) for w in words]
            x[j, :len(ids)] = ids
            shapes[j, :len(ids)] = [_shape(w) for w in original]
            if include_oov:
                for k, idx in enumerate(ids):
                    if idx == 1:
                        extra[j, k] = self.encode_grams(words[k])
        return x, shapes, extra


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
    def __init__(self, dim, heads, dropout, expansion=2):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expansion, dim),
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


class _TextEncoder(nn.Module):
    def __init__(
        self, nwords, ngrams, dim, length, architecture,
        initial=None, dropout=0.16, input_dropout=0.28
    ):
        super().__init__()
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        self.shape = nn.Embedding(8, dim, padding_idx=0)
        nn.init.normal_(self.shape.weight, std=0.018)
        if initial is None:
            nn.init.normal_(self.word.weight, std=0.10)
            nn.init.normal_(self.sub.weight, std=0.075)
        else:
            with torch.no_grad():
                self.word.weight.copy_(initial[0])
                self.sub.weight.copy_(initial[1])
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.word.weight[1].zero_()
            self.sub.weight[0].zero_()
            self.shape.weight[0].zero_()
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Parameter(torch.randn(1, length, dim) * 0.035)
        self.input_dropout = nn.Dropout(input_dropout)
        self.blocks = nn.ModuleList()
        for kind in architecture:
            if kind == "a":
                self.blocks.append(
                    _AttentionBlock(dim, 4, dropout, 3)
                )
            else:
                self.blocks.append(_ConvBlock(dim, int(kind), dropout))
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("merged", None, persistent=False)

    def compose(self, x, grams):
        norm = grams.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        return self.word(x) + self.sub(grams).sum(-2) / norm

    @torch.no_grad()
    def merge_embeddings(self, gram_table):
        self.merged = torch.cat([
            self.compose(ids, gram_table[ids])
            for ids in torch.arange(
                self.word.num_embeddings, device=gram_table.device
            ).split(4096)
        ])

    def forward(self, x, shapes, grams, valid=None):
        if valid is None:
            valid = x.ne(0)
        if self.merged is None:
            h = self.compose(x, grams)
        else:
            h = F.embedding(x, self.merged)
            if grams is not None:
                norm = grams.ne(0).sum(
                    -1, keepdim=True
                ).clamp_min(1).sqrt()
                h = h + self.sub(grams).sum(-2) / norm
        mask = valid.unsqueeze(-1)
        h = self.input_norm(h + self.shape(shapes))
        h = self.input_dropout(h + self.pos[:, :x.shape[1]]) * mask
        for block in self.blocks:
            h = block(h, mask)
        return self.norm(h)


class _SequenceNet(nn.Module):
    def __init__(
        self, nwords, ngrams, dim, length, architecture,
        initial=None, word_dropout=0.12, encoder_state=None
    ):
        super().__init__()
        self.word_dropout = word_dropout
        self.encoder = _TextEncoder(
            nwords, ngrams, dim, length, architecture,
            initial=initial,
            dropout=0.13 if encoder_state is not None else 0.16,
            input_dropout=0.22 if encoder_state is not None else 0.30,
        )
        if encoder_state is not None:
            self.encoder.load_state_dict(encoder_state)
        self.pool_score = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(0.35),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(dim, 4),
        )
        self.direct = nn.Linear(dim, 4)
        self.token_head = nn.Linear(dim, 4)
        self.token_attention = nn.Linear(dim, 4)

    def forward(self, x, shapes, grams):
        valid = x.ne(0)
        if self.training and self.word_dropout:
            keep = torch.rand(x.shape, device=x.device) >= self.word_dropout
            keep[:, 0] = True
            valid = valid & keep
        mask = valid.unsqueeze(-1)
        h = self.encoder(x, shapes, grams, valid)
        mean = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        maximum = h.masked_fill(~mask, -1e4).amax(1)
        score = self.pool_score(h).masked_fill(~mask, -1e4)
        attended = (torch.softmax(score, dim=1) * h).sum(1)
        pooled = torch.cat((mean, maximum, attended), dim=1)
        local_weights = torch.softmax(
            self.token_attention(h).masked_fill(~mask, -1e4), dim=1
        )
        local = (local_weights * self.token_head(h)).sum(1)
        return self.head(pooled) + self.direct(mean) + 0.45 * local


class _MaskedLanguageNet(nn.Module):
    def __init__(self, nwords, ngrams, dim, length, targets, initial):
        super().__init__()
        self.encoder = _TextEncoder(
            nwords, ngrams, dim, length, "1aaa",
            initial=initial, dropout=0.10, input_dropout=0.14
        )
        self.projection = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
        )
        self.decoder = nn.Linear(dim, targets)
        nn.init.normal_(self.decoder.weight, std=0.025)
        nn.init.zeros_(self.decoder.bias)
        self.targets = targets

    def forward(self, x, shapes, table):
        batch, length = x.shape
        eligible = (x >= 3) & (x < self.targets)
        random_scores = torch.rand(
            (batch, length), device=x.device
        ).masked_fill(~eligible, -1.0)
        nmask = min(14, length)
        positions = random_scores.topk(nmask, dim=1).indices
        number = (
            eligible.sum(1).float() * 0.225 +
            torch.rand(batch, device=x.device)
        ).long().clamp(min=1, max=nmask)
        active = (
            torch.arange(nmask, device=x.device)[None, :] < number[:, None]
        )
        active = active & eligible.gather(1, positions)
        targets = x.gather(1, positions).long()
        targets = targets.masked_fill(~active, -100)
        selected = torch.zeros_like(eligible)
        selected.scatter_(1, positions, active)
        random = torch.rand((batch, length), device=x.device)
        replace = selected & (random < 0.82)
        randomize = selected & (random >= 0.82) & (random < 0.92)
        corrupted = x.masked_fill(replace, 2)
        random_ids = torch.randint(
            3, self.targets, x.shape, device=x.device, dtype=x.dtype
        )
        corrupted = torch.where(randomize, random_ids, corrupted)
        new_shapes = shapes.masked_fill(replace | randomize, 0)
        h = self.encoder(
            corrupted, new_shapes, table[corrupted.long()]
        )
        h = h.gather(
            1, positions.unsqueeze(-1).expand(-1, -1, h.shape[-1])
        )
        logits = self.decoder(self.projection(h))
        return F.cross_entropy(
            logits.reshape(-1, self.targets), targets.reshape(-1),
            ignore_index=-100, reduction="sum",
        ) / active.sum().clamp_min(1)


def _lr_factor(step, total, warmup=0.08):
    progress = min(1.0, step / max(1, total))
    if progress < warmup:
        return 0.08 + 0.92 * progress / warmup
    phase = (progress - warmup) / (1.0 - warmup)
    return 0.06 + 0.94 * (0.5 + 0.5 * math.cos(math.pi * phase))


def _center(scores):
    return scores - scores.mean(dim=1, keepdim=True)


class _Stacker:
    def __init__(self):
        self.scales = None
        self.weight = None
        self.bias = None

    def _features(self, scores, kernel):
        normalized = [
            _center(z.float()) / scale
            for z, scale in zip(scores, self.scales)
        ]
        mean = torch.stack(normalized, dim=0).mean(0)
        features = []
        for z in normalized:
            features.append(z)
            features.append(1.5 * (torch.softmax(z * 1.8, 1) - 0.25))
        features.append(mean)
        features.append(torch.tanh(mean))
        if kernel is not None:
            features.extend([
                _center(kernel[:, :4]) * 3.0,
                _center(kernel[:, 4:8]) * 1.3,
                _center(kernel[:, 8:12]),
                _center(kernel[:, 12:16]) * 1.8,
            ])
        return torch.cat(features, dim=1), mean

    def fit(self, scores, kernel, labels):
        self.scales = [
            float(_center(z.float()).square().mean().sqrt().clamp_min(0.25))
            for z in scores
        ]
        features, mean = self._features(scores, kernel)
        features = features.detach().cpu().double()
        mean = mean.detach().cpu().double()
        labels = labels.detach().cpu().long()
        weight = torch.zeros(
            (features.shape[1], 4), dtype=torch.float64,
            requires_grad=True
        )
        bias = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [weight, bias], lr=0.8, max_iter=100,
            tolerance_grad=1e-8, tolerance_change=1e-10,
            line_search_fn="strong_wolfe",
        )
        base = mean * 1.85

        def closure():
            optimizer.zero_grad(set_to_none=True)
            logits = base + features @ weight + bias
            loss = F.cross_entropy(logits, labels)
            loss = loss + 0.0014 * weight.square().sum()
            loss = loss + 0.0007 * bias.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        self.weight = weight.detach().float()
        self.bias = bias.detach().float()
        return self

    def predict(self, scores, kernel):
        features, mean = self._features(scores, kernel)
        return mean * 1.85 + features @ self.weight + self.bias


class Classifier:
    def __init__(self):
        self.batch_size = 32
        self.models = []

    def _optimizer(self, params, lr, decay, beta2=0.98):
        return torch.optim.AdamW(
            params, lr=lr,
            betas=(0.9, beta2),
            eps=1e-8,
            weight_decay=decay,
            fused=self.device.type == "cuda",
        )

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _clear(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _train_bag(self, indices, config, reserve):
        hidden, ratios, dropout, power, lr, epochs = config
        model = _BagNet(
            self.sparse.size, self.idf, self.sparse.widths,
            hidden, ratios, dropout, power,
        ).to(self.device)
        opt = self._optimizer(
            model.parameters(), lr, 0.01, beta2=0.995
        )
        batch = 512 if hidden else 768
        total = epochs * math.ceil(len(indices) / batch)
        step = 0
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
                logits = model(self.sparse_x[idx])
                loss = F.cross_entropy(
                    logits, self.y[idx],
                    label_smoothing=0.014 if hidden else 0.005,
                )
                loss.backward()
                opt.step()
                step += 1
                if step % 64 == 0:
                    self._sync()
                    if self._remaining() < reserve:
                        model.eval()
                        return model, epoch, step
            self._sync()
            if self._remaining() < reserve:
                break
        model.eval()
        return model, epoch + 1, step

    def _pretrain(self, x_np, dim, epochs, window, seed, reserve):
        rng = np.random.default_rng(seed)
        model = _SkipGram(
            len(self.vocab.words), len(self.vocab.grams) + 1, dim
        ).to(self.device)
        opt = self._optimizer(model.parameters(), 0.004, 0.002)
        freq = self.vocab.freq / max(1.0, self.vocab.freq.sum())
        freq = np.maximum(freq, 1e-12)
        keep_prob = np.minimum(
            1.0, np.sqrt(0.0015 / freq) + 0.0015 / freq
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
            eligible = torch.nonzero(
                hi - lo > 1, as_tuple=False
            ).flatten()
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
                    p = (
                        epoch + (repetition + j / nb) / repeats
                    ) / epochs
                    opt.param_groups[0]["lr"] = 0.004 * _lr_factor(
                        p, 1.0, 0.06
                    )
                    opt.zero_grad(set_to_none=True)
                    loss = model(
                        flat[idx], flat[target_idx.long()], self.gram_table
                    )
                    loss.backward()
                    opt.step()
                    if j % 100 == 99:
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
                model.word.weight.detach() +
                0.40 * model.context.weight.detach()
            )
            sub = model.sub.weight.detach().clone()
            word[0].zero_()
            word[1].zero_()
            sub[0].zero_()
        return word, sub

    def _train_mlm(self, initial, dim, epochs, reserve):
        targets = min(24000, len(self.vocab.words))
        if targets <= 3:
            return None
        model = _MaskedLanguageNet(
            len(self.vocab.words), len(self.vocab.grams) + 1,
            dim, self.vocab.length, targets, initial
        ).to(self.device)
        embedding_params = [
            model.encoder.word.weight, model.encoder.sub.weight
        ]
        embedding_ids = {id(p) for p in embedding_params}
        rest = [
            p for p in model.parameters() if id(p) not in embedding_ids
        ]
        opt = self._optimizer([
            {"params": embedding_params, "weight_decay": 0.003},
            {"params": rest, "weight_decay": 0.015},
        ], 0.0014, 0.015, beta2=0.985)
        batch = 192
        total = epochs * math.ceil(len(self.y) / batch)
        step = 0
        use_amp = self.device.type == "cuda"
        model.train()
        for epoch in range(epochs):
            order = torch.randperm(len(self.y), device=self.device)
            for idx in order.split(batch):
                factor = _lr_factor(step, total, 0.07)
                opt.param_groups[0]["lr"] = 0.00075 * factor
                opt.param_groups[1]["lr"] = 0.00135 * factor
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    loss = model(
                        self.x[idx], self.shapes[idx], self.gram_table
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                step += 1
                if step % 48 == 0:
                    self._sync()
                    if self._remaining() < reserve:
                        break
            self._sync()
            if self._remaining() < reserve:
                break
        if step < 100:
            return None
        return {
            k: v.detach().clone()
            for k, v in model.encoder.state_dict().items()
        }

    def _train_sequence(self, indices, config, reserve):
        architecture, initial, dim, epochs, dropout, lr, encoder_state = config
        model = _SequenceNet(
            len(self.vocab.words), len(self.vocab.grams) + 1,
            dim, self.vocab.length, architecture,
            initial, dropout, encoder_state,
        ).to(self.device)
        embedding_params = [
            model.encoder.word.weight, model.encoder.sub.weight
        ]
        embedding_ids = {id(p) for p in embedding_params}
        enc_params = [
            p for p in model.encoder.parameters()
            if id(p) not in embedding_ids
        ]
        enc_ids = {id(p) for p in model.encoder.parameters()}
        head_params = [
            p for p in model.parameters() if id(p) not in enc_ids
        ]
        if encoder_state is not None:
            rates = [lr * 0.25, lr * 0.35, lr]
        elif initial is not None:
            rates = [lr * 0.47, lr, lr]
        else:
            rates = [lr * 1.65, lr, lr]
        opt = self._optimizer([
            {"params": embedding_params, "weight_decay": 0.003},
            {"params": enc_params, "weight_decay": 0.022},
            {"params": head_params, "weight_decay": 0.025},
        ], lr, 0.025)
        batch = 256
        total = epochs * math.ceil(len(indices) / batch)
        step = 0
        average = None
        average_count = 0
        use_amp = self.device.type == "cuda"
        completed = 0
        for epoch in range(epochs):
            model.train()
            order = indices[
                torch.randperm(len(indices), device=self.device)
            ]
            interrupted = False
            for idx in order.split(batch):
                factor = _lr_factor(step, total, 0.09)
                for group, rate in zip(opt.param_groups, rates):
                    group["lr"] = rate * factor
                xb = self.x[idx]
                grams = self.gram_table[xb.long()]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    logits = model(xb, self.shapes[idx], grams)
                    loss = F.cross_entropy(
                        logits.float(), self.y[idx],
                        label_smoothing=0.022,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                step += 1
                if step % 64 == 0:
                    self._sync()
                    if self._remaining() < reserve:
                        interrupted = True
                        break
            self._sync()
            if not interrupted:
                completed = epoch + 1
            if epoch >= max(2, epochs // 2) and not interrupted:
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
        model.eval()
        return model, completed, step

    @torch.no_grad()
    def _validation_scores(self, model, kind):
        results = []
        for idx in self.valid_idx.split(256):
            if kind == "bag":
                z = model(self.sparse_x[idx])
            else:
                xb = self.x[idx]
                z = model(xb, self.shapes[idx], self.gram_table[xb.long()])
            results.append(z.float().cpu())
        return torch.cat(results)

    def _train_pair(self, kind, config, minimum_time):
        if self._remaining() < minimum_time and self.models:
            return False
        train = self._train_bag if kind == "bag" else self._train_sequence
        start = time.monotonic()
        candidate, completed, steps = train(self.train_idx, config, 95)
        self._sync()
        duration = time.monotonic() - start
        if completed < 2 and self.models:
            del candidate
            return False
        scores = self._validation_scores(candidate, kind)
        self._sync()
        if not torch.isfinite(scores).all():
            del candidate
            return False
        if self._remaining() > 1.35 * duration + 105:
            full, full_completed, full_steps = train(
                self.all_idx, config, 80
            )
            if full_completed >= max(2, completed - 1):
                del candidate
                candidate = full
            else:
                del full
        if kind == "seq":
            candidate.encoder.merge_embeddings(self.gram_table)
        candidate.eval()
        self.models.append((kind, candidate))
        self.validation_outputs.append(scores)
        self._sync()
        return True

    def _split(self, labels, seed):
        rng = np.random.default_rng(int(seed) + 173)
        train = []
        valid = []
        for label in range(4):
            indices = rng.permutation(np.flatnonzero(labels == label))
            nvalid = max(1, int(len(indices) * 0.105))
            valid.append(indices[:nvalid])
            train.append(indices[nvalid:])
        train = rng.permutation(np.concatenate(train))
        valid = rng.permutation(np.concatenate(valid))
        self.train_idx = torch.as_tensor(
            train, dtype=torch.long, device=self.device
        )
        self.valid_idx = torch.as_tensor(
            valid, dtype=torch.long, device=self.device
        )
        self.all_idx = torch.arange(len(labels), device=self.device)
        return train, valid

    def fit(self, X_train, y_train, seed):
        self.deadline = time.monotonic() + 4100.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(0).total_memory
            fraction = min(
                0.86, (total_memory - 5.0 * 1024 ** 3) / total_memory
            )
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.models = []
        self.validation_outputs = []
        self.kernel = None
        self.stacker = None
        self.vocab = None
        texts = [_clean(t) for t in X_train]
        labels = np.asarray(y_train, dtype=np.int64)
        self.y = torch.as_tensor(labels, device=self.device)
        train_np, valid_np = self._split(labels, seed)
        validation_labels = torch.as_tensor(labels[valid_np])

        self.sparse = _SparseFeatures()
        sparse_np = self.sparse.fit_transform(texts)
        self.sparse_x = torch.as_tensor(sparse_np, device=self.device)
        del sparse_np
        self.idf = torch.as_tensor(self.sparse.idf, device=self.device)

        self._train_pair(
            "bag",
            (0, (0.59, 0.32, 0.09), 0.35, 1.0, 0.075, 15),
            0,
        )
        self._train_pair(
            "bag",
            (64, (0.49, 0.41, 0.10), 0.48, 1.0, 0.009, 9),
            400,
        )

        kernel_validation = None
        if self._remaining() > 450:
            self.kernel = _LexicalKernel()
            kernel_matrix = self.kernel.fit_transform(texts)
            self.kernel.set_reference(
                kernel_matrix[train_np], labels[train_np]
            )
            kernel_validation = torch.from_numpy(
                self.kernel.scores(kernel_matrix[valid_np])
            )
            self.kernel.set_reference(kernel_matrix, labels)
            del kernel_matrix

        if self._remaining() > 500:
            self._train_pair(
                "bag",
                (48, (0.29, 0.59, 0.12), 0.43, 0.62, 0.007, 9),
                500,
            )
        del self.sparse_x, self.idf
        self._clear()

        if self._remaining() > 300:
            self.vocab = _Vocabulary(texts)
            sequence_np, shape_np, _ = self.vocab.encode(texts)
            self.x = torch.as_tensor(sequence_np, device=self.device)
            self.shapes = torch.as_tensor(shape_np, device=self.device)
            self.gram_table = torch.as_tensor(
                self.vocab.table, device=self.device
            )
            del shape_np

            if self._remaining() > 350:
                self._train_pair(
                    "seq",
                    ("112", None, 128, 9, 0.115, 0.0020, None),
                    350,
                )

            if self._remaining() > 670:
                initial = self._pretrain(
                    sequence_np, 128, 9, 7, int(seed) + 107, 460
                )
                self._clear()
                self._train_pair(
                    "seq",
                    ("11a", initial, 128, 9, 0.125, 0.0016, None),
                    220,
                )
                self._train_pair(
                    "seq",
                    ("12", initial, 128, 8, 0.105, 0.0018, None),
                    260,
                )

                if self._remaining() > 780:
                    remaining = self._remaining()
                    reserve = max(430.0, remaining * 0.46)
                    state = self._train_mlm(
                        initial, 128, 25, reserve
                    )
                    self._clear()
                    if state is not None:
                        self._train_pair(
                            "seq",
                            ("1aaa", None, 128, 7, 0.075, 0.0015, state),
                            250,
                        )
                        if self._remaining() > 600:
                            self._train_pair(
                                "seq",
                                (
                                    "1aaa", None, 128, 8, 0.14,
                                    0.0012, state,
                                ),
                                600,
                            )
                        del state
                if self._remaining() > 390:
                    self._train_pair(
                        "seq",
                        ("1aa", initial, 128, 8, 0.15, 0.0014, None),
                        390,
                    )
                del initial
                self._clear()

            if self._remaining() > 650:
                initial = self._pretrain(
                    sequence_np, 128, 8, 16, int(seed) + 311, 340
                )
                self._train_pair(
                    "seq",
                    ("121", initial, 128, 8, 0.14, 0.0017, None),
                    220,
                )
                self._train_pair(
                    "seq",
                    ("1a", initial, 128, 8, 0.105, 0.0015, None),
                    300,
                )
                del initial

            if self._remaining() > 550:
                self._train_pair(
                    "seq",
                    ("12a", None, 192, 10, 0.16, 0.0017, None),
                    550,
                )

            del self.x, self.shapes, sequence_np, self.gram_table

        self._sync()
        self.stacker = _Stacker().fit(
            self.validation_outputs, kernel_validation, validation_labels
        )
        del self.validation_outputs
        del self.train_idx, self.valid_idx, self.all_idx, self.y
        self.has_sequence = any(kind == "seq" for kind, _ in self.models)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        for _, model in self.models:
            model.eval()
        if len(X_train):
            self.predict(X_train[:1])
        return self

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
            if self.has_sequence:
                seq_np, shape_np, extra_np = self.vocab.encode(
                    texts, include_oov=True
                )
            if self.kernel is not None:
                kernel_np = self.kernel.scores(
                    self.kernel.transform(texts)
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
                if self.has_sequence:
                    seq_batch = np.zeros(
                        (batch, self.vocab.length), dtype=np.int32
                    )
                    seq_batch[:, 0] = 1
                    seq_batch[:count] = seq_np[j:j + count]
                    shape_batch = np.zeros_like(seq_batch)
                    shape_batch[:count] = shape_np[j:j + count]
                    extra_batch = np.zeros(
                        (batch, self.vocab.length, self.vocab.gram_count),
                        dtype=np.int32,
                    )
                    extra_batch[:count] = extra_np[j:j + count]
                    seq_x = torch.as_tensor(
                        seq_batch, device=self.device
                    )
                    shape_x = torch.as_tensor(
                        shape_batch, device=self.device
                    )
                    extra = torch.as_tensor(
                        extra_batch, device=self.device
                    )
                outputs = []
                for kind, model in self.models:
                    if kind == "bag":
                        outputs.append(model(sparse_x))
                    else:
                        outputs.append(model(seq_x, shape_x, extra))
                stacked = torch.stack(outputs, dim=0).float().cpu()
                kernel = None
                if self.kernel is not None:
                    kernel_batch = np.zeros((batch, 16), dtype=np.float32)
                    kernel_batch[:count] = kernel_np[j:j + count]
                    kernel = torch.from_numpy(kernel_batch)
                scores = self.stacker.predict(
                    list(stacked.unbind(0)), kernel
                )
                answers.append(scores[:count].argmax(dim=1).numpy())
        return np.concatenate(answers).astype(np.int64, copy=False)
