import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


_WORD_TRANS = str.maketrans({
    chr(i): " " for i in range(128)
    if not (48 <= i <= 57 or 97 <= i <= 122)
})
_DIGIT_TRANS = str.maketrans("123456789", "000000000")
_PUNCT_TRANS = str.maketrans({
    chr(i): (
        " " + chr(i) + " "
        if chr(i) in ".,!?():;$/%&+-#@"
        else " "
    )
    for i in range(128)
    if not (48 <= i <= 57 or 97 <= i <= 122)
})
_SHAPE_TRANS = str.maketrans({
    chr(i): (
        "A" if 65 <= i <= 90 else
        "a" if 97 <= i <= 122 else
        "0" if 48 <= i <= 57 else
        chr(i)
    )
    for i in range(128)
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


def _punct_words(text):
    return text.translate(_PUNCT_TRANS).translate(_DIGIT_TRANS).split()


def _grams(word):
    word = "<" + word[:36] + ">"
    return [
        word[i:i + k]
        for k in (3, 4, 5)
        for i in range(len(word) - k + 1)
    ]


def _shape(word):
    s = word.translate(_SHAPE_TRANS)
    out = []
    prev = ""
    run = 0
    for c in s:
        if c == prev:
            run += 1
        else:
            prev = c
            run = 1
        if run <= 2:
            out.append(c)
    return "".join(out)


def _style_tokens(text):
    raw = text[:800].split()[:110]
    if not raw:
        return ["empty"]
    result = []
    shapes = []
    previous = ""
    for i, word in enumerate(raw):
        w = word.translate(_DIGIT_TRANS)
        lower = w.lower()
        shape = _shape(w)
        shapes.append(shape)
        result.append("w=" + w)
        result.append("s=" + shape)
        if i < 12:
            result.append("t=" + lower)
            result.append("T=" + w)
            result.append("p" + str(i) + "=" + shape)
        if i < 4:
            result.append("f" + str(i) + "=" + lower)
        if i >= len(raw) - 4:
            result.append("e=" + lower)
        if previous:
            result.append("b=" + previous + "|" + shape)
        previous = shape
        if not word.isalnum():
            result.append("m=" + lower)
        if word.isupper() and len(word) > 1:
            result.append("u=" + lower)
    for i in range(min(25, len(shapes) - 2)):
        result.append("q=" + "|".join(shapes[i:i + 3]))
    result.append("l=" + str(min(25, len(raw) // 4)))
    result.append("c=" + str(min(30, len(text) // 20)))
    result.append("start=" + "|".join(shapes[:4]))
    result.append("end=" + "|".join(shapes[-3:]))
    for marker in ("  ", "\\", "#39;", "quot;", "&amp;", " - ", " -- ",
                   " (", ") ", ": ", "...", "\n", "$", "%", "/"):
        position = text.find(marker)
        if position >= 0:
            result.append("has=" + marker)
            result.append("at=" + marker + str(min(10, position // 12)))
    return result


def _style_analyzer(text):
    return _style_tokens(text)


def _lr_factor(step, total, warmup=0.08):
    progress = min(1.0, step / max(1, total))
    if progress < warmup:
        return 0.08 + 0.92 * progress / warmup
    phase = (progress - warmup) / (1.0 - warmup)
    return 0.045 + 0.955 * (0.5 + 0.5 * math.cos(math.pi * phase))


class _SparseFeatures:
    def __init__(self):
        common = dict(
            lowercase=False,
            alternate_sign=False,
            binary=True,
            norm=None,
            dtype=np.float32,
        )
        self.specs = [
            (
                HashingVectorizer(
                    n_features=1 << 22,
                    analyzer="word",
                    tokenizer=str.split,
                    token_pattern=None,
                    ngram_range=(1, 1),
                    **common
                ),
                96, 2,
            ),
            (
                HashingVectorizer(
                    n_features=1 << 24,
                    analyzer="word",
                    tokenizer=str.split,
                    token_pattern=None,
                    ngram_range=(2, 3),
                    **common
                ),
                160, 2,
            ),
            (
                HashingVectorizer(
                    n_features=1 << 24,
                    analyzer="char",
                    ngram_range=(3, 5),
                    **common
                ),
                960, 3,
            ),
            (
                HashingVectorizer(
                    n_features=1 << 23,
                    analyzer=_style_analyzer,
                    **common
                ),
                288, 3,
            ),
        ]
        self.widths = tuple(s[1] for s in self.specs)
        self.width = sum(self.widths)
        self.maps = []
        self.offsets = []

    def _documents(self, raw, clean, kind):
        if kind < 2:
            return [" ".join(_words(t)[:125]) or "empty" for t in clean]
        if kind == 2:
            return [" " + t[:620] + " " for t in clean]
        return raw

    @staticmethod
    def _pack(matrix, mapping, width):
        n = matrix.shape[0]
        ids = mapping[matrix.indices]
        valid = ids != 0
        rows = np.repeat(
            np.arange(n, dtype=np.int32),
            np.diff(matrix.indptr),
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
        n = len(clean)
        result = np.zeros((n, self.width), dtype=np.int32)
        weights = [np.zeros(1, dtype=np.float32)]
        frequencies = [np.zeros(1, dtype=np.int32)]
        offset = 1
        col = 0
        for kind, (vectorizer, width, minimum) in enumerate(self.specs):
            df = np.zeros(vectorizer.n_features, dtype=np.int32)
            matrices = []
            for start in range(0, n, 2048):
                docs = self._documents(
                    raw[start:start + 2048],
                    clean[start:start + 2048],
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
            weights.append((idf / 5.0).astype(np.float32))
            frequencies.append(freq.copy())
            self.maps.append(mapping)
            self.offsets.append((offset, offset + len(selected)))
            offset += len(selected)
            for j, matrix in enumerate(matrices):
                start = j * 2048
                result[start:start + matrix.shape[0], col:col + width] = (
                    self._pack(matrix, mapping, width)
                )
            col += width
            del matrices, df, selected, matrix
        self.size = offset
        self.idf = np.concatenate(weights)
        self.freq = np.concatenate(frequencies)
        return result

    def transform(self, raw, clean):
        result = np.zeros((len(clean), self.width), dtype=np.int32)
        col = 0
        for kind, (vectorizer, width, _) in enumerate(self.specs):
            matrix = vectorizer.transform(self._documents(raw, clean, kind))
            matrix.sum_duplicates()
            matrix.sort_indices()
            result[:, col:col + width] = self._pack(
                matrix, self.maps[kind], width
            )
            col += width
        return result


class _NeighborView:
    def __init__(self, sparse, groups, max_df, power):
        self.parts = []
        self.power = power
        self.size = 0
        columns = np.cumsum((0,) + sparse.widths)
        self.mapping = np.zeros(sparse.size, dtype=np.int32)
        self.weights = np.zeros(sparse.size, dtype=np.float32)
        for group, coefficient in groups:
            lo, hi = sparse.offsets[group]
            selected = np.flatnonzero(
                (sparse.freq[lo:hi] <= max_df) &
                (sparse.freq[lo:hi] >= 2)
            ) + lo
            self.mapping[selected] = np.arange(
                self.size + 1, self.size + 1 + len(selected),
                dtype=np.int32,
            )
            self.weights[selected] = (
                coefficient * sparse.idf[selected] ** power
            )
            self.size += len(selected)
            self.parts.append((columns[group], columns[group + 1]))

    def matrix(self, packed):
        n = len(packed)
        all_rows = []
        all_cols = []
        all_values = []
        for a, b in self.parts:
            ids = packed[:, a:b]
            mapped = self.mapping[ids]
            rows, cols = np.nonzero(mapped)
            all_rows.append(rows.astype(np.int32))
            all_cols.append(mapped[rows, cols] - 1)
            all_values.append(self.weights[ids[rows, cols]])
        matrix = sp.csr_matrix(
            (
                np.concatenate(all_values),
                (np.concatenate(all_rows), np.concatenate(all_cols)),
            ),
            shape=(n, self.size),
            dtype=np.float32,
        )
        matrix.sum_duplicates()
        matrix.sort_indices()
        return normalize(matrix, norm="l2", copy=False)

    def fit(self, packed, y):
        blocks = [
            self.matrix(packed[start:start + 4096])
            for start in range(0, len(packed), 4096)
        ]
        self.train = sp.vstack(blocks, format="csr")
        self.index = self.train.T.tocsr()
        self.labels = np.asarray(y, dtype=np.int64)

    @staticmethod
    def _summarize(similarities, labels, k=32):
        n = similarities.shape[0]
        top_values = np.zeros((n, k), dtype=np.float32)
        top_labels = np.zeros((n, k), dtype=np.int64)
        for i in range(n):
            a, b = similarities.indptr[i:i + 2]
            values = similarities.data[a:b]
            indices = similarities.indices[a:b]
            if not len(values):
                continue
            if len(values) > k:
                threshold = np.partition(values, len(values) - k)[-k]
                winners = np.flatnonzero(values > threshold)
                equal = np.flatnonzero(values == threshold)
                need = k - len(winners)
                if len(equal) > need:
                    equal = equal[
                        np.argpartition(indices[equal], need - 1)[:need]
                    ]
                chosen = np.concatenate((winners, equal))
            else:
                chosen = np.arange(len(values))
            order = np.lexsort((indices[chosen], -values[chosen]))
            chosen = chosen[order][:k]
            count = len(chosen)
            top_values[i, :count] = values[chosen]
            top_labels[i, :count] = labels[indices[chosen]]

        onehot = np.eye(4, dtype=np.float32)[top_labels]
        valid = top_values > 0
        onehot *= valid[:, :, None]
        result = []
        result.append(
            (onehot * top_values[:, :, None]).max(axis=1)
        )
        for limit, exponent in ((3, 1.0), (10, 2.0), (32, 2.0), (32, 6.0)):
            w = top_values[:, :limit] ** exponent
            votes = (onehot[:, :limit] * w[:, :, None]).sum(axis=1)
            votes /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            result.append(votes)
        result.append(top_values[:, [0, 1, 4, 9, 31]])
        result.append(
            (top_values[:, :1] - top_values[:, [1, 4, 9]])
        )
        result.append(
            np.stack([
                (top_values > t).sum(axis=1) / 32.0
                for t in (0.15, 0.30, 0.50, 0.75, 0.90)
            ], axis=1).astype(np.float32)
        )
        return np.concatenate(result, axis=1).astype(np.float32)

    def features(self, packed=None, training=False):
        source = self.train if training else self.matrix(packed)
        result = []
        for start in range(0, source.shape[0], 256):
            query = source[start:start + 256]
            sims = (query @ self.index).tocsr()
            if training:
                for i in range(query.shape[0]):
                    a, b = sims.indptr[i:i + 2]
                    ids = sims.indices[a:b]
                    match = np.flatnonzero(ids == start + i)
                    if len(match):
                        sims.data[a + match[0]] = 0.0
            result.append(self._summarize(sims, self.labels))
        return np.concatenate(result, axis=0)


class _BagNet(nn.Module):
    def __init__(self, size, idf, widths, hidden, coefficients,
                 dropout, power):
        super().__init__()
        self.hidden = hidden
        self.widths = widths
        self.coefficients = coefficients
        self.dropout = dropout
        self.register_buffer("idf", idf.pow(power))
        self.emb = nn.Embedding(size, hidden or 4, padding_idx=0)
        if hidden:
            nn.init.normal_(self.emb.weight, std=0.025)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.30),
                nn.Linear(hidden, 4),
            )
            self.direct = nn.Linear(hidden, 4, bias=False)
        else:
            nn.init.zeros_(self.emb.weight)
            self.bias = nn.Parameter(torch.zeros(4))
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def forward(self, ids):
        raw = self.idf[ids.long()]
        parts = []
        for w, coefficient in zip(
            raw.split(self.widths, dim=1), self.coefficients
        ):
            w = w * (
                coefficient /
                w.square().sum(1, keepdim=True).clamp_min(1.0).sqrt()
            )
            parts.append(w)
        weights = F.dropout(
            torch.cat(parts, dim=1), self.dropout, self.training
        )
        h = F.embedding_bag(
            ids.long(),
            self.emb.weight,
            mode="sum",
            per_sample_weights=weights,
            padding_idx=0,
        )
        if self.hidden:
            return self.head(h) + self.direct(h)
        return h + self.bias


class _Vocabulary:
    def __init__(self, texts, length=96, gram_count=18, punctuation=False):
        self.length = length
        self.gram_count = gram_count
        self.punctuation = punctuation
        count = Counter()
        for text in texts:
            count.update(self.tokenize(text))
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
            g: i + 1
            for i, (g, _) in enumerate(gc.most_common(150000))
        }
        self.table = np.zeros(
            (len(self.words), gram_count), dtype=np.int32
        )
        for i, word in enumerate(self.words[2:], 2):
            self.table[i] = self.encode_grams(word)

    def tokenize(self, text):
        if self.punctuation:
            return _punct_words(text)[:self.length]
        return _words(text)[:self.length]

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
        extra = None
        if include_oov:
            extra = np.zeros(
                (len(texts), self.length, self.gram_count),
                dtype=np.int32,
            )
        for j, text in enumerate(texts):
            words = self.tokenize(text)
            if not words:
                x[j, 0] = 1
                continue
            ids = [self.lookup.get(w, 1) for w in words]
            x[j, :len(ids)] = ids
            if include_oov:
                for k, idx in enumerate(ids):
                    if idx == 1:
                        extra[j, k] = self.encode_grams(words[k])
        return x, extra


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
        return F.cross_entropy(scores.reshape(-1, group).float(), labels)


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
    def __init__(self, nwords, ngrams, dim, length, architecture,
                 pretrained=None, word_dropout=0.12):
        super().__init__()
        self.word_dropout = word_dropout
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        if pretrained is None:
            nn.init.normal_(self.word.weight, std=0.095)
            nn.init.normal_(self.sub.weight, std=0.075)
        else:
            with torch.no_grad():
                self.word.weight.copy_(pretrained[0])
                self.sub.weight.copy_(pretrained[1])
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.word.weight[1].zero_()
            self.sub.weight[0].zero_()
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Parameter(torch.randn(1, length, dim) * 0.035)
        self.input_dropout = nn.Dropout(0.28)
        self.blocks = nn.ModuleList()
        for kind in architecture:
            if kind == "a":
                self.blocks.append(_AttentionBlock(dim, 4, 0.13))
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
            nn.Dropout(0.33),
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(dim, 4),
        )
        self.direct = nn.Linear(dim, 4)
        self.lexical = nn.Linear(dim, 4)

    def forward(self, x, grams):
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
            lexical_keep = (
                torch.rand(x.shape, device=x.device) >= 0.07
            ).unsqueeze(-1)
            word = word * lexical_keep
        h = self.input_norm(word + sub)
        count = mask.sum(1).clamp_min(1)
        lexical = (h * mask).sum(1) / count
        h = self.input_dropout(h + self.pos) * mask
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        mean = (h * mask).sum(1) / count
        maximum = h.masked_fill(~mask, -1e4).amax(1)
        score = self.pool_score(h).masked_fill(~mask, -1e4)
        attention = torch.softmax(score, dim=1)
        attended = torch.bmm(
            attention.transpose(1, 2), h
        ).flatten(1)
        pooled = torch.cat((mean, maximum, attended), dim=1)
        return self.head(pooled) + self.direct(mean) + self.lexical(lexical)


class _MetaNet(nn.Module):
    def __init__(self, size, hidden, dropout):
        super().__init__()
        self.linear = nn.Linear(size, 4)
        self.net = nn.Sequential(
            nn.Linear(size, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.65),
            nn.Linear(hidden // 2, 4),
        )
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.linear(x) + self.net(x)


def _model_features(scores):
    z = scores.float()
    z = z - z.mean(dim=1, keepdim=True)
    p = torch.softmax(z, dim=1)
    ordered = z.sort(dim=1, descending=True).values
    margin = ordered[:, :1] - ordered[:, 1:2]
    entropy = -(p * p.clamp_min(1e-8).log()).sum(1, keepdim=True)
    return torch.cat((z, p, margin, entropy), dim=1)


def _document_features(raw, clean):
    result = np.zeros((len(raw), 22), dtype=np.float32)
    for i, (text, normalized) in enumerate(zip(raw, clean)):
        words = text.split()
        length = max(1, len(text))
        nw = max(1, len(words))
        result[i, 0] = math.log1p(len(text))
        result[i, 1] = math.log1p(len(words))
        result[i, 2] = sum(w.isupper() for w in words) / nw
        result[i, 3] = sum(w.istitle() for w in words) / nw
        result[i, 4] = sum(c.isdigit() for c in text) / length
        result[i, 5] = sum(c.isupper() for c in text) / length
        result[i, 6] = len(set(_words(normalized))) / nw
        result[i, 7] = math.log1p(text.count("  "))
        result[i, 8] = math.log1p(text.count("\\"))
        result[i, 9] = math.log1p(text.count("("))
        result[i, 10] = math.log1p(text.count("$"))
        result[i, 11] = math.log1p(text.count("%"))
        result[i, 12] = math.log1p(text.count(":"))
        result[i, 13] = math.log1p(text.count("#"))
        result[i, 14] = math.log1p(text.count("&"))
        result[i, 15] = math.log1p(text.count(","))
        result[i, 16] = math.log1p(text.count("."))
        result[i, 17] = float(" - " in text)
        result[i, 18] = float(text.endswith("."))
        result[i, 19] = float("?" in text)
        result[i, 20] = math.log1p(text.count('"'))
        result[i, 21] = math.log1p(text.count("/"))
    return result


class Classifier:
    def __init__(self):
        self.batch_size = 32

    def _optimizer(self, params, lr, decay, beta2=0.98):
        return torch.optim.AdamW(
            params,
            lr=lr,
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

    def _empty_cache(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _make_folds(self, labels, seed):
        rng = np.random.default_rng(seed)
        fold = np.empty(len(labels), dtype=np.int32)
        for c in range(4):
            ids = np.flatnonzero(labels == c)
            rng.shuffle(ids)
            fold[ids] = np.arange(len(ids)) % self.nfolds
        self.folds = []
        for j in range(self.nfolds):
            train = torch.as_tensor(
                np.flatnonzero(fold != j), device=self.device
            )
            valid = torch.as_tensor(
                np.flatnonzero(fold == j), device=self.device
            )
            self.folds.append((train, valid))

    def _train_bag(self, x, y, train, config):
        hidden, coefficients, dropout, power, lr, epochs = config
        model = _BagNet(
            self.sparse.size,
            self.idf,
            self.sparse.widths,
            hidden,
            coefficients,
            dropout,
            power,
        ).to(self.device)
        opt = self._optimizer(model.parameters(), lr, 0.01, 0.985)
        batch = 512 if hidden else 768
        total = epochs * math.ceil(len(train) / batch)
        step = 0
        for epoch in range(epochs):
            model.train()
            order = train[torch.randperm(len(train), device=self.device)]
            for idx in order.split(batch):
                opt.param_groups[0]["lr"] = lr * _lr_factor(
                    step, total, 0.045
                )
                opt.zero_grad(set_to_none=True)
                scores = model(x[idx])
                loss = F.cross_entropy(
                    scores,
                    y[idx],
                    label_smoothing=0.012 if hidden else 0.004,
                )
                loss.backward()
                opt.step()
                step += 1
                if step % 128 == 0:
                    self._sync()
                    if self._remaining() < 105:
                        return None
            self._sync()
            if self._remaining() < 105:
                return None
        del opt
        return model.eval()

    @torch.no_grad()
    def _evaluate_bag(self, model, x, indices):
        scores = []
        for idx in indices.split(256):
            scores.append(model(x[idx]).float())
        return torch.cat(scores, dim=0)

    def _bag_group(self, x, y, config):
        models = []
        oof = torch.empty((len(y), 4), device=self.device)
        started = time.monotonic()
        for j, (train, valid) in enumerate(self.folds):
            if j:
                elapsed = time.monotonic() - started
                estimate = elapsed / j * (self.nfolds - j)
                if self._remaining() < 105 + estimate * 1.06:
                    return False
            model = self._train_bag(x, y, train, config)
            if model is None:
                return False
            oof[valid] = self._evaluate_bag(model, x, valid)
            models.append(model)
            self._sync()
        self.groups.append(("bag", models, None))
        self.oof.append(oof)
        return True

    def _pretrain(self, vocab, gram_table, x_np, dim, epochs,
                  window, seed, reserve):
        rng = np.random.default_rng(seed)
        model = _SkipGram(
            len(vocab.words), len(vocab.grams) + 1, dim
        ).to(self.device)
        opt = self._optimizer(model.parameters(), 0.004, 0.002, 0.995)
        freq = vocab.freq / max(1.0, vocab.freq.sum())
        freq = np.maximum(freq, 1e-12)
        keep_prob = np.minimum(
            1.0, np.sqrt(0.0012 / freq) + 0.0012 / freq
        )
        keep_prob[0] = 0.0
        batch = 8192
        repeats = 3
        completed = 0
        stop = False
        for epoch in range(epochs):
            keep = (
                rng.random(x_np.shape, dtype=np.float32) < keep_prob[x_np]
            )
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
                    if repetition == 2 and window >= 7:
                        lower = left[idx]
                        upper = right[idx]
                    else:
                        lower = lo[idx]
                        upper = hi[idx]
                    span = upper - lower - 1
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
                        flat[idx], flat[target_idx.long()], gram_table
                    )
                    loss.backward()
                    opt.step()
                    completed += 1
                    if completed % 128 == 0:
                        self._sync()
                        if self._remaining() < reserve:
                            stop = True
                            break
                if stop:
                    break
            if stop:
                break
        if completed < 100:
            return None
        with torch.no_grad():
            word = (
                model.word.weight.detach() +
                0.40 * model.context.weight.detach()
            )
            sub = model.sub.weight.detach().clone()
            word[0].zero_()
            word[1].zero_()
            sub[0].zero_()
        del opt, model
        return word, sub

    def _train_sequence(self, x, y, train, vocab, gram_table,
                        architecture, pretrained, dim, epochs,
                        dropout, lr):
        model = _SequenceNet(
            len(vocab.words),
            len(vocab.grams) + 1,
            dim,
            vocab.length,
            architecture,
            pretrained,
            dropout,
        ).to(self.device)
        embedding_params = [model.word.weight, model.sub.weight]
        embedding_ids = {id(p) for p in embedding_params}
        rest = [
            p for p in model.parameters() if id(p) not in embedding_ids
        ]
        embedding_lr = lr * (0.55 if pretrained is not None else 1.65)
        opt = self._optimizer([
            {
                "params": embedding_params,
                "lr": embedding_lr,
                "weight_decay": 0.003,
            },
            {
                "params": rest,
                "lr": lr,
                "weight_decay": 0.025,
            },
        ], lr, 0.025, 0.985)
        batch = 256
        total = epochs * math.ceil(len(train) / batch)
        step = 0
        average = None
        average_count = 0
        use_amp = self.device.type == "cuda"
        for epoch in range(epochs):
            model.train()
            order = train[torch.randperm(len(train), device=self.device)]
            for idx in order.split(batch):
                factor = _lr_factor(step, total, 0.085)
                opt.param_groups[0]["lr"] = embedding_lr * factor
                opt.param_groups[1]["lr"] = lr * factor
                xb = x[idx]
                grams = gram_table[xb.long()]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    logits = model(xb, grams)
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=0.022
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 2.0
                )
                opt.step()
                step += 1
                if step % 128 == 0:
                    self._sync()
                    if self._remaining() < 105:
                        return None
            self._sync()
            if self._remaining() < 105:
                return None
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
        if average is not None:
            with torch.no_grad():
                for p, a in zip(model.parameters(), average):
                    p.copy_(a)
        del opt, average
        return model.eval()

    @torch.no_grad()
    def _evaluate_sequence(self, model, x, gram_table, indices):
        scores = []
        for idx in indices.split(128):
            xb = x[idx]
            scores.append(model(xb, gram_table[xb.long()]).float())
        return torch.cat(scores, dim=0)

    def _sequence_group(self, x, y, view, pretrained, config):
        architecture, dim, epochs, dropout, lr = config
        vocab, gram_table = self.vocabs[view]
        models = []
        oof = torch.empty((len(y), 4), device=self.device)
        started = time.monotonic()
        for j, (train, valid) in enumerate(self.folds):
            if j:
                elapsed = time.monotonic() - started
                estimate = elapsed / j * (self.nfolds - j)
                if self._remaining() < 105 + estimate * 1.07:
                    return False
            model = self._train_sequence(
                x, y, train, vocab, gram_table, architecture,
                pretrained, dim, epochs, dropout, lr,
            )
            if model is None:
                return False
            oof[valid] = self._evaluate_sequence(
                model, x, gram_table, valid
            )
            models.append(model)
            self._sync()
        self.groups.append(("sequence", models, view))
        self.oof.append(oof)
        return True

    def _add_vocab(self, texts, punctuation):
        vocab = _Vocabulary(
            texts,
            length=112 if punctuation else 96,
            gram_count=18,
            punctuation=punctuation,
        )
        sequence_np, _ = vocab.encode(texts)
        gram_table = torch.as_tensor(vocab.table, device=self.device)
        self.vocabs.append((vocab, gram_table))
        x = torch.as_tensor(sequence_np, device=self.device)
        return len(self.vocabs) - 1, x, sequence_np

    def _add_neighbors(self, packed, labels, groups, max_df, power):
        view = _NeighborView(self.sparse, groups, max_df, power)
        view.fit(packed, labels)
        features = view.features(training=True)
        view.train = None
        self.neighbors.append(view)
        self.auxiliary.append(
            torch.as_tensor(features, device=self.device)
        )

    def _assemble_meta(self, scores, auxiliary):
        features = []
        normalized = []
        for score, scale in zip(scores, self.scales):
            centered = score.float() - score.float().mean(1, keepdim=True)
            z = centered / scale
            normalized.append(z)
            features.append(_model_features(z * 2.0))
        stacked = torch.stack(normalized, dim=1)
        mean = stacked.mean(dim=1)
        deviation = (
            stacked - mean.unsqueeze(1)
        ).square().mean(dim=1).sqrt()
        features.append(deviation)
        features.append(_model_features(mean * 2.2))
        features.extend(auxiliary)
        return torch.cat(features, dim=1), mean

    def _train_meta(self, y):
        self.scales = []
        for score in self.oof:
            centered = score - score.mean(1, keepdim=True)
            self.scales.append(
                float(centered.square().mean().sqrt().clamp_min(0.25))
            )
        features, base = self._assemble_meta(self.oof, self.auxiliary)
        self.meta_mean = features.mean(0, keepdim=True)
        self.meta_std = features.std(
            0, keepdim=True, unbiased=False
        ).clamp_min(0.045)
        features = (
            (features - self.meta_mean) / self.meta_std
        ).clamp(-8.0, 8.0)
        self.meta_models = []
        configs = [
            (96, 0.30, 14, 0.0025, 0.035),
            (64, 0.24, 12, 0.0028, 0.045),
            (128, 0.36, 15, 0.0021, 0.040),
            (80, 0.28, 13, 0.0026, 0.035),
            (96, 0.34, 15, 0.0023, 0.050),
        ]
        for hidden, dropout, epochs, lr, decay in configs:
            if self.meta_models and self._remaining() < 30:
                break
            model = _MetaNet(
                features.shape[1], hidden, dropout
            ).to(self.device)
            opt = self._optimizer(
                model.parameters(), lr, decay, 0.995
            )
            batch = 512
            total = epochs * math.ceil(len(y) / batch)
            step = 0
            average = None
            count = 0
            for epoch in range(epochs):
                model.train()
                order = torch.randperm(len(y), device=self.device)
                for idx in order.split(batch):
                    opt.param_groups[0]["lr"] = lr * _lr_factor(
                        step, total, 0.07
                    )
                    opt.zero_grad(set_to_none=True)
                    z = features[idx]
                    z = z + 0.022 * torch.randn_like(z)
                    residual = model(z)
                    logits = 2.15 * base[idx] + residual
                    loss = F.cross_entropy(
                        logits, y[idx], label_smoothing=0.003
                    )
                    loss = loss + 0.00065 * residual.square().mean()
                    loss.backward()
                    opt.step()
                    step += 1
                if epoch >= epochs // 2:
                    with torch.no_grad():
                        if average is None:
                            average = [
                                p.detach().clone()
                                for p in model.parameters()
                            ]
                        else:
                            for a, p in zip(average, model.parameters()):
                                a.lerp_(p.detach(), 1.0 / (count + 1))
                        count += 1
                self._sync()
                if self._remaining() < 20:
                    break
            if average is not None:
                with torch.no_grad():
                    for p, a in zip(model.parameters(), average):
                        p.copy_(a)
            self.meta_models.append(model.eval())
            del opt, average

    def fit(self, X_train, y_train, seed):
        self.deadline = time.monotonic() + 4090
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(0).total_memory
            fraction = min(
                0.865,
                (total_memory - 4.5 * 1024 ** 3) / total_memory,
            )
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.groups = []
        self.vocabs = []
        self.neighbors = []
        self.oof = []
        self.auxiliary = []
        self.nfolds = 4
        raw = [str(t) for t in X_train]
        texts = [_clean(t) for t in raw]
        labels = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(labels, device=self.device)
        self._make_folds(labels, int(seed) + 439)

        self.sparse = _SparseFeatures()
        packed = self.sparse.fit_transform(raw, texts)
        sparse_x = torch.as_tensor(packed, device=self.device)
        self.idf = torch.as_tensor(
            self.sparse.idf, device=self.device
        )
        self.auxiliary.append(
            torch.as_tensor(
                _document_features(raw, texts), device=self.device
            )
        )

        self._bag_group(
            sparse_x, y,
            (0, (0.46, 0.27, 0.39, 0.18),
             0.34, 0.72, 0.078, 15),
        )

        if self._remaining() > 430:
            self._add_neighbors(
                packed, labels, [(0, 1.0)], 3500, 1.15
            )

        if self._remaining() > 550:
            self._bag_group(
                sparse_x, y,
                (48, (0.43, 0.22, 0.41, 0.19),
                 0.46, 0.66, 0.0085, 9),
            )

        if self._remaining() > 650:
            self._add_neighbors(
                packed, labels,
                [(0, 1.0), (1, 0.85), (2, 0.17)],
                650, 0.85,
            )

        self._empty_cache()
        first_view = None
        if self._remaining() > 550:
            first_view, x, sequence_np = self._add_vocab(texts, False)
            vocab, gram_table = self.vocabs[first_view]
            pretrained = self._pretrain(
                vocab, gram_table, sequence_np, 128, 9, 7,
                int(seed) + 107, 430,
            )
            if self._remaining() > 270:
                self._sequence_group(
                    x, y, first_view, pretrained,
                    ("11a", 128, 8, 0.12, 0.00165),
                )
            if self._remaining() > 410:
                self._sequence_group(
                    x, y, first_view, pretrained,
                    ("121", 128, 8, 0.105, 0.00185),
                )
            del pretrained, sequence_np
            self._empty_cache()

        if self._remaining() > 470:
            self._bag_group(
                sparse_x, y,
                (32, (0.27, 0.14, 0.30, 0.52),
                 0.43, 0.52, 0.0075, 9),
            )

        if self._remaining() > 500 and first_view is not None:
            self._sequence_group(
                x, y, first_view, None,
                ("112", 128, 9, 0.115, 0.0020),
            )

        if first_view is not None:
            del x

        if self._remaining() > 760:
            second_view, x2, sequence_np2 = self._add_vocab(texts, True)
            vocab2, table2 = self.vocabs[second_view]
            pretrained2 = self._pretrain(
                vocab2, table2, sequence_np2, 128, 8, 13,
                int(seed) + 311, 450,
            )
            if self._remaining() > 280:
                self._sequence_group(
                    x2, y, second_view, pretrained2,
                    ("1a1", 128, 8, 0.125, 0.0016),
                )
            if self._remaining() > 440:
                self._sequence_group(
                    x2, y, second_view, pretrained2,
                    ("12", 128, 8, 0.14, 0.00175),
                )
            del x2, sequence_np2, pretrained2
            self._empty_cache()

        if self._remaining() > 500:
            self._bag_group(
                sparse_x, y,
                (32, (0.55, 0.32, 0.23, 0.095),
                 0.39, 0.90, 0.008, 9),
            )

        if self._remaining() > 650 and first_view is not None:
            vocab, gram_table = self.vocabs[first_view]
            sequence_np, _ = vocab.encode(texts)
            x = torch.as_tensor(sequence_np, device=self.device)
            pretrained = self._pretrain(
                vocab, gram_table, sequence_np, 128, 7, 19,
                int(seed) + 719, 400,
            )
            if self._remaining() > 280:
                self._sequence_group(
                    x, y, first_view, pretrained,
                    ("1aa", 128, 8, 0.15, 0.00145),
                )
            del x, sequence_np, pretrained

        del sparse_x, packed
        self._empty_cache()

        if not self.groups:
            raise RuntimeError("Training did not complete a classifier group.")

        self._train_meta(y)
        del self.oof, self.auxiliary, self.folds
        self._sync()
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.empty_cache()

        self.active_views = sorted({
            view for kind, _, view in self.groups
            if kind == "sequence"
        })
        for _, models, _ in self.groups:
            for model in models:
                model.eval()
        for model in self.meta_models:
            model.eval()
        if len(X_train):
            self.predict(X_train[:1])
        return self

    def _predict_batch(self, sparse_x, sequences, auxiliary):
        scores = []
        individual = []
        for kind, models, view in self.groups:
            if kind == "bag":
                logits = torch.stack(
                    [model(sparse_x).float() for model in models],
                    dim=0,
                )
            else:
                x, grams = sequences[view]
                logits = torch.stack(
                    [model(x, grams).float() for model in models],
                    dim=0,
                )
            scores.append(logits.mean(dim=0))
            individual.append(logits)

        features, base = self._assemble_meta(scores, auxiliary)
        features = (
            (features - self.meta_mean) / self.meta_std
        ).clamp(-8.0, 8.0)
        residual = torch.stack(
            [model(features) for model in self.meta_models], dim=0
        ).mean(dim=0)
        central = 2.15 * base + residual

        fold_scores = []
        for fold in range(self.nfolds):
            fold_features, fold_base = self._assemble_meta(
                [z[fold] for z in individual], auxiliary
            )
            fold_features = (
                (fold_features - self.meta_mean) / self.meta_std
            ).clamp(-8.0, 8.0)
            correction = torch.stack(
                [model(fold_features) for model in self.meta_models],
                dim=0,
            ).mean(dim=0)
            fold_scores.append(2.15 * fold_base + correction)
        folded = torch.stack(fold_scores, dim=0).mean(dim=0)
        return 0.60 * central + 0.36 * folded + 0.04 * 2.15 * base

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        batch = self.batch_size
        answers = []
        for start in range(0, n, 1024):
            raw = [str(t) for t in X[start:start + 1024]]
            clean = [_clean(t) for t in raw]
            size = len(raw)
            packed = self.sparse.transform(raw, clean)
            auxiliary_np = [_document_features(raw, clean)]
            for view in self.neighbors:
                auxiliary_np.append(view.features(packed))
            encoded = {}
            for view in self.active_views:
                vocab, _ = self.vocabs[view]
                encoded[view] = vocab.encode(clean, include_oov=True)

            for j in range(0, size, batch):
                count = min(batch, size - j)
                sparse_batch = np.zeros(
                    (batch, self.sparse.width), dtype=np.int32
                )
                sparse_batch[:count] = packed[j:j + count]
                sparse_x = torch.as_tensor(
                    sparse_batch, device=self.device
                )
                auxiliary = []
                for values in auxiliary_np:
                    padded = np.zeros(
                        (batch, values.shape[1]), dtype=np.float32
                    )
                    padded[:count] = values[j:j + count]
                    auxiliary.append(
                        torch.as_tensor(padded, device=self.device)
                    )
                sequences = {}
                for view in self.active_views:
                    vocab, gram_table = self.vocabs[view]
                    seq_np, extra_np = encoded[view]
                    seq_batch = np.zeros(
                        (batch, vocab.length), dtype=np.int32
                    )
                    seq_batch[:, 0] = 1
                    seq_batch[:count] = seq_np[j:j + count]
                    extra_batch = np.zeros(
                        (batch, vocab.length, vocab.gram_count),
                        dtype=np.int32,
                    )
                    extra_batch[:count] = extra_np[j:j + count]
                    seq_x = torch.as_tensor(
                        seq_batch, device=self.device
                    )
                    extra = torch.as_tensor(
                        extra_batch, device=self.device
                    )
                    grams = gram_table[seq_x.long()] + extra
                    sequences[view] = (seq_x, grams)

                score = self._predict_batch(
                    sparse_x, sequences, auxiliary
                )
                answers.append(score[:count].argmax(dim=1))
        return torch.cat(answers).cpu().numpy().astype(np.int64, copy=False)
