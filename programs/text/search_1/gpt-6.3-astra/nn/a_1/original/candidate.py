import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfTransformer,
    TfidfVectorizer,
)


_LENGTH = 80
_SUBWORDS = 14
_INFER_BATCH = 32
_CLASSES = 4

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", ' " '),
    ("&apos;", "'"),
    ("&#39;", "'"),
    ("#39;", "'"),
    ("&#34;", ' " '),
    ("&lt;", " < "),
    ("&gt;", " > "),
    ("U.S.A.", "USA"),
    ("U.S.", "US"),
    ("U.K.", "UK"),
    ("U.N.", "UN"),
    ("u.s.", "us"),
    ("u.k.", "uk"),
    ("u.n.", "un"),
    ("’", "'"),
    ("‘", "'"),
    ("“", '"'),
    ("”", '"'),
    ("–", "-"),
    ("—", "-"),
    ("…", " ... "),
    ("\xa0", " "),
)

_PUNCTUATION = "!\"#&'()*+,-./:;<=>?@[\\]^_`{|}~"
_SPLIT = str.maketrans({
    **{c: " " for c in _PUNCTUATION},
    **{c: "0" for c in "0123456789"},
    "$": " dollar ",
    "%": " percent ",
    "£": " pound ",
    "€": " euro ",
})

_RAW_SPLIT = str.maketrans({
    **{c: " " + c + " " for c in _PUNCTUATION + "$%£€"},
    **{c: "0" for c in "0123456789"},
})

_MARKS = frozenset(_PUNCTUATION + "$%£€")


def _normalize(text):
    s = str(text)
    for a, b in _REPLACEMENTS:
        s = s.replace(a, b)
    return s


def _case(w):
    if w.isdigit():
        return 4
    if w.isupper():
        return 3
    if w[0].isupper():
        return 2
    return 1


def _shape(w):
    if w in _MARKS:
        return w
    if w.isdigit():
        return "N" + str(min(5, len(w)))
    if w.isupper():
        return "U"
    if w.istitle():
        return "T"
    if w.islower():
        return "l"
    return "M"


def _pieces(word):
    w = "^" + word + "$"
    n = len(word)
    if n <= 2:
        return (w,)
    p = [w[:4], w[-4:], w[:5], w[-5:], w[:6], w[-6:]]
    if n <= 8:
        p.extend(w[i:i + 3] for i in range(n))
    else:
        p.extend(w[(i * (n - 1)) // 7:(i * (n - 1)) // 7 + 3]
                 for i in range(8))
    return tuple(dict.fromkeys(p))


def _parse(text):
    original = str(text)
    s = _normalize(original)
    words = s.translate(_SPLIT).split() or ["unknown"]
    raw = s.translate(_RAW_SPLIT).split() or ["unknown"]
    shapes = [_shape(w) for w in raw]
    features = []
    for i in range(min(12, len(raw))):
        features.append("h" + str(i // 4) + "=" + raw[i].lower())
    for i in range(min(5, len(raw))):
        features.append("e" + str(i // 2) + "=" + raw[-1 - i].lower())
    for size in (2, 3, 4):
        for i in range(len(shapes) - size + 1):
            features.append("s" + "".join(shapes[i:i + size]))
    for size in (3, 5, 8, 12):
        features.append("b" + "".join(shapes[:size]))
        features.append("z" + "".join(shapes[-size:]))
    for i, w in enumerate(raw):
        if w in ("(", ")", "-", ":", "\\", "/", "$", "%", "@"):
            left = raw[i - 1].lower() if i else "^"
            right = raw[i + 1].lower() if i + 1 < len(raw) else "$"
            features.append("p" + left + w)
            features.append("q" + w + right)
            if i < 20:
                features.append("r" + str(i // 5) + w)
        if w == "(" and i + 2 < len(raw):
            for j in range(i + 2, min(i + 7, len(raw))):
                if raw[j] == ")":
                    features.append("src=" + "_".join(raw[i + 1:j]).lower())
                    break
    for marker in ("#39;", "&quot;", "&amp;", "&lt;", "\\", "...",
                   " -- ", " - ", " (", ")", ":", "$", "%", "www."):
        if marker in original:
            features.append("m" + marker.replace(" ", "_"))
    features.append("len" + str(min(len(words) // 8, 12)))
    features.append("caps" + str(min(7, sum(w.isupper() for w in words))))
    return words, " ".join(w.lower() for w in words), " ".join(raw), " ".join(features)


def _parse_many(X):
    tokens, texts, raw, style = [], [], [], []
    for t in X:
        a, b, c, d = _parse(t)
        tokens.append(a)
        texts.append(b)
        raw.append(c)
        style.append(d)
    return tokens, texts, raw, style


def _vectorizer(ngram, maximum, minimum=2, max_df=0.98):
    return TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram,
        min_df=minimum,
        max_df=max_df,
        max_features=maximum,
        sublinear_tf=True,
        dtype=np.float32,
        norm="l2",
    )


def _combine(parts):
    x = sp.hstack(
        [a.multiply(np.float32(w)) for a, w in parts],
        format="csr",
        dtype=np.float32,
    )
    x.sort_indices()
    return x


class _SparseFeatures:
    def __init__(self, n):
        minimum = 2 if n >= 100 else 1
        maximum = 0.98 if n >= 100 else 1.0
        self.word = _vectorizer((1, 2), 650000, minimum, maximum)
        self.raw = _vectorizer((1, 2), 470000, minimum, maximum)
        self.style = _vectorizer((1, 1), 110000, minimum, maximum)
        self.near = _vectorizer(
            (1, 1), 110000, minimum,
            0.12 if n >= 100 else 1.0,
        )
        self.char = CountVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=False,
            binary=True,
            min_df=minimum,
            max_features=235000,
            dtype=np.float32,
        )
        self.char_tfidf = TfidfTransformer(
            sublinear_tf=True, norm="l2"
        )

    def _characters(self, texts, fit):
        vocab = {}
        indices = []
        indptr = [0]
        data = []
        for text in texts:
            for w, c in Counter(text.split()).items():
                indices.append(vocab.setdefault(w, len(vocab)))
                data.append(c)
            indptr.append(len(indices))
        bow = sp.csr_matrix(
            (
                np.asarray(data, dtype=np.float32),
                np.asarray(indices, dtype=np.int32),
                np.asarray(indptr, dtype=np.int32),
            ),
            shape=(len(texts), len(vocab)),
        )
        del indices, indptr, data
        words = list(vocab)
        table = (
            self.char.fit_transform(words)
            if fit else self.char.transform(words)
        )
        output = (bow @ table).tocsr()
        output.sort_indices()
        if fit:
            return self.char_tfidf.fit_transform(output)
        return self.char_tfidf.transform(output)

    def word_features(self, texts, fit=False):
        x = self.word.fit_transform(texts) if fit else self.word.transform(texts)
        x.sort_indices()
        return x

    def primary(self, words, texts, fit=False):
        chars = self._characters(texts, fit)
        return _combine(((words, 0.835), (chars, 0.55025)))

    def secondary(self, words, raw, style, fit=False):
        a = self.raw.fit_transform(raw) if fit else self.raw.transform(raw)
        b = self.style.fit_transform(style) if fit else self.style.transform(style)
        return _combine(((words, 0.635), (a, 0.715), (b, 0.292)))

    def neighbors(self, texts, fit=False):
        x = self.near.fit_transform(texts) if fit else self.near.transform(texts)
        x.sort_indices()
        return x


def _cuda_sparse(x, device):
    x = x.tocsr()
    x.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(x.indptr, dtype=torch.int32, device=device),
        torch.as_tensor(x.indices, dtype=torch.int32, device=device),
        torch.as_tensor(x.data, dtype=torch.float32, device=device),
        size=x.shape,
        device=device,
    )


class _LinearNetwork(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, _CLASSES))

    def forward(self, x):
        return torch.sparse.mm(x, self.weight) - 0.55


def _fit_linear(x, y, device, deadline, strength):
    a = _cuda_sparse(x, device)
    at = _cuda_sparse(x.transpose().tocsr(), device)
    target = F.one_hot(y, _CLASSES).float().mul_(2).sub_(1)
    net = _LinearNetwork(x.shape[1]).to(device)
    optimizer = torch.optim.LBFGS(
        net.parameters(),
        lr=1.0,
        max_iter=10,
        history_size=10,
        tolerance_grad=1e-6,
        tolerance_change=1e-8,
    )

    @torch.no_grad()
    def closure():
        scores = net(a)
        violation = (1.0 - target * scores).clamp_min_(0)
        loss = 0.5 * net.weight.square().sum()
        loss = loss + strength * violation.square().sum()
        grad = torch.sparse.mm(at, violation * target)
        grad.mul_(-2.0 * strength).add_(net.weight)
        net.weight.grad = grad
        return loss

    for _ in range(10):
        optimizer.step(closure)
        if time.monotonic() >= deadline:
            break
    return net.weight.detach().cpu().numpy().copy()


def _neighbor_scores(query, inverted, labels):
    results = []
    n = len(labels)
    k = min(48, n)
    class_ids = np.arange(_CLASSES, dtype=np.int64)
    for start in range(0, query.shape[0], 64):
        block = query[start:start + 64]
        sim = (block @ inverted).toarray()
        idx = np.argpartition(sim, n - k, axis=1)[:, -k:]
        values = np.take_along_axis(sim, idx, axis=1)
        targets = labels[idx]
        membership = targets[:, :, None] == class_ids[None, None, :]
        v = values[:, :, None].astype(np.float64)
        weak = (membership * v ** 3).sum(1)
        weak = np.log(weak + 0.0025)
        strong = (membership * v ** 7).sum(1)
        strong = np.log(strong + 0.00015)
        best = (membership * v).max(1)
        results.append((weak, strong, best))
    return [
        np.concatenate([r[i] for r in results], axis=0)
        for i in range(3)
    ]


class _ContextNetwork(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.input = nn.Embedding(size, dim, padding_idx=0)
        self.output = nn.Embedding(size, dim, padding_idx=0)
        nn.init.normal_(self.input.weight, std=0.045)
        nn.init.zeros_(self.output.weight)
        with torch.no_grad():
            self.input.weight[0].zero_()

    def forward(self, center, positive, negative):
        h = self.input(center)
        p = self.output(positive)
        n = self.output(negative)
        pos_score = torch.bmm(p, h.unsqueeze(-1)).squeeze(-1)
        neg_score = torch.bmm(n, h.unsqueeze(-1)).squeeze(-1)
        mask = positive.ne(0)
        pos_loss = (F.softplus(-pos_score) * mask).sum(1)
        pos_loss = pos_loss / mask.sum(1).clamp_min(1)
        neg_loss = F.softplus(neg_score).mean(1)
        return (pos_loss + 5.0 * neg_loss).sum()


def _learn_context(ids, size, device, deadline):
    dim = 128
    net = _ContextNetwork(size, dim).to(device)
    optimizer = torch.optim.Adagrad(
        net.parameters(), lr=0.105, initial_accumulator_value=0.1
    )
    freq = torch.bincount(ids.flatten(), minlength=size).float()
    freq[:2] = 0
    distribution = freq.pow(0.75)
    if float(distribution.sum()) == 0:
        return torch.zeros(size, dim, device=device)
    negative_pool = torch.multinomial(
        distribution, 1048576, replacement=True
    )
    probability = freq / freq.sum()
    keep = (0.00018 / probability.clamp_min(1e-12)).sqrt()
    keep = (keep + keep.square()).clamp_max_(1.0)
    keep[:2] = 0
    offsets = torch.tensor(
        [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5],
        device=device, dtype=torch.long,
    )
    rows = torch.arange(len(ids), device=device).unsqueeze(1).expand_as(ids)
    batch = 4096 if device.type == "cuda" else 1024
    epochs = 14 if device.type == "cuda" else 2
    for epoch in range(epochs):
        select = torch.rand(ids.shape, device=device) < keep[ids]
        words = ids[select]
        doc = rows[select]
        count = len(words)
        if count < 2:
            break
        order = torch.randperm(count, device=device)
        optimizer.param_groups[0]["lr"] = 0.105 * (
            1.0 - 0.65 * epoch / epochs
        )
        for step, ix in enumerate(order.split(batch)):
            neighbors = ix[:, None] + offsets[None, :]
            neighbors.clamp_(0, count - 1)
            same = doc[neighbors].eq(doc[ix, None])
            same &= neighbors.ne(ix[:, None])
            positive = words[neighbors].masked_fill(~same, 0)
            negative = negative_pool[torch.randint(
                len(negative_pool), (len(ix), 12), device=device
            )]
            optimizer.zero_grad(set_to_none=True)
            loss = net(words[ix], positive, negative)
            loss.backward()
            optimizer.step()
            if step % 80 == 0 and time.monotonic() >= deadline:
                break
        if time.monotonic() >= deadline:
            break
    with torch.no_grad():
        a = F.normalize(net.input.weight.detach(), dim=1)
        b = F.normalize(net.output.weight.detach(), dim=1)
        h = a + 0.65 * b
        if size > 2:
            h = h - h[2:].mean(0, keepdim=True)
        h = F.normalize(h, dim=1) * math.sqrt(dim)
        h[:2].zero_()
        return h.contiguous()


class _ConvBlock(nn.Module):
    def __init__(self, width, kernel, dilation, dropout=0.15):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width, width * 2, kernel,
            padding=(kernel // 2) * dilation,
            dilation=dilation,
        )
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        h = self.norm(x) * valid
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        a, b = h.chunk(2, dim=-1)
        h = F.gelu(a) * torch.sigmoid(b)
        return (x + self.drop(self.out(h))) * valid


class _AttentionBlock(nn.Module):
    def __init__(self, width, heads=4, dropout=0.13):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.dropout = dropout
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x))
        qkv = qkv.reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        att = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=valid.squeeze(-1)[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        att = att.transpose(1, 2).reshape(batch, length, width)
        x = x + self.drop(self.out(att))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x * valid


class _NewsNetwork(nn.Module):
    def __init__(self, nwords, npieces, kind):
        super().__init__()
        self.kind = kind
        self.word = nn.Embedding(nwords, 128, padding_idx=0)
        self.piece = nn.EmbeddingBag(
            npieces, 64, mode="sum", padding_idx=0
        )
        self.case = nn.Embedding(5, 8, padding_idx=0)
        self.position = nn.Embedding(_LENGTH, 8)
        self.register_buffer("positions", torch.arange(_LENGTH))
        self.word_drop = nn.Dropout(0.22)
        self.context_drop = nn.Dropout(0.16)
        self.piece_drop = nn.Dropout(0.20)
        width = 192
        self.project = nn.Sequential(
            nn.Linear(336, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.13),
        )
        if kind == 0:
            self.blocks = nn.ModuleList([
                _ConvBlock(width, 3, 1),
                _ConvBlock(width, 3, 1),
                _ConvBlock(width, 3, 2),
            ])
        elif kind == 1:
            self.rnn = nn.GRU(
                width, width // 2,
                batch_first=True, bidirectional=True,
            )
            self.rnn_out = nn.Linear(width, width)
            self.rnn_drop = nn.Dropout(0.18)
        elif kind == 2:
            self.blocks = nn.ModuleList([
                _ConvBlock(width, 3, 1, 0.12),
                _AttentionBlock(width),
                _ConvBlock(width, 3, 1, 0.12),
                _AttentionBlock(width),
            ])
            self.positional = nn.Parameter(
                torch.randn(1, _LENGTH, width) * 0.035
            )
        else:
            self.blocks = nn.ModuleList([
                _ConvBlock(width, 5, 1),
                _ConvBlock(width, 3, 2),
                _AttentionBlock(width),
            ])
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Sequential(
            nn.Linear(width, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Dropout(0.32),
            nn.Linear(width * 4, 192),
            nn.GELU(),
            nn.Dropout(0.24),
            nn.Linear(192, _CLASSES),
        )
        nn.init.normal_(self.word.weight, std=0.28)
        nn.init.normal_(self.piece.weight, std=0.23)
        nn.init.normal_(self.case.weight, std=0.18)
        nn.init.normal_(self.position.weight, std=0.12)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.piece.weight[0].zero_()
            self.case.weight[0].zero_()

    def encode(self, x, pieces, context, masked=None):
        ids, surface, casing = x.unbind(-1)
        pad = ids.eq(0)
        valid = (~pad).unsqueeze(-1)
        if masked is not None:
            ids = ids.masked_fill(masked, 1)
            surface = surface.masked_fill(masked, 0)
            casing = casing.masked_fill(masked, 0)
        if self.training:
            rate = 0.045 if masked is not None else 0.085
            drop = torch.rand(ids.shape, device=ids.device) < rate
            dropped = ids.masked_fill(drop & ~pad, 1)
        else:
            dropped = ids
        w = self.word_drop(self.word(dropped))
        c = self.context_drop(F.embedding(ids, context))
        pids = pieces[surface].reshape(-1, _SUBWORDS)
        p = self.piece(pids)
        denom = pids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        p = self.piece_drop(p / denom)
        p = p.reshape(ids.shape[0], ids.shape[1], -1)
        case = self.case(casing)
        pos = self.position(self.positions[:ids.shape[1]])
        pos = pos.unsqueeze(0).expand(ids.shape[0], -1, -1)
        h = torch.cat((w, c * 0.36, p, case, pos), dim=-1)
        h = self.project(h) * valid
        if self.kind == 1:
            r, _ = self.rnn(h)
            h = h + self.rnn_drop(self.rnn_out(r))
        else:
            if self.kind == 2:
                h = (h + self.positional[:, :h.shape[1]]) * valid
            for block in self.blocks:
                h = block(h, valid)
        return self.norm(h), valid

    def forward(self, x, pieces, context):
        h, valid = self.encode(x, pieces, context)
        count = valid.sum(1).clamp_min(1)
        mean = (h * valid).sum(1) / count
        maximum = h.masked_fill(~valid, -1e4).amax(1)
        att = self.attention(h).squeeze(-1)
        att = att.masked_fill(~valid.squeeze(-1), -1e4)
        att = torch.softmax(att.float(), dim=1).to(h.dtype)
        pooled = torch.bmm(att.unsqueeze(1), h).squeeze(1)
        first = valid[:, :10]
        title = (h[:, :10] * first).sum(1) / first.sum(1).clamp_min(1)
        return self.head(torch.cat((mean, maximum, pooled, title), dim=-1))


class _MaskedHead(nn.Module):
    def __init__(self, context, vocab_size, frequencies):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(192, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        self.decoder = nn.Linear(128, vocab_size)
        with torch.no_grad():
            self.decoder.weight.copy_(context[:vocab_size] * 0.055)
            prior = frequencies[:vocab_size].float().clamp_min(1).log()
            self.decoder.bias.copy_(prior - prior.mean())

    def forward(self, h):
        return self.decoder(self.proj(h))


def _schedule(step, total, warm, minimum):
    if step < warm:
        return 0.12 + 0.88 * (step + 1) / max(1, warm)
    progress = (step - warm) / max(1, total - warm)
    return minimum + (1.0 - minimum) * (
        0.5 + 0.5 * math.cos(math.pi * progress)
    )


def _calibrate(logits, labels):
    z = torch.as_tensor(np.stack(logits, axis=1), dtype=torch.float64)
    z = z - z.mean(2, keepdim=True)
    scales = z.square().mean((0, 2)).sqrt().clamp_min(1e-5)
    z = z / scales[None, :, None]
    labels = torch.as_tensor(labels, dtype=torch.long)
    m = z.shape[1]
    raw = torch.full((m,), -0.7, dtype=torch.float64, requires_grad=True)
    offsets = torch.zeros((m, _CLASSES), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(_CLASSES, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [raw, offsets, bias], lr=0.85, max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        base = F.softplus(raw)
        delta = offsets - offsets.mean(1, keepdim=True)
        weights = base[:, None] + delta
        pred = (z * weights[None]).sum(1) + bias
        loss = F.cross_entropy(pred, labels)
        loss = loss + 0.00032 * base.square().sum()
        loss = loss + 0.0065 * delta.square().sum()
        loss = loss + 0.003 * bias.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        base = F.softplus(raw)
        delta = offsets - offsets.mean(1, keepdim=True)
        weights = (base[:, None] + delta) / scales[:, None]
        return weights.numpy().copy(), bias.numpy().copy()


def _center(x):
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=1, keepdims=True)


class Classifier:
    def __init__(self):
        self.models = []
        self.pretrained = None

    def _make_dictionary(self, tokens):
        counts = Counter()
        for words in tokens:
            counts.update(w.lower() for w in words)
        minimum = 2 if len(tokens) >= 100 else 1
        self.vocab = {
            w: i + 2
            for i, (w, count) in enumerate(
                item for item in counts.most_common(120000)
                if item[1] >= minimum
            )
        }
        pc = Counter()
        for w in counts:
            pc.update(_pieces(w))
        self.piece_vocab = {
            p: i + 1
            for i, (p, count) in enumerate(
                item for item in pc.most_common(90000)
                if item[1] >= minimum
            )
        }

    def _encode(self, tokens):
        surfaces = {}
        x = np.zeros((len(tokens), _LENGTH, 3), dtype=np.int64)
        vocab = self.vocab
        for i, words in enumerate(tokens):
            for j, word in enumerate(words[:_LENGTH]):
                w = word.lower()
                surface = surfaces.setdefault(w, len(surfaces) + 1)
                x[i, j, 0] = vocab.get(w, 1)
                x[i, j, 1] = surface
                x[i, j, 2] = _case(word)
        pieces = np.zeros(
            (len(surfaces) + 1, _SUBWORDS), dtype=np.int64
        )
        pv = self.piece_vocab
        for word, i in surfaces.items():
            for j, p in enumerate(_pieces(word)):
                pieces[i, j] = pv.get(p, 0)
        return (
            torch.as_tensor(x, device=self.device),
            torch.as_tensor(pieces, device=self.device),
        )

    def _new_model(self, kind, initialize=True):
        model = _NewsNetwork(
            len(self.vocab) + 2,
            len(self.piece_vocab) + 1,
            kind,
        ).to(self.device)
        if initialize:
            if kind == 2 and self.pretrained is not None:
                model.load_state_dict(self.pretrained, strict=False)
            elif kind in (1, 3):
                with torch.no_grad():
                    model.word.weight.mul_(0.62)
                    model.word.weight.add_(self.context, alpha=0.18)
                    model.word.weight[0].zero_()
        return model

    def _pretrain(self, x, pieces, deadline):
        if self.device.type != "cuda" or len(x) < 1000:
            return None
        size = len(self.vocab) + 2
        limit = min(40000, size)
        if limit < 100:
            return None
        net = self._new_model(2, initialize=False)
        with torch.no_grad():
            net.word.weight.mul_(0.65)
            net.word.weight.add_(self.context, alpha=0.16)
            net.word.weight[0].zero_()
        freq = torch.bincount(x[:, :, 0].flatten(), minlength=size)
        head = _MaskedHead(self.context, limit, freq).to(self.device)
        embedding_params = [
            net.word.weight,
            net.piece.weight,
            net.case.weight,
            net.position.weight,
        ]
        embedding_ids = {id(p) for p in embedding_params}
        remaining = [
            p for name, p in net.named_parameters()
            if id(p) not in embedding_ids
            and not name.startswith("head.")
            and not name.startswith("attention.")
        ]
        remaining.extend(head.parameters())
        opt = torch.optim.AdamW(
            [
                {"params": embedding_params, "lr": 0.0035,
                 "weight_decay": 0.005},
                {"params": remaining, "lr": 0.0011,
                 "weight_decay": 0.02},
            ],
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=True,
        )
        batch = 192
        epochs = 18
        steps = math.ceil(len(x) / batch)
        total = steps * epochs
        warm = max(1, steps // 2)
        completed = 0
        net.train()
        for epoch in range(epochs):
            order = torch.randperm(len(x), device=self.device)
            for j, idx in enumerate(order.split(batch)):
                step = epoch * steps + j
                factor = _schedule(step, total, warm, 0.15)
                opt.param_groups[0]["lr"] = 0.0035 * factor
                opt.param_groups[1]["lr"] = 0.0011 * factor
                part = x[idx]
                ids = part[:, :, 0]
                eligible = (ids >= 2) & (ids < limit)
                mask = eligible & (
                    torch.rand(ids.shape, device=self.device) < 0.175
                )
                indices = mask.reshape(-1).nonzero().flatten()
                if len(indices) == 0:
                    continue
                targets = ids.reshape(-1)[indices]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    h, _ = net.encode(part, pieces, self.context, mask)
                    h = h.reshape(-1, h.shape[-1])[indices]
                    logits = head(h)
                    loss = F.cross_entropy(logits, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(embedding_params + remaining, 2.0)
                opt.step()
                completed += 1
                if j % 24 == 0:
                    torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if time.monotonic() >= deadline:
                break
        if completed < max(10, steps // 3):
            return None
        return {
            name: tensor.detach().clone()
            for name, tensor in net.state_dict().items()
            if not name.startswith("head.")
            and not name.startswith("attention.")
        }

    @torch.inference_mode()
    def _network_logits(self, model, x, pieces):
        model.eval()
        result = []
        for part in x.split(_INFER_BATCH):
            n = len(part)
            if n < _INFER_BATCH:
                filler = part[:1].expand(_INFER_BATCH - n, -1, -1)
                part = torch.cat((part, filler), dim=0)
            logits = model(part, pieces, self.context)
            result.append(logits[:n].float())
        return torch.cat(result, dim=0).cpu().numpy()

    def _train_network(self, kind, x, pieces, y, indices, validation,
                       deadline, repeat=0):
        net = self._new_model(kind)
        pretrained = kind == 2 and self.pretrained is not None
        embedding_params = [
            net.word.weight,
            net.piece.weight,
            net.case.weight,
            net.position.weight,
        ]
        embedding_ids = {id(p) for p in embedding_params}
        classifier_params = list(net.head.parameters()) + list(net.attention.parameters())
        classifier_ids = {id(p) for p in classifier_params}
        other = [
            p for p in net.parameters()
            if id(p) not in embedding_ids and id(p) not in classifier_ids
        ]
        embed_lr = 0.0025 if pretrained else 0.0048
        body_lr = (
            0.00062 if pretrained else
            0.00125 if kind in (2, 3) else
            0.00165
        )
        head_lr = 0.0018
        opt = torch.optim.AdamW(
            [
                {"params": embedding_params, "lr": embed_lr,
                 "weight_decay": 0.006},
                {"params": other, "lr": body_lr,
                 "weight_decay": 0.025},
                {"params": classifier_params, "lr": head_lr,
                 "weight_decay": 0.025},
            ],
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device.type == "cuda",
        )
        batch = 256 if self.device.type == "cuda" else 96
        epochs = 7 if pretrained else 8
        if self.device.type == "cpu":
            epochs = 5
        steps_per_epoch = math.ceil(len(indices) / batch)
        total = max(1, steps_per_epoch * epochs)
        warm = max(1, int(0.45 * steps_per_epoch))
        snapshots = []
        early = min(3, epochs)
        stopped = False
        smoothing = (0.022, 0.035, 0.012)[repeat % 3]
        for epoch in range(epochs):
            net.train()
            order = indices[torch.randperm(len(indices), device=self.device)]
            for j, idx in enumerate(order.split(batch)):
                t = epoch * steps_per_epoch + j
                factor = _schedule(t, total, warm, 0.09)
                opt.param_groups[0]["lr"] = factor * embed_lr
                opt.param_groups[1]["lr"] = factor * body_lr
                opt.param_groups[2]["lr"] = factor * head_lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda" and kind != 1,
                ):
                    output = net(x[idx], pieces, self.context)
                    loss = F.cross_entropy(
                        output.float(), y[idx], label_smoothing=smoothing
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                if j % 48 == 0:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        stopped = True
                        break
            if epoch + 1 in (early, epochs) or stopped:
                net.eval()
                if validation is not None:
                    result = self._network_logits(net, x[validation], pieces)
                elif epoch + 1 == epochs or stopped:
                    result = net
                else:
                    result = self._new_model(kind, initialize=False)
                    result.load_state_dict(net.state_dict())
                    result.eval()
                snapshots.append(result)
            if stopped:
                break
        return snapshots

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4060.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            total_memory = torch.cuda.get_device_properties(0).total_memory
            free_memory, _ = torch.cuda.mem_get_info()
            budget = min(
                39 * 1024 ** 3,
                max(1, free_memory - 4 * 1024 ** 3),
            )
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, budget / total_memory)
            )

        self.models = []
        self.pretrained = None
        self.weights = {}
        self.bias = np.zeros(_CLASSES, dtype=np.float64)
        self.linear = {}
        self.inverted = None

        tokens, texts, raw, style = _parse_many(X_train)
        self._make_dictionary(tokens)
        x, pieces = self._encode(tokens)
        del tokens
        y_np = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
        n = len(y)
        rng = np.random.default_rng(int(seed))
        val_parts = []
        train_parts = []
        for label in range(_CLASSES):
            group = rng.permutation(np.flatnonzero(y_np == label))
            nv = min(max(1, len(group) // 10), max(0, len(group) - 1))
            val_parts.append(group[:nv])
            train_parts.append(group[nv:])
        val_np = rng.permutation(np.concatenate(val_parts))
        train_np = rng.permutation(np.concatenate(train_parts))
        val = torch.as_tensor(val_np, dtype=torch.long, device=self.device)
        train = torch.as_tensor(train_np, dtype=torch.long, device=self.device)
        full = torch.arange(n, device=self.device)
        validation = {}
        can_validate = len(val_np) >= 16 and len(train_np) >= 16
        self.sparse = _SparseFeatures(n)
        words = self.sparse.word_features(texts, fit=True)

        primary = self.sparse.primary(words, texts, fit=True)
        self.linear["primary"] = _fit_linear(
            primary, y, self.device,
            min(deadline, time.monotonic() + 260.0), 2.0,
        )
        if can_validate and time.monotonic() < deadline - 250:
            valid_weight = _fit_linear(
                primary[train_np], y[train], self.device,
                min(deadline - 180, time.monotonic() + 220.0), 2.0,
            )
            validation["primary"] = np.asarray(
                primary[val_np] @ valid_weight
            ) - 0.55
            del valid_weight
        del primary

        if time.monotonic() < deadline - 220:
            secondary = self.sparse.secondary(words, raw, style, fit=True)
            self.linear["secondary"] = _fit_linear(
                secondary, y, self.device,
                min(deadline - 100, time.monotonic() + 230.0), 1.7,
            )
            if can_validate and time.monotonic() < deadline - 200:
                valid_weight = _fit_linear(
                    secondary[train_np], y[train], self.device,
                    min(deadline - 120, time.monotonic() + 200.0), 1.7,
                )
                validation["secondary"] = np.asarray(
                    secondary[val_np] @ valid_weight
                ) - 0.55
                del valid_weight
            del secondary
        del words, raw, style

        if time.monotonic() < deadline - 160:
            near = self.sparse.neighbors(texts, fit=True)
            if can_validate:
                near_train = near[train_np].transpose().tocsr()
                near_train.sort_indices()
                scores = _neighbor_scores(
                    near[val_np], near_train, y_np[train_np]
                )
                for i, score in enumerate(scores):
                    validation[("near", i)] = score
                del near_train
            self.inverted = near.transpose().tocsr()
            self.inverted.sort_indices()
            self.near_labels = y_np.copy()
            del near
        del texts

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if time.monotonic() < deadline - 100:
            self.context = _learn_context(
                x[:, :, 0].contiguous(),
                len(self.vocab) + 2,
                self.device,
                min(deadline - 90, time.monotonic() + 540.0),
            )
        else:
            self.context = torch.zeros(
                len(self.vocab) + 2, 128, device=self.device
            )

        remaining = deadline - time.monotonic()
        if remaining > 750:
            self.pretrained = self._pretrain(
                x, pieces,
                time.monotonic() + min(790.0, remaining * 0.24),
            )
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        kinds = (0, 1, 2, 3) if self.device.type == "cuda" else (0, 1)
        measured = {}
        if can_validate and time.monotonic() < deadline - 160:
            current = time.monotonic()
            calibration_deadline = min(
                deadline - 120,
                current + (deadline - current) * 0.31,
            )
            for kind in kinds:
                if time.monotonic() >= calibration_deadline - 12:
                    break
                before = time.monotonic()
                outputs = self._train_network(
                    kind, x, pieces, y, train, val,
                    calibration_deadline,
                )
                measured[kind] = time.monotonic() - before
                for stage, output in enumerate(outputs):
                    validation[(kind, stage)] = output
                if len(outputs) < 2:
                    break

        collected = {}
        rounds = 3 if self.device.type == "cuda" else 1
        for repeat in range(rounds):
            for kind in kinds:
                now = time.monotonic()
                estimate = measured.get(kind, 45.0) * 1.10
                if now + max(12.0, estimate) >= deadline:
                    continue
                before = time.monotonic()
                outputs = self._train_network(
                    kind, x, pieces, y, full, None,
                    deadline, repeat=repeat,
                )
                measured[kind] = time.monotonic() - before
                for stage, model in enumerate(outputs):
                    model.eval()
                    model.requires_grad_(False)
                    collected.setdefault((kind, stage), []).append(model)
                if time.monotonic() >= deadline:
                    break
            if time.monotonic() >= deadline:
                break

        self.pretrained = None
        active = []
        for key in validation:
            if isinstance(key, str):
                if key in self.linear:
                    active.append(key)
            elif key[0] == "near":
                if self.inverted is not None:
                    active.append(key)
            elif key in collected:
                active.append(key)

        if len(active) >= 2:
            coefs, self.bias = _calibrate(
                [validation[k] for k in active], y_np[val_np]
            )
            self.weights = dict(zip(active, coefs))
        else:
            self.weights = {
                "primary": np.full(_CLASSES, 2.65, dtype=np.float64),
                "secondary": np.full(_CLASSES, 1.65, dtype=np.float64),
                ("near", 0): np.full(_CLASSES, 0.12, dtype=np.float64),
                ("near", 1): np.full(_CLASSES, 0.08, dtype=np.float64),
                ("near", 2): np.full(_CLASSES, 0.22, dtype=np.float64),
            }

        known_neural = [
            v for k, v in self.weights.items()
            if isinstance(k, tuple) and isinstance(k[0], int)
        ]
        if known_neural:
            default_neural = np.mean(known_neural, axis=0) * 0.76
        else:
            default_neural = np.full(_CLASSES, 0.20, dtype=np.float64)

        for key, models in collected.items():
            weight = self.weights.get(key, default_neural)
            if np.max(np.abs(weight)) < 0.002:
                continue
            for model in models:
                self.models.append((model, weight / len(models)))

        if "primary" not in self.weights:
            self.weights["primary"] = np.full(_CLASSES, 1.0)
        if "secondary" in self.linear and "secondary" not in self.weights:
            self.weights["secondary"] = np.full(_CLASSES, 0.5)

        del validation, x, pieces, y
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        answers = []
        for start in range(0, len(X), 1024):
            tokens, texts, raw, style = _parse_many(X[start:start + 1024])
            words = self.sparse.word_features(texts)
            primary = self.sparse.primary(words, texts)
            scores = _center(primary @ self.linear["primary"])
            scores *= self.weights["primary"]
            scores += self.bias
            del primary
            if "secondary" in self.linear:
                secondary = self.sparse.secondary(words, raw, style)
                scores += (
                    _center(secondary @ self.linear["secondary"])
                    * self.weights["secondary"]
                )
                del secondary
            if self.inverted is not None:
                near = self.sparse.neighbors(texts)
                neighbors = _neighbor_scores(
                    near, self.inverted, self.near_labels
                )
                for i, part in enumerate(neighbors):
                    weight = self.weights.get(("near", i))
                    if weight is not None:
                        scores += _center(part) * weight
            if self.models:
                x, pieces = self._encode(tokens)
                for model, weight in self.models:
                    logits = self._network_logits(model, x, pieces)
                    scores += _center(logits) * weight
            answers.append(np.argmax(scores, axis=1).astype(np.int64))
        return np.concatenate(answers)
