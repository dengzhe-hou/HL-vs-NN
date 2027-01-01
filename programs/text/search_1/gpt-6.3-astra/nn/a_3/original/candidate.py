import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.preprocessing import normalize


_LENGTH = 88
_SUBWORDS = 14
_INFER_BATCH = 32

_TRANSLATE = str.maketrans({
    **{c: " " for c in "!\"#&'()*+,-./:;<=>?@[\\]^_`{|}~\t\n\r"},
    **{c: "0" for c in "0123456789"},
    "$": " dollar ",
    "%": " percent ",
    "£": " pound ",
    "€": " euro ",
    "’": " ",
    "‘": " ",
    "“": " ",
    "”": " ",
    "–": " ",
    "—": " ",
    "…": " ",
    "\xa0": " ",
})

_DIGITS = str.maketrans("0123456789", "0000000000")

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", " "),
    ("&#39;", "'"),
    ("#39;", "'"),
    ("&lt;", " "),
    ("&gt;", " "),
    ("&apos;", "'"),
    ("U.S.A.", "USA"),
    ("U.S.", "US"),
    ("U.K.", "UK"),
    ("u.s.", "us"),
    ("u.k.", "uk"),
    ("U.N.", "UN"),
    ("E.U.", "EU"),
    ("D.C.", "DC"),
)


def _tokenize(text):
    s = str(text)
    for a, b in _REPLACEMENTS:
        s = s.replace(a, b)
    return s.translate(_TRANSLATE).split() or ["unknown"]


def _case(word):
    if word.isdigit():
        return 4
    if word.isupper():
        return 3
    if word[0].isupper():
        return 2
    if not word.islower():
        return 5
    return 1


def _pieces(word):
    w = "^" + word + "$"
    n = len(word)
    if n <= 2:
        return (w,)
    parts = [w[:4], w[-4:], w[:5], w[-5:], w[:3], w[-3:]]
    if n <= 8:
        parts.extend(w[i:i + 3] for i in range(n))
    else:
        for i in range(8):
            j = (i * (n - 1)) // 7
            parts.append(w[j:j + 3])
    return tuple(dict.fromkeys(parts))


def _style_tokens(text):
    raw = str(text).translate(_DIGITS).split()
    features = []
    shapes = []
    previous = None
    for i, token in enumerate(raw):
        if len(token) > 65:
            token = token[:65]
        lower = token.lower()
        clean = lower.strip(".,!?;:'\"()[]{}<>")
        features.append("r=" + lower)
        if i < 10:
            features.append("t=" + clean)
        if token.isupper() and len(token) > 1:
            features.append("u=" + clean)
        if token[0].isupper():
            features.append("c=" + clean)
        if previous is not None:
            features.append("b=" + previous + "|" + lower)
        previous = lower
        shape = []
        last = ""
        for c in token:
            if c.isupper():
                a = "A"
            elif c.islower():
                a = "a"
            elif c.isdigit():
                a = "0"
            else:
                a = c
            if a != last or a not in ("A", "a", "0"):
                shape.append(a)
            last = a
        shape = "".join(shape)
        shapes.append(shape)
        if i < 16:
            features.append("p" + str(i // 4) + "=" + shape)
        if len(shapes) >= 2:
            features.append("s=" + "|".join(shapes[-2:]))
        if len(shapes) >= 3:
            features.append("q=" + "|".join(shapes[-3:]))
    return features or ["empty"]


class _Features:
    def __init__(self):
        self.word = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=720000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
        )
        self.char = CountVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=False,
            binary=True,
            min_df=2,
            max_features=250000,
            dtype=np.float32,
        )
        self.char_tfidf = TfidfTransformer(
            sublinear_tf=True, norm="l2"
        )
        self.style = TfidfVectorizer(
            analyzer=_style_tokens,
            lowercase=False,
            min_df=3,
            max_df=0.99,
            max_features=380000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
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
            (np.asarray(data, dtype=np.float32),
             np.asarray(indices, dtype=np.int32),
             np.asarray(indptr, dtype=np.int32)),
            shape=(len(texts), len(vocab)),
        )
        del indices, indptr, data
        words = list(vocab)
        if fit:
            table = self.char.fit_transform(words)
        else:
            table = self.char.transform(words)
        x = (bow @ table).tocsr()
        x.sort_indices()
        if fit:
            return self.char_tfidf.fit_transform(x)
        return self.char_tfidf.transform(x)

    def words(self, texts, fit=False):
        a = self.word.fit_transform(texts) if fit else self.word.transform(texts)
        a.sort_indices()
        if fit:
            df = np.bincount(a.indices, minlength=a.shape[1])
            self.retrieval_columns = np.flatnonzero(
                (df >= 2) & (df <= max(24, int(len(texts) * 0.035)))
            ).astype(np.int32)
        return a

    def retrieval(self, a):
        r = a[:, self.retrieval_columns].tocsr()
        r.sort_indices()
        return normalize(r, norm="l2", copy=False)

    def lexical(self, a, texts, fit=False):
        b = self._characters(texts, fit)
        x = sp.hstack(
            (a * np.float32(0.835), b * np.float32(0.55025)),
            format="csr", dtype=np.float32,
        )
        x.sort_indices()
        return x

    def formatted(self, a, raw, fit=False):
        b = self.style.fit_transform(raw) if fit else self.style.transform(raw)
        x = sp.hstack(
            (a * np.float32(0.773), b * np.float32(0.63442)),
            format="csr", dtype=np.float32,
        )
        x.sort_indices()
        return x


def _sparse_tensor(x, device):
    x = x.tocsr()
    x.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(x.indptr, dtype=torch.int32, device=device),
        torch.as_tensor(x.indices, dtype=torch.int32, device=device),
        torch.as_tensor(x.data, dtype=torch.float32, device=device),
        size=x.shape,
        device=device,
    )


class _SparseNetwork(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, 4))

    def forward(self, x):
        return torch.sparse.mm(x, self.weight) - 0.55


def _fit_sparse(x, y, device, deadline, strength):
    a = _sparse_tensor(x, device)
    at = _sparse_tensor(x.transpose().tocsr(), device)
    target = F.one_hot(y, 4).float().mul_(2).sub_(1)
    net = _SparseNetwork(x.shape[1]).to(device)
    optimizer = torch.optim.LBFGS(
        net.parameters(),
        lr=1.0,
        max_iter=10,
        history_size=12,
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

    previous = None
    for _ in range(10):
        loss = float(optimizer.step(closure))
        if time.monotonic() >= deadline:
            break
        if previous is not None and abs(previous - loss) < 0.00001 * max(loss, 1):
            break
        previous = loss
    return net.weight.detach().cpu().numpy().copy()


class _Retrieval:
    def __init__(self, matrix, labels):
        self.index = matrix.transpose().tocsr()
        self.index.sort_indices()
        self.labels = np.asarray(labels, dtype=np.int64).copy()

    def transform(self, queries):
        out = np.zeros((queries.shape[0], 4, 4), dtype=np.float32)
        for start in range(0, queries.shape[0], 96):
            similarities = (queries[start:start + 96] @ self.index).tocsr()
            for i in range(similarities.shape[0]):
                lo, hi = similarities.indptr[i:i + 2]
                scores = similarities.data[lo:hi]
                ids = similarities.indices[lo:hi]
                if len(scores) == 0:
                    continue
                if len(scores) > 96:
                    threshold = np.partition(scores, -96)[-96]
                    selected = scores >= threshold
                    scores = scores[selected]
                    ids = ids[selected]
                labels = self.labels[ids]
                row = out[start + i]
                for c in range(4):
                    s = scores[labels == c]
                    if len(s) == 0:
                        continue
                    s = np.sort(s)[::-1]
                    row[0, c] = s[0]
                    row[1, c] = s[:5].sum() / 5.0
                    row[2, c] = np.log1p(
                        60.0 * np.sum(s[:32].astype(np.float64) ** 3)
                    )
                    row[3, c] = max(0.0, float(s[0]) - 0.60)
        return [out[:, i, :].copy() for i in range(4)]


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
    if float(freq.sum()) == 0:
        return torch.zeros(size, dim, device=device)
    distribution = freq.pow(0.75)
    negative_pool = torch.multinomial(
        distribution, 1048576, replacement=True
    )
    probability = freq / freq.sum()
    keep = (0.00015 / probability.clamp_min(1e-12)).sqrt()
    keep = (keep + keep.square()).clamp_max_(1.0)
    keep[:2] = 0
    offsets = torch.tensor(
        [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5],
        device=device, dtype=torch.long,
    )
    rows = torch.arange(len(ids), device=device).unsqueeze(1).expand_as(ids)
    batch = 4096 if device.type == "cuda" else 1024
    epochs = 15 if device.type == "cuda" else 2
    for epoch in range(epochs):
        select = torch.rand(ids.shape, device=device) < keep[ids]
        words = ids[select]
        doc = rows[select]
        count = len(words)
        if count < 2:
            break
        order = torch.randperm(count, device=device)
        optimizer.param_groups[0]["lr"] = 0.105 * (
            1.0 - 0.69 * epoch / epochs
        )
        for step, ix in enumerate(order.split(batch)):
            neighbors = ix[:, None] + offsets[None, :]
            inside = (neighbors >= 0) & (neighbors < count)
            neighbors.clamp_(0, count - 1)
            same = doc[neighbors].eq(doc[ix, None]) & inside
            positive = words[neighbors].masked_fill(~same, 0)
            negative = negative_pool[torch.randint(
                len(negative_pool), (len(ix), 15), device=device
            )]
            optimizer.zero_grad(set_to_none=True)
            loss = net(words[ix], positive, negative)
            loss.backward()
            optimizer.step()
            if step % 100 == 0 and time.monotonic() >= deadline:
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


class _CbowNetwork(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.input = nn.Embedding(size, dim, padding_idx=0)
        self.output = nn.Embedding(size, dim, padding_idx=0)
        nn.init.normal_(self.input.weight, std=0.1)
        nn.init.normal_(self.output.weight, std=0.06)
        with torch.no_grad():
            self.input.weight[0].zero_()
            self.output.weight[0].zero_()

    def forward(self, contexts, targets):
        mask = contexts.ne(0)
        h = self.input(contexts).sum(1)
        h = h / mask.sum(1, keepdim=True).clamp_min(1).sqrt()
        p = self.output(targets)
        h = F.normalize(h, dim=-1)
        p = F.normalize(p, dim=-1)
        groups = len(targets) // 256
        h = h.reshape(groups, 256, -1)
        p = p.reshape(groups, 256, -1)
        logits = torch.bmm(h, p.transpose(1, 2)) * 13.0
        t = targets.reshape(groups, 256)
        duplicate = t.unsqueeze(1).eq(t.unsqueeze(2))
        diagonal = torch.eye(256, device=t.device, dtype=torch.bool)
        logits = logits.masked_fill(duplicate & ~diagonal, -1e4)
        labels = torch.arange(256, device=t.device).repeat(groups)
        return F.cross_entropy(logits.reshape(-1, 256), labels)


def _learn_cbow(ids, size, device, deadline):
    dim = 96
    if time.monotonic() >= deadline:
        return torch.zeros(size, dim, device=device)
    net = _CbowNetwork(size, dim).to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.005, weight_decay=0.002,
        betas=(0.9, 0.98), fused=device.type == "cuda",
    )
    freq = torch.bincount(ids.flatten(), minlength=size).float()
    freq[:2] = 0
    probability = freq / freq.sum().clamp_min(1)
    keep = (0.00035 / probability.clamp_min(1e-12)).sqrt()
    keep = (keep + keep.square()).clamp_max_(1.0)
    keep[:2] = 0
    rows = torch.arange(len(ids), device=device)[:, None].expand_as(ids)
    offsets = torch.tensor(
        [-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7],
        device=device,
    )
    epochs = 9 if device.type == "cuda" else 1
    batch = 4096 if device.type == "cuda" else 1024
    for epoch in range(epochs):
        select = torch.rand(ids.shape, device=device) < keep[ids]
        words = ids[select]
        docs = rows[select]
        count = len(words)
        if count < 256:
            break
        order = torch.randperm(count, device=device)
        optimizer.param_groups[0]["lr"] = 0.005 * (
            0.18 + 0.82 * (1 + math.cos(math.pi * epoch / epochs)) / 2
        )
        for step, ix in enumerate(order.split(batch)):
            ix = ix[:len(ix) // 256 * 256]
            if len(ix) == 0:
                continue
            nb = ix[:, None] + offsets
            valid = (nb >= 0) & (nb < count)
            nb.clamp_(0, count - 1)
            valid &= docs[nb].eq(docs[ix, None])
            valid &= torch.rand(nb.shape, device=device) > 0.15
            context = words[nb].masked_fill(~valid, 0)
            optimizer.zero_grad(set_to_none=True)
            loss = net(context, words[ix])
            loss.backward()
            optimizer.step()
            if step % 80 == 0 and time.monotonic() >= deadline:
                break
        if time.monotonic() >= deadline:
            break
    with torch.no_grad():
        h = F.normalize(net.input.weight.detach(), dim=1)
        h = h + 0.8 * F.normalize(net.output.weight.detach(), dim=1)
        if size > 2:
            h = h - h[2:].mean(0, keepdim=True)
        h = F.normalize(h, dim=1) * math.sqrt(dim)
        h[:2].zero_()
        return h.contiguous()


class _ConvBlock(nn.Module):
    def __init__(self, width, kernel, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width, width * 2, kernel,
            padding=(kernel // 2) * dilation,
            dilation=dilation,
        )
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(0.16)

    def forward(self, x, valid):
        h = self.norm(x) * valid
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        a, b = h.chunk(2, dim=-1)
        h = F.gelu(a) * torch.sigmoid(b)
        return (x + self.drop(self.out(h))) * valid


class _AttentionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(0.16)
        self.ff = nn.Sequential(
            nn.Linear(width, 384),
            nn.GELU(),
            nn.Dropout(0.16),
            nn.Linear(384, width),
        )

    def forward(self, x, valid):
        n, length, width = x.shape
        qkv = self.qkv(self.norm1(x))
        qkv = qkv.reshape(n, length, 3, 4, width // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=valid[:, None, :, 0].unsqueeze(2),
            dropout_p=0.12 if self.training else 0.0,
        )
        h = h.transpose(1, 2).reshape(n, length, width)
        x = x + self.drop(self.out(h))
        return (x + self.drop(self.ff(self.norm2(x)))) * valid


class _NewsNetwork(nn.Module):
    def __init__(self, nwords, npieces, kind):
        super().__init__()
        self.kind = kind
        self.word = nn.Embedding(nwords, 128, padding_idx=0)
        self.piece = nn.EmbeddingBag(
            npieces, 64, mode="sum", padding_idx=0
        )
        self.case = nn.Embedding(6, 8, padding_idx=0)
        self.position = nn.Embedding(_LENGTH, 16)
        self.length = nn.Embedding(17, 8, padding_idx=0)
        self.register_buffer("positions", torch.arange(_LENGTH))
        self.word_drop = nn.Dropout(0.23)
        self.context_drop = nn.Dropout(0.19)
        self.piece_drop = nn.Dropout(0.21)
        width = 192
        self.project = nn.Sequential(
            nn.Linear(448, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.14),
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
                _AttentionBlock(width),
                _AttentionBlock(width),
            ])
            self.positional = nn.Parameter(
                torch.randn(1, _LENGTH, width) * 0.035
            )
        else:
            self.blocks = nn.ModuleList([
                _ConvBlock(width, 5, 1),
                _AttentionBlock(width),
            ])
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Sequential(
            nn.Linear(width, 64),
            nn.Tanh(),
            nn.Linear(64, 2, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Dropout(0.34),
            nn.Linear(width * 4, 224),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(224, 4),
        )
        nn.init.normal_(self.word.weight, std=0.28)
        nn.init.normal_(self.piece.weight, std=0.23)
        nn.init.normal_(self.case.weight, std=0.18)
        nn.init.normal_(self.position.weight, std=0.12)
        nn.init.normal_(self.length.weight, std=0.16)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.piece.weight[0].zero_()
            self.case.weight[0].zero_()
            self.length.weight[0].zero_()

    def forward(self, x, pieces, context):
        ids, surface, casing, lengths = x.unbind(-1)
        pad = ids.eq(0)
        valid = (~pad).unsqueeze(-1)
        if self.training:
            drop = torch.rand(ids.shape, device=ids.device) < 0.085
            dropped = ids.masked_fill(drop & ~pad, 1)
        else:
            dropped = ids
        w = self.word_drop(self.word(dropped))
        c = self.context_drop(F.embedding(ids, context))
        pids = pieces[surface].reshape(-1, _SUBWORDS)
        if self.training:
            p = self.piece(pids)
        else:
            p = F.embedding(pids, self.piece.weight).sum(dim=1)
        denom = pids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        p = self.piece_drop(p / denom)
        p = p.reshape(ids.shape[0], ids.shape[1], -1)
        case = self.case(casing)
        lengths = self.length(lengths)
        pos = self.position(self.positions[:ids.shape[1]])
        pos = pos.unsqueeze(0).expand(ids.shape[0], -1, -1)
        h = torch.cat((w, c * 0.32, p, case, pos, lengths), dim=-1)
        h = self.project(h) * valid
        if self.kind == 1:
            r, _ = self.rnn(h)
            h = h + self.rnn_drop(self.rnn_out(r))
        else:
            if self.kind == 2:
                h = h + self.positional[:, :h.shape[1]]
            for block in self.blocks:
                h = block(h, valid)
        h = self.norm(h)
        count = valid.sum(1).clamp_min(1)
        mean = (h * valid).sum(1) / count
        maximum = h.masked_fill(~valid, -1e4).amax(1)
        att = self.attention(h).masked_fill(~valid, -1e4)
        att = torch.softmax(att.float(), dim=1).to(h.dtype)
        pooled = torch.bmm(att.transpose(1, 2), h).flatten(1)
        return self.head(torch.cat((mean, maximum, pooled), dim=-1))


class _Calibrator:
    def fit(self, logits, labels, keys):
        z = torch.as_tensor(np.stack(logits, axis=1), dtype=torch.float64)
        z = z - z.mean(2, keepdim=True)
        scales = z.square().mean((0, 2)).sqrt().clamp_min(1e-4)
        z = z / scales[None, :, None]
        labels = torch.as_tensor(labels, dtype=torch.long)
        count = z.shape[1]
        raw = torch.full((count,), -0.5, dtype=torch.float64)
        for i, key in enumerate(keys):
            if key[0] == -2:
                raw[i] = -2.5
            elif key[0] == -1:
                raw[i] = 0.1
        raw.requires_grad_()
        delta = torch.zeros(count, 4, dtype=torch.float64, requires_grad=True)
        bias = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        interaction = torch.zeros(4, 4, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [raw, delta, bias, interaction], lr=0.85, max_iter=100,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            weights = F.softplus(raw)
            correction = delta - delta.mean(1, keepdim=True)
            pred = (z * (weights[:, None] + correction)[None]).sum(1)
            pred = pred + pred @ interaction + bias
            loss = F.cross_entropy(pred, labels)
            loss = loss + 0.00038 * weights.square().sum()
            loss = loss + 0.009 * correction.square().sum()
            loss = loss + 0.003 * bias.square().sum()
            loss = loss + 0.016 * interaction.square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            correction = delta - delta.mean(1, keepdim=True)
            weights = (F.softplus(raw)[:, None] + correction) / scales[:, None]
            self.weights = {
                key: value.copy()
                for key, value in zip(keys, weights.numpy())
            }
            self.bias = bias.numpy().copy()
            self.interaction = interaction.numpy().copy()
        return self

    def combine(self, scores):
        result = np.zeros_like(next(iter(scores.values())), dtype=np.float64)
        for key, values in scores.items():
            if key in self.weights:
                values = np.asarray(values, dtype=np.float64)
                values = values - values.mean(axis=1, keepdims=True)
                result += values * self.weights[key]
        return result + np.einsum(
            "ij,jk->ik", result, self.interaction, optimize=False
        ) + self.bias


class Classifier:
    def __init__(self):
        self.models = []

    def _make_dictionary(self, tokens):
        counts = Counter()
        for words in tokens:
            counts.update(w.lower() for w in words)
        self.vocab = {
            w: i + 2
            for i, (w, count) in enumerate(
                item for item in counts.most_common(125000)
                if item[1] >= 2
            )
        }
        pc = Counter()
        for w in counts:
            pc.update(_pieces(w))
        self.piece_vocab = {
            p: i + 1
            for i, (p, count) in enumerate(
                item for item in pc.most_common(95000)
                if item[1] >= 2
            )
        }

    def _encode(self, tokens):
        surfaces = {}
        x = np.zeros((len(tokens), _LENGTH, 4), dtype=np.int64)
        for i, words in enumerate(tokens):
            for j, word in enumerate(words[:_LENGTH]):
                w = word.lower()
                s = surfaces.setdefault(w, len(surfaces) + 1)
                x[i, j, 0] = self.vocab.get(w, 1)
                x[i, j, 1] = s
                x[i, j, 2] = _case(word)
                x[i, j, 3] = min(16, len(word))
        pieces = np.zeros(
            (len(surfaces) + 1, _SUBWORDS), dtype=np.int64
        )
        for word, i in surfaces.items():
            for j, p in enumerate(_pieces(word)):
                pieces[i, j] = self.piece_vocab.get(p, 0)
        return (
            torch.as_tensor(x, device=self.device),
            torch.as_tensor(pieces, device=self.device),
        )

    def _new_model(self, kind):
        return _NewsNetwork(
            len(self.vocab) + 2,
            len(self.piece_vocab) + 1,
            kind,
        ).to(self.device)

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
                       deadline, epochs=8):
        net = self._new_model(kind)
        embedding_params = [
            net.word.weight,
            net.piece.weight,
            net.case.weight,
            net.position.weight,
            net.length.weight,
        ]
        embedding_ids = {id(p) for p in embedding_params}
        other = [p for p in net.parameters() if id(p) not in embedding_ids]
        opt = torch.optim.AdamW(
            [
                {"params": embedding_params, "lr": 0.0048,
                 "weight_decay": 0.006},
                {"params": other, "lr": 0.00165,
                 "weight_decay": 0.025},
            ],
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device.type == "cuda",
        )
        batch = 256 if self.device.type == "cuda" else 96
        steps_per_epoch = math.ceil(len(indices) / batch)
        total = max(1, steps_per_epoch * epochs)
        warm = max(1, int(0.45 * steps_per_epoch))
        snapshots = {}
        stopped = False
        for epoch in range(epochs):
            net.train()
            order = indices[torch.randperm(len(indices), device=self.device)]
            for j, idx in enumerate(order.split(batch)):
                t = epoch * steps_per_epoch + j
                if t < warm:
                    factor = 0.12 + 0.88 * (t + 1) / warm
                else:
                    progress = (t - warm) / max(1, total - warm)
                    factor = 0.085 + 0.915 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                opt.param_groups[0]["lr"] = factor * 0.0048
                opt.param_groups[1]["lr"] = factor * (
                    0.00132 if kind in (2, 3) else 0.00165
                )
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda" and kind != 1,
                ):
                    output = net(x[idx], pieces, self.context)
                    loss = F.cross_entropy(
                        output.float(), y[idx], label_smoothing=0.022
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                if j % 64 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break
            if stopped:
                break
            if epoch + 1 in (3, epochs):
                stage = 0 if epoch + 1 == 3 else 1
                net.eval()
                if validation is not None:
                    result = self._network_logits(
                        net, x[validation], pieces
                    )
                elif epoch + 1 == epochs:
                    result = net
                else:
                    result = self._new_model(kind)
                    result.load_state_dict(net.state_dict())
                    result.eval()
                snapshots[stage] = result
            if time.monotonic() >= deadline:
                break
        return snapshots

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4050.0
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
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            free_memory, _ = torch.cuda.mem_get_info(self.device)
            limit = min(
                38 * 1024 ** 3,
                max(1024 ** 3, free_memory - 4 * 1024 ** 3),
            )
            torch.cuda.set_per_process_memory_fraction(
                min(0.95, limit / total_memory)
            )
        self.models = []
        self.linear = {}
        self.calibrator = None
        self.context = None
        self.retrieval = None
        tokens = [_tokenize(t) for t in X_train]
        texts = [" ".join(w.lower() for w in words) for words in tokens]
        self._make_dictionary(tokens)
        x, pieces = self._encode(tokens)
        del tokens
        y_np = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
        n = len(y)
        rng = np.random.default_rng(int(seed))
        val_parts = []
        train_parts = []
        for c in range(4):
            ids = rng.permutation(np.flatnonzero(y_np == c))
            nv = min(2750, max(1, len(ids) // 9))
            val_parts.append(ids[:nv])
            train_parts.append(ids[nv:])
        val_np = rng.permutation(np.concatenate(val_parts))
        train_np = rng.permutation(np.concatenate(train_parts))
        val = torch.as_tensor(val_np, device=self.device)
        train = torch.as_tensor(train_np, device=self.device)
        full = torch.arange(n, device=self.device)
        self.features = _Features()
        words = self.features.words(texts, fit=True)
        validation = {}

        sx = self.features.lexical(words, texts, fit=True)
        self.linear[0] = _fit_sparse(
            sx, y, self.device, min(deadline, time.monotonic() + 320.0),
            2.0,
        )
        if len(train_np) and time.monotonic() < deadline - 180:
            vweight = _fit_sparse(
                sx[train_np], y[train], self.device,
                min(deadline - 120, time.monotonic() + 260.0), 2.0,
            )
            validation[(-1, 0)] = np.asarray(sx[val_np] @ vweight) - 0.55
            del vweight
        del sx, texts

        if time.monotonic() < deadline - 480:
            sx = self.features.formatted(words, X_train, fit=True)
            self.linear[1] = _fit_sparse(
                sx, y, self.device,
                min(deadline - 120, time.monotonic() + 230.0), 2.7,
            )
            if len(train_np) and time.monotonic() < deadline - 240:
                vweight = _fit_sparse(
                    sx[train_np], y[train], self.device,
                    min(deadline - 120, time.monotonic() + 200.0), 2.7,
                )
                validation[(-1, 1)] = np.asarray(sx[val_np] @ vweight) - 0.55
                del vweight
            del sx

        if len(train_np) and time.monotonic() < deadline - 240:
            retrieval_matrix = self.features.retrieval(words)
            retrieval = _Retrieval(retrieval_matrix[train_np], y_np[train_np])
            outputs = retrieval.transform(retrieval_matrix[val_np])
            for j, output in enumerate(outputs):
                validation[(-2, j)] = output
            del retrieval, outputs
            self.retrieval = _Retrieval(retrieval_matrix, y_np)
            del retrieval_matrix
        del words
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        if time.monotonic() < deadline - 300:
            word_ids = x[:, :, 0].contiguous()
            skip = _learn_context(
                word_ids, len(self.vocab) + 2, self.device,
                min(deadline - 200, time.monotonic() + 560.0),
            )
            cbow = _learn_cbow(
                word_ids, len(self.vocab) + 2, self.device,
                min(deadline - 180, time.monotonic() + 410.0),
            )
            self.context = torch.cat((skip, cbow), dim=1).contiguous()
            del word_ids, skip, cbow

        kinds = (0, 1, 2, 3)
        measured = {}
        if self.context is not None and (-1, 0) in validation:
            now = time.monotonic()
            calibration_deadline = min(
                deadline - 180,
                now + (deadline - now) * 0.34,
            )
            for kind in kinds:
                if time.monotonic() >= calibration_deadline - 15:
                    break
                before = time.monotonic()
                outputs = self._train_network(
                    kind, x, pieces, y, train, val,
                    calibration_deadline,
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                measured[kind] = time.monotonic() - before
                for stage, output in outputs.items():
                    validation[(kind, stage)] = output
                if len(outputs) < 2:
                    break

        collected = {}
        rounds = 3 if self.device.type == "cuda" else 1
        if self.context is not None:
            for repeat in range(rounds):
                for kind in kinds:
                    if (kind, 0) not in validation:
                        continue
                    now = time.monotonic()
                    estimate = measured.get(kind, 60.0) * 1.16
                    if now + max(15.0, estimate) >= deadline:
                        continue
                    before = time.monotonic()
                    outputs = self._train_network(
                        kind, x, pieces, y, full, None, deadline
                    )
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    measured[kind] = time.monotonic() - before
                    for stage, model in outputs.items():
                        if (kind, stage) in validation:
                            model.eval()
                            model.requires_grad_(False)
                            collected.setdefault((kind, stage), []).append(model)
                    if time.monotonic() >= deadline:
                        break
                if time.monotonic() >= deadline:
                    break

        available = []
        for key in validation:
            if key[0] == -1 and key[1] in self.linear:
                available.append(key)
            elif key[0] == -2 and self.retrieval is not None:
                available.append(key)
            elif key in collected:
                available.append(key)
        if available and (-1, 0) in available:
            self.calibrator = _Calibrator().fit(
                [validation[key] for key in available],
                y_np[val_np],
                available,
            )
        for key, models in collected.items():
            self.models.append((key, models))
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
            raw = X[start:start + 1024]
            tokens = [_tokenize(t) for t in raw]
            texts = [" ".join(w.lower() for w in words) for words in tokens]
            words = self.features.words(texts)
            scores = {}
            sx = self.features.lexical(words, texts)
            scores[(-1, 0)] = np.asarray(sx @ self.linear[0]) - 0.55
            del sx
            if self.calibrator is None:
                answers.append(
                    scores[(-1, 0)].argmax(axis=1).astype(np.int64)
                )
                continue
            if (-1, 1) in self.calibrator.weights:
                sx = self.features.formatted(words, raw)
                scores[(-1, 1)] = np.asarray(sx @ self.linear[1]) - 0.55
                del sx
            if self.retrieval is not None:
                outputs = self.retrieval.transform(
                    self.features.retrieval(words)
                )
                for j, output in enumerate(outputs):
                    scores[(-2, j)] = output
            if self.models:
                x, pieces = self._encode(tokens)
                for key, models in self.models:
                    total = np.zeros((len(tokens), 4), dtype=np.float64)
                    for model in models:
                        total += self._network_logits(model, x, pieces)
                    scores[key] = total / len(models)
            result = self.calibrator.combine(scores)
            answers.append(result.argmax(axis=1).astype(np.int64))
        return np.concatenate(answers)
