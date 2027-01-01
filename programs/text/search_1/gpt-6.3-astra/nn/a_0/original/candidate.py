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
from sklearn.preprocessing import normalize


_LENGTH = 80
_SUBWORDS = 14
_INFER_BATCH = 32
_CONTEXT_DIM = 128
_MLM_DIM = 256

_PUNCT = "!\"#&'()*+,-./:;<=>?@[\\]^_`{|}~$%£€’‘“”–—…"
_PUNCT_SET = frozenset(_PUNCT)
_SPLIT = str.maketrans({
    **{c: " " + c + " " for c in _PUNCT},
    "\xa0": " ",
    "\t": " ",
    "\n": " ",
    "\r": " ",
})
_DIGITS = str.maketrans({c: "0" for c in "0123456789"})
_SYMBOLS = {
    "$": "dollar",
    "%": "percent",
    "£": "pound",
    "€": "euro",
}
_BOUNDARIES = {
    ".": 1,
    ",": 2,
    ":": 3,
    ";": 3,
    "-": 4,
    "–": 4,
    "—": 4,
    "(": 5,
    "[": 5,
    ")": 6,
    "]": 6,
    "'": 7,
    "’": 7,
    "‘": 7,
    '"': 8,
    "“": 8,
    "”": 8,
    "\\": 9,
    "/": 10,
    "?": 11,
    "!": 11,
    "&": 12,
    "#": 13,
    "$": 14,
    "%": 15,
}


def _clean(text):
    s = str(text)
    for a, b in (
        ("&amp;", " and "),
        ("&quot;", '"'),
        ("&#39;", "'"),
        ("#39;", "'"),
        ("&apos;", "'"),
        ("&lt;", " < "),
        ("&gt;", " > "),
        ("&nbsp;", " "),
        ("U.S.A.", "USA"),
        ("U.S.", "US"),
        ("U.K.", "UK"),
        ("U.N.", "UN"),
        ("u.s.a.", "usa"),
        ("u.s.", "us"),
        ("u.k.", "uk"),
        ("u.n.", "un"),
    ):
        s = s.replace(a, b)
    return s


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


def _parse(text):
    raw = _clean(text).translate(_SPLIT).split()
    words = []
    style = []
    before = 16
    for t in raw:
        if t in _PUNCT_SET:
            mark = _BOUNDARIES.get(t, 17)
            if words:
                w, case, left, right = words[-1]
                if right == 0:
                    words[-1] = (w, case, left, mark)
            before = mark
            style.append(t)
            if t not in _SYMBOLS:
                continue
            t = _SYMBOLS[t]
        t = t.translate(_DIGITS)
        case = _case(t)
        words.append((t.lower(), case, before, 0))
        before = 0
        style.append(t)
    if not words:
        words.append(("unknown", 1, 16, 0))
    return words, " ".join(style)


def _pieces(word):
    w = "^" + word + "$"
    n = len(word)
    if n <= 2:
        return (w,)
    parts = [w[:4], w[-4:], w[:5], w[-5:], w[:6], w[-6:]]
    if n <= 8:
        parts.extend(w[i:i + 3] for i in range(n))
    else:
        for i in range(8):
            j = i * (n - 1) // 7
            parts.append(w[j:j + 3])
    return tuple(dict.fromkeys(parts))


def _style_analyzer(text):
    seq = text.split()
    shapes = []
    previous = None
    word_position = 0
    for t in seq:
        if t in _PUNCT_SET:
            shape = t
            token = t
        else:
            c = _case(t)
            shape = str(c)
            token = t
            yield "w=" + t
            if word_position < 10:
                yield "h=" + t.lower()
            if word_position < 3:
                yield "b" + str(word_position) + "=" + t.lower()
            if c == 3:
                yield "u=" + t
            word_position += 1
        if previous is not None:
            yield "p=" + previous + "\x01" + token
        previous = token
        shapes.append(shape)
    for n in (3, 5):
        for i in range(len(shapes) - n + 1):
            yield "s" + str(n) + "=" + "".join(shapes[i:i + n])
    for i in range(min(14, len(shapes))):
        yield "a" + str(i) + "=" + shapes[i]
    if shapes:
        yield "start=" + "".join(shapes[:8])
        yield "end=" + "".join(shapes[-5:])


class _SparseFeatures:
    def __init__(self):
        self.word = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.97,
            max_features=680000,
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
            analyzer=_style_analyzer,
            min_df=3,
            max_df=0.98,
            max_features=400000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
        )

    def _characters(self, texts, fit):
        vocab = {}
        indices = []
        data = []
        ptr = [0]
        for text in texts:
            for word, count in Counter(text.split()).items():
                j = vocab.setdefault(word, len(vocab))
                indices.append(j)
                data.append(count)
            ptr.append(len(indices))
        bow = sp.csr_matrix(
            (
                np.asarray(data, dtype=np.float32),
                np.asarray(indices, dtype=np.int32),
                np.asarray(ptr, dtype=np.int32),
            ),
            shape=(len(texts), len(vocab)),
        )
        del indices, data, ptr
        words = list(vocab)
        if fit:
            table = self.char.fit_transform(words)
        else:
            table = self.char.transform(words)
        result = (bow @ table).tocsr()
        result.sort_indices()
        if fit:
            return self.char_tfidf.fit_transform(result)
        return self.char_tfidf.transform(result)

    def transform(self, texts, styles, fit=False):
        if fit:
            word = self.word.fit_transform(texts)
            self.keep = np.asarray(self.word.idf_ > 3.65)
        else:
            word = self.word.transform(texts)
        word.sort_indices()

        near = word.copy()
        near.data *= self.keep[near.indices]
        near.eliminate_zeros()
        near = normalize(near, norm="l2", copy=False)
        near.sort_indices()

        char = self._characters(texts, fit)
        if fit:
            style = self.style.fit_transform(styles)
        else:
            style = self.style.transform(styles)

        word.data *= np.float32(0.82)
        char.data *= np.float32(0.572364)
        base = sp.hstack((word, char), format="csr", dtype=np.float32)
        base.sort_indices()
        del word, char
        style.sort_indices()
        return base, style, near


def _combined_sparse(base, style):
    x = sp.hstack((base, style), format="csr", dtype=np.float32)
    cutoff = base.shape[1]
    mask = x.indices >= cutoff
    x.data *= np.float32(0.8)
    x.data[mask] *= np.float32(0.75)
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
        self.weight = nn.Parameter(torch.zeros(width, 4))
        self.bias = nn.Parameter(torch.full((4,), -0.55))

    def forward(self, x):
        return torch.sparse.mm(x, self.weight) + self.bias


def _fit_linear(x, y, device, deadline, strength=2.2):
    a = _cuda_sparse(x, device)
    at = _cuda_sparse(x.transpose().tocsr(), device)
    target = F.one_hot(y, 4).float().mul_(2).sub_(1)
    net = _LinearNetwork(x.shape[1]).to(device)
    optimizer = torch.optim.LBFGS(
        net.parameters(),
        lr=1.0,
        max_iter=12,
        history_size=12,
        tolerance_grad=1e-6,
        tolerance_change=1e-8,
        line_search_fn="strong_wolfe",
    )

    @torch.no_grad()
    def closure():
        scores = net(a)
        violation = (1.0 - target * scores).clamp_min_(0)
        loss = 0.5 * net.weight.square().sum()
        loss = loss + strength * violation.square().sum()
        residual = violation * target
        grad = torch.sparse.mm(at, residual)
        grad.mul_(-2.0 * strength).add_(net.weight)
        net.weight.grad = grad
        net.bias.grad = residual.sum(0).mul_(-2.0 * strength)
        return loss

    for _ in range(10):
        optimizer.step(closure)
        if time.monotonic() >= deadline:
            break
    return (
        net.weight.detach().cpu().numpy().copy(),
        net.bias.detach().cpu().numpy().copy(),
    )


def _linear_predict(x, model):
    return np.asarray(x @ model[0], dtype=np.float32) + model[1]


class _Neighbors:
    def __init__(self, x, y):
        self.tables = []
        for c in range(4):
            table = x[y == c].transpose().tocsr()
            table.sort_indices()
            self.tables.append(table)

    def transform(self, x):
        n = x.shape[0]
        maximum = np.zeros((n, 4), dtype=np.float32)
        local = np.zeros_like(maximum)
        broad = np.zeros_like(maximum)
        for c, table in enumerate(self.tables):
            if table.shape[1] == 0:
                continue
            for start in range(0, n, 128):
                end = min(start + 128, n)
                sim = (x[start:end] @ table).toarray()
                k = min(16, sim.shape[1])
                if k < sim.shape[1]:
                    sim.partition(sim.shape[1] - k, axis=1)
                top = sim[:, -k:].copy()
                top.sort(axis=1)
                maximum[start:end, c] = top[:, -1]
                top2 = top * top
                local[start:end, c] = (
                    np.sum(top2 * top2 * top2, axis=1) + 1e-12
                ) ** (1.0 / 6.0)
                broad[start:end, c] = np.sqrt(
                    np.sum(top2, axis=1) + 1e-10
                )
        return [
            np.log(maximum + 0.055),
            np.log(local + 0.055),
            np.log(broad + 0.12),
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
    dim = _CONTEXT_DIM
    net = _ContextNetwork(size, dim).to(device)
    optimizer = torch.optim.Adagrad(
        net.parameters(), lr=0.105, initial_accumulator_value=0.1
    )
    freq = torch.bincount(ids.flatten(), minlength=size).float()
    freq[:3] = 0
    distribution = freq.pow(0.75)
    if float(distribution.sum()) == 0:
        return torch.zeros(size, dim, device=device)
    negative_pool = torch.multinomial(
        distribution, 1048576, replacement=True
    )
    probability = freq / freq.sum()
    keep = (0.00018 / probability.clamp_min(1e-12)).sqrt()
    keep = (keep + keep.square()).clamp_max_(1.0)
    keep[:3] = 0
    offsets = torch.tensor(
        [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5],
        device=device,
        dtype=torch.long,
    )
    rows = torch.arange(len(ids), device=device).unsqueeze(1).expand_as(ids)
    batch = 4096 if device.type == "cuda" else 1024
    epochs = 16 if device.type == "cuda" else 2
    for epoch in range(epochs):
        select = torch.rand(ids.shape, device=device) < keep[ids]
        words = ids[select]
        doc = rows[select]
        count = len(words)
        if count < 2:
            break
        order = torch.randperm(count, device=device)
        optimizer.param_groups[0]["lr"] = 0.105 * (
            1.0 - 0.70 * epoch / epochs
        )
        for step, ix in enumerate(order.split(batch)):
            neighbors = ix[:, None] + offsets[None, :]
            valid = (neighbors >= 0) & (neighbors < count)
            neighbors.clamp_(0, count - 1)
            valid &= doc[neighbors].eq(doc[ix, None])
            if epoch % 3 == 0:
                valid &= offsets.abs()[None, :] <= 3
            positive = words[neighbors].masked_fill(~valid, 0)
            negative = negative_pool[torch.randint(
                len(negative_pool), (len(ix), 14), device=device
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
        if size > 3:
            h = h - h[3:].mean(0, keepdim=True)
        h = F.normalize(h, dim=1) * math.sqrt(dim)
        h[:3].zero_()
        return h.contiguous()


class _SurfaceEmbedding(nn.Module):
    def __init__(self, nwords, npieces, word_dim=128, piece_dim=64):
        super().__init__()
        self.word = nn.Embedding(nwords, word_dim, padding_idx=0)
        self.piece = nn.EmbeddingBag(
            npieces, piece_dim, mode="sum", padding_idx=0
        )
        self.case = nn.Embedding(6, 8, padding_idx=0)
        self.left = nn.Embedding(18, 8, padding_idx=0)
        self.right = nn.Embedding(18, 8, padding_idx=0)
        self.position = nn.Embedding(_LENGTH, 8)
        self.register_buffer("positions", torch.arange(_LENGTH))
        nn.init.normal_(self.word.weight, std=0.28)
        nn.init.normal_(self.piece.weight, std=0.23)
        nn.init.normal_(self.case.weight, std=0.18)
        nn.init.normal_(self.left.weight, std=0.18)
        nn.init.normal_(self.right.weight, std=0.18)
        nn.init.normal_(self.position.weight, std=0.12)
        with torch.no_grad():
            for emb in (
                self.word, self.piece, self.case, self.left, self.right
            ):
                emb.weight[0].zero_()

    def forward(self, x, pieces, context, word_dropout=0.0):
        ids, surface, casing, left, right = x.unbind(-1)
        if self.training and word_dropout:
            drop = torch.rand(ids.shape, device=ids.device) < word_dropout
            dropped = ids.masked_fill(drop & ids.gt(2), 1)
        else:
            dropped = ids
        w = self.word(dropped)
        c = F.embedding(ids, context)
        pids = pieces[surface].reshape(-1, _SUBWORDS)
        p = self.piece(pids)
        denom = pids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        p = (p / denom).reshape(ids.shape[0], ids.shape[1], -1)
        pos = self.position(self.positions[:ids.shape[1]])
        pos = pos.unsqueeze(0).expand(ids.shape[0], -1, -1)
        style = torch.cat((
            self.case(casing), self.left(left), self.right(right), pos
        ), dim=-1)
        return w, c, p, style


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
    def __init__(self, dim, heads, expansion, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expansion, dim),
        )
        self.drop = nn.Dropout(dropout)
        self.attention_dropout = dropout * 0.65

    def forward(self, x, mask):
        b, length, dim = x.shape
        qkv = self.qkv(self.norm1(x))
        qkv = qkv.view(b, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        h = h.transpose(1, 2).reshape(b, length, dim)
        x = x + self.drop(self.out(h))
        return x + self.drop(self.ff(self.norm2(x)))


class _PoolingHead(nn.Module):
    def __init__(self, width, dropout=0.30):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Sequential(
            nn.Linear(width, 80),
            nn.Tanh(),
            nn.Linear(80, 2, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Dropout(dropout),
            nn.Linear(width * 4, 224),
            nn.GELU(),
            nn.Dropout(0.23),
            nn.Linear(224, 4),
        )

    def forward(self, x, mask):
        h = self.norm(x)
        valid = mask.unsqueeze(-1)
        count = valid.sum(1).clamp_min(1)
        mean = (h * valid).sum(1) / count
        maximum = h.masked_fill(~valid, -1e4).amax(1)
        att = self.attention(h).masked_fill(~valid, -1e4)
        att = torch.softmax(att.float(), dim=1).to(h.dtype)
        pooled = torch.bmm(att.transpose(1, 2), h).flatten(1)
        return self.head(torch.cat((mean, maximum, pooled), dim=-1))


class _NewsNetwork(nn.Module):
    def __init__(self, nwords, npieces, kind):
        super().__init__()
        self.kind = kind
        self.surface = _SurfaceEmbedding(nwords, npieces)
        self.word_drop = nn.Dropout(0.23)
        self.context_drop = nn.Dropout(0.17)
        self.piece_drop = nn.Dropout(0.20)
        width = 192
        self.project = nn.Sequential(
            nn.Linear(352, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.15),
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
                batch_first=True, bidirectional=True
            )
            self.rnn_out = nn.Linear(width, width)
            self.rnn_drop = nn.Dropout(0.18)
        elif kind == 2:
            self.blocks = nn.ModuleList([
                _AttentionBlock(width, 4, 448, 0.16)
                for _ in range(2)
            ])
            self.positional = nn.Parameter(
                torch.randn(1, _LENGTH, width) * 0.045
            )
        else:
            self.blocks = nn.ModuleList([
                _ConvBlock(width, 5, 1),
                _ConvBlock(width, 3, 2),
            ])
            self.global_block = _AttentionBlock(width, 4, 448, 0.15)
        self.pool = _PoolingHead(width)

    def forward(self, x, pieces, context):
        mask = x[:, :, 0].ne(0)
        valid = mask.unsqueeze(-1)
        w, c, p, style = self.surface(x, pieces, context, 0.085)
        h = torch.cat((
            self.word_drop(w),
            self.context_drop(c) * 0.35,
            self.piece_drop(p),
            style,
        ), dim=-1)
        h = self.project(h) * valid
        if self.kind == 0:
            for block in self.blocks:
                h = block(h, valid)
        elif self.kind == 1:
            r, _ = self.rnn(h)
            h = h + self.rnn_drop(self.rnn_out(r))
        elif self.kind == 2:
            h = h + self.positional[:, :h.shape[1]]
            for block in self.blocks:
                h = block(h, mask)
        else:
            for block in self.blocks:
                h = block(h, valid)
            h = self.global_block(h, mask)
        return self.pool(h, mask)


class _LanguageEncoder(nn.Module):
    def __init__(self, nwords, npieces):
        super().__init__()
        self.surface = _SurfaceEmbedding(nwords, npieces)
        self.project = nn.Linear(352, _MLM_DIM)
        self.position = nn.Parameter(
            torch.randn(1, _LENGTH, _MLM_DIM) * 0.045
        )
        self.input_norm = nn.LayerNorm(_MLM_DIM)
        self.input_drop = nn.Dropout(0.12)
        self.blocks = nn.ModuleList([
            _AttentionBlock(_MLM_DIM, 4, 768, 0.12)
            for _ in range(4)
        ])
        self.norm = nn.LayerNorm(_MLM_DIM)

    def forward(self, x, pieces, context, return_layers=False):
        mask = x[:, :, 0].ne(0)
        w, c, p, style = self.surface(x, pieces, context)
        h = torch.cat((w, c * 0.29, p, style), dim=-1)
        h = self.project(h) + self.position[:, :h.shape[1]]
        h = self.input_drop(self.input_norm(h))
        layers = []
        for block in self.blocks:
            h = block(h, mask)
            if return_layers:
                layers.append(h)
        if return_layers:
            return layers
        return self.norm(h)


class _MaskedLanguageModel(nn.Module):
    def __init__(self, nwords, npieces, vocab_size):
        super().__init__()
        self.encoder = _LanguageEncoder(nwords, npieces)
        self.vocab_size = vocab_size
        self.decoder = nn.Sequential(
            nn.Linear(_MLM_DIM, 128),
            nn.GELU(),
            nn.LayerNorm(128),
        )
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, x, pieces, context):
        ids = x[:, :, 0]
        b, length = ids.shape
        eligible = ids.gt(2) & ids.lt(self.vocab_size)
        random = torch.rand((b, length), device=x.device)
        random.masked_fill_(~eligible, -1.0)
        k = max(1, (b * length) // 11)
        positions = random.flatten().topk(k, sorted=False).indices
        target = ids.flatten()[positions]
        good = eligible.flatten()[positions]
        target = target.masked_fill(~good, -100)

        corrupted = x.clone().reshape(-1, x.shape[-1])
        selected = corrupted[positions].clone()
        draw = torch.rand(k, device=x.device)
        replace = (draw < 0.80) & good
        randomize = (draw >= 0.80) & (draw < 0.90) & good
        replacement = selected[torch.randperm(k, device=x.device)]
        selected = torch.where(randomize[:, None], replacement, selected)
        masked = torch.zeros_like(selected)
        masked[:, 0] = 2
        selected = torch.where(replace[:, None], masked, selected)
        corrupted[positions] = selected
        corrupted = corrupted.view_as(x)

        states = self.encoder(corrupted, pieces, context)
        states = states.reshape(-1, _MLM_DIM)[positions]
        h = self.decoder(states)
        weight = self.encoder.surface.word.weight[:self.vocab_size]
        logits = F.linear(h, weight, self.bias)
        loss = F.cross_entropy(
            logits.float(), target, ignore_index=-100, reduction="sum"
        )
        return loss / good.sum().clamp_min(1)


class _FineTunedNetwork(nn.Module):
    def __init__(self, nwords, npieces):
        super().__init__()
        self.encoder = _LanguageEncoder(nwords, npieces)
        self.mix = nn.Parameter(torch.tensor([-0.8, -0.3, 0.1, 0.4]))
        self.drop = nn.Dropout(0.12)
        self.pool = _PoolingHead(_MLM_DIM, 0.25)

    def forward(self, x, pieces, context):
        mask = x[:, :, 0].ne(0)
        layers = self.encoder(x, pieces, context, return_layers=True)
        weights = self.mix.softmax(0)
        h = layers[0] * weights[0]
        for i in range(1, len(layers)):
            h = h + layers[i] * weights[i]
        return self.pool(self.drop(self.encoder.norm(h)), mask)


def _schedule(step, total, warm, floor=0.08):
    if step < warm:
        return 0.12 + 0.88 * (step + 1) / max(1, warm)
    progress = (step - warm) / max(1, total - warm)
    return floor + (1.0 - floor) * (
        0.5 + 0.5 * math.cos(math.pi * min(1.0, progress))
    )


def _learn_language(x, pieces, context, nwords, npieces, device, deadline):
    if device.type != "cuda" or nwords < 100:
        return None
    vocab_size = min(nwords, 32768)
    net = _MaskedLanguageModel(nwords, npieces, vocab_size).to(device)
    with torch.no_grad():
        net.encoder.surface.word.weight.mul_(0.27)
        net.encoder.surface.word.weight[3:].add_(context[3:] * 0.045)
        counts = torch.bincount(
            x[:, :, 0].flatten(), minlength=nwords
        )[:vocab_size].float()
        counts[:3] = 0
        net.bias.copy_((counts + 1).log() * 0.45)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.0016,
        weight_decay=0.015,
        betas=(0.9, 0.98),
        eps=1e-8,
        fused=True,
    )
    batch = 256
    epochs = 24
    steps = math.ceil(len(x) / batch)
    total = steps * epochs
    warm = max(1, int(steps * 0.85))
    completed = 0
    stopped = False
    for epoch in range(epochs):
        order = torch.randperm(len(x), device=device)
        for j, idx in enumerate(order.split(batch)):
            t = epoch * steps + j
            factor = _schedule(t, total, warm, 0.12)
            opt.param_groups[0]["lr"] = 0.0016 * factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(x[idx], pieces, context)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            completed += 1
            if j % 40 == 0 and time.monotonic() >= deadline:
                stopped = True
                break
        if stopped:
            break
    if completed < steps:
        return None
    return {
        k: v.detach().clone()
        for k, v in net.encoder.state_dict().items()
    }


def _center_predictions(a):
    a = np.asarray(a, dtype=np.float64)
    return a - a.mean(axis=1, keepdims=True)


class _Calibrator:
    def fit(self, predictions, labels, keys):
        z = torch.as_tensor(
            np.stack([_center_predictions(a) for a in predictions], axis=1),
            dtype=torch.float64,
        )
        scales = z.square().mean((0, 2)).sqrt().clamp_min(1e-5)
        z = z / scales[None, :, None]
        labels = torch.as_tensor(labels, dtype=torch.long)
        m = z.shape[1]
        initial = torch.full((m,), -1.25, dtype=torch.float64)
        for i, key in enumerate(keys):
            if key[0] == -1:
                initial[i] = -0.35
            elif key[0] == -2:
                initial[i] = -2.5
        raw = initial.clone().requires_grad_(True)
        correction = torch.zeros(
            (m, 4), dtype=torch.float64, requires_grad=True
        )
        bias = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [raw, correction, bias],
            lr=0.8,
            max_iter=100,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            base = F.softplus(raw)
            delta = correction - correction.mean(1, keepdim=True)
            weights = base[:, None] + delta
            pred = (z * weights[None, :, :]).sum(1) + bias
            loss = F.cross_entropy(pred, labels)
            loss = loss + 0.00040 * base.square().sum()
            loss = loss + 0.013 * delta.square().sum()
            loss = loss + 0.003 * bias.square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            delta = correction - correction.mean(1, keepdim=True)
            weights = F.softplus(raw)[:, None] + delta
            weights = weights / scales[:, None]
            self.weights = {
                key: weights[i].numpy().copy()
                for i, key in enumerate(keys)
            }
            self.bias = bias.numpy().copy()
        return self


class Classifier:
    def __init__(self):
        self.models = []

    def _make_dictionary(self, tokens):
        counts = Counter()
        for words in tokens:
            counts.update(w[0] for w in words)
        self.vocab = {
            w: i + 3
            for i, (w, count) in enumerate(
                (item for item in counts.most_common(125000)
                 if item[1] >= 2)
            )
        }
        pc = Counter()
        for w in counts:
            pc.update(_pieces(w))
        self.piece_vocab = {
            p: i + 1
            for i, (p, count) in enumerate(
                (item for item in pc.most_common(100000)
                 if item[1] >= 2)
            )
        }

    def _encode(self, tokens):
        surfaces = {}
        x = np.zeros((len(tokens), _LENGTH, 5), dtype=np.int64)
        for i, words in enumerate(tokens):
            for j, (w, case, left, right) in enumerate(words[:_LENGTH]):
                s = surfaces.setdefault(w, len(surfaces) + 1)
                x[i, j] = (self.vocab.get(w, 1), s, case, left, right)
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

    def _new_model(self, kind, initialize=True):
        nwords = len(self.vocab) + 3
        npieces = len(self.piece_vocab) + 1
        if kind == 4:
            net = _FineTunedNetwork(nwords, npieces).to(self.device)
            if initialize:
                net.encoder.load_state_dict(self.language_state)
            return net
        return _NewsNetwork(nwords, npieces, kind).to(self.device)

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

    def _train_network(
        self, kind, x, pieces, y, indices, validation, deadline, repeat=0
    ):
        net = self._new_model(kind)
        if kind == 4:
            encoder = list(net.encoder.parameters())
            enc_ids = {id(p) for p in encoder}
            other = [p for p in net.parameters() if id(p) not in enc_ids]
            rates = (0.00032 if repeat % 2 == 0 else 0.00045, 0.0015)
            groups = [
                {"params": encoder, "weight_decay": 0.015},
                {"params": other, "weight_decay": 0.025},
            ]
            epochs = 6
            early = 3
            smoothing = 0.022
        else:
            embedding = list(net.surface.parameters())
            emb_ids = {id(p) for p in embedding}
            other = [p for p in net.parameters() if id(p) not in emb_ids]
            rates = (
                0.0048,
                0.00135 if kind in (2, 3) else 0.0017,
            )
            groups = [
                {"params": embedding, "weight_decay": 0.006},
                {"params": other, "weight_decay": 0.025},
            ]
            epochs = 8
            early = 3
            smoothing = 0.025 if repeat % 2 == 0 else 0.015

        opt = torch.optim.AdamW(
            groups,
            lr=0.001,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device.type == "cuda",
        )
        batch = 256 if self.device.type == "cuda" else 96
        steps = math.ceil(len(indices) / batch)
        total = max(1, steps * epochs)
        warm = max(1, int((0.65 if kind == 4 else 0.45) * steps))
        snapshots = []
        stopped = False
        for epoch in range(epochs):
            net.train()
            order = indices[torch.randperm(len(indices), device=self.device)]
            for j, idx in enumerate(order.split(batch)):
                t = epoch * steps + j
                factor = _schedule(t, total, warm, 0.09)
                for group, rate in zip(opt.param_groups, rates):
                    group["lr"] = factor * rate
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
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                if j % 40 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break
            if not stopped and epoch + 1 in (early, epochs):
                net.eval()
                if validation is not None:
                    result = self._network_logits(
                        net, x[validation], pieces
                    )
                elif epoch + 1 == epochs:
                    result = net
                else:
                    result = self._new_model(kind, initialize=False)
                    result.load_state_dict(net.state_dict())
                    result.eval()
                snapshots.append(result)
            if stopped:
                break
        return snapshots

    def _stratified_split(self, y, rng):
        val = []
        train = []
        for c in range(4):
            idx = rng.permutation(np.flatnonzero(y == c))
            nv = min(max(1, len(idx) // 10), max(0, len(idx) - 1))
            val.append(idx[:nv])
            train.append(idx[nv:])
        return (
            rng.permutation(np.concatenate(train)),
            rng.permutation(np.concatenate(val)),
        )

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
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(0.90, (38.0 * 1024 ** 3) / total_memory)
            )

        self.models = []
        self.linear = {}
        self.neighbors = None
        self.language_state = None
        self.weights = {}
        self.bias = np.zeros(4, dtype=np.float64)
        tokens = []
        texts = []
        styles = []
        for text in X_train:
            words, style = _parse(text)
            tokens.append(words)
            texts.append(" ".join(w[0] for w in words))
            styles.append(style)
        self._make_dictionary(tokens)
        x, pieces = self._encode(tokens)
        del tokens

        y_np = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
        n = len(y_np)
        rng = np.random.default_rng(int(seed))
        train_np, val_np = self._stratified_split(y_np, rng)
        train = torch.as_tensor(train_np, device=self.device)
        val = torch.as_tensor(val_np, device=self.device)
        full = torch.arange(n, device=self.device)

        self.sparse = _SparseFeatures()
        base, style, near = self.sparse.transform(texts, styles, fit=True)
        del texts, styles

        validation = {}
        self.linear[0] = _fit_linear(
            base, y, self.device,
            min(deadline - 200, time.monotonic() + 220.0),
            strength=2.1,
        )
        if len(val_np) and time.monotonic() < deadline - 600:
            valid_linear = _fit_linear(
                base[train_np], y[train], self.device,
                min(deadline - 400, time.monotonic() + 200.0),
                strength=2.1,
            )
            validation[(-1, 0)] = _linear_predict(
                base[val_np], valid_linear
            )
            del valid_linear

        if time.monotonic() < deadline - 650:
            combined = _combined_sparse(base, style)
            self.linear[1] = _fit_linear(
                combined, y, self.device,
                min(deadline - 400, time.monotonic() + 240.0),
                strength=2.7,
            )
            if len(val_np) and time.monotonic() < deadline - 500:
                valid_linear = _fit_linear(
                    combined[train_np], y[train], self.device,
                    min(deadline - 350, time.monotonic() + 220.0),
                    strength=2.7,
                )
                validation[(-1, 1)] = _linear_predict(
                    combined[val_np], valid_linear
                )
                del valid_linear
            del combined
        del base, style

        if len(val_np) and time.monotonic() < deadline - 500:
            neighbor_valid = _Neighbors(near[train_np], y_np[train_np])
            near_logits = neighbor_valid.transform(near[val_np])
            for j, output in enumerate(near_logits):
                validation[(-2, j)] = output
            del neighbor_valid, near_logits
            self.neighbors = _Neighbors(near, y_np)
        del near

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        now = time.monotonic()
        self.context = _learn_context(
            x[:, :, 0].contiguous(),
            len(self.vocab) + 3,
            self.device,
            min(deadline - 250, now + min(570, (deadline - now) * 0.19)),
        )

        now = time.monotonic()
        if self.device.type == "cuda" and deadline - now > 950:
            self.language_state = _learn_language(
                x, pieces, self.context,
                len(self.vocab) + 3,
                len(self.piece_vocab) + 1,
                self.device,
                min(now + 950.0, now + (deadline - now) * 0.31),
            )
            torch.cuda.empty_cache()

        kinds = [0, 1, 2, 3]
        if self.language_state is not None:
            kinds = [4, 0, 1, 2, 3]
        measured = {}
        now = time.monotonic()
        calibration_deadline = now + max(0.0, deadline - now) * 0.33
        if len(val_np):
            for kind in kinds:
                before = time.monotonic()
                if before >= calibration_deadline - 12:
                    break
                outputs = self._train_network(
                    kind, x, pieces, y, train, val,
                    calibration_deadline,
                )
                elapsed = time.monotonic() - before
                if len(outputs) == 2:
                    measured[kind] = elapsed
                for stage, output in enumerate(outputs):
                    validation[(kind, stage)] = output
                if len(outputs) < 2:
                    break

        collected = {}
        rounds = 4 if self.device.type == "cuda" else 1
        for repeat in range(rounds):
            for kind in kinds:
                now = time.monotonic()
                estimate = measured.get(kind, 45.0) * 1.15
                if now + max(15.0, estimate) >= deadline:
                    continue
                before = time.monotonic()
                outputs = self._train_network(
                    kind, x, pieces, y, full, None, deadline, repeat
                )
                elapsed = time.monotonic() - before
                if len(outputs) == 2:
                    measured[kind] = elapsed
                for stage, model in enumerate(outputs):
                    model.eval()
                    model.requires_grad_(False)
                    collected.setdefault((kind, stage), []).append(model)
                if time.monotonic() >= deadline:
                    break
            if time.monotonic() >= deadline:
                break

        self.language_state = None
        usable = []
        for key in validation:
            if key[0] == -1 and key[1] in self.linear:
                usable.append(key)
            elif key[0] == -2 and self.neighbors is not None:
                usable.append(key)
            elif key in collected:
                usable.append(key)
        if usable and len(val_np):
            calibrator = _Calibrator().fit(
                [validation[key] for key in usable],
                y_np[val_np],
                usable,
            )
            self.weights = calibrator.weights
            self.bias = calibrator.bias
        else:
            self.weights = {
                (-1, j): np.full(4, 2.0 / len(self.linear))
                for j in self.linear
            }

        for j in self.linear:
            key = (-1, j)
            if key not in self.weights:
                if (-1, 0) in self.weights and j != 0:
                    self.weights[key] = self.weights[(-1, 0)] * 0.30
                    self.weights[(-1, 0)] *= 0.70
                else:
                    self.weights[key] = np.full(4, 1.0)

        learned = [
            v for k, v in self.weights.items() if k[0] >= 0
        ]
        for key, models in collected.items():
            if key in self.weights:
                weight = self.weights[key]
            elif learned:
                weight = np.mean(np.stack(learned), axis=0) * 0.75
            else:
                weight = np.full(4, 0.20 if key[1] == 0 else 0.16)
            for model in models:
                self.models.append((model, weight / len(models)))

        if not any(k[0] == -2 for k in self.weights):
            self.neighbors = None
        del validation, collected, x, pieces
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
            tokens = []
            texts = []
            styles = []
            for text in X[start:start + 1024]:
                words, style = _parse(text)
                tokens.append(words)
                texts.append(" ".join(w[0] for w in words))
                styles.append(style)
            base, style, near = self.sparse.transform(texts, styles)
            logits = _linear_predict(base, self.linear[0])
            scores = _center_predictions(logits) * self.weights[(-1, 0)]
            scores += self.bias
            if 1 in self.linear:
                combined = _combined_sparse(base, style)
                logits = _linear_predict(combined, self.linear[1])
                scores += _center_predictions(logits) * self.weights[(-1, 1)]
                del combined
            if self.neighbors is not None:
                neighbor_logits = self.neighbors.transform(near)
                for j, logits in enumerate(neighbor_logits):
                    key = (-2, j)
                    if key in self.weights:
                        scores += _center_predictions(logits) * self.weights[key]
            if self.models:
                x, pieces = self._encode(tokens)
                for model, weight in self.models:
                    logits = self._network_logits(model, x, pieces)
                    scores += _center_predictions(logits) * weight
            answers.append(np.argmax(scores, axis=1).astype(np.int64))
        return np.concatenate(answers)
