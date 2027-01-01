import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 80
_SUBWORDS = 24
_BATCH = 256
_INFER_BATCH = 32
_FOLDS = 4
_NEIGHBORS = 64


def _identity(x):
    return x


def _tokenize(text):
    text = str(text)
    for old, new in (
        ("&amp;", " & "),
        ("&quot;", '"'),
        ("&lt;", " < "),
        ("&gt;", " > "),
        ("&apos;", "'"),
        ("&#39;", "'"),
        ("#39;", "'"),
        ("&#36;", " $ "),
        ("#36;", " $ "),
        ("&nbsp;", " "),
        ("’", "'"),
        ("‘", "'"),
        ("“", '"'),
        ("”", '"'),
        ("–", "-"),
        ("—", "-"),
    ):
        text = text.replace(old, new)

    words = []
    cases = []
    gaps = []
    start = -1
    gap = 1

    for i, c in enumerate(text + " "):
        if c.isalnum():
            if start < 0:
                start = i
            continue

        if start >= 0:
            word = text[start:i]
            start = -1
            if word.isdigit():
                case = 4
                if len(word) == 4 and word[:2] in ("19", "20"):
                    word = "<year>"
                elif len(word) <= 2:
                    word = "<num" + str(len(word)) + ">"
                else:
                    word = "<num>"
            else:
                if word.isupper() and len(word) > 1:
                    case = 3
                elif word[0].isupper():
                    case = 2
                elif any(ch.isdigit() for ch in word):
                    case = 5
                else:
                    case = 1
                word = word.lower()
            words.append(word)
            cases.append(case)
            gaps.append(gap)
            gap = 2

        if c in "$%":
            words.append(c)
            cases.append(6)
            gaps.append(gap)
            gap = 2
        elif c == ".":
            gap = 3
        elif c == ",":
            gap = 4
        elif c == "-":
            gap = 5
        elif c == "'":
            gap = 6
        elif c == '"':
            gap = 7
        elif c == "(":
            gap = 8
        elif c == ")":
            gap = 9
        elif c == ":":
            gap = 10
        elif c == "/":
            gap = 11
        elif c == "\\":
            gap = 12
        elif c in "!?":
            gap = 13
        elif c == "&":
            gap = 14
        elif c in "\n\r\t":
            gap = 15
        elif c == " " and i > 0 and text[i - 1] == " " and gap == 2:
            gap = 16
        elif not c.isspace():
            gap = 17

    if not words:
        return ["<empty>"], [1], [1]
    return words, cases, gaps


def _pieces(word):
    w = "^" + word[:32] + "$"
    result = []
    for n in (3, 4, 5):
        result.extend(w[i:i + n] for i in range(len(w) - n + 1))
    if len(result) > _SUBWORDS:
        result = result[:12] + result[-12:]
    return result


def _subword_table(vocab):
    counts = Counter()
    for w in vocab:
        counts.update(_pieces(w))

    mapping = {
        p: i + 1
        for i, (p, count) in enumerate(counts.most_common(95000))
        if count >= 2
    }
    del counts

    table = np.zeros((len(vocab) + 3, _SUBWORDS), dtype=np.int32)
    for w, i in vocab.items():
        ids = [mapping[p] for p in _pieces(w) if p in mapping]
        if ids:
            table[i, :len(ids)] = ids
    return torch.from_numpy(table), len(mapping) + 1


def _lr_factor(step, total, warmup, floor=0.06):
    if step < warmup:
        return max(0.01, (step + 1) / max(1, warmup))
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (1.0 - floor) * 0.5 * (
        1.0 + math.cos(math.pi * min(1.0, progress))
    )


def _optimizer(params, lr, device, weight_decay=0.01):
    return torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=weight_decay,
        fused=device.type == "cuda",
    )


def _autocast(device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    )


def _expired(device, deadline):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.monotonic() >= deadline


def _finish(model):
    model.eval()
    for p in model.parameters():
        p.grad = None
        p.requires_grad_(False)
    return model


class _Average:
    def __init__(self):
        self.values = None

    @torch.no_grad()
    def update(self, model, rate=0.12):
        params = [p for p in model.parameters() if p.requires_grad]
        if self.values is None:
            self.values = [p.detach().clone() for p in params]
        else:
            torch._foreach_lerp_(self.values, params, rate)

    @torch.no_grad()
    def apply(self, model):
        if self.values is not None:
            params = [p for p in model.parameters() if p.requires_grad]
            torch._foreach_copy_(params, self.values)


class _WordContext(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.center = nn.Embedding(n, dim, padding_idx=0)
        self.context = nn.Embedding(n, dim, padding_idx=0)
        nn.init.normal_(self.center.weight, std=0.05)
        nn.init.normal_(self.context.weight, std=0.05)
        with torch.no_grad():
            self.center.weight[0].zero_()
            self.context.weight[0].zero_()

    def forward(self, center, positive, negative):
        a = self.center(center)
        b = self.context(positive)
        c = self.context(negative)
        pos = torch.bmm(b, a.unsqueeze(2)).squeeze(2).float()
        neg = torch.bmm(
            a.reshape(-1, 64, a.size(-1)),
            c.transpose(1, 2),
        ).float()
        valid = positive.ne(0)
        pos_loss = -(F.logsigmoid(pos) * valid).sum(1)
        pos_loss = pos_loss / valid.sum(1).clamp_min(1)
        neg_loss = -F.logsigmoid(-neg).mean(2).reshape(-1)
        return (pos_loss + 5.0 * neg_loss).mean()


def _learn_context(x, counts, device, deadline, epochs=16):
    n = len(counts)
    dim = 192
    freq = torch.as_tensor(counts, dtype=torch.float32, device=device)
    freq[:3] = 0
    relative = freq / freq.sum().clamp_min(1)
    keep = (
        (0.00035 / relative.clamp_min(1e-12)).sqrt()
        + 0.00035 / relative.clamp_min(1e-12)
    ).clamp_max(1)
    keep[:3] = 0
    noise = freq.pow(0.75)
    if float(noise.sum()) == 0:
        return None
    cdf = (noise / noise.sum()).cumsum(0)
    cdf[-1] = 1.0

    model = _WordContext(n, dim).to(device)
    opt = _optimizer(model.parameters(), 0.005, device, 0.005)
    positions = torch.arange(_LENGTH, device=device)[None, :]
    offsets = torch.tensor(
        [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6],
        device=device,
    )
    batch = 4096
    steps = 0
    stop = False

    for epoch in range(epochs):
        if _expired(device, deadline):
            break

        retained = torch.rand(x.shape, device=device) < keep[x]
        order = (positions + (~retained).long() * _LENGTH).argsort(1)
        packed = (x * retained).gather(1, order)
        centers = packed.ne(0).flatten().nonzero().flatten()
        centers = centers[torch.randperm(centers.numel(), device=device)]
        num_batches = centers.numel() // batch
        if num_batches == 0:
            break

        padded = F.pad(packed, (6, 6))
        width = padded.size(1)
        flat = padded.reshape(-1)

        for j in range(num_batches):
            if j % 80 == 0 and _expired(device, deadline):
                stop = True
                break

            idx = centers[j * batch:(j + 1) * batch]
            row = torch.div(idx, _LENGTH, rounding_mode="floor")
            col = idx.remainder(_LENGTH)
            location = row * width + col + 6
            center = flat[location]
            positive = flat[location[:, None] + offsets]
            radius = torch.randint(2, 7, (batch, 1), device=device)
            positive = positive.masked_fill(offsets.abs() > radius, 0)
            negative = torch.searchsorted(
                cdf, torch.rand((batch // 64, 128), device=device)
            ).clamp_max(n - 1)

            progress = (epoch + j / num_batches) / epochs
            lr = 0.0045 * (0.12 + 0.88 * (1.0 - progress))
            lr *= min(1.0, (steps + 1) / 150)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with _autocast(device):
                loss = model(center, positive, negative)
            loss.backward()
            opt.step()
            steps += 1
        if stop:
            break

    if steps == 0:
        return None

    with torch.no_grad():
        a = model.center.weight.float()
        b = model.context.weight.float()
        a = a - a[3:].mean(0, keepdim=True)
        b = b - b[3:].mean(0, keepdim=True)
        result = F.normalize(a, dim=1) + 0.65 * F.normalize(b, dim=1)
        result = F.normalize(result, dim=1) * math.sqrt(dim)
        result[:3].zero_()
    return result.contiguous()


class _Pool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, 96),
            nn.Tanh(),
            nn.Linear(96, 1, bias=False),
        )

    def forward(self, h, mask):
        valid = mask.unsqueeze(-1)
        h = h.float()
        mean = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        maximum = h.masked_fill(~valid, -1e4).amax(1)
        weights = self.attention(h).float().masked_fill(~valid, -1e4)
        weighted = (weights.softmax(1) * h).sum(1)
        return torch.cat((mean, maximum, weighted), dim=-1)


class _ConvBlock(nn.Module):
    def __init__(self, dim, kernel, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel,
            padding=(kernel // 2) * dilation,
            dilation=dilation,
        )
        self.projection = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, valid):
        z = self.norm(h) * valid
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        z = self.projection(F.gelu(z))
        return (h + self.dropout(z)) * valid


class _LexicalClassifier(nn.Module):
    def __init__(self, n, subtable, nsub, context, classes, variant):
        super().__init__()
        self.variant = variant
        dim = 192
        word_dim = 128
        sub_dim = 64

        self.word = nn.Embedding(n, word_dim, padding_idx=0)
        self.sub = nn.Embedding(nsub, sub_dim, padding_idx=0)
        self.case = nn.Embedding(7, 16, padding_idx=0)
        self.gap = nn.Embedding(18, 16, padding_idx=0)
        self.register_buffer("subtable", subtable, persistent=False)
        for layer in (self.word, self.sub, self.case, self.gap):
            nn.init.normal_(layer.weight, std=0.09)
            with torch.no_grad():
                layer.weight[0].zero_()

        self.has_context = context is not None
        if self.has_context:
            self.register_buffer("context", context, persistent=False)
            self.context_projection = nn.Linear(context.size(1), 128, bias=False)

        self.lexical_norm = nn.LayerNorm(word_dim + sub_dim)
        self.input = nn.Linear(
            word_dim + sub_dim + 32 + (128 if self.has_context else 0),
            dim,
        )
        self.input_norm = nn.LayerNorm(dim)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, dim) * 0.025)

        self.recurrent = variant % 3 == 2
        if self.recurrent:
            kernels = ((3, 1),)
            self.gru = nn.GRU(
                dim, dim // 2, batch_first=True, bidirectional=True
            )
            self.gru_norm = nn.LayerNorm(dim)
            self.gru_out = nn.Linear(dim, dim)
        elif variant % 3 == 1:
            kernels = ((5, 1), (3, 1), (3, 2))
        else:
            kernels = ((3, 1), (3, 1), (3, 2), (3, 1))

        self.blocks = nn.ModuleList(
            _ConvBlock(dim, k, d, 0.17) for k, d in kernels
        )
        self.final_norm = nn.LayerNorm(dim)
        self.pool = _Pool(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Dropout(0.38),
            nn.Linear(3 * dim, 192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, classes),
        )
        self.word_dropout = 0.14 if self.has_context else 0.09
        self.register_buffer("lexicon", None, persistent=False)

    def lexical(self, x):
        word = self.word(x)
        pieces = self.subtable[x].long()
        scale = pieces.ne(0).sum(-1, keepdim=True).clamp_min(1).float().rsqrt()
        sub = self.sub(pieces).sum(-2) * scale

        if self.training:
            keep_word = torch.rand(x.shape, device=x.device).ge(self.word_dropout)
            word = word * keep_word.unsqueeze(-1)
            sub = F.dropout(sub, 0.12, True)

        h = self.lexical_norm(torch.cat((word, sub), -1))
        if self.has_context:
            c = self.context_projection(self.context[x])
            if self.training:
                c = F.dropout(c, 0.15, True)
            h = torch.cat((h, c), -1)
        return h

    @torch.no_grad()
    def compact(self):
        self.eval()
        device = self.word.weight.device
        chunks = []
        for ids in torch.arange(self.word.num_embeddings, device=device).split(4096):
            chunks.append(self.lexical(ids).float())
        self.lexicon = torch.cat(chunks)
        self.word = None
        self.sub = None
        self.subtable = None
        self.lexical_norm = None
        if self.has_context:
            self.context = None
            self.context_projection = None

    def forward(self, x, cases, gaps):
        mask = x.ne(0)
        valid = mask.unsqueeze(-1)
        if self.lexicon is None:
            h = self.lexical(x)
        else:
            h = self.lexicon[x]

        h = self.input(torch.cat((h, self.case(cases), self.gap(gaps)), -1))
        h = self.input_norm(h + self.position)

        if self.training:
            h = F.dropout1d(h.transpose(1, 2), 0.16, True).transpose(1, 2)
            keep = torch.rand(x.shape, device=x.device).ge(0.065)
            h = h * keep.unsqueeze(-1)

        h = h * valid
        for block in self.blocks:
            h = block(h, valid)

        if self.recurrent:
            with torch.autocast(device_type=x.device.type, enabled=False):
                z = self.gru_norm(h.float()) * valid
                z, _ = self.gru(z)
            h = h + F.dropout(self.gru_out(z), 0.18, self.training)

        h = self.final_norm(h)
        return self.head(self.pool(h, mask))


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ff1 = nn.Linear(dim, 4 * dim)
        self.ff2 = nn.Linear(4 * dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = dropout

    def forward(self, x, mask):
        b, length, dim = x.shape
        qkv = self.qkv(self.norm1(x))
        qkv = qkv.reshape(
            b, length, 3, self.heads, dim // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        h = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        h = h.transpose(1, 2).reshape(b, length, dim)
        x = x + self.dropout(self.out(h))
        h = self.ff2(self.dropout(F.gelu(self.ff1(self.norm2(x)))))
        return x + self.dropout(h)


class _Backbone(nn.Module):
    def __init__(self, n, dim=256, layers=4, dropout=0.12):
        super().__init__()
        self.n = n
        self.dim = dim
        self.word = nn.Embedding(n, dim, padding_idx=0)
        self.case = nn.Embedding(7, dim, padding_idx=0)
        self.gap = nn.Embedding(18, dim, padding_idx=0)
        self.position = nn.Parameter(torch.empty(1, _LENGTH, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            _AttentionBlock(dim, 4, dropout) for _ in range(layers)
        )
        self.final_norm = nn.LayerNorm(dim)
        nn.init.normal_(self.word.weight, std=0.035)
        nn.init.normal_(self.case.weight, std=0.012)
        nn.init.normal_(self.gap.weight, std=0.009)
        nn.init.normal_(self.position, std=0.018)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.case.weight[0].zero_()
            self.gap.weight[0].zero_()

    def forward(self, x, cases, gaps):
        x = x.masked_fill(x >= self.n, 1)
        mask = x.ne(0)[:, None, None, :]
        h = self.word(x) + self.case(cases) + self.gap(gaps) + self.position
        h = self.dropout(self.norm(h))
        for block in self.blocks:
            h = block(h, mask)
        return self.final_norm(h)


class _MaskedLM(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        dim = backbone.dim
        self.transform = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
        )
        self.bias = nn.Parameter(torch.zeros(backbone.n))

    def forward(self, x, cases, gaps):
        b, length = x.shape
        n = self.backbone.n
        x = x.masked_fill(x >= n, 1)
        valid = x.ge(3)
        scores = torch.rand(x.shape, device=x.device).masked_fill(~valid, 2.0)
        count = min(14, length)
        selected = scores.topk(count, dim=1, largest=False).indices
        target = x.gather(1, selected)
        rows = torch.arange(b, device=x.device)[:, None]

        num_valid = valid.sum(1, keepdim=True)
        num_mask = (num_valid.float() * 0.235).round().long().clamp_min(1)
        active = (
            torch.arange(count, device=x.device)[None, :] < num_mask
        ) & target.ge(3)
        target = target.masked_fill(~active, -100)

        random = torch.rand((b, count), device=x.device)
        replacement = torch.randint(3, n, (b, count), device=x.device)
        replacement = torch.where(random < 0.82, 2, replacement)
        change = active & random.lt(0.93)
        corrupted = x.clone()
        corrupted_cases = cases.clone()
        corrupted[rows, selected] = torch.where(
            change, replacement, x[rows, selected]
        )
        corrupted_cases[rows, selected] = torch.where(
            change, 0, cases[rows, selected]
        )

        h = self.backbone(corrupted, corrupted_cases, gaps)
        h = self.transform(h[rows, selected]).reshape(-1, h.size(-1))
        logits = F.linear(h, self.backbone.word.weight, self.bias)
        loss = F.cross_entropy(
            logits, target.reshape(-1), ignore_index=-100, reduction="sum"
        )
        return loss / active.sum().clamp_min(1)


class _TransformerClassifier(nn.Module):
    def __init__(self, backbone, classes, dropout):
        super().__init__()
        self.backbone = backbone
        dim = backbone.dim
        self.pool = _Pool(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Dropout(dropout),
            nn.Linear(3 * dim, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, classes),
        )

    def forward(self, x, cases, gaps):
        mask = x.ne(0)
        if self.training:
            drop = torch.rand(x.shape, device=x.device) < 0.07
            x = x.masked_fill(drop & mask, 1)
            cases = cases.masked_fill(drop, 0)
        h = self.backbone(x, cases, gaps)
        return self.head(self.pool(h, mask))


class _SparseNetwork(nn.Module):
    def __init__(self, n_features, classes, dim=96, dropout=0.4):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features,
            dim,
            mode="sum",
            include_last_offset=True,
        )
        nn.init.normal_(self.embedding.weight, std=0.025)
        self.dropout = dropout
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(0.25),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, classes),
        )
        self.direct = nn.Linear(dim, classes)

    def forward(self, indices, offsets, values):
        if self.training:
            values = F.dropout(values, self.dropout, True)
        h = self.embedding(indices, offsets, per_sample_weights=values)
        return self.output(h) + self.direct(h)


def _sparse_inputs(matrix, device):
    matrix = matrix.tocsr()
    return (
        torch.as_tensor(matrix.indices, dtype=torch.long, device=device),
        torch.as_tensor(matrix.indptr, dtype=torch.long, device=device),
        torch.as_tensor(matrix.data, dtype=torch.float32, device=device),
    )


class _Memory:
    def __init__(self, device, classes):
        self.device = device
        self.classes = classes
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.semantic = None
        self.context = None

    @torch.no_grad()
    def build(self, x, y, folds, vocab_size, context):
        self.n = len(y)
        self.width = min(vocab_size, 40960)
        self.labels = y
        self.folds = folds
        self.k = min(_NEIGHBORS, max(1, self.n // 2))
        df = torch.zeros(self.width, dtype=torch.float32, device=self.device)
        for xb in x.split(1024):
            indices = xb.masked_fill(xb >= self.width, 0)
            present = torch.zeros(
                (len(xb), self.width), dtype=torch.bool, device=self.device
            )
            present.scatter_(1, indices, True)
            df.add_(present.sum(0))
        self.idf = ((self.n + 1.0) / (df + 1.0)).log().clamp_min(0.0)
        self.idf = self.idf.pow(1.25)
        self.idf[:3] = 0
        self.position = torch.ones(_LENGTH, device=self.device, dtype=torch.int32)
        self.position[:10] = 3
        self.position[10:] = 2

        self.lexical = torch.empty(
            (self.n, self.width), device=self.device, dtype=self.dtype
        )
        if context is not None:
            self.context = F.normalize(context.float(), dim=1)
            self.semantic = torch.empty(
                (self.n, self.context.size(1)),
                device=self.device,
                dtype=self.dtype,
            )
        for start in range(0, self.n, 512):
            xb = x[start:start + 512]
            lex, sem = self.encode(xb)
            self.lexical[start:start + len(xb)] = lex
            if sem is not None:
                self.semantic[start:start + len(xb)] = sem

    @torch.no_grad()
    def encode(self, x):
        valid = x.ge(3) & x.lt(self.width)
        indices = x.masked_fill(~valid, 0)
        counts = torch.zeros(
            (len(x), self.width),
            device=self.device,
            dtype=torch.int32,
        )
        counts.scatter_add_(1, indices, self.position.expand_as(indices))
        tf = torch.log1p(counts.float() * 0.5)
        lexical = F.normalize(tf * self.idf, dim=1).to(self.dtype)
        semantic = None
        if self.context is not None:
            weights = self.idf[indices].clamp_max(10.0).sqrt()
            weights = weights * valid * self.position.float().sqrt()
            v = (self.context[x] * weights.unsqueeze(-1)).sum(1)
            semantic = F.normalize(v, dim=1).to(self.dtype)
        return lexical, semantic

    def _statistics(self, similarity, excluded):
        if excluded is not None:
            similarity.masked_fill_(
                excluded[:, None].eq(self.folds[None, :]), -2.0
            )
        values, index = similarity.topk(self.k, dim=1)
        values = values.float().clamp_min(0.0)
        labels = self.labels[index]
        hot = F.one_hot(labels, num_classes=self.classes).float()
        parts = []
        for k in (1, 3, 8, 24, 64):
            k = min(k, self.k)
            parts.append(hot[:, :k].mean(1))
        for temperature in (8.0, 25.0, 65.0):
            weights = (values * temperature).softmax(1)
            parts.append((hot * weights.unsqueeze(-1)).sum(1))
        for exponent in (2.0, 6.0):
            weights = values.pow(exponent)
            weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-10)
            parts.append((hot * weights.unsqueeze(-1)).sum(1))
        class_values = hot * values.unsqueeze(-1)
        top = class_values.topk(min(3, self.k), dim=1).values
        parts.append(top[:, 0])
        parts.append(top.mean(1))
        parts.append(top[:, 0] - values[:, :1])
        parts.append(hot[:, 0] * values[:, :1])
        for scalar in (
            values[:, 0],
            values[:, 0] - values[:, min(self.k - 1, 1)],
            values[:, 0] - values[:, min(self.k - 1, 7)],
            values.mean(1),
        ):
            parts.append(scalar[:, None].expand(-1, self.classes))
        return torch.stack(parts, dim=-1)

    @torch.no_grad()
    def features(self, x=None, rows=None):
        if rows is None:
            lexical, semantic = self.encode(x)
            excluded = None
        else:
            lexical = self.lexical[rows]
            semantic = self.semantic[rows] if self.semantic is not None else None
            excluded = self.folds[rows]

        sim = F.linear(lexical, self.lexical)
        result = [self._statistics(sim, excluded)]
        del sim
        if semantic is not None:
            sim = F.linear(semantic, self.semantic)
            result.append(self._statistics(sim, excluded))
        return torch.cat(result, dim=-1)


def _fusion_features(logits, memory, classes):
    parts = []
    for z in logits:
        z = z.float()
        centered = z - z.mean(1, keepdim=True)
        margin = z - z.amax(1, keepdim=True)
        p = z.softmax(1)
        parts.extend((
            centered / 3.0,
            margin / 4.0,
            p,
            (z * 0.5).softmax(1),
            p.amax(1, keepdim=True).expand_as(p),
        ))
    stacked = torch.stack(logits, dim=0).float()
    z = stacked.mean(0)
    parts.append(z.softmax(1))
    parts.append(stacked.softmax(2).mean(0))
    parts.append(stacked.softmax(2).std(0, unbiased=False))
    main = torch.stack(parts, dim=-1)
    identity = torch.eye(
        classes, dtype=torch.float32, device=z.device
    ).unsqueeze(0).expand(len(z), -1, -1)
    if memory is not None:
        return torch.cat((main, memory, identity), dim=-1)
    return torch.cat((main, identity), dim=-1)


class _Fusion(nn.Module):
    def __init__(self, width, classes, branches):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, 1, width))
        self.register_buffer("scale", torch.ones(1, 1, width))
        self.network = nn.Sequential(
            nn.Linear(width, 48),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.linear = nn.Linear(width, 1, bias=False)
        self.branch_weights = nn.Parameter(torch.full((branches,), 1.0 / branches))
        self.class_bias = nn.Parameter(torch.zeros(classes))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    @torch.no_grad()
    def normalize(self, features):
        self.center.copy_(features.mean((0, 1), keepdim=True))
        self.scale.copy_(
            features.std((0, 1), unbiased=False, keepdim=True).clamp_min(0.075)
        )

    def forward(self, features, raw):
        h = ((features - self.center) / self.scale).clamp(-8.0, 8.0)
        residual = self.network(h).squeeze(-1) + self.linear(h).squeeze(-1)
        base = (raw * self.branch_weights[None, None, :]).sum(-1)
        return base + residual + self.class_bias


class Classifier:
    def __init__(self):
        self.groups = []
        self.memory = None
        self.fusion = []
        self.word_vectorizer = None
        self.char_vectorizer = None

    def _encode(self, tokenized):
        n = len(tokenized)
        x = np.zeros((n, _LENGTH), dtype=np.int64)
        cases = np.zeros((n, _LENGTH), dtype=np.int64)
        gaps = np.zeros((n, _LENGTH), dtype=np.int64)
        lookup = self.vocab.get
        for i, (words, flags, separators) in enumerate(tokenized):
            length = min(len(words), _LENGTH)
            x[i, :length] = [lookup(w, 1) for w in words[:length]]
            cases[i, :length] = flags[:length]
            gaps[i, :length] = separators[:length]
        return tuple(torch.from_numpy(a).to(self.device) for a in (x, cases, gaps))

    def _time_left(self):
        return self.deadline - time.monotonic()

    def _fit_classifier(
        self,
        model,
        data,
        y,
        train,
        epochs,
        lr,
        deadline,
        transformer=False,
        smoothing=0.03,
    ):
        device = self.device
        if transformer:
            backbone = list(model.backbone.parameters())
            head = list(model.pool.parameters()) + list(model.head.parameters())
            groups = [
                {"params": backbone, "lr": lr},
                {"params": head, "lr": lr * 5.0},
            ]
            opt = _optimizer(groups, lr, device, 0.025)
            base_lrs = [lr, lr * 5.0]
        else:
            opt = _optimizer(model.parameters(), lr, device, 0.015)
            base_lrs = [lr]

        total = epochs * math.ceil(len(train) / _BATCH)
        warmup = max(1, int(total * 0.075))
        average = _Average()
        step = 0
        completed = 0
        model.train()
        stop = False

        for epoch in range(epochs):
            order = train[torch.randperm(len(train), device=device)]
            for idx in order.split(_BATCH):
                if step % 50 == 0 and _expired(device, deadline):
                    stop = True
                    break
                factor = _lr_factor(step, total, warmup)
                for group, base in zip(opt.param_groups, base_lrs):
                    group["lr"] = base * factor
                opt.zero_grad(set_to_none=True)
                with _autocast(device):
                    logits = model(*(v[idx] for v in data))
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=smoothing
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                step += 1
                if step >= total * 0.40 and step % 10 == 0:
                    average.update(model, 0.10)
            if stop:
                break
            completed += 1

        if completed < min(2, epochs):
            return False
        average.apply(model)
        model.eval()
        return True

    @torch.no_grad()
    def _dense_output(self, model, data, rows):
        results = []
        for idx in rows.split(256):
            results.append(model(*(v[idx] for v in data)).float())
        return torch.cat(results)

    def _train_dense_group(
        self, kind, data, y, folds, factory, epochs, lr,
        smoothing, deadline, transformer=False,
    ):
        models = []
        oof = torch.zeros((len(y), self.classes), device=self.device)
        completed = True
        for fold in range(_FOLDS):
            if time.monotonic() >= deadline:
                completed = False
                break

            train = (folds != fold).nonzero().flatten()
            valid = (folds == fold).nonzero().flatten()
            if len(train) == 0 or len(valid) == 0:
                completed = False
                break

            model = factory(fold)
            success = self._fit_classifier(
                model, data, y, train, epochs, lr, deadline,
                transformer=transformer, smoothing=smoothing,
            )
            if not success:
                completed = False
                del model
                break
            if isinstance(model, _LexicalClassifier):
                model.compact()
            _finish(model)
            oof[valid] = self._dense_output(model, data, valid)
            models.append(model)

        if completed and len(models) == _FOLDS:
            self.groups.append((kind, models))
            self.oof.append(oof)
            return True

        if not self.groups and models:
            self.fallback = models
        return False

    def _pretrain_transformer(self, data, n, epochs, deadline, layers=4):
        backbone = _Backbone(n, dim=256, layers=layers).to(self.device)
        model = _MaskedLM(backbone).to(self.device)
        model.train()
        opt = _optimizer(model.parameters(), 0.0013, self.device, 0.025)
        batch = 192
        total = math.ceil(len(data[0]) / batch) * epochs
        warmup = max(1, int(total * 0.07))
        step = 0
        completed = 0
        stop = False
        for epoch in range(epochs):
            order = torch.randperm(len(data[0]), device=self.device)
            for idx in order.split(batch):
                if step % 40 == 0 and _expired(self.device, deadline):
                    stop = True
                    break
                opt.param_groups[0]["lr"] = 0.0013 * _lr_factor(
                    step, total, warmup, 0.08
                )
                opt.zero_grad(set_to_none=True)
                with _autocast(self.device):
                    loss = model(*(v[idx] for v in data))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
            if stop:
                break
            completed += 1

        if completed < 4:
            return None
        return {
            name: value.detach().clone()
            for name, value in backbone.state_dict().items()
        }

    def _sparse_features(self, documents, texts, fitting=False):
        if fitting:
            minimum = 2 if len(documents) >= 1000 else 1
            self.word_vectorizer = TfidfVectorizer(
                tokenizer=_identity,
                preprocessor=_identity,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                min_df=minimum,
                max_features=210000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            word = self.word_vectorizer.fit_transform(documents)
        else:
            word = self.word_vectorizer.transform(documents)

        strings = [
            str(text).lower() if str(text).strip() else "<empty>"
            for text in texts
        ]
        if fitting:
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=False,
                min_df=5 if len(documents) >= 1000 else 1,
                max_features=175000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            char = self.char_vectorizer.fit_transform(strings)
        else:
            char = self.char_vectorizer.transform(strings)

        char.data *= np.float32(0.82)
        result = sp.hstack((word, char), format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    def _train_sparse_model(self, matrix, y, train, variant, deadline):
        batch = 512
        epochs = 8
        total = epochs * math.ceil(len(train) / batch)
        rng = np.random.default_rng(self.seed + 9173 + variant)
        model = _SparseNetwork(
            matrix.shape[1],
            self.classes,
            dim=96,
            dropout=0.37 if variant % 2 == 0 else 0.45,
        ).to(self.device)
        opt = _optimizer(model.parameters(), 0.0035, self.device, 0.015)
        average = _Average()
        completed = 0
        step = 0
        stop = False

        for epoch in range(epochs):
            permutation = rng.permutation(train)
            model.train()
            for start in range(0, len(train), batch):
                if step % 40 == 0 and _expired(self.device, deadline):
                    stop = True
                    break
                idx = permutation[start:start + batch]
                inputs = _sparse_inputs(matrix[idx], self.device)
                target = y[torch.as_tensor(idx, device=self.device)]
                opt.param_groups[0]["lr"] = 0.0035 * _lr_factor(
                    step, total, max(1, total // 15), 0.08
                )
                opt.zero_grad(set_to_none=True)
                logits = model(*inputs)
                loss = F.cross_entropy(logits, target, label_smoothing=0.025)
                loss.backward()
                opt.step()
                step += 1
                if step >= total * 0.42 and step % 12 == 0:
                    average.update(model, 0.14)
            if stop:
                break
            completed += 1

        if completed < 2:
            return None
        average.apply(model)
        return _finish(model)

    def _train_sparse_group(self, matrix, y, folds, deadline):
        models = []
        oof = torch.zeros((len(y), self.classes), device=self.device)
        fold_array = folds.cpu().numpy()
        for fold in range(_FOLDS):
            if time.monotonic() >= deadline:
                return False
            train = np.flatnonzero(fold_array != fold)
            valid = np.flatnonzero(fold_array == fold)
            model = self._train_sparse_model(matrix, y, train, fold, deadline)
            if model is None:
                return False
            with torch.no_grad():
                for start in range(0, len(valid), 512):
                    idx = valid[start:start + 512]
                    inputs = _sparse_inputs(matrix[idx], self.device)
                    oof[torch.as_tensor(idx, device=self.device)] = model(*inputs)
            models.append(model)

        self.groups.append(("sparse", models))
        self.oof.append(oof)
        return True

    def _fit_memory(self, x, y, folds, context, deadline):
        if len(y) < 128 or self.device.type != "cuda":
            return None
        if _expired(self.device, deadline):
            return None

        memory = _Memory(self.device, self.classes)
        memory.build(x, y, folds, len(self.vocab) + 3, context)
        results = []
        rows = torch.arange(len(y), device=self.device)
        for j, idx in enumerate(rows.split(256)):
            if j % 12 == 0 and _expired(self.device, deadline):
                return None
            results.append(memory.features(rows=idx))
        self.memory = memory
        return torch.cat(results, dim=0)

    def _fit_fusion(self, y, memory_features, deadline):
        if not self.oof:
            return
        features = _fusion_features(self.oof, memory_features, self.classes)
        raw = torch.stack(self.oof, dim=-1)
        raw = raw - raw.mean(1, keepdim=True)
        n = len(y)
        batch = 512
        epochs = 13
        total = epochs * math.ceil(n / batch)

        for variant in range(3):
            if _expired(self.device, deadline):
                break
            model = _Fusion(
                features.size(-1), self.classes, len(self.oof)
            ).to(self.device)
            model.normalize(features)
            opt = _optimizer(model.parameters(), 0.003, self.device, 0.045)
            average = _Average()
            step = 0
            completed = 0
            stop = False

            for epoch in range(epochs):
                model.train()
                order = torch.randperm(n, device=self.device)
                for idx in order.split(batch):
                    if step % 100 == 0 and _expired(self.device, deadline):
                        stop = True
                        break
                    opt.param_groups[0]["lr"] = 0.003 * _lr_factor(
                        step, total, max(1, total // 20), 0.08
                    )
                    opt.zero_grad(set_to_none=True)
                    logits = model(features[idx], raw[idx])
                    loss = F.cross_entropy(
                        logits, y[idx], label_smoothing=0.0025
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    step += 1
                    if step > total * 0.38 and step % 6 == 0:
                        average.update(model, 0.12)
                if stop:
                    break
                completed += 1
            if completed >= 3:
                average.apply(model)
                self.fusion.append(_finish(model))
            if stop:
                break

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 4070.0
        self.seed = int(seed)
        self.groups = []
        self.oof = []
        self.fusion = []
        self.fallback = []
        self.memory = None
        self.word_vectorizer = None
        self.char_vectorizer = None

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.set_per_process_memory_fraction(0.865)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        labels = np.asarray(y_train, dtype=np.int64)
        self.classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.prior = int(np.bincount(labels).argmax())

        rng = np.random.default_rng(self.seed + 871)
        fold_array = np.zeros(len(labels), dtype=np.int64)
        for label in range(self.classes):
            idx = np.flatnonzero(labels == label)
            rng.shuffle(idx)
            fold_array[idx] = np.arange(len(idx)) % _FOLDS
        folds = torch.as_tensor(fold_array, device=self.device)

        tokenized = [_tokenize(text) for text in X_train]
        counts = Counter()
        for words, _, _ in tokenized:
            counts.update(words)
        self.vocab = {
            word: i + 3
            for i, (word, count) in enumerate(counts.most_common(105000))
        }
        frequencies = np.zeros(len(self.vocab) + 3, dtype=np.float32)
        for word, index in self.vocab.items():
            frequencies[index] = counts[word]

        data = self._encode(tokenized)
        x = data[0]
        documents = [words for words, _, _ in tokenized]
        del tokenized
        del counts

        subtable, nsub = _subword_table(self.vocab)
        subtable = subtable.to(self.device)
        n_vocab = len(self.vocab) + 3

        context = _learn_context(
            x, frequencies, self.device,
            min(self.deadline - 600, time.monotonic() + 460),
            epochs=16,
        )

        def make_cnn(fold):
            return _LexicalClassifier(
                n_vocab, subtable, nsub, context, self.classes,
                0 if fold % 2 == 0 else 1,
            ).to(self.device)

        self._train_dense_group(
            "cnn", data, y, folds, make_cnn,
            9, 0.00235, 0.032,
            min(self.deadline - 350, time.monotonic() + 820),
        )

        if not self.groups and not self.fallback:
            model = make_cnn(0)
            train = torch.arange(len(y), device=self.device)
            if self._fit_classifier(
                model, data, y, train, 8, 0.0024,
                min(self.deadline - 60, time.monotonic() + 480),
            ):
                model.compact()
                self.fallback.append(_finish(model))
            del model

        sparse_matrix = None
        if self._time_left() > 540 and len(y) >= 128:
            sparse_matrix = self._sparse_features(
                documents, X_train, fitting=True
            )
            self._train_sparse_group(
                sparse_matrix, y, folds,
                min(self.deadline - 300, time.monotonic() + 590),
            )
        del documents

        n_lm = min(32768, n_vocab)
        lm_state = None
        if n_lm > 3 and self._time_left() > 650:
            available = self._time_left() - 350
            lm_state = self._pretrain_transformer(
                data, n_lm, 28,
                time.monotonic() + min(1200, available * 0.65),
                layers=4,
            )

        if lm_state is not None and self._time_left() > 320:
            def make_transformer(fold):
                backbone = _Backbone(n_lm, dim=256, layers=4).to(self.device)
                backbone.load_state_dict(lm_state)
                return _TransformerClassifier(
                    backbone, self.classes, 0.33 if fold % 2 == 0 else 0.39
                ).to(self.device)

            self._train_dense_group(
                "transformer", data, y, folds, make_transformer,
                7, 0.000285, 0.030,
                min(self.deadline - 230, time.monotonic() + 730),
                transformer=True,
            )

        if self._time_left() > 510:
            def make_recurrent(fold):
                return _LexicalClassifier(
                    n_vocab, subtable, nsub, context, self.classes, 2
                ).to(self.device)

            self._train_dense_group(
                "recurrent", data, y, folds, make_recurrent,
                8, 0.00205, 0.030,
                min(self.deadline - 225, time.monotonic() + 760),
            )

        full = torch.arange(len(y), device=self.device)
        for kind, models in self.groups:
            if self._time_left() < 330:
                break
            end = min(self.deadline - 220, time.monotonic() + 260)
            if kind == "sparse":
                if sparse_matrix is not None:
                    model = self._train_sparse_model(
                        sparse_matrix, y, np.arange(len(y)), 10, end
                    )
                    if model is not None:
                        models.append(model)
                continue

            if kind == "transformer":
                model = make_transformer(4)
                success = self._fit_classifier(
                    model, data, y, full, 7, 0.00026, end,
                    transformer=True, smoothing=0.030,
                )
            elif kind == "recurrent":
                model = make_recurrent(4)
                success = self._fit_classifier(
                    model, data, y, full, 8, 0.0020, end,
                    smoothing=0.030,
                )
            else:
                model = make_cnn(5)
                success = self._fit_classifier(
                    model, data, y, full, 9, 0.00225, end,
                    smoothing=0.030,
                )

            if success:
                if isinstance(model, _LexicalClassifier):
                    model.compact()
                models.append(_finish(model))
            del model

        del sparse_matrix
        del lm_state
        del subtable
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        memory_features = None
        if self.groups and self._time_left() > 65:
            memory_features = self._fit_memory(
                x, y, folds, context, self.deadline - 45
            )
        del context

        if self.groups:
            self._fit_fusion(y, memory_features, self.deadline)
            self.fallback = []
        if not self.fusion:
            self.memory = None

        self.oof = []
        del memory_features
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if not self.groups and not self.fallback:
            return np.full(n, self.prior, dtype=np.int64)

        has_sparse = any(kind == "sparse" for kind, _ in self.groups)
        results = []
        for start in range(0, n, 512):
            texts = list(X[start:start + 512])
            tokenized = [_tokenize(text) for text in texts]
            actual = len(tokenized)
            padding = (-actual) % _INFER_BATCH
            if padding:
                tokenized.extend([(["<empty>"], [1], [1])] * padding)
                texts.extend(["<empty>"] * padding)

            data = self._encode(tokenized)
            if has_sparse:
                documents = [words for words, _, _ in tokenized]
                sparse = self._sparse_features(documents, texts)

            outputs = []
            for offset in range(0, len(tokenized), _INFER_BATCH):
                end = offset + _INFER_BATCH
                batch = tuple(v[offset:end] for v in data)
                logits = []
                for kind, models in self.groups:
                    if kind == "sparse":
                        inputs = _sparse_inputs(sparse[offset:end], self.device)
                    else:
                        inputs = batch
                    scores = torch.zeros(
                        (_INFER_BATCH, self.classes),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    total_weight = 0.0
                    for j, model in enumerate(models):
                        weight = 1.6 if j >= _FOLDS else 1.0
                        scores.add_(model(*inputs).float(), alpha=weight)
                        total_weight += weight
                    logits.append(scores / total_weight)

                if not logits:
                    scores = torch.stack(
                        [model(*batch).float() for model in self.fallback], dim=0
                    ).mean(0)
                elif self.fusion:
                    memory = None
                    if self.memory is not None:
                        memory = self.memory.features(x=batch[0])
                    features = _fusion_features(logits, memory, self.classes)
                    raw = torch.stack(logits, dim=-1)
                    raw = raw - raw.mean(1, keepdim=True)
                    calibrated = torch.stack(
                        [model(features, raw) for model in self.fusion], dim=0
                    ).mean(0)
                    scores = 0.94 * calibrated + 0.06 * raw.mean(-1)
                else:
                    scores = torch.stack(logits, dim=0).mean(0)

                outputs.append(scores.argmax(1))

            results.append(torch.cat(outputs)[:actual].cpu().numpy())

        return np.concatenate(results).astype(np.int64, copy=False)
