import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 80
_PIECES = 20
_BATCH = 256
_INFER = 32
_NEIGHBORS = 32


def _identity(x):
    return x


_REPLACEMENTS = (
    ("&amp;", " and "),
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
)


def _gap_type(gap):
    if not gap:
        return 1
    if "\\" in gap or "\n" in gap:
        return 2
    if "(" in gap or "[" in gap:
        return 3
    if ")" in gap or "]" in gap:
        return 4
    if "." in gap:
        return 5
    if "," in gap:
        return 6
    if ":" in gap:
        return 7
    if "-" in gap:
        return 8
    if "'" in gap:
        return 9
    if '"' in gap:
        return 10
    if "/" in gap:
        return 11
    if "!" in gap or "?" in gap:
        return 12
    if ";" in gap:
        return 13
    if gap == " ":
        return 14
    if gap.isspace():
        return 15
    return 16


def _tokenize(text):
    original = str(text)
    text = original
    for old, new in _REPLACEMENTS:
        if old in text:
            text = text.replace(old, new)

    words = []
    cases = []
    gaps = []
    extra = []
    raw_words = []
    start = -1
    previous = 0

    for i, c in enumerate(text + " "):
        if c.isalnum():
            if start < 0:
                start = i
            continue

        if start >= 0:
            raw = text[start:i]
            gap = _gap_type(text[previous:start])
            previous = i
            start = -1

            if raw.isdigit():
                case = 4
                if len(raw) == 4 and raw[:2] in ("19", "20"):
                    word = "<year>"
                elif len(raw) == 1:
                    word = "<num1>"
                elif len(raw) == 2:
                    word = "<num2>"
                else:
                    word = "<num>"
                if len(raw) <= 6:
                    extra.append("N" + raw)
            else:
                word = raw.lower()
                if raw.isupper() and len(raw) > 1:
                    case = 3
                elif any(ch.isdigit() for ch in raw):
                    case = 5
                elif raw[0].isupper():
                    case = 2
                else:
                    case = 1

            words.append(word)
            cases.append(case)
            gaps.append(gap)
            raw_words.append(raw.lower())

        if c in "$%":
            words.append(c)
            raw_words.append(c)
            cases.append(6)
            gaps.append(_gap_type(text[previous:i]))
            previous = i + 1

    if not words:
        words = ["<empty>"]
        raw_words = ["<empty>"]
        cases = [1]
        gaps = [1]

    for j, (word, case, gap) in enumerate(zip(words, cases, gaps)):
        if j < 9:
            extra.append("H" + word)
        if j < 3:
            extra.append("P" + str(j) + ":" + word)
        if case in (3, 5):
            extra.append("A" + word)
        if gap in (2, 3, 4, 7, 8, 11):
            extra.append("G" + str(gap) + ":" + word)
        if j > 0 and gap in (2, 3, 4, 7):
            extra.append("B" + str(gap) + ":" + words[j - 1])
        if j < 20:
            extra.append("C" + str(j) + ":" + str(case) + ":" + str(gap))

    for marker in ("#39;", "&quot;", "\\", "  ", "(", "$", "%", ":", " - ", "...", "&amp;"):
        if marker in original:
            extra.append("M" + marker)

    extra.append("L" + str(min(15, len(words) // 6)))
    extra.append("Z" + words[-1])
    return words, cases, gaps, raw_words, extra


def _pieces(word):
    w = "^" + word[:32] + "$"
    pieces = []
    for size in (3, 4, 5):
        pieces.extend(w[i:i + size] for i in range(len(w) - size + 1))
    if len(pieces) > _PIECES:
        pieces = pieces[:10] + pieces[-10:]
    return pieces


def _make_subtable(vocab):
    counts = Counter()
    for word in vocab:
        counts.update(_pieces(word))
    mapping = {
        p: i + 1
        for i, (p, count) in enumerate(counts.most_common(100000))
        if count >= 2
    }
    del counts
    table = np.zeros((len(vocab) + 3, _PIECES), dtype=np.int32)
    for word, pos in vocab.items():
        indices = [mapping[p] for p in _pieces(word) if p in mapping]
        if indices:
            table[pos, :len(indices)] = indices
    return torch.from_numpy(table), len(mapping) + 1


def _schedule(step, total, warmup, floor=0.06):
    if step < warmup:
        return max(0.01, (step + 1) / max(1, warmup))
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * p))


def _optimizer(params, lr, device, decay=0.015, beta2=0.98):
    return torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, beta2),
        eps=1e-8,
        weight_decay=decay,
        fused=device.type == "cuda",
    )


def _amp(device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    )


def _expired(device, deadline):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.monotonic() >= deadline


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
        nn.init.normal_(self.center.weight, std=0.045)
        nn.init.normal_(self.context.weight, std=0.045)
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
    freq = torch.as_tensor(counts, dtype=torch.float32, device=device).clone()
    freq[:3] = 0
    if float(freq.sum()) == 0:
        return None

    model = _WordContext(n, dim).to(device)
    opt = _optimizer(model.parameters(), 0.0045, device, 0.003, 0.995)
    relative = freq / freq.sum()
    threshold = 0.00035 / relative.clamp_min(1e-12)
    keep = (threshold.sqrt() + threshold).clamp_max(1)
    keep[:3] = 0
    noise = freq.pow(0.75)
    cdf = (noise / noise.sum()).cumsum(0)
    cdf[-1] = 1.0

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
        if not num_batches:
            break

        padded = F.pad(packed, (6, 6))
        width = padded.size(1)
        flat = padded.flatten()

        for j in range(num_batches):
            if j % 100 == 0 and _expired(device, deadline):
                stop = True
                break
            index = centers[j * batch:(j + 1) * batch]
            location = (index // _LENGTH) * width + index % _LENGTH + 6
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
            with _amp(device):
                loss = model(center, positive, negative)
            loss.backward()
            opt.step()
            steps += 1
        if stop:
            break

    if steps < 100:
        return None

    with torch.no_grad():
        a = model.center.weight.float()
        b = model.context.weight.float()
        frequent = min(n, 30003)
        a = a - a[3:frequent].mean(0, keepdim=True)
        b = b - b[3:frequent].mean(0, keepdim=True)
        h = F.normalize(a, dim=1) + 0.55 * F.normalize(b, dim=1)
        h = F.normalize(h, dim=1) * math.sqrt(dim)
        h[:3].zero_()
        return h.contiguous()


class _Pool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, 96),
            nn.Tanh(),
            nn.Linear(96, 1, bias=False),
        )

    def forward(self, h, mask):
        h = h.float()
        valid = mask.unsqueeze(-1)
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
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        h = self.norm(x) * valid
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.proj(F.gelu(h))
        return (x + self.drop(h)) * valid


class _CNN(nn.Module):
    def __init__(self, n, subtable, nsub, context, classes, variant):
        super().__init__()
        dim = 192
        self.word = nn.Embedding(n, 128, padding_idx=0)
        self.sub = nn.Embedding(nsub, 64, padding_idx=0)
        self.case = nn.Embedding(7, 16, padding_idx=0)
        self.gap = nn.Embedding(17, 16, padding_idx=0)
        self.register_buffer("subtable", subtable, persistent=False)
        self.register_buffer(
            "subscale",
            subtable.ne(0).sum(1, keepdim=True).clamp_min(1).float().rsqrt(),
            persistent=False,
        )
        for embedding in (self.word, self.sub, self.case, self.gap):
            nn.init.normal_(embedding.weight, std=0.09)
            with torch.no_grad():
                embedding.weight[0].zero_()

        self.has_context = context is not None
        if self.has_context:
            self.register_buffer("context", context, persistent=False)
            self.context_projection = nn.Linear(context.size(1), 128, bias=False)
            self.context_norm = nn.LayerNorm(128)

        self.lexical_norm = nn.LayerNorm(192)
        self.input = nn.Linear(224 + (128 if self.has_context else 0), dim)
        self.input_norm = nn.LayerNorm(dim)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, dim) * 0.025)

        kernels = (
            ((3, 1), (3, 1), (3, 2)),
            ((5, 1), (3, 1), (3, 1)),
            ((3, 1), (5, 1), (3, 2), (3, 1)),
            ((3, 1), (3, 2), (3, 3)),
        )[variant % 4]

        self.blocks = nn.ModuleList(
            _ConvBlock(dim, k, d, 0.16) for k, d in kernels
        )
        self.final_norm = nn.LayerNorm(dim)
        self.pool = _Pool(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Dropout(0.35),
            nn.Linear(3 * dim, 192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, classes),
        )
        self.word_dropout = 0.17 if self.has_context else 0.095
        self.token_dropout = 0.055 + 0.015 * (variant % 2)
        self.register_buffer("lexicon", None, persistent=False)

    def lexical(self, x):
        word = self.word(x)
        p = self.subtable[x]
        sub = self.sub(p).sum(-2) * self.subscale[x]
        if self.training:
            keep = torch.rand(x.shape, device=x.device) >= self.word_dropout
            word = word * keep.unsqueeze(-1)
            sub = F.dropout(sub, 0.10, True)

        h = self.lexical_norm(torch.cat((word, sub), -1))
        if self.has_context:
            c = self.context_norm(self.context_projection(self.context[x]))
            if self.training:
                c = F.dropout(c, 0.14, True)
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
        self.subscale = None
        self.lexical_norm = None
        if self.has_context:
            self.context = None
            self.context_projection = None
            self.context_norm = None

    def forward(self, x, cases, gaps):
        mask = x.ne(0)
        valid = mask.unsqueeze(-1)
        h = self.lexical(x) if self.lexicon is None else self.lexicon[x]
        h = self.input(torch.cat((h, self.case(cases), self.gap(gaps)), -1))
        h = self.input_norm(h + self.position)
        if self.training:
            h = F.dropout1d(h.transpose(1, 2), 0.15, True).transpose(1, 2)
            keep = torch.rand(x.shape, device=x.device) >= self.token_dropout
            h = h * keep.unsqueeze(-1)
        h = h * valid
        for block in self.blocks:
            h = block(h, valid)
        return self.head(self.pool(self.final_norm(h), mask))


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
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        h = h.transpose(1, 2).reshape(b, length, dim)
        x = x + self.dropout(self.out(h))
        h = self.ff2(self.dropout(F.gelu(self.ff1(self.norm2(x)))))
        return x + self.dropout(h)


class _Backbone(nn.Module):
    def __init__(self, n, dim=192, layers=5, dropout=0.12, context=None):
        super().__init__()
        self.n = n
        self.dim = dim
        self.word = nn.Embedding(n, dim, padding_idx=0)
        self.case = nn.Embedding(7, dim, padding_idx=0)
        self.gap = nn.Embedding(17, dim, padding_idx=0)
        self.position = nn.Parameter(torch.empty(1, _LENGTH, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.local = nn.Conv1d(dim, dim, 3, padding=1)
        self.local_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(
            _AttentionBlock(dim, 4, dropout) for _ in range(layers)
        )
        self.final_norm = nn.LayerNorm(dim)

        nn.init.normal_(self.word.weight, std=0.035)
        nn.init.normal_(self.case.weight, std=0.012)
        nn.init.normal_(self.gap.weight, std=0.010)
        nn.init.normal_(self.position, std=0.018)
        with torch.no_grad():
            if context is not None and context.size(1) == dim:
                initial_context = context[3:n].to(
                    device=self.word.weight.device,
                    dtype=self.word.weight.dtype,
                )
                self.word.weight[3:].mul_(0.35)
                self.word.weight[3:].add_(initial_context, alpha=0.032)
            self.word.weight[0].zero_()
            self.case.weight[0].zero_()
            self.gap.weight[0].zero_()

    def forward(self, x, cases, gaps):
        x = x.masked_fill(x >= self.n, 1)
        valid = x.ne(0)
        mask = valid[:, None, None, :]
        h = self.word(x) + self.case(cases) + self.gap(gaps) + self.position
        h = self.dropout(self.norm(h))
        local = self.local_norm(h) * valid.unsqueeze(-1)
        local = self.local(local.transpose(1, 2)).transpose(1, 2)
        h = h + self.dropout(F.gelu(local))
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
        num_mask = (valid.sum(1, keepdim=True).float() * 0.23).round().long()
        num_mask = num_mask.clamp_min(1)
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
            change, replacement, corrupted[rows, selected]
        )
        corrupted_cases[rows, selected] = torch.where(
            change, 0, corrupted_cases[rows, selected]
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
            drop = torch.rand(x.shape, device=x.device) < 0.065
            x = x.masked_fill(drop & mask, 1)
            cases = cases.masked_fill(drop, 0)
        h = self.backbone(x, cases, gaps)
        return self.head(self.pool(h, mask))


class _SparseNetwork(nn.Module):
    def __init__(self, n_features, classes, dim=96, dropout=0.40):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, dim, mode="sum", include_last_offset=True,
        )
        nn.init.normal_(self.embedding.weight, std=0.025)
        self.dropout = dropout
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(0.27),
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
    return (
        torch.as_tensor(matrix.indices, dtype=torch.long, device=device),
        torch.as_tensor(matrix.indptr, dtype=torch.long, device=device),
        torch.as_tensor(matrix.data, dtype=torch.float32, device=device),
    )


def _vectorizer(minimum, maximum, ngram_range=(1, 1), max_df=1.0):
    return TfidfVectorizer(
        tokenizer=_identity,
        preprocessor=_identity,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=minimum,
        max_df=max_df,
        max_features=maximum,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )


def _neighbor_features(similarities, labels, classes, semantic=False):
    sim = similarities.float().clamp(0, 1)
    onehot = F.one_hot(labels.long(), classes).float()
    valid = sim.gt(0).unsqueeze(-1)
    onehot = onehot * valid
    weighted = sim.unsqueeze(-1) * onehot
    best = weighted.amax(1)
    top = sim[:, :1]
    features = [best, best - top]

    for k in (1, 3, 8, 16, 32):
        k = min(k, sim.size(1))
        v = onehot[:, :k]
        s = sim[:, :k].unsqueeze(-1)
        features.append(v.sum(1) / float(k))
        features.append((v * s).sum(1) / s.sum(1).clamp_min(1e-6))

    for scale in ((15.0, 35.0, 75.0) if semantic else (6.0, 15.0, 40.0)):
        weights = ((sim - top) * scale).exp() * sim.gt(0)
        vote = (onehot * weights.unsqueeze(-1)).sum(1)
        features.append(vote / weights.sum(1, keepdim=True).clamp_min(1e-6))

    for power in (2, 5):
        weights = sim.pow(power)
        vote = (onehot * weights.unsqueeze(-1)).sum(1)
        features.append(vote / weights.sum(1, keepdim=True).clamp_min(1e-6))

    features.append(top.expand(-1, classes))
    if sim.size(1) > 1:
        features.append((top - sim[:, 1:2]).expand(-1, classes))
    else:
        features.append(torch.zeros_like(best))
    features.append(onehot[:, 0] * top)
    features.append(onehot[:, 0] * top.square())
    return torch.stack(features, dim=-1)


class _Stacker(nn.Module):
    def __init__(self, feature_dim, classes):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(feature_dim, 48),
            nn.SiLU(),
            nn.Dropout(0.13),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.linear = nn.Linear(feature_dim, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(classes))
        self.cross = nn.Sequential(
            nn.Linear(feature_dim * classes, 32),
            nn.SiLU(),
            nn.Dropout(0.22),
            nn.Linear(32, classes),
        )
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        nn.init.zeros_(self.cross[-1].weight)
        nn.init.zeros_(self.cross[-1].bias)

    def forward(self, features, base):
        local = self.local(features).squeeze(-1)
        linear = self.linear(features).squeeze(-1)
        cross = self.cross(features.flatten(1))
        return base + local + linear + 0.40 * cross + self.bias


def _stack_inputs(logits, neighbors):
    features = []
    centered = []
    for z in logits:
        z = z.float()
        c = z - z.mean(1, keepdim=True)
        centered.append(c)
        p = z.softmax(1)
        maximum = z.amax(1, keepdim=True)
        top = z.topk(2, dim=1).values
        margin = top[:, :1] - top[:, 1:2]
        entropy = -(p * p.clamp_min(1e-7).log()).sum(1, keepdim=True)
        features.extend((
            c.unsqueeze(-1),
            (z - maximum).unsqueeze(-1),
            p.unsqueeze(-1),
            p.square().unsqueeze(-1),
            (p * margin).unsqueeze(-1),
            (p * entropy).unsqueeze(-1),
            z.eq(maximum).float().unsqueeze(-1),
        ))

    stacked = torch.stack(centered, dim=0)
    mean = stacked.mean(0)
    features.append(mean.unsqueeze(-1))
    features.append(stacked.std(0, unbiased=False).unsqueeze(-1))
    features.append(mean.softmax(1).unsqueeze(-1))
    if neighbors is not None:
        features.append(neighbors)
        features.append(neighbors * mean.softmax(1).unsqueeze(-1))

    base = 1.18 * mean
    return torch.cat(features, dim=-1), base


class Classifier:
    def __init__(self):
        self.models = {"cnn": [], "transformer": [], "sparse": []}
        self.stackers = []
        self.stack_families = []
        self.retrieval = None
        self.semantic_train = None
        self.context = None

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _encode(self, tokenized):
        n = len(tokenized)
        x = np.zeros((n, _LENGTH), dtype=np.int64)
        cases = np.zeros_like(x)
        gaps = np.zeros_like(x)
        lookup = self.vocab.get
        for i, item in enumerate(tokenized):
            words, flags, separators = item[:3]
            length = min(len(words), _LENGTH)
            x[i, :length] = [lookup(w, 1) for w in words[:length]]
            cases[i, :length] = flags[:length]
            gaps[i, :length] = separators[:length]
        return tuple(
            torch.from_numpy(a).to(self.device)
            for a in (x, cases, gaps)
        )

    def _sparse_features(self, tokenized, fitting=False):
        words = [item[0] for item in tokenized]
        styles = [item[4] for item in tokenized]
        strings = [" ".join(w) for w in words]
        if fitting:
            minimum = 2 if len(words) >= 1000 else 1
            self.word_vectorizer = _vectorizer(minimum, 225000, (1, 2))
            self.style_vectorizer = _vectorizer(minimum, 85000)
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=False,
                min_df=5 if len(words) >= 1000 else 1,
                max_features=165000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            word = self.word_vectorizer.fit_transform(words)
            style = self.style_vectorizer.fit_transform(styles)
            char = self.char_vectorizer.fit_transform(strings)
        else:
            word = self.word_vectorizer.transform(words)
            style = self.style_vectorizer.transform(styles)
            char = self.char_vectorizer.transform(strings)

        style.data *= np.float32(0.44)
        char.data *= np.float32(0.77)
        result = sp.hstack((word, char, style), format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    def _retrieval_features(self, tokenized, fitting=False):
        docs = [item[3] for item in tokenized]
        if fitting:
            minimum = 2 if len(docs) >= 1000 else 1
            max_df = 0.035 if len(docs) >= 1000 else 1.0
            self.retrieval_vectorizer = _vectorizer(
                minimum, 300000, (1, 2), max_df=max_df
            )
            matrix = self.retrieval_vectorizer.fit_transform(docs).tocsr()
            names = self.retrieval_vectorizer.get_feature_names_out()
            self.retrieval_scale = np.asarray(
                [0.68 if " " in name else 1.0 for name in names],
                dtype=np.float32,
            )
        else:
            matrix = self.retrieval_vectorizer.transform(docs).tocsr()

        matrix.data *= self.retrieval_scale[matrix.indices]
        matrix = normalize(matrix, norm="l2", copy=False)
        matrix.sort_indices()
        return matrix

    @torch.no_grad()
    def _semantic_vectors(self, x, fitting=False):
        chunks = []
        for ids in x.split(1024):
            weights = self.semantic_weights[ids].unsqueeze(-1)
            h = (self.context[ids] * weights).sum(1)
            h = h / weights.sum(1).clamp_min(1e-6)
            chunks.append(h)
        result = torch.cat(chunks, dim=0)
        if fitting:
            self.semantic_mean = result.mean(0, keepdim=True)
        return F.normalize(result - self.semantic_mean, dim=1)

    @torch.no_grad()
    def _semantic_neighbors(self, vectors, train_indices=None):
        n = self.semantic_train.size(0)
        k = min(_NEIGHBORS, max(1, n - 1))
        output = []
        batch = 256 if train_indices is not None else _INFER
        for start in range(0, len(vectors), batch):
            query = vectors[start:start + batch]
            sim = torch.mm(query, self.semantic_train.t())
            if train_indices is not None:
                rows = torch.arange(len(query), device=self.device)
                sim[rows, train_indices[start:start + batch]] = -1
            values, indices = sim.topk(k, dim=1)
            labels = self.reference_labels[indices]
            output.append(
                _neighbor_features(values, labels, self.classes, semantic=True)
            )
        return torch.cat(output, dim=0)

    @torch.no_grad()
    def _lexical_neighbors(self, matrix, train_indices=None, deadline=None):
        n = self.retrieval.shape[1]
        k = min(_NEIGHBORS, max(1, n - 1))
        outputs = []
        batch = 128 if train_indices is not None else _INFER
        for start in range(0, matrix.shape[0], batch):
            if deadline is not None and start % 2048 == 0:
                if _expired(self.device, deadline):
                    return None

            block = (matrix[start:start + batch] @ self.retrieval).tocsr()
            count = block.shape[0]
            sims = np.zeros((count, k), dtype=np.float32)
            ids = np.zeros((count, k), dtype=np.int64)

            for j in range(count):
                lo, hi = block.indptr[j:j + 2]
                values = block.data[lo:hi]
                columns = block.indices[lo:hi]
                if train_indices is not None:
                    values[columns == train_indices[start + j]] = -1.0
                if len(values) > k:
                    positions = np.argpartition(values, -k)[-k:]
                    threshold = values[positions].min()
                    above = np.flatnonzero(values > threshold)
                    equal = np.flatnonzero(values == threshold)
                    if len(above) + len(equal) > k:
                        equal = equal[np.argsort(columns[equal])[:k - len(above)]]
                    positions = np.concatenate((above, equal))
                else:
                    positions = np.arange(len(values))
                if len(positions):
                    positions = positions[
                        np.lexsort((columns[positions], -values[positions]))
                    ][:k]
                    m = len(positions)
                    sims[j, :m] = values[positions]
                    ids[j, :m] = columns[positions]

            sim_tensor = torch.from_numpy(sims).to(self.device)
            id_tensor = torch.from_numpy(ids).to(self.device)
            labels = self.reference_labels[id_tensor]
            outputs.append(_neighbor_features(sim_tensor, labels, self.classes))
        return torch.cat(outputs, dim=0)

    def _fit_sequence(
        self, model, encoded, y, train_idx, epochs, lr, deadline,
        transformer=False, smoothing=0.035,
    ):
        device = self.device
        x, cases, gaps = encoded
        if transformer:
            backbone = list(model.backbone.parameters())
            head = list(model.pool.parameters()) + list(model.head.parameters())
            groups = [
                {"params": backbone, "lr": lr},
                {"params": head, "lr": lr * 5.0},
            ]
            opt = _optimizer(groups, lr, device, 0.025)
            rates = (lr, lr * 5.0)
        else:
            opt = _optimizer(model.parameters(), lr, device, 0.015)
            rates = (lr,)

        steps_per_epoch = math.ceil(len(train_idx) / _BATCH)
        total = epochs * steps_per_epoch
        warmup = max(1, int(total * 0.075))
        average = _Average()
        step = 0
        completed = 0
        model.train()

        for epoch in range(epochs):
            permutation = train_idx[
                torch.randperm(len(train_idx), device=device)
            ]
            for idx in permutation.split(_BATCH):
                if step % 50 == 0 and _expired(device, deadline):
                    if completed >= 3:
                        average.apply(model)
                        model.eval()
                        return True
                    return False

                factor = _schedule(step, total, warmup)
                for group, rate in zip(opt.param_groups, rates):
                    group["lr"] = rate * factor

                opt.zero_grad(set_to_none=True)
                with _amp(device):
                    logits = model(x[idx], cases[idx], gaps[idx])
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=smoothing,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                step += 1

                if step >= total * 0.39 and step % 12 == 0:
                    average.update(model, 0.10)

            completed += 1

        average.apply(model)
        model.eval()
        return True

    def _new_cnn(self, subtable, nsub, context, variant):
        return _CNN(
            len(self.vocab) + 3,
            subtable,
            nsub,
            context,
            self.classes,
            variant,
        ).to(self.device)

    def _fit_cnn(
        self, encoded, y, train_idx, subtable, nsub,
        context, variant, deadline, weight=1.0,
    ):
        model = self._new_cnn(subtable, nsub, context, variant)
        success = self._fit_sequence(
            model,
            encoded,
            y,
            train_idx,
            epochs=9 if context is not None else 10,
            lr=0.0022 if variant % 2 else 0.0025,
            deadline=deadline,
            smoothing=0.025 if variant % 2 else 0.04,
        )
        if success:
            model.compact()
            self.models["cnn"].append((model, weight))
            return model
        return None

    def _pretrain(self, encoded, n, epochs, deadline):
        x, cases, gaps = encoded
        backbone = _Backbone(
            n, dim=192, layers=5, context=self.context,
        ).to(self.device)
        model = _MaskedLM(backbone).to(self.device)
        model.train()
        opt = _optimizer(model.parameters(), 0.0012, self.device, 0.025)
        batch = 192
        total = math.ceil(len(x) / batch) * epochs
        warmup = max(1, int(total * 0.065))
        step = 0
        completed = 0

        for epoch in range(epochs):
            indices = torch.randperm(len(x), device=self.device)
            for idx in indices.split(batch):
                if step % 40 == 0 and _expired(self.device, deadline):
                    return backbone if completed >= 4 else None
                opt.param_groups[0]["lr"] = 0.0012 * _schedule(
                    step, total, warmup, 0.07
                )
                opt.zero_grad(set_to_none=True)
                with _amp(self.device):
                    loss = model(x[idx], cases[idx], gaps[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
            completed += 1
        return backbone

    def _fit_transformer(
        self, encoded, y, train_idx, state, n, variant, deadline, weight=1.0,
    ):
        backbone = _Backbone(n, dim=192, layers=5).to(self.device)
        backbone.load_state_dict(state)
        model = _TransformerClassifier(
            backbone, self.classes, 0.32 if variant % 2 == 0 else 0.38
        ).to(self.device)
        success = self._fit_sequence(
            model,
            encoded,
            y,
            train_idx,
            epochs=7 if variant % 2 == 0 else 8,
            lr=0.00030 if variant % 2 == 0 else 0.00023,
            deadline=deadline,
            transformer=True,
            smoothing=0.025 if variant % 2 == 0 else 0.04,
        )
        if success:
            model.eval()
            self.models["transformer"].append((model, weight))
            return model
        return None

    def _fit_sparse(self, matrix, y, train_indices, variant, deadline, weight=1.0):
        batch = 512
        epochs = 8
        total = epochs * math.ceil(len(train_indices) / batch)
        rng = np.random.default_rng(self.seed + 9137 + variant * 197)
        model = _SparseNetwork(
            matrix.shape[1], self.classes, dim=96,
            dropout=0.36 if variant % 2 == 0 else 0.46,
        ).to(self.device)
        opt = _optimizer(model.parameters(), 0.0035, self.device, 0.015)
        average = _Average()
        completed = 0
        step = 0
        stop = False

        for epoch in range(epochs):
            permutation = rng.permutation(train_indices)
            model.train()
            for start in range(0, len(permutation), batch):
                if step % 40 == 0 and _expired(self.device, deadline):
                    stop = True
                    break
                idx = permutation[start:start + batch]
                inputs = _sparse_inputs(matrix[idx], self.device)
                target = y[torch.as_tensor(idx, device=self.device)]
                opt.param_groups[0]["lr"] = 0.0035 * _schedule(
                    step, total, max(1, total // 15), 0.075
                )
                opt.zero_grad(set_to_none=True)
                logits = model(*inputs)
                loss = F.cross_entropy(
                    logits, target, label_smoothing=0.025,
                )
                loss.backward()
                opt.step()
                step += 1
                if step >= total * 0.42 and step % 16 == 0:
                    average.update(model, 0.14)
            if stop:
                break
            completed += 1

        if completed >= 3:
            average.apply(model)
            model.eval()
            self.models["sparse"].append((model, weight))
            return model
        return None

    @torch.no_grad()
    def _sequence_logits(self, model, encoded, indices):
        x, cases, gaps = encoded
        outputs = []
        model.eval()
        for idx in indices.split(256):
            outputs.append(model(x[idx], cases[idx], gaps[idx]).float())
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def _sparse_logits(self, model, matrix, indices):
        outputs = []
        for start in range(0, len(indices), 1024):
            idx = indices[start:start + 1024]
            inputs = _sparse_inputs(matrix[idx], self.device)
            outputs.append(model(*inputs).float())
        return torch.cat(outputs, dim=0)

    def _fit_stackers(self, logits, neighbors, y, deadline):
        features, base = _stack_inputs(logits, neighbors)
        self.stack_mean = features.mean((0, 1), keepdim=True)
        self.stack_scale = features.std((0, 1), unbiased=False, keepdim=True)
        self.stack_scale = self.stack_scale.clamp_min(0.065)
        features = ((features - self.stack_mean) / self.stack_scale).clamp(-8, 8)
        features = features.detach()
        base = base.detach()

        for repeat in range(4):
            if _expired(self.device, deadline):
                break
            model = _Stacker(features.size(-1), self.classes).to(self.device)
            opt = _optimizer(model.parameters(), 0.0022, self.device, 0.035)
            epochs = 13 + (repeat % 2) * 3
            batch = 512
            total = epochs * math.ceil(len(y) / batch)
            step = 0
            average = _Average()
            completed = 0

            for epoch in range(epochs):
                if _expired(self.device, deadline):
                    break
                model.train()
                perm = torch.randperm(len(y), device=self.device)
                for idx in perm.split(batch):
                    opt.param_groups[0]["lr"] = 0.0022 * _schedule(
                        step, total, max(1, total // 12), 0.10
                    )
                    opt.zero_grad(set_to_none=True)
                    out = model(features[idx], base[idx])
                    loss = F.cross_entropy(out, y[idx], label_smoothing=0.006)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    step += 1
                    if step >= total * 0.38 and step % 8 == 0:
                        average.update(model, 0.14)
                completed += 1

            if completed >= 4:
                average.apply(model)
                model.eval()
                self.stackers.append(model)

    def _make_folds(self, labels, count):
        rng = np.random.default_rng(self.seed + 3761)
        folds = np.empty(len(labels), dtype=np.int64)
        for c in range(self.classes):
            idx = np.flatnonzero(labels == c)
            rng.shuffle(idx)
            folds[idx] = np.arange(len(idx)) % count
        return folds

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        self.deadline = started + 4070.0
        self.seed = int(seed)
        self.models = {"cnn": [], "transformer": [], "sparse": []}
        self.stackers = []
        self.stack_families = []
        self.retrieval = None
        self.semantic_train = None
        self.context = None
        self.use_lexical = False
        self.use_semantic = False

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.set_per_process_memory_fraction(0.86)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        self.classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.reference_labels = y
        full_np = np.arange(n, dtype=np.int64)
        full = torch.arange(n, device=self.device)

        tokenized = [_tokenize(text) for text in X_train]
        counts = Counter()
        for item in tokenized:
            counts.update(item[0])
        self.vocab = {
            word: i + 3 for i, (word, _) in enumerate(counts.most_common(110000))
        }
        frequencies = np.zeros(len(self.vocab) + 3, dtype=np.float32)
        for word, index in self.vocab.items():
            frequencies[index] = counts[word]
        del counts

        encoded = self._encode(tokenized)
        x = encoded[0]
        subtable, nsub = _make_subtable(self.vocab)
        subtable = subtable.to(self.device)

        self._fit_cnn(
            encoded, y, full, subtable, nsub, None, 0,
            min(self.deadline, started + 520.0), weight=0.85,
        )

        if self._remaining() > 300:
            self.context = _learn_context(
                x, frequencies, self.device,
                min(self.deadline - 240, time.monotonic() + 520),
                epochs=16,
            )

        if self._remaining() > 160:
            self._fit_cnn(
                encoded, y, full, subtable, nsub, self.context, 1,
                min(self.deadline - 100, time.monotonic() + 400),
                weight=1.55,
            )

        sparse_matrix = None
        if self._remaining() > 280:
            sparse_matrix = self._sparse_features(tokenized, fitting=True)
            self._fit_sparse(
                sparse_matrix, y, full_np, 0,
                min(self.deadline - 120, time.monotonic() + 350),
                weight=1.60,
            )

        retrieval_matrix = None
        if n >= 1000 and self._remaining() > 350:
            retrieval_matrix = self._retrieval_features(tokenized, fitting=True)
            self.retrieval = retrieval_matrix.transpose().tocsr()
            self.retrieval.sort_indices()
        del tokenized

        if self.context is not None and n >= 1000:
            freq = torch.as_tensor(
                frequencies, dtype=torch.float32, device=self.device
            )
            relative = freq / freq.sum().clamp_min(1)
            self.semantic_weights = (
                (0.0003 / (relative + 0.0003)).sqrt()
                * (freq / (freq + 4.0)).sqrt()
            )
            self.semantic_weights[:3] = 0
            self.semantic_train = self._semantic_vectors(x, fitting=True)

        n_lm = min(36864, len(self.vocab) + 3)
        pretrained = None
        if n_lm > 3 and self._remaining() > 420:
            available = self._remaining()
            pretrain_budget = min(1270.0, available * 0.43)
            backbone = self._pretrain(
                encoded, n_lm, 30, time.monotonic() + pretrain_budget,
            )
            if backbone is not None:
                pretrained = {
                    key: value.detach().clone()
                    for key, value in backbone.state_dict().items()
                }
                del backbone
                if self._remaining() > 100:
                    self._fit_transformer(
                        encoded, y, full, pretrained, n_lm, 0,
                        min(self.deadline - 60, time.monotonic() + 300),
                        weight=1.60,
                    )

        neighbor_parts = []
        if retrieval_matrix is not None and self._remaining() > 260:
            lexical = self._lexical_neighbors(
                retrieval_matrix, full_np,
                deadline=min(self.deadline - 160, time.monotonic() + 300),
            )
            if lexical is not None:
                self.use_lexical = True
                neighbor_parts.append(lexical)
        del retrieval_matrix

        if self.semantic_train is not None and self._remaining() > 170:
            semantic = self._semantic_neighbors(self.semantic_train, full)
            self.use_semantic = True
            neighbor_parts.append(semantic)

        neighbors = torch.cat(neighbor_parts, dim=-1) if neighbor_parts else None
        del neighbor_parts

        oof = {}
        masks = {}
        for family in ("cnn", "transformer", "sparse"):
            oof[family] = torch.zeros(
                (n, self.classes), dtype=torch.float32, device=self.device
            )
            masks[family] = np.zeros(n, dtype=bool)

        if n >= 2000 and self._remaining() > 180:
            fold_count = 5
            folds = self._make_folds(labels, fold_count)
            for fold in range(fold_count):
                if self._remaining() < 100:
                    break

                train_np = np.flatnonzero(folds != fold)
                valid_np = np.flatnonzero(folds == fold)
                train_idx = torch.as_tensor(train_np, device=self.device)
                valid_idx = torch.as_tensor(valid_np, device=self.device)
                variant = fold + 2

                if self._remaining() > 85:
                    model = self._fit_cnn(
                        encoded, y, train_idx, subtable, nsub,
                        self.context, variant,
                        min(self.deadline - 55, time.monotonic() + 310),
                        weight=0.82,
                    )
                    if model is not None:
                        oof["cnn"][valid_idx] = self._sequence_logits(
                            model, encoded, valid_idx
                        )
                        masks["cnn"][valid_np] = True

                if pretrained is not None and self._remaining() > 90:
                    model = self._fit_transformer(
                        encoded, y, train_idx, pretrained, n_lm, variant,
                        min(self.deadline - 55, time.monotonic() + 260),
                        weight=0.85,
                    )
                    if model is not None:
                        oof["transformer"][valid_idx] = self._sequence_logits(
                            model, encoded, valid_idx
                        )
                        masks["transformer"][valid_np] = True

                if sparse_matrix is not None and self._remaining() > 85:
                    model = self._fit_sparse(
                        sparse_matrix, y, train_np, variant,
                        min(self.deadline - 50, time.monotonic() + 240),
                        weight=0.82,
                    )
                    if model is not None:
                        oof["sparse"][valid_idx] = self._sparse_logits(
                            model, sparse_matrix, valid_np
                        )
                        masks["sparse"][valid_np] = True

        eligible = [
            family for family in ("cnn", "transformer", "sparse")
            if masks[family].sum() >= min(8000, max(1000, n // 6))
        ]
        if eligible:
            valid = np.ones(n, dtype=bool)
            for family in eligible:
                valid &= masks[family]

            if valid.sum() >= min(8000, max(1000, n // 6)):
                idx = torch.as_tensor(np.flatnonzero(valid), device=self.device)
                self.stack_families = eligible
                self._fit_stackers(
                    [oof[family][idx] for family in eligible],
                    neighbors[idx] if neighbors is not None else None,
                    y[idx],
                    min(self.deadline - 8, time.monotonic() + 100),
                )

        del oof, masks, neighbors

        if self._remaining() > 160:
            self._fit_cnn(
                encoded, y, full, subtable, nsub, self.context, 7,
                min(self.deadline - 15, time.monotonic() + 330),
                weight=1.45,
            )

        if pretrained is not None and self._remaining() > 120:
            self._fit_transformer(
                encoded, y, full, pretrained, n_lm, 1,
                min(self.deadline - 12, time.monotonic() + 280),
                weight=1.50,
            )

        if sparse_matrix is not None and self._remaining() > 100:
            self._fit_sparse(
                sparse_matrix, y, full_np, 9,
                min(self.deadline - 10, time.monotonic() + 240),
                weight=1.35,
            )

        del sparse_matrix, pretrained, subtable
        if not self.stackers:
            self.use_lexical = False
            self.use_semantic = False
        if not self.use_lexical:
            self.retrieval = None
        if not self.use_semantic:
            self.semantic_train = None
            self.context = None

        for family in self.models.values():
            for model, _ in family:
                model.eval()
                model.zero_grad(set_to_none=True)

        for model in self.stackers:
            model.eval()
            model.zero_grad(set_to_none=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.empty_cache()

        return self

    @torch.inference_mode()
    def _family_scores(self, encoded, sparse_inputs):
        outputs = {}
        x, cases, gaps = encoded
        for family, models in self.models.items():
            if not models:
                continue
            score = torch.zeros(
                (len(x), self.classes), dtype=torch.float32, device=self.device
            )
            total = 0.0
            for model, weight in models:
                if family == "sparse":
                    logits = model(*sparse_inputs)
                else:
                    logits = model(x, cases, gaps)
                score.add_(logits.float(), alpha=weight)
                total += weight
            outputs[family] = score / total
        return outputs

    @torch.inference_mode()
    def _combine(self, scores, neighbors):
        weights = {"cnn": 1.15, "transformer": 1.35, "sparse": 0.95}
        plain = None
        total = 0.0
        for family, logits in scores.items():
            value = weights[family] * (logits - logits.mean(1, keepdim=True))
            plain = value if plain is None else plain + value
            total += weights[family]
        plain = plain / total

        if not self.stackers:
            return plain

        features, base = _stack_inputs(
            [scores[family] for family in self.stack_families], neighbors
        )
        features = (
            (features - self.stack_mean) / self.stack_scale
        ).clamp(-8, 8)
        stacked = torch.zeros_like(base)
        for model in self.stackers:
            stacked.add_(model(features, base))
        stacked = stacked / len(self.stackers)
        stacked = stacked - stacked.mean(1, keepdim=True)
        return 0.80 * stacked + 0.20 * plain * 1.35

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        results = []
        empty = (["<empty>"], [1], [1], ["<empty>"], ["L0"])
        for start in range(0, n, 512):
            texts = X[start:start + 512]
            tokenized = [_tokenize(text) for text in texts]
            actual = len(tokenized)
            padding = (-actual) % _INFER
            if padding:
                tokenized.extend([empty] * padding)

            encoded = self._encode(tokenized)
            sparse = None
            retrieval_matrix = None
            if self.models["sparse"]:
                sparse = self._sparse_features(tokenized)
            if self.use_lexical:
                retrieval_matrix = self._retrieval_features(tokenized)

            batch_results = []
            for offset in range(0, len(tokenized), _INFER):
                end = offset + _INFER
                batch_encoded = tuple(a[offset:end] for a in encoded)
                sparse_inputs = None
                if sparse is not None:
                    sparse_inputs = _sparse_inputs(sparse[offset:end], self.device)

                scores = self._family_scores(batch_encoded, sparse_inputs)
                parts = []
                if self.use_lexical:
                    parts.append(
                        self._lexical_neighbors(retrieval_matrix[offset:end])
                    )
                if self.use_semantic:
                    vectors = self._semantic_vectors(batch_encoded[0])
                    parts.append(self._semantic_neighbors(vectors))
                neighbors = torch.cat(parts, dim=-1) if parts else None
                combined = self._combine(scores, neighbors)
                batch_results.append(combined.argmax(1))

            results.append(torch.cat(batch_results)[:actual].cpu().numpy())

        return np.concatenate(results).astype(np.int64, copy=False)
