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
_PIECES = 24
_BATCH = 256
_INFER = 32
_CLASSES = 4


def _identity(x):
    return x


def _tokenize(text):
    text = str(text)
    for old, new in (
        ("&amp;", " & "),
        ("&quot;", '"'),
        ("&apos;", "'"),
        ("&#39;", "'"),
        ("#39;", "'"),
        ("&#36;", "$"),
        ("#36;", "$"),
        ("&nbsp;", " "),
        ("’", "'"),
        ("‘", "'"),
        ("“", '"'),
        ("”", '"'),
    ):
        text = text.replace(old, new)

    words = []
    shapes = []
    gaps = []
    start = -1
    previous = 0

    for i, c in enumerate(text + " "):
        if c.isalnum():
            if start < 0:
                start = i
            continue

        if start >= 0:
            raw = text[start:i]
            length = len(raw)
            gap = text[previous:start][:12]
            gaps.append(gap)

            if raw.isdigit():
                kind = 4
                if length == 4 and raw[:2] in ("19", "20"):
                    word = raw
                elif length <= 2:
                    word = "<num" + str(length) + ">"
                else:
                    word = "<num>"
            else:
                word = raw.lower()
                if raw.isupper() and length > 1:
                    kind = 3
                elif raw[0].isupper():
                    kind = 2
                elif any(ch.isdigit() for ch in raw):
                    kind = 5
                else:
                    kind = 1

            words.append(word)
            shapes.append(kind + 7 * min(length - 1, 11))
            previous = i
            start = -1

        if c in "$%":
            gaps.append(text[previous:i][:12])
            words.append(c)
            shapes.append(6)
            previous = i + 1

    if not words:
        return ["<empty>"], [1], ["", ""]

    gaps.append(text[previous:][:12])
    return words, shapes, gaps


def _pieces(word):
    w = "^" + word[:32] + "$"
    result = []
    for n in (3, 4, 5):
        result.extend(w[i:i + n] for i in range(len(w) - n + 1))
    if len(result) > _PIECES:
        result = result[:12] + result[-12:]
    return result


def _subword_table(vocab):
    counts = Counter()
    for word in vocab:
        counts.update(_pieces(word))

    mapping = {
        piece: i + 1
        for i, (piece, count) in enumerate(counts.most_common(100000))
        if count >= 2
    }
    del counts

    table = np.zeros((len(vocab) + 3, _PIECES), dtype=np.int32)
    for word, index in vocab.items():
        ids = [mapping[p] for p in _pieces(word) if p in mapping]
        table[index, :len(ids)] = ids

    return torch.from_numpy(table), len(mapping) + 1


def _schedule(step, total, warmup, floor=0.065):
    if step < warmup:
        return max(0.01, (step + 1) / max(1, warmup))
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * (0.5 + 0.5 * math.cos(math.pi * t))


def _optimizer(params, lr, device, decay=0.015):
    return torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.98),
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


def _embedding(n, dim, std):
    layer = nn.Embedding(n, dim, padding_idx=0)
    nn.init.normal_(layer.weight, std=std)
    with torch.no_grad():
        layer.weight[0].zero_()
    return layer


class _Average:
    def __init__(self):
        self.values = None

    @torch.no_grad()
    def update(self, model, rate=0.15):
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


class _Context(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.center = _embedding(n, dim, 0.045)
        self.context = _embedding(n, dim, 0.045)

    def forward(self, center, positive, negative):
        a = self.center(center)
        b = self.context(positive)
        c = self.context(negative)
        pos = torch.bmm(b, a.unsqueeze(-1)).squeeze(-1).float()
        neg = torch.bmm(
            a.reshape(-1, 64, a.size(-1)),
            c.transpose(1, 2),
        ).float()

        valid = positive.ne(0)
        p = -(F.logsigmoid(pos) * valid).sum(1)
        p = p / valid.sum(1).clamp_min(1)
        q = -F.logsigmoid(-neg).mean(2).reshape(-1)
        return (p + 5.0 * q).mean()


def _learn_context(x, frequencies, device, deadline, epochs=17):
    n = len(frequencies)
    model = _Context(n, 192).to(device)
    opt = _optimizer(model.parameters(), 0.005, device, 0.004)

    freq = torch.as_tensor(frequencies, device=device, dtype=torch.float32)
    freq[:3] = 0.0
    if float(freq.sum()) == 0:
        return None

    relative = freq / freq.sum()
    ratio = 0.0004 / relative.clamp_min(1e-12)
    keep = (ratio.sqrt() + ratio).clamp_max(1.0)
    keep[:3] = 0.0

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
        retained = torch.rand(x.shape, device=device) < keep[x]
        order = (positions + (~retained).long() * _LENGTH).argsort(1)
        packed = (x * retained).gather(1, order)
        centers = packed.flatten().nonzero().flatten()
        centers = centers[torch.randperm(centers.numel(), device=device)]
        batches = centers.numel() // batch
        if batches == 0:
            break

        padded = F.pad(packed, (6, 6))
        width = padded.size(1)
        flat = padded.flatten()

        for j in range(batches):
            if steps % 80 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    stop = True
                    break

            idx = centers[j * batch:(j + 1) * batch]
            location = (
                torch.div(idx, _LENGTH, rounding_mode="floor") * width
                + idx.remainder(_LENGTH) + 6
            )
            center = flat[location]
            positive = flat[location[:, None] + offsets]
            radius = torch.randint(2, 7, (batch, 1), device=device)
            positive = positive.masked_fill(offsets.abs() > radius, 0)

            negative = torch.searchsorted(
                cdf, torch.rand((batch // 64, 128), device=device)
            ).clamp_max(n - 1)

            progress = (epoch + j / batches) / epochs
            lr = 0.005 * (1.0 - 0.87 * progress)
            opt.param_groups[0]["lr"] = lr * min(1.0, (steps + 1) / 140)
            opt.zero_grad(set_to_none=True)
            with _amp(device):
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
        a = F.normalize(a - a[3:].mean(0, keepdim=True), dim=1)
        b = F.normalize(b - b[3:].mean(0, keepdim=True), dim=1)
        result = F.normalize(a + 0.65 * b, dim=1) * math.sqrt(a.size(1))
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
        attention = self.attention(h).float().masked_fill(~valid, -1e4)
        weighted = (attention.softmax(1) * h).sum(1)
        return torch.cat((mean, maximum, weighted), -1)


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


class _TextNetwork(nn.Module):
    def __init__(self, n, ngap, subtable, nsub, context, variant):
        super().__init__()
        self.variant = variant
        self.use_style = variant != 0
        self.recurrent = variant == 3
        dim = 192

        self.word = _embedding(n, 128, 0.09)
        self.sub = _embedding(nsub, 64, 0.09)
        self.shape = _embedding(85, 24, 0.10)
        self.gap = _embedding(ngap, 24, 0.12)
        self.register_buffer("subtable", subtable, persistent=False)
        self.register_buffer("lexicon", None, persistent=False)
        self.register_buffer("context", context, persistent=False)
        self.has_context = context is not None

        self.lexical_norm = nn.LayerNorm(192)
        if self.has_context:
            self.context_projection = nn.Linear(context.size(1), 128, bias=False)

        lexical_dim = 192 + (128 if self.has_context else 0)
        self.input = nn.Linear(
            lexical_dim + 24 + (48 if self.use_style else 0), dim
        )
        self.input_norm = nn.LayerNorm(dim)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, dim) * 0.035)

        if variant == 0:
            kernels = ((3, 1), (3, 1), (3, 2))
        elif variant == 1:
            kernels = ((5, 1), (3, 1), (3, 1))
        elif variant == 2:
            kernels = ((3, 1), (5, 1), (3, 2), (3, 1))
        elif variant == 3:
            kernels = ((3, 1),)
        else:
            kernels = ((3, 1), (3, 2), (3, 3), (3, 1))

        self.blocks = nn.ModuleList(
            _ConvBlock(dim, k, d, 0.15) for k, d in kernels
        )
        if self.recurrent:
            self.rnn = nn.GRU(
                dim, dim // 2, batch_first=True, bidirectional=True
            )
            self.rnn_norm = nn.LayerNorm(dim)

        self.final_norm = nn.LayerNorm(dim)
        self.pool = _Pool(dim)

        if self.use_style:
            self.style = nn.Sequential(
                nn.Conv1d(72, 80, 3, padding=1),
                nn.GELU(),
                nn.Conv1d(80, 80, 5, padding=2),
                nn.GELU(),
            )
            self.style_norm = nn.LayerNorm(160)

        self.head = nn.Sequential(
            nn.LayerNorm(3 * dim + (160 if self.use_style else 0)),
            nn.Dropout(0.34),
            nn.Linear(3 * dim + (160 if self.use_style else 0), 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, _CLASSES),
        )
        self.word_dropout = 0.15 if self.has_context else 0.09

    def lexical(self, x):
        word = self.word(x)
        pieces = self.subtable[x].long()
        scale = pieces.ne(0).sum(-1, keepdim=True).clamp_min(1).float().rsqrt()
        sub = self.sub(pieces).sum(-2) * scale

        if self.training:
            keep = torch.rand(x.shape, device=x.device).ge(self.word_dropout)
            word = word * keep.unsqueeze(-1)
            sub = F.dropout(sub, 0.12, True)

        h = self.lexical_norm(torch.cat((word, sub), -1))
        if self.has_context:
            c = self.context_projection(self.context[x])
            if self.training:
                c = F.dropout(c, 0.13, True)
            h = torch.cat((h, c), -1)
        return h

    @torch.no_grad()
    def compact(self):
        self.eval()
        device = self.word.weight.device
        chunks = []
        for ids in torch.arange(
            self.word.num_embeddings, device=device
        ).split(4096):
            chunks.append(self.lexical(ids).float())
        self.lexicon = torch.cat(chunks)
        self.word = None
        self.sub = None
        self.subtable = None
        self.lexical_norm = None
        if self.has_context:
            self.context = None
            self.context_projection = None

    def forward(self, x, shapes, before, after):
        mask = x.ne(0)
        valid = mask.unsqueeze(-1)
        if self.lexicon is None:
            lexical = self.lexical(x)
        else:
            lexical = self.lexicon[x]

        shape = self.shape(shapes)
        if self.use_style:
            style = torch.cat(
                (shape, self.gap(before), self.gap(after)), -1
            )
            h = torch.cat((lexical, style), -1)
        else:
            h = torch.cat((lexical, shape), -1)

        h = self.input_norm(self.input(h) + self.position)
        if self.training:
            h = F.dropout1d(h.transpose(1, 2), 0.14, True).transpose(1, 2)
            keep = torch.rand(x.shape, device=x.device).ge(0.055)
            h = h * keep.unsqueeze(-1)

        h = h * valid
        for block in self.blocks:
            h = block(h, valid)

        if self.recurrent:
            z, _ = self.rnn(self.rnn_norm(h) * valid)
            h = h + z

        pooled = self.pool(self.final_norm(h), mask)

        if self.use_style:
            z = self.style((style * valid).transpose(1, 2)).transpose(1, 2)
            z = z.float()
            mean = (z * valid).sum(1) / valid.sum(1).clamp_min(1)
            maximum = z.masked_fill(~valid, -1e4).amax(1)
            s = self.style_norm(torch.cat((mean, maximum), -1))
            pooled = torch.cat((pooled, F.dropout(s, 0.2, self.training)), -1)

        return self.head(pooled)


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.ff1 = nn.Linear(dim, dim * 4)
        self.ff2 = nn.Linear(dim * 4, dim)
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = dropout

    def forward(self, h, mask):
        batch, length, dim = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(
            batch, length, 3, self.heads, dim // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        z = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        z = z.transpose(1, 2).reshape(batch, length, dim)
        h = h + self.dropout(self.out(z))
        z = self.ff2(self.dropout(F.gelu(self.ff1(self.norm2(h)))))
        return h + self.dropout(z)


class _Backbone(nn.Module):
    def __init__(self, n, ngap, dim=256, layers=4, dropout=0.12):
        super().__init__()
        self.n = n
        self.dim = dim
        self.word = _embedding(n, dim, 0.035)
        self.shape = _embedding(85, dim, 0.011)
        self.gap = _embedding(ngap, dim, 0.012)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, dim) * 0.018)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            _AttentionBlock(dim, 4, dropout) for _ in range(layers)
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x, shapes, before, after):
        x = x.masked_fill(x >= self.n, 1)
        mask = x.ne(0)[:, None, None, :]
        h = (
            self.word(x)
            + self.shape(shapes)
            + self.gap(before)
            + 0.5 * self.gap(after)
            + self.position
        )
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

    def forward(self, x, shapes, before, after):
        batch, length = x.shape
        n = self.backbone.n
        x = x.masked_fill(x >= n, 1)
        valid = x.ge(3)
        scores = torch.rand(x.shape, device=x.device).masked_fill(~valid, 2.0)
        count = min(15, length)
        selected = scores.topk(count, dim=1, largest=False).indices
        target = x.gather(1, selected)
        rows = torch.arange(batch, device=x.device)[:, None]

        num_mask = (valid.sum(1, keepdim=True).float() * 0.235).round()
        active = (
            torch.arange(count, device=x.device)[None, :] < num_mask.clamp_min(1)
        ) & target.ge(3)

        random = torch.rand((batch, count), device=x.device)
        replacement = torch.randint(3, n, (batch, count), device=x.device)
        replacement = torch.where(random < 0.81, 2, replacement)
        change = active & random.lt(0.92)

        corrupted = x.clone()
        corrupted[rows, selected] = torch.where(change, replacement, target)
        corrupted_shape = shapes.clone()
        corrupted_shape[rows, selected] = torch.where(
            change, 0, shapes[rows, selected]
        )

        h = self.backbone(corrupted, corrupted_shape, before, after)
        h = self.transform(h[rows, selected]).reshape(-1, h.size(-1))
        logits = F.linear(h, self.backbone.word.weight, self.bias)
        target = target.masked_fill(~active, -100)
        loss = F.cross_entropy(
            logits, target.reshape(-1), ignore_index=-100, reduction="sum"
        )
        return loss / active.sum().clamp_min(1)


class _TransformerClassifier(nn.Module):
    def __init__(self, backbone, dropout):
        super().__init__()
        self.backbone = backbone
        dim = backbone.dim
        self.pool = _Pool(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Dropout(dropout),
            nn.Linear(3 * dim, 256),
            nn.GELU(),
            nn.Dropout(0.24),
            nn.Linear(256, _CLASSES),
        )

    def forward(self, x, shapes, before, after):
        mask = x.ne(0)
        if self.training:
            drop = torch.rand(x.shape, device=x.device) < 0.065
            x = x.masked_fill(drop & mask, 1)
            shapes = shapes.masked_fill(drop, 0)
        h = self.backbone(x, shapes, before, after)
        return self.head(self.pool(h, mask))


class _SparseNetwork(nn.Module):
    def __init__(self, n_features, dim, dropout):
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
            nn.Dropout(0.22),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(128, _CLASSES),
        )
        self.direct = nn.Linear(dim, _CLASSES)

    def forward(self, indices, offsets, values):
        values = F.dropout(values, self.dropout, self.training)
        h = self.embedding(indices, offsets, per_sample_weights=values)
        return self.output(h) + self.direct(h)


def _sparse_inputs(matrix, device):
    matrix = matrix.tocsr()
    return (
        torch.as_tensor(matrix.indices, dtype=torch.long, device=device),
        torch.as_tensor(matrix.indptr, dtype=torch.long, device=device),
        torch.as_tensor(matrix.data, dtype=torch.float32, device=device),
    )


class _Fusion(nn.Module):
    def __init__(self, families):
        super().__init__()
        self.register_buffer(
            "prior", torch.tensor(families, dtype=torch.float32)
        )
        self.log_scale = nn.Parameter(torch.zeros(len(families)))
        self.bias = nn.Parameter(torch.zeros(_CLASSES))
        self.correction = nn.Parameter(torch.zeros(_CLASSES, _CLASSES))
        self.retrieval = nn.Parameter(torch.tensor([0.12, 0.10, 0.08, 0.08]))
        self.temperature = nn.Parameter(torch.tensor(0.0))

    def forward(self, logits, neighbors):
        centered = logits - logits.mean(-1, keepdim=True)
        weights = self.prior * self.log_scale.exp()
        weights = weights / weights.sum().clamp_min(1e-6)
        base = (centered * weights[None, :, None]).sum(1)
        result = base * self.temperature.exp()
        result = result + F.linear(base, self.correction)
        result = result + self.bias
        if neighbors is not None:
            result = result + (neighbors * self.retrieval[None, :, None]).sum(1)
        return result

    def penalty(self):
        return (
            0.0020 * self.log_scale.square().sum()
            + 0.0030 * self.bias.square().sum()
            + 0.0120 * self.correction.square().sum()
            + 0.0020 * self.retrieval.square().sum()
            + 0.0008 * self.temperature.square()
        )


class Classifier:
    def __init__(self):
        self.families = []
        self.fusion = None
        self.retrieval_matrix = None
        self.word_vectorizer = None
        self.char_vectorizer = None

    def _time_left(self):
        return self.deadline - time.monotonic()

    def _expired(self, deadline):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.monotonic() >= deadline

    def _encode(self, tokenized):
        n = len(tokenized)
        arrays = [
            np.zeros((n, _LENGTH), dtype=np.int64) for _ in range(4)
        ]
        x, shapes, before, after = arrays
        word_lookup = self.vocab.get
        gap_lookup = self.gaps.get

        for i, (words, flags, gaps) in enumerate(tokenized):
            length = min(len(words), _LENGTH)
            x[i, :length] = [word_lookup(w, 1) for w in words[:length]]
            shapes[i, :length] = flags[:length]
            ids = [gap_lookup(g, 1) for g in gaps[:length + 1]]
            before[i, :length] = ids[:length]
            after[i, :length] = ids[1:length + 1]

        return tuple(torch.from_numpy(a).to(self.device) for a in arrays)

    def _fit_classifier(
        self, model, data, y, train_ids, epochs, lr, deadline,
        transformer=False, smoothing=0.035,
    ):
        if transformer:
            groups = [
                {"params": list(model.backbone.parameters()), "lr": lr},
                {
                    "params": (
                        list(model.pool.parameters()) + list(model.head.parameters())
                    ),
                    "lr": lr * 5.0,
                },
            ]
            opt = _optimizer(groups, lr, self.device, 0.025)
            base_lrs = [lr, lr * 5.0]
        else:
            opt = _optimizer(model.parameters(), lr, self.device)
            base_lrs = [lr]

        steps_per_epoch = math.ceil(len(train_ids) / _BATCH)
        total = epochs * steps_per_epoch
        warmup = max(1, int(total * 0.075))
        average = _Average()
        completed = 0
        step = 0
        model.train()

        for epoch in range(epochs):
            permutation = train_ids[
                torch.randperm(len(train_ids), device=self.device)
            ]
            for idx in permutation.split(_BATCH):
                if step % 40 == 0 and self._expired(deadline):
                    if completed >= 2:
                        average.apply(model)
                        model.eval()
                        return True
                    return False

                factor = _schedule(step, total, warmup)
                for group, base in zip(opt.param_groups, base_lrs):
                    group["lr"] = base * factor

                opt.zero_grad(set_to_none=True)
                inputs = tuple(a[idx] for a in data)
                with _amp(self.device):
                    logits = model(*inputs)
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=smoothing
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                step += 1

                if step >= total * 0.38 and step % 10 == 0:
                    average.update(model, 0.105)

            completed += 1

        average.apply(model)
        model.eval()
        return True

    @torch.no_grad()
    def _validation_logits(self, model, data, ids):
        outputs = []
        model.eval()
        for idx in ids.split(256):
            inputs = tuple(a[idx] for a in data)
            outputs.append(model(*inputs).float())
        return torch.cat(outputs)

    def _register(self, kind, model, validation, weight):
        self.families.append({
            "kind": kind,
            "models": [model],
            "validation": validation,
            "weight": weight,
        })
        return self.families[-1]

    def _fit_text_family(
        self, data, y, train, valid, all_ids, subtable, nsub,
        context, variant, deadline, repeats=2,
    ):
        family = None
        for repeat in range(repeats):
            if repeat and deadline - time.monotonic() < 25:
                break

            model = _TextNetwork(
                len(self.vocab) + 3,
                len(self.gaps) + 2,
                subtable,
                nsub,
                context,
                variant,
            ).to(self.device)

            ids = train if repeat == 0 else all_ids
            success = self._fit_classifier(
                model, data, y, ids,
                epochs=9 if context is not None else 10,
                lr=0.0021 if variant in (2, 3) else 0.0025,
                deadline=deadline,
                smoothing=0.030 if variant % 2 else 0.040,
            )
            if not success:
                del model
                break

            model.compact()
            if repeat == 0:
                validation = self._validation_logits(model, data, valid)
                family = self._register(
                    "text", model, validation,
                    1.15 if context is not None else 0.85,
                )
            else:
                family["models"].append(model)
        return family

    def _pretrain(
        self, data, n, context, epochs, deadline, layers=4
    ):
        backbone = _Backbone(
            n, len(self.gaps) + 2, dim=256, layers=layers
        ).to(self.device)

        if context is not None:
            with torch.no_grad():
                projection = torch.randn(
                    context.size(1), backbone.dim, device=self.device
                ) / math.sqrt(context.size(1))
                initial = context[:n] @ projection
                initial = F.normalize(initial, dim=1) * math.sqrt(backbone.dim)
                backbone.word.weight[3:].mul_(0.60)
                backbone.word.weight[3:].add_(initial[3:], alpha=0.027)

        model = _MaskedLM(backbone).to(self.device)
        opt = _optimizer(model.parameters(), 0.0012, self.device, 0.025)
        batch = 192
        total = math.ceil(len(data[0]) / batch) * epochs
        warmup = max(1, int(total * 0.07))
        step = 0
        completed = 0
        model.train()

        for epoch in range(epochs):
            indices = torch.randperm(len(data[0]), device=self.device)
            for idx in indices.split(batch):
                if step % 32 == 0 and self._expired(deadline):
                    return backbone if completed >= 4 else None
                opt.param_groups[0]["lr"] = 0.0012 * _schedule(
                    step, total, warmup, 0.075
                )
                opt.zero_grad(set_to_none=True)
                inputs = tuple(a[idx] for a in data)
                with _amp(self.device):
                    loss = model(*inputs)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
            completed += 1

        return backbone

    def _fit_transformer_family(
        self, data, y, train, valid, all_ids, context, n,
        epochs, deadline, layers=4, repeats=3,
    ):
        available = deadline - time.monotonic()
        if available < 110 or n <= 3:
            return

        pretrain_end = min(
            deadline - 85,
            time.monotonic() + 0.72 * available,
        )
        backbone = self._pretrain(
            data, n, context, epochs, pretrain_end, layers
        )
        if backbone is None:
            return

        state = {
            key: value.detach().clone()
            for key, value in backbone.state_dict().items()
        }
        family = None

        for repeat in range(repeats):
            if deadline - time.monotonic() < 28:
                break
            if repeat:
                backbone = _Backbone(
                    n, len(self.gaps) + 2, dim=256, layers=layers
                ).to(self.device)
                backbone.load_state_dict(state)

            model = _TransformerClassifier(
                backbone, 0.32 if repeat != 1 else 0.39
            ).to(self.device)
            ids = train if repeat == 0 else all_ids
            success = self._fit_classifier(
                model, data, y, ids,
                epochs=7 if repeat != 1 else 8,
                lr=0.00030 if repeat != 1 else 0.000235,
                deadline=deadline,
                transformer=True,
                smoothing=0.030 if repeat != 1 else 0.045,
            )
            if not success:
                break
            if repeat == 0:
                validation = self._validation_logits(model, data, valid)
                family = self._register("text", model, validation, 1.65)
            else:
                family["models"].append(model)

    def _sparse_features(self, documents, raw, fitting=False):
        if fitting:
            minimum = 2 if len(documents) >= 1000 else 1
            self.word_vectorizer = TfidfVectorizer(
                tokenizer=_identity,
                preprocessor=_identity,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                min_df=minimum,
                max_features=220000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            word = self.word_vectorizer.fit_transform(documents)
        else:
            word = self.word_vectorizer.transform(documents)

        if fitting:
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                lowercase=False,
                min_df=4 if len(documents) >= 1000 else 1,
                max_features=205000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            if len(raw) > 36000:
                rng = np.random.default_rng(self.seed + 511)
                ids = rng.choice(len(raw), 36000, replace=False)
                self.char_vectorizer.fit([raw[i] for i in ids])
                chunks = []
                for i in range(0, len(raw), 4096):
                    chunks.append(self.char_vectorizer.transform(raw[i:i + 4096]))
                char = sp.vstack(chunks, format="csr")
                del chunks
            else:
                char = self.char_vectorizer.fit_transform(raw)
        else:
            char = self.char_vectorizer.transform(raw)

        char.data *= np.float32(0.88)
        result = sp.hstack((word, char), format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    @torch.no_grad()
    def _sparse_validation(self, model, matrix, ids):
        outputs = []
        model.eval()
        for i in range(0, len(ids), 512):
            inputs = _sparse_inputs(matrix[ids[i:i + 512]], self.device)
            outputs.append(model(*inputs).float())
        return torch.cat(outputs)

    def _fit_sparse(self, documents, raw, y, train, valid, all_ids, deadline):
        matrix = self._sparse_features(documents, raw, fitting=True)
        train_np = train.cpu().numpy()
        valid_np = valid.cpu().numpy()
        all_np = all_ids.cpu().numpy()
        batch = 512
        epochs = 9
        rng = np.random.default_rng(self.seed + 9137)
        family = None

        for repeat in range(3):
            if deadline - time.monotonic() < 20:
                break
            ids = train_np if repeat == 0 else all_np
            total = math.ceil(len(ids) / batch) * epochs
            model = _SparseNetwork(
                matrix.shape[1], 128, (0.37, 0.45, 0.33)[repeat]
            ).to(self.device)
            opt = _optimizer(model.parameters(), 0.0035, self.device)
            average = _Average()
            completed = 0
            step = 0
            stop = False

            for epoch in range(epochs):
                permutation = rng.permutation(ids)
                model.train()
                for start in range(0, len(ids), batch):
                    if step % 32 == 0 and self._expired(deadline):
                        stop = True
                        break
                    idx = permutation[start:start + batch]
                    inputs = _sparse_inputs(matrix[idx], self.device)
                    target = y[torch.as_tensor(idx, device=self.device)]
                    opt.param_groups[0]["lr"] = 0.0035 * _schedule(
                        step, total, max(1, total // 15), 0.08
                    )
                    opt.zero_grad(set_to_none=True)
                    logits = model(*inputs)
                    loss = F.cross_entropy(
                        logits, target, label_smoothing=0.03
                    )
                    loss.backward()
                    opt.step()
                    step += 1
                    if step >= total * 0.40 and step % 12 == 0:
                        average.update(model, 0.16)

                if stop:
                    break
                completed += 1

            if completed >= 2:
                average.apply(model)
                model.eval()
                if repeat == 0:
                    validation = self._sparse_validation(model, matrix, valid_np)
                    family = self._register("sparse", model, validation, 0.95)
                elif family is not None:
                    family["models"].append(model)
            if stop or family is None:
                break

    def _retrieval_features(self, documents):
        matrix = self.retrieval_vectorizer.transform(documents).tocsr()
        matrix.sort_indices()
        return matrix

    def _dense_retrieval(self, matrix):
        dense = torch.zeros(
            (matrix.shape[0], matrix.shape[1]),
            dtype=self.retrieval_dtype,
            device=self.device,
        )
        for start in range(0, matrix.shape[0], 1024):
            part = matrix[start:start + 1024]
            values = torch.from_numpy(part.toarray()).to(
                device=self.device, dtype=self.retrieval_dtype
            )
            dense[start:start + len(values)].copy_(values)
        return dense

    @torch.no_grad()
    def _neighbor_scores(self, queries, matrix, labels, batch_size=128):
        outputs = []
        count = min(96, len(labels))
        for query in queries.split(batch_size):
            similarities = query @ matrix.T
            values, indices = similarities.topk(count, dim=1)
            values = values.float().clamp(0.0, 1.0)
            classes = F.one_hot(labels[indices], _CLASSES).float()

            w1 = values.pow(3.0)
            w2 = values.pow(9.0)
            w3 = torch.exp(26.0 * (values - values[:, :1]))
            w3 = w3 * values.square()

            def vote(weights, smooth):
                totals = (weights.unsqueeze(-1) * classes).sum(1)
                mass = totals.sum(1, keepdim=True)
                probs = (totals + smooth) / (mass + _CLASSES * smooth)
                z = probs.log()
                return z - z.mean(1, keepdim=True)

            broad = vote(w1, 0.025)
            local = vote(w2, 0.000025)
            sharp = vote(w3, 0.012)
            max_class = (values.unsqueeze(-1) * classes).amax(1)
            max_class = (max_class - max_class.mean(1, keepdim=True)) * 10.0
            outputs.append(torch.stack((broad, local, sharp, max_class), 1))
        return torch.cat(outputs)

    def _fit_retrieval(self, documents, y, train, valid):
        if self.device.type != "cuda" or len(documents) < 1000:
            return None

        self.retrieval_dtype = torch.float16
        self.retrieval_vectorizer = TfidfVectorizer(
            tokenizer=_identity,
            preprocessor=_identity,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 1),
            min_df=2,
            max_features=49152,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        matrix = self.retrieval_vectorizer.fit_transform(documents).tocsr()
        matrix.sort_indices()
        train_np = train.cpu().numpy()
        valid_np = valid.cpu().numpy()

        reference = self._dense_retrieval(matrix[train_np])
        query = self._dense_retrieval(matrix[valid_np])
        validation = self._neighbor_scores(
            query, reference, y[train], batch_size=256
        )
        del reference, query

        self.retrieval_matrix = self._dense_retrieval(matrix)
        self.retrieval_labels = y.clone()
        return validation

    def _fit_fusion(self, y, valid, neighbors):
        logits = torch.stack(
            [family["validation"] for family in self.families], dim=1
        ).detach()
        target = y[valid]
        prior = [family["weight"] for family in self.families]
        fusion = _Fusion(prior).to(self.device)

        if len(valid) >= 128:
            opt = torch.optim.Adam(
                fusion.parameters(), lr=0.035, betas=(0.9, 0.99)
            )
            for step in range(240):
                opt.param_groups[0]["lr"] = 0.035 * (
                    0.1 + 0.9 * (1.0 - step / 240)
                )
                opt.zero_grad(set_to_none=True)
                output = fusion(logits, neighbors)
                loss = F.cross_entropy(output, target) + fusion.penalty()
                loss.backward()
                opt.step()

        self.fusion = fusion.eval()
        for family in self.families:
            del family["validation"]

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 4080.0
        self.seed = int(seed)
        self.families = []
        self.fusion = None
        self.retrieval_matrix = None
        self.word_vectorizer = None
        self.char_vectorizer = None

        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        labels = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        rng = np.random.default_rng(self.seed + 1907)
        train_indices = []
        valid_indices = []

        for label in range(_CLASSES):
            ids = np.flatnonzero(labels == label)
            rng.shuffle(ids)
            nvalid = min(max(1, len(ids) // 10), max(0, len(ids) - 1))
            valid_indices.extend(ids[:nvalid])
            train_indices.extend(ids[nvalid:])

        if not valid_indices:
            valid_indices = train_indices[:]
        rng.shuffle(train_indices)
        rng.shuffle(valid_indices)
        train = torch.tensor(train_indices, dtype=torch.long, device=self.device)
        valid = torch.tensor(valid_indices, dtype=torch.long, device=self.device)
        all_ids = torch.arange(len(y), device=self.device)

        raw = [str(t) for t in X_train]
        tokenized = [_tokenize(t) for t in raw]
        counts = Counter()
        gap_counts = Counter()
        for words, flags, gaps in tokenized:
            counts.update(words)
            gap_counts.update(gaps)

        self.vocab = {
            w: i + 3
            for i, (w, _) in enumerate(counts.most_common(110000))
        }
        self.gaps = {
            g: i + 2
            for i, (g, _) in enumerate(gap_counts.most_common(768))
        }

        frequencies = np.zeros(len(self.vocab) + 3, dtype=np.float32)
        for word, index in self.vocab.items():
            frequencies[index] = counts[word]

        data = self._encode(tokenized)
        documents = [words for words, flags, gaps in tokenized]
        del tokenized, counts, gap_counts

        subtable, nsub = _subword_table(self.vocab)
        subtable = subtable.to(self.device)

        self._fit_text_family(
            data, y, train, valid, all_ids, subtable, nsub,
            None, 0, min(self.deadline - 60, start + 580),
            repeats=2,
        )

        context = None
        if self._time_left() > 240:
            context = _learn_context(
                data[0], frequencies, self.device,
                min(self.deadline - 160, time.monotonic() + 500),
                epochs=17,
            )

        if self._time_left() > 150:
            self._fit_text_family(
                data, y, train, valid, all_ids, subtable, nsub,
                context, 1,
                min(self.deadline - 70, time.monotonic() + 480),
                repeats=2,
            )

        if self._time_left() > 200:
            self._fit_sparse(
                documents, raw, y, train, valid, all_ids,
                min(self.deadline - 90, time.monotonic() + 560),
            )

        del raw

        if self._time_left() > 160:
            self._fit_text_family(
                data, y, train, valid, all_ids, subtable, nsub,
                context, 2,
                min(self.deadline - 80, time.monotonic() + 460),
                repeats=2,
            )

        if self._time_left() > 260:
            self._fit_transformer_family(
                data, y, train, valid, all_ids, context,
                min(36864, len(self.vocab) + 3),
                epochs=28,
                deadline=min(self.deadline - 100, time.monotonic() + 1500),
                layers=4,
                repeats=3,
            )

        if self._time_left() > 200:
            self._fit_text_family(
                data, y, train, valid, all_ids, subtable, nsub,
                context, 3,
                min(self.deadline - 90, time.monotonic() + 470),
                repeats=2,
            )

        if self._time_left() > 320:
            self._fit_transformer_family(
                data, y, train, valid, all_ids, None,
                min(45056, len(self.vocab) + 3),
                epochs=24,
                deadline=min(self.deadline - 100, time.monotonic() + 1250),
                layers=3,
                repeats=2,
            )

        if self._time_left() > 190:
            self._fit_text_family(
                data, y, train, valid, all_ids, subtable, nsub,
                context, 4,
                min(self.deadline - 90, time.monotonic() + 420),
                repeats=2,
            )

        del data, subtable, context, frequencies

        if not self.families:
            raise RuntimeError("No neural classifier completed training")

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        neighbors = None
        if self._time_left() > 55:
            neighbors = self._fit_retrieval(documents, y, train, valid)
        del documents

        self._fit_fusion(y, valid, neighbors)

        for family in self.families:
            for model in family["models"]:
                model.eval()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        outputs = []
        use_sparse = any(f["kind"] == "sparse" for f in self.families)

        for start in range(0, len(X), 512):
            raw = [str(t) for t in X[start:start + 512]]
            tokenized = [_tokenize(t) for t in raw]
            actual = len(tokenized)
            padding = (-actual) % _INFER

            if padding:
                tokenized.extend([(["<empty>"], [1], ["", ""])] * padding)
                raw.extend([""] * padding)

            data = self._encode(tokenized)
            documents = [words for words, flags, gaps in tokenized]

            if use_sparse:
                sparse = self._sparse_features(documents, raw)

            if self.retrieval_matrix is not None:
                query_matrix = self._retrieval_features(documents)
                queries = self._dense_retrieval(query_matrix)

            chunk_outputs = []
            for offset in range(0, len(tokenized), _INFER):
                end = offset + _INFER
                inputs = tuple(a[offset:end] for a in data)
                if use_sparse:
                    sparse_inputs = _sparse_inputs(sparse[offset:end], self.device)

                family_logits = []
                for family in self.families:
                    models = family["models"]
                    total = torch.zeros(
                        (_INFER, _CLASSES),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    denominator = 0.0
                    for j, model in enumerate(models):
                        if family["kind"] == "text":
                            logits = model(*inputs).float()
                        else:
                            logits = model(*sparse_inputs).float()

                        weight = 0.85 if j == 0 and len(models) > 1 else 1.0
                        total.add_(logits, alpha=weight)
                        denominator += weight

                    family_logits.append(total / denominator)

                neighbors = None
                if self.retrieval_matrix is not None:
                    neighbors = self._neighbor_scores(
                        queries[offset:end],
                        self.retrieval_matrix,
                        self.retrieval_labels,
                        batch_size=_INFER,
                    )

                logits = torch.stack(family_logits, dim=1)
                scores = self.fusion(logits, neighbors)
                chunk_outputs.append(scores.argmax(1))

            outputs.append(torch.cat(chunk_outputs)[:actual].cpu().numpy())

        return np.concatenate(outputs).astype(np.int64, copy=False)
