import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 72
_SUBWORDS = 24
_BATCH = 256
_INFER_BATCH = 32


def _identity(x):
    return x


def _tokenize(text):
    text = str(text)
    for old, new in (
        ("&amp;", " and "),
        ("&quot;", " "),
        ("&lt;", " "),
        ("&gt;", " "),
        ("&apos;", "'"),
        ("&#39;", "'"),
        ("#39;", "'"),
        ("&#36;", " $ "),
        ("#36;", " $ "),
        ("&nbsp;", " "),
        ("\\", " "),
        ("’", "'"),
        ("‘", "'"),
    ):
        text = text.replace(old, new)

    words = []
    cases = []
    start = -1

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

        if c == "$" or c == "%":
            words.append(c)
            cases.append(6)

    if not words:
        return ["<empty>"], [1]
    return words, cases


def _pieces(word):
    w = "^" + word[:32] + "$"
    result = []
    for n in (3, 4, 5):
        if len(w) >= n:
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
        for i, (p, count) in enumerate(counts.most_common(85000))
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


def _learn_context(x, counts, device, deadline, epochs=13):
    n = len(counts)
    dim = 160
    model = _WordContext(n, dim).to(device)
    opt = _optimizer(model.parameters(), 0.005, device, 0.005)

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
    noise = noise / noise.sum()
    cdf = noise.cumsum(0)
    cdf[-1] = 1.0

    positions = torch.arange(_LENGTH, device=device)[None, :]
    offsets = torch.tensor(
        [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5],
        device=device,
    )
    batch = 4096
    steps = 0
    completed = 0

    for epoch in range(epochs):
        if time.monotonic() > deadline:
            break

        retained = torch.rand(x.shape, device=device) < keep[x]
        order = (positions + (~retained).long() * _LENGTH).argsort(1)
        packed = (x * retained).gather(1, order)
        valid = packed.ne(0)
        centers = valid.flatten().nonzero().flatten()
        centers = centers[torch.randperm(centers.numel(), device=device)]
        num_batches = centers.numel() // batch
        if num_batches == 0:
            break

        padded = F.pad(packed, (5, 5))
        width = padded.size(1)
        flat = padded.reshape(-1)

        for j in range(num_batches):
            if j % 100 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() > deadline:
                    break

            index = centers[j * batch:(j + 1) * batch]
            row = torch.div(index, _LENGTH, rounding_mode="floor")
            col = index.remainder(_LENGTH)
            location = row * width + col + 5
            center = flat[location]
            positive = flat[location[:, None] + offsets]
            radius = torch.randint(2, 6, (batch, 1), device=device)
            positive = positive.masked_fill(offsets.abs() > radius, 0)
            negative = torch.searchsorted(
                cdf, torch.rand((batch // 64, 128), device=device)
            ).clamp_max(n - 1)

            progress = (epoch + j / num_batches) / epochs
            lr = 0.005 * (0.15 + 0.85 * (1.0 - progress))
            lr *= min(1.0, (steps + 1) / 150)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)

            with _autocast(device):
                loss = model(center, positive, negative)
            loss.backward()
            opt.step()
            steps += 1

        completed += 1

    if completed == 0 or steps == 0:
        return None

    with torch.no_grad():
        a = model.center.weight.float()
        b = model.context.weight.float()
        a = a - a[3:].mean(0, keepdim=True)
        b = b - b[3:].mean(0, keepdim=True)
        result = F.normalize(a, dim=1) + 0.55 * F.normalize(b, dim=1)
        result = F.normalize(result, dim=1) * math.sqrt(dim)
        result[:3].zero_()
        result = result.contiguous()
    return result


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
        weights = weights.softmax(1)
        weighted = (weights * h).sum(1)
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


class _CNN(nn.Module):
    def __init__(
        self,
        n,
        subtable,
        nsub,
        context,
        classes,
        variant,
    ):
        super().__init__()
        self.variant = variant
        dim = 192
        word_dim = 128
        sub_dim = 64

        self.word = nn.Embedding(n, word_dim, padding_idx=0)
        self.sub = nn.Embedding(nsub, sub_dim, padding_idx=0)
        self.case = nn.Embedding(7, 16, padding_idx=0)
        self.register_buffer("subtable", subtable, persistent=False)

        nn.init.normal_(self.word.weight, std=0.09)
        nn.init.normal_(self.sub.weight, std=0.09)
        nn.init.normal_(self.case.weight, std=0.09)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.sub.weight[0].zero_()
            self.case.weight[0].zero_()

        self.has_context = context is not None
        if self.has_context:
            self.register_buffer("context", context, persistent=False)
            self.context_projection = nn.Linear(context.size(1), 96, bias=False)

        self.lexical_norm = nn.LayerNorm(word_dim + sub_dim)
        self.input = nn.Linear(
            word_dim + sub_dim + 16 + (96 if self.has_context else 0),
            dim,
        )
        self.input_norm = nn.LayerNorm(dim)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, dim) * 0.025)

        if variant % 3 == 0:
            kernels = ((3, 1), (3, 1), (3, 2))
        elif variant % 3 == 1:
            kernels = ((5, 1), (3, 1), (3, 1))
        else:
            kernels = ((3, 1), (5, 1), (3, 2), (3, 1))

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
        self.word_dropout = 0.12 if self.has_context else 0.09
        self.register_buffer("lexicon", None, persistent=False)

    def lexical(self, x):
        word = self.word(x)
        pieces = self.subtable[x].long()
        scale = pieces.ne(0).sum(-1, keepdim=True).clamp_min(1).float().rsqrt()
        sub = self.sub(pieces).sum(-2) * scale

        if self.training:
            word_mask = torch.rand(x.shape, device=x.device)
            word = word * word_mask.ge(self.word_dropout).unsqueeze(-1)
            sub = F.dropout(sub, 0.10, True)

        h = self.lexical_norm(torch.cat((word, sub), -1))
        if self.has_context:
            c = self.context_projection(self.context[x])
            if self.training:
                c = F.dropout(c, 0.12, True)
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

    def forward(self, x, cases):
        mask = x.ne(0)
        valid = mask.unsqueeze(-1)
        if self.lexicon is None:
            h = self.lexical(x)
        else:
            h = self.lexicon[x]

        c = self.case(cases)
        h = self.input(torch.cat((h, c), -1))
        h = self.input_norm(h + self.position)

        if self.training:
            h = F.dropout1d(h.transpose(1, 2), 0.15, True).transpose(1, 2)
            token_mask = torch.rand(x.shape, device=x.device).ge(0.055)
            h = h * token_mask.unsqueeze(-1)

        h = h * valid
        for block in self.blocks:
            h = block(h, valid)
        h = self.final_norm(h)
        return self.head(self.pool(h, mask))


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.dim = dim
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
    def __init__(self, n, dim=256, layers=4, dropout=0.12):
        super().__init__()
        self.n = n
        self.dim = dim
        self.word = nn.Embedding(n, dim, padding_idx=0)
        self.case = nn.Embedding(7, dim, padding_idx=0)
        self.position = nn.Parameter(torch.empty(1, _LENGTH, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            _AttentionBlock(dim, 4, dropout) for _ in range(layers)
        )
        self.final_norm = nn.LayerNorm(dim)

        nn.init.normal_(self.word.weight, std=0.035)
        nn.init.normal_(self.case.weight, std=0.012)
        nn.init.normal_(self.position, std=0.018)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.case.weight[0].zero_()

    def forward(self, x, cases):
        x = x.masked_fill(x >= self.n, 1)
        mask = x.ne(0)[:, None, None, :]
        h = self.word(x) + self.case(cases) + self.position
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

    def forward(self, x, cases):
        b, length = x.shape
        n = self.backbone.n
        x = x.masked_fill(x >= n, 1)
        valid = x.ge(3)
        scores = torch.rand(x.shape, device=x.device)
        scores = scores.masked_fill(~valid, 2.0)
        count = min(14, length)
        selected = scores.topk(count, dim=1, largest=False).indices
        target = x.gather(1, selected)
        rows = torch.arange(b, device=x.device)[:, None]

        num_valid = valid.sum(1, keepdim=True)
        num_mask = (num_valid.float() * 0.24).round().long().clamp_min(1)
        active = (
            torch.arange(count, device=x.device)[None, :] < num_mask
        ) & target.ge(3)
        target = target.masked_fill(~active, -100)

        random = torch.rand((b, count), device=x.device)
        replacement = torch.randint(
            3, n, (b, count), device=x.device
        )
        replacement = torch.where(random < 0.82, 2, replacement)
        change = active & random.lt(0.93)

        corrupted = x.clone()
        corrupted_cases = cases.clone()
        original = corrupted[rows, selected]
        corrupted[rows, selected] = torch.where(
            change, replacement, original
        )
        original_cases = corrupted_cases[rows, selected]
        corrupted_cases[rows, selected] = torch.where(
            change, 0, original_cases
        )

        h = self.backbone(corrupted, corrupted_cases)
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

    def forward(self, x, cases):
        mask = x.ne(0)
        if self.training:
            drop = torch.rand(x.shape, device=x.device) < 0.07
            x = x.masked_fill(drop & mask, 1)
            cases = cases.masked_fill(drop, 0)
        h = self.backbone(x, cases)
        return self.head(self.pool(h, mask))


class _SparseNetwork(nn.Module):
    def __init__(self, n_features, classes, dim=128, dropout=0.35):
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


class Classifier:
    def __init__(self):
        self.models = []
        self.sparse_models = []
        self.word_vectorizer = None
        self.char_vectorizer = None

    def _encode(self, tokenized):
        n = len(tokenized)
        x = np.zeros((n, _LENGTH), dtype=np.int64)
        cases = np.zeros((n, _LENGTH), dtype=np.int64)
        lookup = self.vocab.get

        for i, (words, flags) in enumerate(tokenized):
            length = min(len(words), _LENGTH)
            x[i, :length] = [lookup(w, 1) for w in words[:length]]
            cases[i, :length] = flags[:length]

        return (
            torch.from_numpy(x).to(self.device),
            torch.from_numpy(cases).to(self.device),
        )

    def _time_left(self):
        return self.deadline - time.monotonic()

    def _expired(self, deadline):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.monotonic() >= deadline

    def _fit_classifier(
        self,
        model,
        x,
        cases,
        y,
        epochs,
        lr,
        deadline,
        transformer=False,
        smoothing=0.035,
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

        steps_per_epoch = math.ceil(len(y) / _BATCH)
        total_steps = epochs * steps_per_epoch
        warmup = max(1, int(total_steps * 0.075))
        average = _Average()
        step = 0
        completed = 0
        model.train()

        for epoch in range(epochs):
            permutation = torch.randperm(len(y), device=device)
            for idx in permutation.split(_BATCH):
                if step % 50 == 0 and self._expired(deadline):
                    if completed >= 2:
                        average.apply(model)
                        model.eval()
                        return True
                    return False

                factor = _lr_factor(step, total_steps, warmup)
                for group, base in zip(opt.param_groups, base_lrs):
                    group["lr"] = base * factor

                opt.zero_grad(set_to_none=True)
                with _autocast(device):
                    logits = model(x[idx], cases[idx])
                    loss = F.cross_entropy(
                        logits.float(),
                        y[idx],
                        label_smoothing=smoothing,
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                step += 1

                if step >= total_steps * 0.42 and step % 12 == 0:
                    average.update(model, 0.10)

            completed += 1

        average.apply(model)
        model.eval()
        return True

    def _fit_cnn(
        self,
        x,
        cases,
        y,
        subtable,
        nsub,
        context,
        variant,
        deadline,
    ):
        model = _CNN(
            len(self.vocab) + 3,
            subtable,
            nsub,
            context,
            self.classes,
            variant,
        ).to(self.device)

        success = self._fit_classifier(
            model,
            x,
            cases,
            y,
            epochs=9 if context is not None else 10,
            lr=0.0022 if variant % 2 else 0.0026,
            deadline=deadline,
            smoothing=0.035 if variant % 2 else 0.045,
        )
        if success:
            model.compact()
            weight = 1.10 if context is not None else 0.85
            self.models.append((model, weight))
        return success

    def _pretrain_transformer(
        self, x, cases, n, epochs, deadline, layers=4
    ):
        backbone = _Backbone(n, dim=256, layers=layers).to(self.device)
        model = _MaskedLM(backbone).to(self.device)
        model.train()
        opt = _optimizer(model.parameters(), 0.0013, self.device, 0.025)

        batch = 192
        steps_per_epoch = math.ceil(len(x) / batch)
        total = steps_per_epoch * epochs
        warmup = max(1, int(total * 0.07))
        step = 0
        completed = 0

        for epoch in range(epochs):
            indices = torch.randperm(len(x), device=self.device)
            for idx in indices.split(batch):
                if step % 40 == 0 and self._expired(deadline):
                    return backbone if completed >= 4 else None

                opt.param_groups[0]["lr"] = 0.0013 * _lr_factor(
                    step, total, warmup, 0.08
                )
                opt.zero_grad(set_to_none=True)
                with _autocast(self.device):
                    loss = model(x[idx], cases[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1

            completed += 1
        return backbone

    def _fit_transformer_family(
        self,
        x,
        cases,
        y,
        n,
        epochs,
        variants,
        deadline,
        layers=4,
    ):
        available = deadline - time.monotonic()
        if available < 100:
            return

        pretrain_end = min(
            deadline - 65,
            time.monotonic() + available * 0.76,
        )
        backbone = self._pretrain_transformer(
            x, cases, n, epochs, pretrain_end, layers
        )
        if backbone is None:
            return

        state = {
            key: value.detach().clone()
            for key, value in backbone.state_dict().items()
        }

        for variant in range(variants):
            if deadline - time.monotonic() < 35:
                break

            if variant > 0:
                backbone = _Backbone(
                    n, dim=256, layers=layers
                ).to(self.device)
                backbone.load_state_dict(state)

            model = _TransformerClassifier(
                backbone,
                self.classes,
                0.32 if variant == 0 else 0.40,
            ).to(self.device)

            success = self._fit_classifier(
                model,
                x,
                cases,
                y,
                epochs=7 if variant == 0 else 8,
                lr=0.00032 if variant == 0 else 0.00023,
                deadline=deadline,
                transformer=True,
                smoothing=0.035 if variant == 0 else 0.055,
            )
            if success:
                self.models.append((model, 1.30))
            else:
                break

    def _sparse_features(self, documents, fitting=False):
        if fitting:
            minimum = 2 if len(documents) >= 1000 else 1
            self.word_vectorizer = TfidfVectorizer(
                tokenizer=_identity,
                preprocessor=_identity,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                min_df=minimum,
                max_features=190000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            word = self.word_vectorizer.fit_transform(documents)
        else:
            word = self.word_vectorizer.transform(documents)

        strings = [" ".join(words) for words in documents]
        if fitting:
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=False,
                min_df=5 if len(documents) >= 1000 else 1,
                max_features=150000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            char = self.char_vectorizer.fit_transform(strings)
        else:
            char = self.char_vectorizer.transform(strings)

        char.data *= np.float32(0.78)
        result = sp.hstack((word, char), format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    def _fit_sparse(self, documents, y, deadline, repeats=2):
        matrix = self._sparse_features(documents, fitting=True)
        n = matrix.shape[0]
        batch = 512
        epochs = 8
        steps_per_epoch = math.ceil(n / batch)
        steps_total = epochs * steps_per_epoch
        rng = np.random.default_rng(self.seed + 9137)

        for variant in range(repeats):
            if deadline - time.monotonic() < 20:
                break

            model = _SparseNetwork(
                matrix.shape[1],
                self.classes,
                dim=128,
                dropout=0.36 if variant == 0 else 0.47,
            ).to(self.device)
            opt = _optimizer(model.parameters(), 0.0035, self.device, 0.015)
            average = _Average()
            completed = 0
            step = 0
            stop = False

            for epoch in range(epochs):
                permutation = rng.permutation(n)
                model.train()
                for start in range(0, n, batch):
                    if step % 40 == 0 and self._expired(deadline):
                        stop = True
                        break
                    idx = permutation[start:start + batch]
                    inputs = _sparse_inputs(matrix[idx], self.device)
                    target = y[torch.as_tensor(idx, device=self.device)]
                    opt.param_groups[0]["lr"] = 0.0035 * _lr_factor(
                        step, steps_total, max(1, steps_total // 15), 0.08
                    )
                    opt.zero_grad(set_to_none=True)
                    logits = model(*inputs)
                    loss = F.cross_entropy(
                        logits,
                        target,
                        label_smoothing=0.035,
                    )
                    loss.backward()
                    opt.step()
                    step += 1
                    if step >= steps_total * 0.45 and step % 16 == 0:
                        average.update(model, 0.16)

                if stop:
                    break
                completed += 1

            if completed >= 2:
                average.apply(model)
                model.eval()
                self.sparse_models.append((model, 0.75))
            if stop:
                break

    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        self.deadline = start_time + 4070.0
        self.seed = int(seed)
        self.models = []
        self.sparse_models = []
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
            torch.cuda.set_per_process_memory_fraction(0.875)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        labels = np.asarray(y_train, dtype=np.int64)
        self.classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        tokenized = [_tokenize(t) for t in X_train]
        counts = Counter()
        for words, flags in tokenized:
            counts.update(words)

        self.vocab = {
            word: i + 3
            for i, (word, count) in enumerate(counts.most_common(105000))
        }
        frequencies = np.zeros(len(self.vocab) + 3, dtype=np.float32)
        for word, index in self.vocab.items():
            frequencies[index] = counts[word]

        x, cases = self._encode(tokenized)
        documents = [words for words, flags in tokenized]
        del tokenized
        del counts

        subtable, nsub = _subword_table(self.vocab)
        subtable = subtable.to(self.device)

        self._fit_cnn(
            x,
            cases,
            y,
            subtable,
            nsub,
            None,
            0,
            min(self.deadline, start_time + 650),
        )

        if self._time_left() > 250:
            context = _learn_context(
                x,
                frequencies,
                self.device,
                min(self.deadline - 200, time.monotonic() + 550),
                epochs=13,
            )
        else:
            context = None

        if self._time_left() > 140:
            self._fit_cnn(
                x,
                cases,
                y,
                subtable,
                nsub,
                context,
                1,
                min(self.deadline - 80, time.monotonic() + 500),
            )

        if self._time_left() > 200:
            self._fit_sparse(
                documents,
                y,
                min(self.deadline - 100, time.monotonic() + 600),
                repeats=2,
            )
        del documents

        if self._time_left() > 180:
            self._fit_cnn(
                x,
                cases,
                y,
                subtable,
                nsub,
                context,
                2,
                min(self.deadline - 100, time.monotonic() + 450),
            )

        n_lm = min(32768, len(self.vocab) + 3)
        if n_lm > 3 and self._time_left() > 220:
            family_deadline = min(
                self.deadline,
                time.monotonic() + 1750,
            )
            self._fit_transformer_family(
                x,
                cases,
                y,
                n_lm,
                epochs=25,
                variants=2,
                deadline=family_deadline,
                layers=4,
            )

        if self._time_left() > 150:
            self._fit_cnn(
                x,
                cases,
                y,
                subtable,
                nsub,
                context,
                4,
                min(self.deadline, time.monotonic() + 430),
            )

        del subtable
        del context

        if n_lm > 3 and self._time_left() > 350:
            self._fit_transformer_family(
                x,
                cases,
                y,
                min(45000, len(self.vocab) + 3),
                epochs=22,
                variants=2,
                deadline=self.deadline,
                layers=3,
            )

        for model, weight in self.models:
            model.eval()
        for model, weight in self.sparse_models:
            model.eval()

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        results = []
        for start in range(0, n, 512):
            texts = X[start:start + 512]
            tokenized = [_tokenize(text) for text in texts]
            actual = len(tokenized)
            padding = (-actual) % _INFER_BATCH

            if padding:
                tokenized.extend([(["<empty>"], [1])] * padding)

            x, cases = self._encode(tokenized)
            scores = torch.zeros(
                (len(tokenized), self.classes),
                dtype=torch.float32,
                device=self.device,
            )

            if self.sparse_models:
                documents = [words for words, flags in tokenized]
                sparse = self._sparse_features(documents)

            for offset in range(0, len(tokenized), _INFER_BATCH):
                end = offset + _INFER_BATCH
                xb = x[offset:end]
                cb = cases[offset:end]
                batch_scores = scores[offset:end]

                for model, weight in self.models:
                    logits = model(xb, cb).float()
                    batch_scores.add_(logits, alpha=weight)

                if self.sparse_models:
                    inputs = _sparse_inputs(sparse[offset:end], self.device)
                    for model, weight in self.sparse_models:
                        logits = model(*inputs).float()
                        batch_scores.add_(logits, alpha=weight)

            results.append(scores[:actual].argmax(1).cpu().numpy())

        return np.concatenate(results).astype(np.int64, copy=False)
