import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 80
_NPIECES = 24
_BATCH = 256
_INFER_BATCH = 32
_FOLDS = 4
_NEIGHBORS = 20


def _identity(x):
    return x


def _clean(text):
    text = str(text)
    for old, new in (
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
        ("&#8217;", "'"),
        ("&#8212;", " - "),
        ("’", "'"),
        ("‘", "'"),
        ("“", '"'),
        ("”", '"'),
        ("–", "-"),
        ("—", "-"),
    ):
        text = text.replace(old, new)
    return text


def _tokenize(text):
    text = _clean(text)
    words = []
    cases = []
    gaps = []
    original = []
    start = -1
    previous_end = 0

    for i, c in enumerate(text + " "):
        if c.isalnum():
            if start < 0:
                start = i
            continue

        if start >= 0:
            raw = text[start:i]
            gap = text[previous_end:start]
            previous_end = i
            start = -1
            original.append(raw.lower())

            if raw.isdigit():
                case = 4
                if len(raw) == 4 and raw[:2] in ("19", "20"):
                    word = "<year>"
                elif len(raw) <= 2:
                    word = "<num" + str(len(raw)) + ">"
                elif len(raw) == 3:
                    word = "<num3>"
                else:
                    word = "<num>"
            else:
                if raw.isupper() and len(raw) > 1:
                    case = 3
                elif raw[0].isupper():
                    case = 2
                elif any(ch.isdigit() for ch in raw):
                    case = 5
                elif not raw.islower():
                    case = 7
                else:
                    case = 1
                word = raw.lower()

            words.append(word)
            cases.append(case)
            gaps.append(gap[:10] if len(words) > 1 else "<start>" + gap[:5])

        if c in ("$", "%", "£", "€"):
            words.append(c)
            original.append(c)
            cases.append(6)
            gaps.append(text[previous_end:i][:10])
            previous_end = i + 1

    if not words:
        return ["<empty>"], [1], ["<start>"], ["<empty>"]

    return words, cases, gaps, original


def _pieces(word):
    w = "^" + word[:32] + "$"
    result = []
    for n in (3, 4, 5):
        result.extend(w[i:i + n] for i in range(len(w) - n + 1))
    if len(result) > _NPIECES:
        result = result[:12] + result[-12:]
    return result


def _piece_table(vocab):
    counts = Counter()
    for word in vocab:
        counts.update(_pieces(word))
    mapping = {
        p: i + 1
        for i, (p, count) in enumerate(counts.most_common(95000))
        if count >= 2
    }
    del counts
    table = np.zeros((len(vocab) + 3, _NPIECES), dtype=np.int32)
    for word, index in vocab.items():
        ids = [mapping[p] for p in _pieces(word) if p in mapping]
        table[index, :len(ids)] = ids
    return torch.from_numpy(table), mapping


def _schedule(step, total, warmup, floor=0.055):
    if step < warmup:
        return max(0.015, (step + 1) / max(1, warmup))
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * t))


def _optimizer(params, lr, device, decay=0.015):
    return torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=decay,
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


def _learn_context(x, counts, device, deadline, epochs=16):
    n = len(counts)
    dim = 192
    freq = torch.as_tensor(counts, dtype=torch.float32, device=device)
    freq[:3] = 0
    if float(freq.sum()) == 0:
        return None

    model = _WordContext(n, dim).to(device)
    opt = _optimizer(model.parameters(), 0.005, device, 0.004)
    relative = freq / freq.sum()
    ratio = 0.00035 / relative.clamp_min(1e-12)
    keep = (ratio.sqrt() + ratio).clamp_max(1)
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
            if j % 100 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    stop = True
                    break

            index = centers[j * batch:(j + 1) * batch]
            location = (
                torch.div(index, _LENGTH, rounding_mode="floor") * width
                + index.remainder(_LENGTH) + 6
            )
            center = flat[location]
            positive = flat[location[:, None] + offsets]
            radius = torch.randint(2, 7, (batch, 1), device=device)
            positive = positive.masked_fill(offsets.abs() > radius, 0)
            negative = torch.searchsorted(
                cdf, torch.rand((batch // 64, 128), device=device)
            ).clamp_max(n - 1)

            progress = (epoch + j / num_batches) / epochs
            lr = 0.005 * (0.12 + 0.88 * (1.0 - progress))
            opt.param_groups[0]["lr"] = lr * min(1.0, (steps + 1) / 150)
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
        result = F.normalize(a, dim=1) + 0.6 * F.normalize(b, dim=1)
        result = F.normalize(result, dim=1) * math.sqrt(dim)
        result[:3].zero_()
        return result.contiguous()


class _Pool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, 96),
            nn.Tanh(),
            nn.Linear(96, 2, bias=False),
        )

    def forward(self, h, mask):
        h = h.float()
        valid = mask.unsqueeze(-1)
        mean = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        maximum = h.masked_fill(~valid, -1e4).amax(1)
        weights = self.attention(h).float().masked_fill(~valid, -1e4)
        weights = weights.softmax(1)
        weighted = torch.bmm(weights.transpose(1, 2), h)
        return torch.cat((mean, maximum, weighted.flatten(1)), dim=-1)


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
        return (h + self.dropout(self.projection(F.gelu(z)))) * valid


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout, expansion=4):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ff1 = nn.Linear(dim, expansion * dim)
        self.ff2 = nn.Linear(expansion * dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = dropout

    def forward(self, x, mask):
        b, length, dim = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(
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


class _CNN(nn.Module):
    def __init__(self, n, ngaps, table, nsub, context, classes, variant):
        super().__init__()
        self.variant = variant
        dim = 192
        self.word = nn.Embedding(n, 128, padding_idx=0)
        self.sub = nn.Embedding(nsub, 64, padding_idx=0)
        self.case = nn.Embedding(8, 16, padding_idx=0)
        self.gap = nn.Embedding(ngaps, 24, padding_idx=0)
        self.register_buffer("table", table, persistent=False)
        self.register_buffer("lexicon", None, persistent=False)
        for layer in (self.word, self.sub, self.case, self.gap):
            nn.init.normal_(layer.weight, std=0.09)
            with torch.no_grad():
                layer.weight[0].zero_()

        self.has_context = context is not None
        if self.has_context:
            self.register_buffer("context", context, persistent=False)
            self.context_projection = nn.Linear(context.size(1), 96, bias=False)

        self.lexical_norm = nn.LayerNorm(192)
        self.input = nn.Linear(192 + 16 + 48 + 96 * self.has_context, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, dim) * 0.025)

        if variant == 0:
            kernels = ((3, 1), (3, 1), (3, 2))
        elif variant == 1:
            kernels = ((5, 1), (3, 1), (3, 1))
        else:
            kernels = ((3, 1), (5, 1), (3, 2), (3, 1))

        self.blocks = nn.ModuleList(
            _ConvBlock(dim, k, d, 0.16) for k, d in kernels
        )
        self.attention = (
            _AttentionBlock(dim, 4, 0.13, expansion=2)
            if variant == 1 else None
        )
        self.final_norm = nn.LayerNorm(dim)
        self.pool = _Pool(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * dim),
            nn.Dropout(0.36),
            nn.Linear(4 * dim, 224),
            nn.GELU(),
            nn.Dropout(0.26),
            nn.Linear(224, classes),
        )
        self.word_dropout = 0.16 if self.has_context else 0.11

    def lexical(self, x, explicit_pieces=None):
        word = self.word(x)
        pieces = self.table[x] if explicit_pieces is None else explicit_pieces
        scale = pieces.ne(0).sum(-1, keepdim=True).clamp_min(1).float().rsqrt()
        sub = self.sub(pieces).sum(-2) * scale
        if self.training:
            word_mask = torch.rand(x.shape, device=x.device)
            word = word * word_mask.ge(self.word_dropout).unsqueeze(-1)
            sub = F.dropout(sub, 0.12, True)

        h = self.lexical_norm(torch.cat((word, sub), -1))
        if self.has_context:
            c = self.context_projection(self.context[x])
            c = F.dropout(c, 0.14, self.training)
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
        self.table = None
        if self.has_context:
            self.context = None
            self.context_projection = None

    def unknown_lexical(self, pieces):
        scale = pieces.ne(0).sum(-1, keepdim=True).clamp_min(1).float().rsqrt()
        sub = self.sub(pieces).sum(-2) * scale
        word = sub.new_zeros((*sub.shape[:-1], 128))
        h = self.lexical_norm(torch.cat((word, sub), -1))
        if self.has_context:
            h = torch.cat((h, h.new_zeros((*h.shape[:-1], 96))), -1)
        return h

    def forward(self, x, cases, gaps, unknown=None):
        mask = x.ne(0)
        valid = mask.unsqueeze(-1)
        if self.lexicon is None:
            h = self.lexical(x)
        else:
            h = self.lexicon[x]
            if unknown is not None:
                locations, pieces = unknown
                h = h.clone()
                h[locations[:, 0], locations[:, 1]] = self.unknown_lexical(pieces)

        c = self.case(cases)
        g = self.gap(gaps)
        next_g = F.pad(g[:, 1:], (0, 0, 0, 1))
        h = self.input(torch.cat((h, c, g, next_g), -1))
        h = self.input_norm(h + self.position)

        if self.training:
            h = F.dropout1d(h.transpose(1, 2), 0.16, True).transpose(1, 2)
            token_mask = torch.rand(x.shape, device=x.device).ge(0.05)
            h = h * token_mask.unsqueeze(-1)

        h = h * valid
        for block in self.blocks:
            h = block(h, valid)
        if self.attention is not None:
            h = self.attention(h, mask[:, None, None, :])
        return self.head(self.pool(self.final_norm(h), mask))


class _Backbone(nn.Module):
    def __init__(self, n, ngaps, dim=256, layers=4, dropout=0.12):
        super().__init__()
        self.n = n
        self.dim = dim
        self.word = nn.Embedding(n, dim, padding_idx=0)
        self.case = nn.Embedding(8, dim, padding_idx=0)
        self.gap = nn.Embedding(ngaps, dim, padding_idx=0)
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
        num_mask = (valid.sum(1, keepdim=True).float() * 0.23).round()
        num_mask = num_mask.long().clamp_min(1)
        active = (
            torch.arange(count, device=x.device)[None, :] < num_mask
        ) & target.ge(3)
        target = target.masked_fill(~active, -100)

        random = torch.rand((b, count), device=x.device)
        replacement = torch.randint(3, n, (b, count), device=x.device)
        replacement = torch.where(random < 0.80, 2, replacement)
        change = active & random.lt(0.90)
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
            nn.LayerNorm(4 * dim),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, classes),
        )

    def forward(self, x, cases, gaps, unknown=None):
        mask = x.ne(0)
        if self.training:
            drop = torch.rand(x.shape, device=x.device) < 0.065
            x = x.masked_fill(drop & mask, 1)
            cases = cases.masked_fill(drop, 0)
        h = self.backbone(x, cases, gaps)
        return self.head(self.pool(h, mask))


class _SparseNetwork(nn.Module):
    def __init__(self, n_features, classes, dim=96, dropout=0.38):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, dim, mode="sum", include_last_offset=True
        )
        nn.init.normal_(self.embedding.weight, std=0.024)
        self.dropout = dropout
        self.output = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(0.26),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(128, classes),
        )
        self.direct = nn.Linear(dim, classes)

    def forward(self, indices, offsets, values):
        values = F.dropout(values, self.dropout, self.training)
        h = self.embedding(indices, offsets, per_sample_weights=values)
        return self.output(h) + self.direct(h)


def _sparse_inputs(matrix, device):
    return (
        torch.as_tensor(matrix.indices, dtype=torch.long, device=device),
        torch.as_tensor(matrix.indptr, dtype=torch.long, device=device),
        torch.as_tensor(matrix.data, dtype=torch.float32, device=device),
    )


class _Retrieval:
    def __init__(self, classes):
        self.classes = classes

    def fit(self, documents, labels):
        n = len(documents)
        self.vectorizer = TfidfVectorizer(
            tokenizer=_identity,
            preprocessor=_identity,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2 if n >= 1000 else 1,
            max_df=0.025 if n >= 1000 else 1.0,
            max_features=350000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        matrix = self.vectorizer.fit_transform(documents).tocsr()
        matrix.sort_indices()
        self.labels = np.asarray(labels, dtype=np.int64)
        self.index = matrix.T.tocsr()
        self.index.sort_indices()
        return matrix

    def transform(self, documents):
        result = self.vectorizer.transform(documents).tocsr()
        result.sort_indices()
        return result

    def features(self, matrix, exclusion=None, row_ids=None):
        n = matrix.shape[0]
        k = _NEIGHBORS
        classes = self.classes
        out = np.zeros((n, classes, 6), dtype=np.float32)
        for start in range(0, n, 128):
            end = min(n, start + 128)
            similarity = (matrix[start:end] @ self.index).tocsr()
            for local in range(end - start):
                i = start + local
                left = similarity.indptr[local]
                right = similarity.indptr[local + 1]
                ids = similarity.indices[left:right]
                scores = similarity.data[left:right]

                if exclusion is not None:
                    keep = exclusion[ids] != exclusion[row_ids[i]]
                    ids = ids[keep]
                    scores = scores[keep]

                if scores.size == 0:
                    continue

                if scores.size > k:
                    threshold = np.partition(scores, -k)[-k]
                    eligible = np.flatnonzero(scores >= threshold)
                    ids = ids[eligible]
                    scores = scores[eligible]

                order = np.lexsort((ids, -scores))[:k]
                ids = ids[order]
                scores = np.clip(scores[order], 0.0, 1.0)
                labels = self.labels[ids]
                strongest = float(scores[0])
                last = float(scores[-1])
                weights = scores ** 3
                sharp = np.exp((scores - strongest) * 15.0)
                total = float(weights.sum()) + 1e-8
                sharp_total = float(sharp.sum()) + 1e-8

                np.maximum.at(out[i, :, 0], labels, scores)
                out[i, :, 1] = np.bincount(
                    labels, weights=weights, minlength=classes
                ) / total
                out[i, :, 2] = np.bincount(
                    labels, weights=sharp, minlength=classes
                ) / sharp_total
                out[i, :, 3] = np.bincount(
                    labels[:5], weights=scores[:5], minlength=classes
                ) / 5.0
                out[i, :, 4] = strongest
                out[i, :, 5] = strongest - last
        return out


class _Stacker(nn.Module):
    def __init__(self, families, classes):
        super().__init__()
        self.families = families
        self.classes = classes
        self.family_weight = nn.Parameter(torch.zeros(families))
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.bias = nn.Parameter(torch.zeros(classes))
        self.class_weight = nn.Parameter(torch.zeros(families, classes))
        self.retrieval_weight = nn.Parameter(
            torch.tensor([0.4, 0.12, 0.12, 0.2])
        )
        self.residual = nn.Sequential(
            nn.Linear(2 * families + 12, 48),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1, bias=False),
        )
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, logits, retrieval):
        z = logits.float()
        z = z - z.mean(-1, keepdim=True)
        weights = self.family_weight.softmax(0)
        base = (z * weights[None, :, None]).sum(1)
        base = base * self.scale.exp()
        adjustment = (
            z * self.class_weight[None, :, :]
        ).sum(1) / self.families
        r = retrieval.float()
        evidence = r[:, :, :4]
        evidence = evidence - evidence.mean(1, keepdim=True)
        retrieval_score = (evidence * self.retrieval_weight).sum(-1)
        p = z.softmax(-1)
        mean_p = p.mean(1)
        std_p = p.std(1, unbiased=False)
        consensus = z.mean(1)
        top = consensus.amax(1, keepdim=True)
        peak = mean_p.amax(1, keepdim=True)
        features = torch.cat(
            (
                z.transpose(1, 2) * 0.35,
                p.transpose(1, 2),
                r,
                mean_p.unsqueeze(-1),
                std_p.unsqueeze(-1),
                ((consensus - top) * 0.3).unsqueeze(-1),
                (mean_p - peak).unsqueeze(-1),
                (r[:, :, 0] * r[:, :, 4]).unsqueeze(-1),
                (r[:, :, 2] * r[:, :, 4]).unsqueeze(-1),
            ),
            dim=-1,
        )
        extra = self.residual(features).squeeze(-1)
        return base + adjustment + self.bias + retrieval_score + extra


class Classifier:
    def __init__(self):
        self.families = []
        self.stackers = []
        self.retrieval = None
        self.word_vectorizer = None
        self.char_vectorizer = None

    def _expired(self, deadline):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.monotonic() >= deadline

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _encode(self, tokenized, inference=False):
        n = len(tokenized)
        x = np.zeros((n, _LENGTH), dtype=np.int64)
        cases = np.zeros_like(x)
        gaps = np.zeros_like(x)
        unknown_locations = []
        unknown_pieces = []
        lookup = self.vocab.get
        gap_lookup = self.gap_vocab.get

        for i, (words, flags, separators, original) in enumerate(tokenized):
            length = min(_LENGTH, len(words))
            ids = [lookup(w, 1) for w in words[:length]]
            x[i, :length] = ids
            cases[i, :length] = flags[:length]
            gaps[i, :length] = [
                gap_lookup(g, 1) for g in separators[:length]
            ]
            if inference:
                for j, index in enumerate(ids):
                    if index == 1:
                        p = [
                            self.piece_vocab[piece]
                            for piece in _pieces(words[j])
                            if piece in self.piece_vocab
                        ]
                        if p:
                            unknown_locations.append((i, j))
                            unknown_pieces.append(p + [0] * (_NPIECES - len(p)))

        unknown = None
        if unknown_locations:
            unknown = (
                torch.tensor(
                    unknown_locations, device=self.device, dtype=torch.long
                ),
                torch.tensor(
                    unknown_pieces, device=self.device, dtype=torch.long
                ),
            )
        return (
            torch.from_numpy(x).to(self.device),
            torch.from_numpy(cases).to(self.device),
            torch.from_numpy(gaps).to(self.device),
            unknown,
        )

    def _sparse_features(self, documents, strings, fitting=False):
        if fitting:
            minimum = 2 if len(documents) >= 1000 else 1
            self.word_vectorizer = TfidfVectorizer(
                tokenizer=_identity,
                preprocessor=_identity,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                min_df=minimum,
                max_features=230000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            word = self.word_vectorizer.fit_transform(documents)
        else:
            word = self.word_vectorizer.transform(documents)

        if fitting:
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                lowercase=True,
                min_df=5 if len(documents) >= 1000 else 1,
                max_features=185000,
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

    def _fit_classifier(
        self,
        model,
        features,
        y,
        train_ids,
        epochs,
        lr,
        deadline,
        transformer=False,
        smoothing=0.035,
    ):
        device = self.device
        x, cases, gaps = features

        if transformer:
            groups = [
                {"params": list(model.backbone.parameters()), "lr": lr},
                {
                    "params": list(model.pool.parameters())
                    + list(model.head.parameters()),
                    "lr": lr * 5.0,
                },
            ]
            opt = _optimizer(groups, lr, device, 0.025)
            base_lrs = [lr, lr * 5.0]
        else:
            opt = _optimizer(model.parameters(), lr, device, 0.015)
            base_lrs = [lr]

        steps_per_epoch = math.ceil(len(train_ids) / _BATCH)
        total = epochs * steps_per_epoch
        warmup = max(1, int(total * 0.075))
        average = _Average()
        step = 0
        model.train()
        train_ids = torch.as_tensor(train_ids, device=device, dtype=torch.long)

        for epoch in range(epochs):
            order = torch.randperm(len(train_ids), device=device)
            for idx in train_ids[order].split(_BATCH):
                if step % 50 == 0 and self._expired(deadline):
                    return False
                factor = _schedule(step, total, warmup)
                for group, base in zip(opt.param_groups, base_lrs):
                    group["lr"] = base * factor

                opt.zero_grad(set_to_none=True)
                with _autocast(device):
                    logits = model(x[idx], cases[idx], gaps[idx])
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=smoothing
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                step += 1
                if step >= total * 0.40 and step % 12 == 0:
                    average.update(model, 0.11)

        average.apply(model)
        model.eval()
        return True

    @torch.no_grad()
    def _sequence_oof(self, model, features, valid_ids):
        x, cases, gaps = features
        valid_ids = torch.as_tensor(
            valid_ids, device=self.device, dtype=torch.long
        )
        output = []
        for idx in valid_ids.split(256):
            logits = model(x[idx], cases[idx], gaps[idx])
            output.append(logits.float())
        return torch.cat(output).cpu().numpy()

    def _fit_cnn_family(
        self, features, y, table, nsub, context, variant, deadline
    ):
        models = []
        oof = np.zeros((len(y), self.classes), dtype=np.float32)
        for train_ids, valid_ids in self.splits:
            if self._expired(deadline):
                return False
            model = _CNN(
                len(self.vocab) + 3,
                len(self.gap_vocab) + 2,
                table,
                nsub,
                context,
                self.classes,
                variant,
            ).to(self.device)
            success = self._fit_classifier(
                model,
                features,
                y,
                train_ids,
                epochs=10 if variant != 1 else 9,
                lr=0.0024 if variant != 1 else 0.0019,
                deadline=deadline,
                smoothing=0.035 if variant != 2 else 0.025,
            )
            if not success:
                return False
            model.compact()
            oof[valid_ids] = self._sequence_oof(model, features, valid_ids)
            models.append(model)
        self.families.append(("sequence", models))
        self.oof.append(oof)
        return True

    def _pretrain(self, features, n, epochs, deadline, layers):
        x, cases, gaps = features
        backbone = _Backbone(
            n, len(self.gap_vocab) + 2, dim=256, layers=layers
        ).to(self.device)
        model = _MaskedLM(backbone).to(self.device)
        opt = _optimizer(model.parameters(), 0.0013, self.device, 0.025)
        batch = 192
        total = math.ceil(len(x) / batch) * epochs
        warmup = max(1, int(total * 0.07))
        step = 0
        completed = 0
        model.train()

        for epoch in range(epochs):
            indices = torch.randperm(len(x), device=self.device)
            for idx in indices.split(batch):
                if step % 40 == 0 and self._expired(deadline):
                    return backbone if completed >= 5 else None
                opt.param_groups[0]["lr"] = 0.0013 * _schedule(
                    step, total, warmup, 0.07
                )
                opt.zero_grad(set_to_none=True)
                with _autocast(self.device):
                    loss = model(x[idx], cases[idx], gaps[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                step += 1
            completed += 1
        return backbone

    def _fit_transformer_family(
        self, features, y, n, epochs, layers, deadline, variant=0
    ):
        available = deadline - time.monotonic()
        if available < 120 or n <= 3:
            return False

        pretrain_end = time.monotonic() + available * 0.69
        backbone = self._pretrain(
            features, n, epochs, pretrain_end, layers
        )
        if backbone is None:
            return False
        state = {
            key: value.detach().clone()
            for key, value in backbone.state_dict().items()
        }
        models = []
        oof = np.zeros((len(y), self.classes), dtype=np.float32)

        for fold, (train_ids, valid_ids) in enumerate(self.splits):
            if self._expired(deadline):
                return False
            if fold:
                backbone = _Backbone(
                    n, len(self.gap_vocab) + 2, dim=256, layers=layers
                ).to(self.device)
                backbone.load_state_dict(state)
            model = _TransformerClassifier(
                backbone, self.classes, 0.34 if variant == 0 else 0.38
            ).to(self.device)
            success = self._fit_classifier(
                model,
                features,
                y,
                train_ids,
                epochs=7 if variant == 0 else 8,
                lr=0.00030 if variant == 0 else 0.00024,
                deadline=deadline,
                transformer=True,
                smoothing=0.035 if variant == 0 else 0.045,
            )
            if not success:
                return False
            oof[valid_ids] = self._sequence_oof(model, features, valid_ids)
            models.append(model)

        self.families.append(("sequence", models))
        self.oof.append(oof)
        return True

    @torch.no_grad()
    def _sparse_oof(self, model, matrix, valid_ids):
        output = []
        for start in range(0, len(valid_ids), 512):
            idx = valid_ids[start:start + 512]
            inputs = _sparse_inputs(matrix[idx], self.device)
            output.append(model(*inputs).float())
        return torch.cat(output).cpu().numpy()

    def _fit_sparse_family(self, matrix, y, deadline):
        batch = 512
        epochs = 9
        rng = np.random.default_rng(self.seed + 9137)
        oof = np.zeros((len(y), self.classes), dtype=np.float32)
        models = []

        for fold, (train_ids, valid_ids) in enumerate(self.splits):
            if self._expired(deadline):
                return False
            model = _SparseNetwork(
                matrix.shape[1],
                self.classes,
                dim=96,
                dropout=0.39 + 0.025 * (fold % 2),
            ).to(self.device)
            opt = _optimizer(model.parameters(), 0.0034, self.device, 0.015)
            total = math.ceil(len(train_ids) / batch) * epochs
            average = _Average()
            step = 0
            model.train()

            for epoch in range(epochs):
                order = rng.permutation(train_ids)
                for start in range(0, len(order), batch):
                    if step % 40 == 0 and self._expired(deadline):
                        return False
                    idx = order[start:start + batch]
                    inputs = _sparse_inputs(matrix[idx], self.device)
                    target = y[torch.as_tensor(idx, device=self.device)]
                    opt.param_groups[0]["lr"] = 0.0034 * _schedule(
                        step, total, max(1, total // 15), 0.08
                    )
                    opt.zero_grad(set_to_none=True)
                    logits = model(*inputs)
                    loss = F.cross_entropy(
                        logits, target, label_smoothing=0.035
                    )
                    loss.backward()
                    opt.step()
                    step += 1
                    if step >= total * 0.42 and step % 12 == 0:
                        average.update(model, 0.14)

            average.apply(model)
            model.eval()
            oof[valid_ids] = self._sparse_oof(model, matrix, valid_ids)
            models.append(model)

        self.families.append(("sparse", models))
        self.oof.append(oof)
        return True

    def _fit_stackers(self, y, retrieval_features):
        logits = torch.as_tensor(
            np.stack(self.oof, axis=1), device=self.device, dtype=torch.float32
        )
        retrieval = torch.as_tensor(
            retrieval_features, device=self.device, dtype=torch.float32
        )
        families = logits.size(1)
        self.stackers = []

        for repeat in range(4):
            model = _Stacker(families, self.classes).to(self.device)
            opt = _optimizer(model.parameters(), 0.006, self.device, 0.035)
            epochs = 13 + repeat % 3
            batch = 1024
            total = epochs * math.ceil(len(y) / batch)
            step = 0
            average = _Average()
            model.train()

            for epoch in range(epochs):
                permutation = torch.randperm(len(y), device=self.device)
                for idx in permutation.split(batch):
                    opt.param_groups[0]["lr"] = 0.006 * _schedule(
                        step, total, max(1, total // 15), 0.10
                    )
                    z = logits[idx]
                    r = retrieval[idx]
                    noise = torch.randn(
                        (len(idx), families, 1), device=self.device
                    )
                    z = z * (1.0 + noise * 0.035)
                    opt.zero_grad(set_to_none=True)
                    scores = model(z, r)
                    loss = F.cross_entropy(
                        scores, y[idx], label_smoothing=0.003
                    )
                    loss = loss + 0.002 * model.class_weight.square().sum()
                    loss = loss + 0.001 * model.bias.square().sum()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    step += 1
                    if step >= total * 0.55 and step % 8 == 0:
                        average.update(model, 0.12)

            average.apply(model)
            model.eval()
            self.stackers.append(model)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 4070.0
        self.seed = int(seed)
        self.families = []
        self.stackers = []
        self.oof = []
        self.retrieval = None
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
            torch.cuda.set_per_process_memory_fraction(0.865)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        labels = np.asarray(y_train, dtype=np.int64)
        self.classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        splitter = StratifiedKFold(
            n_splits=_FOLDS, shuffle=True, random_state=self.seed + 417
        )
        self.splits = list(splitter.split(np.zeros(len(labels)), labels))
        fold_ids = np.empty(len(labels), dtype=np.int32)
        for fold, (_, valid_ids) in enumerate(self.splits):
            fold_ids[valid_ids] = fold

        tokenized = [_tokenize(t) for t in X_train]
        counts = Counter()
        gap_counts = Counter()
        for words, cases, gaps, original in tokenized:
            counts.update(words)
            gap_counts.update(gaps)

        self.vocab = {
            word: i + 3
            for i, (word, count) in enumerate(counts.most_common(115000))
        }
        self.gap_vocab = {
            gap: i + 2
            for i, (gap, count) in enumerate(gap_counts.most_common(512))
        }
        frequencies = np.zeros(len(self.vocab) + 3, dtype=np.float32)
        for word, index in self.vocab.items():
            frequencies[index] = counts[word]

        x, cases, gaps, _ = self._encode(tokenized)
        features = (x, cases, gaps)
        documents = [item[0] for item in tokenized]
        originals = [item[3] for item in tokenized]
        del tokenized, counts, gap_counts

        table, self.piece_vocab = _piece_table(self.vocab)
        table = table.to(self.device)
        nsub = len(self.piece_vocab) + 1

        self.retrieval = _Retrieval(self.classes)
        retrieval_matrix = self.retrieval.fit(originals, labels)
        retrieval_features = self.retrieval.features(
            retrieval_matrix,
            exclusion=fold_ids,
            row_ids=np.arange(len(labels)),
        )
        del retrieval_matrix, originals

        context = _learn_context(
            x,
            frequencies,
            self.device,
            min(self.deadline - 1300, time.monotonic() + 480),
            epochs=16,
        )

        self._fit_cnn_family(
            features,
            y,
            table,
            nsub,
            context,
            0,
            min(self.deadline - 100, time.monotonic() + 850),
        )

        if self._remaining() > 350:
            strings = [_clean(t) for t in X_train]
            matrix = self._sparse_features(documents, strings, fitting=True)
            del strings
            self._fit_sparse_family(
                matrix, y, min(self.deadline - 100, time.monotonic() + 650)
            )
            del matrix

        del documents

        if self._remaining() > 420:
            self._fit_transformer_family(
                features,
                y,
                min(32768, len(self.vocab) + 3),
                epochs=32,
                layers=4,
                deadline=min(
                    self.deadline - 100, time.monotonic() + 1550
                ),
                variant=0,
            )

        if self._remaining() > 260:
            self._fit_cnn_family(
                features,
                y,
                table,
                nsub,
                context,
                1,
                min(self.deadline - 85, time.monotonic() + 700),
            )

        if self._remaining() > 260:
            self._fit_cnn_family(
                features,
                y,
                table,
                nsub,
                context,
                2,
                min(self.deadline - 85, time.monotonic() + 650),
            )

        del table, context

        if self._remaining() > 550:
            self._fit_transformer_family(
                features,
                y,
                min(45000, len(self.vocab) + 3),
                epochs=26,
                layers=3,
                deadline=self.deadline - 80,
                variant=1,
            )

        if not self.families:
            raise RuntimeError("No classifier family completed within the fit budget.")

        self._fit_stackers(y, retrieval_features)
        del self.oof, self.splits
        self.has_sparse = any(kind == "sparse" for kind, _ in self.families)

        for kind, models in self.families:
            for model in models:
                model.eval()
                model.requires_grad_(False)
        for model in self.stackers:
            model.eval()
            model.requires_grad_(False)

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
                tokenized.extend(
                    [(["<empty>"], [1], ["<start>"], ["<empty>"])] * padding
                )

            original = [item[3] for item in tokenized]
            retrieval_matrix = self.retrieval.transform(original)
            retrieval = torch.as_tensor(
                self.retrieval.features(retrieval_matrix),
                device=self.device,
                dtype=torch.float32,
            )

            if self.has_sparse:
                documents = [item[0] for item in tokenized]
                strings = [_clean(t) for t in texts] + [""] * padding
                sparse = self._sparse_features(documents, strings)

            chunk_scores = []
            for offset in range(0, len(tokenized), _INFER_BATCH):
                end = offset + _INFER_BATCH
                x, cases, gaps, unknown = self._encode(
                    tokenized[offset:end], inference=True
                )
                if self.has_sparse:
                    inputs = _sparse_inputs(sparse[offset:end], self.device)

                family_logits = []
                for kind, models in self.families:
                    accumulated = torch.zeros(
                        (_INFER_BATCH, self.classes),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    if kind == "sparse":
                        for model in models:
                            accumulated.add_(model(*inputs).float())
                    else:
                        for model in models:
                            accumulated.add_(
                                model(x, cases, gaps, unknown).float()
                            )
                    family_logits.append(accumulated / len(models))

                logits = torch.stack(family_logits, dim=1)
                scores = torch.zeros(
                    (_INFER_BATCH, self.classes),
                    device=self.device,
                    dtype=torch.float32,
                )
                for model in self.stackers:
                    scores.add_(model(logits, retrieval[offset:end]))
                chunk_scores.append(scores)

            scores = torch.cat(chunk_scores, dim=0)
            results.append(scores[:actual].argmax(1).cpu().numpy())

        return np.concatenate(results).astype(np.int64, copy=False)
