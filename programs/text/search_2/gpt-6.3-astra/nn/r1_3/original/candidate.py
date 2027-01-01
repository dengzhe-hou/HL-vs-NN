import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 80
_SUBWORDS = 24
_INFERENCE_BATCH = 32


_TRANSLATE = str.maketrans({
    c: " " for c in
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    "\t\r\n\u00a0\u2010\u2011\u2012\u2013\u2014"
    "\u2015\u2018\u2019\u201c\u201d\u2026\u2022"
})


def _tokenize(text):
    text = text.lower()
    if "&" in text or "#" in text:
        text = (
            text.replace("&amp;", " and ")
            .replace("&quot;", " ")
            .replace("&lt;", " ")
            .replace("&gt;", " ")
            .replace("&nbsp;", " ")
            .replace("&#39;", "'")
            .replace("#39;", "'")
            .replace("&#36;", " dollar ")
            .replace("#36;", " dollar ")
            .replace("&#151;", " ")
            .replace("#151;", " ")
            .replace("&#133;", " ")
            .replace("#133;", " ")
        )
    text = (
        text.replace("u.s.", " us ")
        .replace("u.n.", " un ")
        .replace("u.k.", " uk ")
        .replace("s&p", " spindex ")
        .replace("'s ", " ")
        .replace("\u2019s ", " ")
        .replace("$", " dollar ")
        .replace("%", " percent ")
    )
    words = text.translate(_TRANSLATE).split()
    if len(words) > _LENGTH:
        words = words[:68] + words[-12:]
    return words


def _ngrams(word):
    word = "<" + word[:40] + ">"
    size = len(word)
    grams = []
    for n in (3, 4, 5):
        grams.extend(word[i:i + n] for i in range(size - n + 1))
    if len(grams) > _SUBWORDS:
        last = len(grams) - 1
        grams = [grams[i * last // (_SUBWORDS - 1)]
                 for i in range(_SUBWORDS)]
    return grams


class _Features:
    def __init__(self):
        self.word_index = {}
        self.char_index = {}

    def fit_transform(self, texts):
        documents = [_tokenize(t) for t in texts]
        counts = Counter(w for doc in documents for w in doc)
        ordered = counts.most_common(180000)
        self.word_index = {
            w: i + 2 for i, (w, count) in enumerate(ordered)
        }
        self.n_words = len(ordered) + 2
        self.frequencies = np.zeros(self.n_words, dtype=np.float32)
        self.frequencies[1] = 1
        for i, (_, count) in enumerate(ordered):
            self.frequencies[i + 2] = count

        x = np.zeros((len(documents), _LENGTH), dtype=np.int32)
        lookup = self.word_index.get
        for i, doc in enumerate(documents):
            if doc:
                x[i, :len(doc)] = [lookup(w, 1) for w in doc]
            else:
                x[i, 0] = 1
        del documents

        char_counts = Counter()
        for w, count in ordered:
            increment = min(count, 5)
            for gram in _ngrams(w):
                char_counts[gram] += increment
        self.char_index = {
            gram: i + 1
            for i, (gram, count) in enumerate(
                (item for item in char_counts.most_common(220000)
                 if item[1] >= 3)
            )
        }
        self.n_chars = len(self.char_index) + 1
        del char_counts

        self.char_table = np.zeros(
            (self.n_words, _SUBWORDS), dtype=np.int32
        )
        char_lookup = self.char_index.get
        for i, (word, _) in enumerate(ordered):
            ids = [char_lookup(g, 0) for g in _ngrams(word)]
            ids = [j for j in ids if j]
            if ids:
                self.char_table[i + 2, :len(ids)] = ids

        pairs = (
            x[:, :-1].astype(np.int64) * self.n_words
            + x[:, 1:]
        )
        pairs[x[:, 1:] == 0] = 0
        keys, values = np.unique(pairs, return_counts=True)
        valid = (keys != 0) & (values >= 2)
        keys = keys[valid]
        values = values[valid]
        if len(keys) > 350000:
            keep = np.argpartition(values, -350000)[-350000:]
            keys = np.sort(keys[keep])
        self.pair_keys = keys
        self.n_pairs = len(keys) + 1
        b = self._pair_ids(pairs)
        return x, b

    def _pair_ids(self, pairs):
        out = np.zeros((len(pairs), _LENGTH), dtype=np.int32)
        if self.pair_keys.size:
            pos = np.searchsorted(self.pair_keys, pairs)
            np.minimum(pos, len(self.pair_keys) - 1, out=pos)
            valid = self.pair_keys[pos] == pairs
            out[:, :-1] = np.where(valid, pos + 1, 0)
        return out

    def transform(self, texts):
        x = np.zeros((_INFERENCE_BATCH, _LENGTH), dtype=np.int32)
        x[:, 0] = 1
        unknown = []
        lookup = self.word_index.get
        for i, text in enumerate(texts):
            words = _tokenize(text)
            for j, word in enumerate(words):
                idx = lookup(word, 1)
                x[i, j] = idx
                if idx == 1:
                    unknown.append((i, j, word))
        pairs = x[:, :-1].astype(np.int64) * self.n_words + x[:, 1:]
        pairs[x[:, 1:] == 0] = 0
        b = self._pair_ids(pairs)
        chars = self.char_table[x]
        if unknown:
            lookup_char = self.char_index.get
            for i, j, word in unknown:
                ids = [lookup_char(g, 0) for g in _ngrams(word)]
                ids = [k for k in ids if k]
                if ids:
                    chars[i, j, :len(ids)] = ids
        return x, b, chars


def _embedding(n, d, scale=0.05):
    layer = nn.Embedding(n, d, padding_idx=0)
    with torch.no_grad():
        layer.weight.normal_(0.0, scale)
        layer.weight[0].zero_()
    return layer


def _pretrain(x, frequencies, device, deadline):
    n_words = len(frequencies)
    dim = 128
    source = _embedding(n_words, dim, 0.045).to(device)
    target = _embedding(n_words, dim, 0.045).to(device)
    params = list(source.parameters()) + list(target.parameters())
    opt = torch.optim.AdamW(
        params, lr=0.008, betas=(0.9, 0.99),
        weight_decay=0.002, fused=device.type == "cuda"
    )

    freq = torch.as_tensor(
        frequencies, device=device, dtype=torch.float32
    )
    freq = freq / freq.sum().clamp_min(1)
    threshold = 0.00035
    keep = (
        torch.sqrt(threshold / freq.clamp_min(1e-10))
        + threshold / freq.clamp_min(1e-10)
    ).clamp(max=1)
    keep[0] = 0
    keep[1] = 0

    batch_size = 512
    length = 40
    positions = torch.arange(_LENGTH, device=device)
    distance = (
        torch.arange(length, device=device)[:, None]
        - torch.arange(length, device=device)[None, :]
    ).abs().float()
    weight = (0.22 + 1.0 / (distance + 0.5))
    weight.fill_diagonal_(0)
    epochs = 30
    steps = max(1, math.ceil(len(x) / batch_size) * epochs)
    step = 0
    stop = False

    for epoch in range(epochs):
        permutation = torch.randperm(len(x), device=device)
        for indices in permutation.split(batch_size):
            if len(indices) < 4:
                continue
            if step % 50 == 0 and time.monotonic() >= deadline:
                stop = True
                break
            progress = step / steps
            lr = 0.008 * (
                0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * progress))
            )
            if step < 100:
                lr *= 0.2 + 0.8 * step / 100
            opt.param_groups[0]["lr"] = lr

            docs = x.index_select(0, indices)
            selected = torch.rand(
                docs.shape, device=device
            ) < keep[docs.long()]
            order = positions[None, :] + (~selected).long() * _LENGTH
            locations = order.topk(
                length, dim=1, largest=False, sorted=True
            ).indices
            ids = docs.gather(1, locations)
            ids = ids.masked_fill(~selected.gather(1, locations), 0)
            valid = ids.ne(0)
            a = source(ids)
            c = target(ids)

            positive = torch.bmm(a, c.transpose(1, 2)) - 1.6
            pw = weight[None, :, :] * valid[:, None, :]
            pw = pw / pw.sum(-1, keepdim=True).clamp_min(0.1)
            pos_loss = (F.softplus(-positive) * pw).sum(-1)

            shift = 1 + step % (len(indices) - 1)
            negatives = torch.roll(c, shift, 0)
            neg_valid = torch.roll(valid, shift, 0)
            negative = torch.bmm(
                a, negatives.transpose(1, 2)
            ) - 1.6
            neg_loss = (
                F.softplus(negative) * neg_valid[:, None, :]
            ).sum(-1) / neg_valid.sum(-1, keepdim=True).clamp_min(1)

            usable = valid & (valid.sum(1, keepdim=True) > 1)
            loss = (
                (pos_loss + 5.0 * neg_loss) * usable
            ).sum() / usable.sum().clamp_min(1)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        if stop:
            break

    with torch.no_grad():
        vectors = source.weight.detach() + target.weight.detach()
        frequent = torch.as_tensor(
            frequencies >= 5, device=device
        )
        if frequent.any():
            vectors = vectors - vectors[frequent].mean(0)
        vectors = F.normalize(vectors, dim=1) * (0.1 * math.sqrt(dim))
        confidence = torch.as_tensor(
            np.minimum(1.0, np.sqrt(frequencies / 4.0)),
            device=device, dtype=torch.float32
        )
        vectors = vectors * confidence[:, None]
        vectors[0].zero_()
        vectors[1].zero_()
        return vectors.contiguous()


class _TokenEncoder(nn.Module):
    def __init__(self, features, pretrained, use_chars, width,
                 word_drop, feature_drop):
        super().__init__()
        self.word_drop = word_drop
        self.feature_drop = feature_drop
        self.use_chars = use_chars
        self.has_pretrained = pretrained is not None
        self.word = _embedding(features.n_words, 96, 0.065)
        total = 96
        if self.has_pretrained:
            self.semantic = nn.Embedding.from_pretrained(
                pretrained.detach().clone(),
                freeze=False, padding_idx=0
            )
            total += pretrained.size(1)
        if use_chars:
            self.char = _embedding(features.n_chars, 64, 0.055)
            total += 64
        self.proj = nn.Linear(total, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, chars):
        mask = x.ne(0)
        ids = x
        if self.training and self.word_drop:
            dropped = torch.rand(
                x.shape, device=x.device
            ) < self.word_drop
            dropped[:, 0] = False
            ids = x.masked_fill(dropped & mask, 1)

        parts = [self.word(ids)]
        if self.has_pretrained:
            parts.append(self.semantic(ids))

        if self.use_chars:
            if self.training:
                offsets = torch.randint(
                    0, 3, (chars.size(0), 1, 1),
                    device=chars.device
                )
                loc = torch.arange(
                    0, _SUBWORDS, 3, device=chars.device
                )[None, None, :] + offsets
                chars = chars.gather(
                    2, loc.expand(-1, chars.size(1), -1)
                )
            count = chars.ne(0).sum(2, keepdim=True).clamp_min(1)
            sub = self.char(chars).sum(2) / count
            parts.append(sub * 3.0)

        h = torch.cat(parts, dim=2)
        if self.training:
            channel_mask = F.dropout(
                torch.ones_like(h[:, :1, :]),
                self.feature_drop, True
            )
            h = h * channel_mask
        h = self.norm(self.proj(h))
        return h * mask.unsqueeze(-1), mask


class _Pooling(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(width, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False)
        )

    def forward(self, h, mask):
        valid = mask.unsqueeze(-1)
        mean = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        maximum = h.masked_fill(~valid, -1e4).amax(1)
        scores = self.attention(h).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        attention = torch.softmax(scores, dim=1)
        weighted = (h * attention.unsqueeze(-1)).sum(1)
        return torch.cat((mean, maximum, weighted), dim=1)


class _CNN(nn.Module):
    def __init__(self, features, pretrained, use_chars, variant):
        super().__init__()
        width = 160
        channels = 128
        kernels = (1, 2, 3, 4) if variant == 0 else (1, 2, 3, 5)
        self.tokens = _TokenEncoder(
            features, pretrained, use_chars, width,
            0.075 if variant == 0 else 0.11, 0.18
        )
        self.convs = nn.ModuleList([
            nn.Conv1d(width, channels, k) for k in kernels
        ])
        self.kernels = kernels
        self.dropout = nn.Dropout(0.15)
        combined = 2 * channels * len(kernels) + width
        self.head = nn.Sequential(
            nn.LayerNorm(combined),
            nn.Dropout(0.45),
            nn.Linear(combined, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4)
        )
        self.direct = nn.Linear(width, 4)

    def forward(self, x, pairs, chars):
        h, mask = self.tokens(x, chars)
        denom = mask.sum(1, keepdim=True).clamp_min(1)
        mean = h.sum(1) / denom
        h = self.dropout(h).transpose(1, 2)
        valid = mask[:, None, :]
        pooled = [mean]
        for conv, k in zip(self.convs, self.kernels):
            z = F.gelu(conv(F.pad(h, (0, k - 1))))
            mx = z.masked_fill(~valid, -1e4).amax(2)
            avg = (z * valid).sum(2) / denom
            pooled.extend((mx, avg))
        return self.head(torch.cat(pooled, 1)) + self.direct(mean)


class _AttentionBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.output = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 3, width),
            nn.Dropout(dropout)
        )
        self.attention_dropout = dropout * 0.6

    def forward(self, h, mask):
        batch, length, width = h.shape
        qkv = self.qkv(self.norm1(h)).view(
            batch, length, 3, self.heads, self.dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.attention_dropout if self.training else 0.0
        )
        attended = attended.transpose(1, 2).reshape(
            batch, length, width
        )
        h = h + self.drop(self.output(attended))
        h = h + self.ff(self.norm2(h))
        return h * mask.unsqueeze(-1)


class _Transformer(nn.Module):
    def __init__(self, features, pretrained, use_chars, variant):
        super().__init__()
        width = 192
        self.tokens = _TokenEncoder(
            features, pretrained, use_chars, width,
            0.09 if variant == 0 else 0.06, 0.2
        )
        self.position = nn.Parameter(
            torch.randn(1, _LENGTH, width) * 0.12
        )
        self.blocks = nn.ModuleList([
            _AttentionBlock(width, 4, 0.17)
            for _ in range(2 if variant == 0 else 3)
        ])
        self.norm = nn.LayerNorm(width)
        self.pool = _Pooling(width)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Dropout(0.35),
            nn.Linear(width * 4, 192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 4)
        )

    def forward(self, x, pairs, chars):
        h, mask = self.tokens(x, chars)
        mean = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        h = h + self.position
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        return self.head(torch.cat((self.pool(h, mask), mean), 1))


class _Recurrent(nn.Module):
    def __init__(self, features, pretrained, use_chars, variant):
        super().__init__()
        width = 160
        self.tokens = _TokenEncoder(
            features, pretrained, use_chars, width,
            0.08, 0.18
        )
        self.rnn = nn.GRU(
            width, 112, num_layers=1, batch_first=True,
            bidirectional=True
        )
        self.norm = nn.LayerNorm(224)
        self.pool = _Pooling(224)
        self.head = nn.Sequential(
            nn.LayerNorm(224 * 3 + width),
            nn.Dropout(0.4),
            nn.Linear(224 * 3 + width, 192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 4)
        )

    def forward(self, x, pairs, chars):
        h, mask = self.tokens(x, chars)
        mean = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        z, _ = self.rnn(F.dropout(h, 0.16, self.training))
        z = self.norm(z)
        pooled = self.pool(z, mask)
        return self.head(torch.cat((pooled, mean), 1))


class _Bag(nn.Module):
    def __init__(self, features, pretrained, use_chars, variant):
        super().__init__()
        self.use_chars = use_chars
        self.has_pretrained = pretrained is not None
        self.word = _embedding(features.n_words, 128, 0.035)
        self.pair = _embedding(features.n_pairs, 64, 0.025)
        if use_chars:
            self.char = _embedding(features.n_chars, 64, 0.035)
        if self.has_pretrained:
            self.semantic = nn.Embedding.from_pretrained(
                pretrained.detach().clone(),
                freeze=False, padding_idx=0
            )
        freq = torch.as_tensor(features.frequencies).float()
        idf = torch.log(
            (float(freq.sum()) + 10.0) / (freq + 10.0)
        )
        idf = (idf / 8.0).clamp(0.25, 1.6)
        idf[0] = 0
        idf[1] = 0.3
        self.register_buffer("idf", idf)
        self.variant = variant
        dim = 128 + 64 + 128
        if use_chars:
            dim += 64
        if self.has_pretrained:
            dim += pretrained.size(1)

        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, 4)
        self.head = nn.Sequential(
            nn.Dropout(0.45),
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, 4)
        )

    def forward(self, x, pairs, chars):
        valid = x.ne(0)
        word_weight = self.idf[x.long()]
        if self.variant:
            word_weight = word_weight.sqrt()
        if self.training:
            retain = torch.rand(
                x.shape, device=x.device
            ) > (0.22 if self.variant else 0.16)
            retain[:, 0] = True
            word_weight = word_weight * retain
        denominator = word_weight.square().sum(
            1, keepdim=True
        ).clamp_min(1).sqrt()
        weights = word_weight.unsqueeze(-1)
        words = self.word(x)
        word_sum = (words * weights).sum(1) / denominator
        max_words = words.masked_fill(
            (word_weight == 0).unsqueeze(-1), -1e3
        ).amax(1)
        max_words = max_words.clamp_min(-1)

        pair_valid = pairs.ne(0)
        if self.training:
            pair_valid = pair_valid & (
                torch.rand(pairs.shape, device=pairs.device) > 0.25
            )
        pair_sum = (
            self.pair(pairs) * pair_valid.unsqueeze(-1)
        ).sum(1) / pair_valid.sum(1, keepdim=True).clamp_min(1).sqrt()

        parts = [word_sum, pair_sum, max_words * 0.45]
        if self.use_chars:
            if self.training:
                offsets = torch.randint(
                    0, 3, (chars.size(0), 1, 1),
                    device=chars.device
                )
                loc = torch.arange(
                    0, _SUBWORDS, 3, device=chars.device
                )[None, None, :] + offsets
                chars = chars.gather(
                    2, loc.expand(-1, chars.size(1), -1)
                )
            char_count = chars.ne(0).sum(2, keepdim=True).clamp_min(1)
            sub = self.char(chars).sum(2) / char_count
            parts.append(
                (sub * weights).sum(1) * 2.5 / denominator
            )
        if self.has_pretrained:
            sem = self.semantic(x)
            parts.append(
                (sem * weights).sum(1) * 0.35 / denominator
            )

        pooled = self.norm(torch.cat(parts, dim=1))
        return self.linear(
            F.dropout(pooled, 0.25, self.training)
        ) + self.head(pooled)


def _optimizer(model, kind, device):
    regular = []
    unregularized = []
    lexical = []
    semantic = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("semantic.weight"):
            semantic.append(parameter)
        elif (
            name.endswith("word.weight")
            or name.endswith("char.weight")
            or name.endswith("pair.weight")
        ):
            lexical.append(parameter)
        elif parameter.ndim < 2 or "position" in name:
            unregularized.append(parameter)
        else:
            regular.append(parameter)

    if kind == "bag":
        base_lr, lexical_lr, semantic_lr = 0.002, 0.006, 0.0012
    elif kind == "transformer":
        base_lr, lexical_lr, semantic_lr = 0.00075, 0.0035, 0.0008
    elif kind == "gru":
        base_lr, lexical_lr, semantic_lr = 0.0013, 0.004, 0.001
    else:
        base_lr, lexical_lr, semantic_lr = 0.0014, 0.0045, 0.001

    groups = []
    for params, lr, decay in (
        (regular, base_lr, 0.035),
        (unregularized, base_lr, 0.0),
        (lexical, lexical_lr, 0.01),
        (semantic, semantic_lr, 0.005),
    ):
        if params:
            groups.append({
                "params": params,
                "lr": lr,
                "initial_lr": lr,
                "weight_decay": decay,
            })
    return torch.optim.AdamW(
        groups, betas=(0.9, 0.98), eps=1e-8,
        fused=device.type == "cuda"
    )


def _train_model(model, kind, x, b, char_table, y, epochs,
                 batch_size, deadline, device, smoothing):
    optimizer = _optimizer(model, kind, device)
    steps_per_epoch = math.ceil(len(y) / batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup = max(1, int(steps_per_epoch * 0.55))
    use_amp = device.type == "cuda" and kind != "gru"
    step = 0
    snapshots = 0
    average = None
    completed_epochs = 0
    stop = False
    use_chars = (
        model.use_chars if kind == "bag" else model.tokens.use_chars
    )

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(y), device=device)
        for idx in indices.split(batch_size):
            if step % 40 == 0 and time.monotonic() >= deadline:
                stop = True
                break

            if step < warmup:
                factor = 0.15 + 0.85 * step / warmup
            else:
                progress = (step - warmup) / max(1, total_steps - warmup)
                factor = 0.08 + 0.92 * (
                    0.5 + 0.5 * math.cos(math.pi * progress)
                )
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * factor

            xx = x.index_select(0, idx)
            bb = b.index_select(0, idx) if kind == "bag" else None
            cc = char_table[xx.long()] if use_chars else None
            yy = y.index_select(0, idx)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_amp
            ):
                logits = model(xx, bb, cc)
                loss = F.cross_entropy(
                    logits.float(), yy, label_smoothing=smoothing
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 3.0, foreach=True
            )
            optimizer.step()
            step += 1

        if stop:
            break

        completed_epochs += 1
        if completed_epochs >= max(2, epochs - 3):
            with torch.no_grad():
                if average is None:
                    average = [
                        p.detach().clone() for p in model.parameters()
                    ]
                else:
                    alpha = 1.0 / (snapshots + 1)
                    torch._foreach_lerp_(
                        average,
                        [p.detach() for p in model.parameters()],
                        alpha
                    )
                snapshots += 1

    if average is not None:
        with torch.no_grad():
            for parameter, value in zip(model.parameters(), average):
                parameter.copy_(value)
    model.eval()
    model.requires_grad_(False)
    return completed_epochs, step


class Classifier:
    def __init__(self):
        self.models = []
        self.features = None
        self.device = None

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        device = self.device

        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.models = []
        self.features = _Features()
        word_ids, pair_ids = self.features.fit_transform(X_train)

        x = torch.as_tensor(word_ids, dtype=torch.int32, device=device)
        b = torch.as_tensor(pair_ids, dtype=torch.int32, device=device)
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            dtype=torch.long, device=device
        )
        char_table = torch.as_tensor(
            self.features.char_table, dtype=torch.int32, device=device
        )
        del word_ids, pair_ids

        deadline = started + 4070.0
        pretrain_deadline = min(
            started + 620.0,
            time.monotonic() + 540.0
        )
        pretrained = _pretrain(
            x, self.features.frequencies, device, pretrain_deadline
        )

        specifications = [
            ("cnn", True, True, 0, 8, 256, 1.25, 0.025),
            ("bag", True, True, 0, 10, 384, 1.05, 0.020),
            ("gru", True, True, 0, 7, 256, 1.20, 0.025),
            ("transformer", True, True, 0, 8, 256, 1.15, 0.035),
            ("cnn", True, False, 1, 8, 256, 1.05, 0.020),
            ("bag", False, True, 1, 10, 384, 0.90, 0.025),
            ("cnn", False, True, 1, 9, 256, 0.95, 0.025),
            ("transformer", True, False, 1, 8, 256, 1.00, 0.035),
            ("gru", True, False, 1, 7, 256, 1.00, 0.020),
            ("cnn", True, True, 1, 8, 256, 1.10, 0.030),
        ]

        constructors = {
            "cnn": _CNN,
            "bag": _Bag,
            "gru": _Recurrent,
            "transformer": _Transformer,
        }
        durations = {}

        for index, spec in enumerate(specifications):
            kind, use_pretrain, use_chars, variant, epochs, batch_size, weight, smoothing = spec
            now = time.monotonic()
            if self.models and now >= deadline - 20:
                break
            if (
                self.models and kind in durations
                and now + durations[kind] * 0.65 > deadline
            ):
                continue

            torch.manual_seed(int(seed) + 104729 * (index + 1))
            vectors = pretrained if use_pretrain else None
            model = constructors[kind](
                self.features, vectors, use_chars, variant
            ).to(device)

            training_start = time.monotonic()
            completed, steps = _train_model(
                model, kind, x, b, char_table, y,
                epochs, batch_size, deadline, device, smoothing
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            durations[kind] = time.monotonic() - training_start

            if completed >= 2 or (not self.models and steps > 0):
                if completed < epochs:
                    weight *= min(1.0, completed / max(1, epochs - 2))
                    weight = max(weight, 0.25)
                self.models.append((model, float(weight)))
            else:
                del model

            if time.monotonic() >= deadline:
                break

        if not self.models:
            raise RuntimeError("Training did not complete a classifier.")

        del x, b, y, char_table, pretrained

        self.total_weight = sum(weight for _, weight in self.models)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warm_x = torch.ones(
                (_INFERENCE_BATCH, _LENGTH),
                dtype=torch.int32, device=device
            )
            warm_b = torch.zeros_like(warm_x)
            warm_c = torch.zeros(
                (_INFERENCE_BATCH, _LENGTH, _SUBWORDS),
                dtype=torch.int32, device=device
            )
            self._predict_tensor(warm_x, warm_b, warm_c)
            if device.type == "cuda":
                torch.cuda.synchronize()
        return self

    def _predict_tensor(self, x, b, chars):
        scores = torch.zeros(
            (x.size(0), 4), device=self.device, dtype=torch.float32
        )
        probabilities = torch.zeros_like(scores)
        for model, weight in self.models:
            logits = model(x, b, chars).float()
            logits = logits - logits.mean(1, keepdim=True)
            logits = logits.clamp(-9.0, 9.0)
            scores.add_(logits, alpha=weight)
            probabilities.add_(
                torch.softmax(logits / 1.25, dim=1), alpha=weight
            )
        scores = scores / self.total_weight
        probabilities = probabilities / self.total_weight
        combined = 0.68 * scores + 0.32 * torch.log(
            probabilities.clamp_min(1e-7)
        )
        return combined.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, _INFERENCE_BATCH):
            end = min(start + _INFERENCE_BATCH, n)
            xx, bb, cc = self.features.transform(X[start:end])
            x = torch.as_tensor(
                xx, dtype=torch.int32, device=self.device
            )
            b = torch.as_tensor(
                bb, dtype=torch.int32, device=self.device
            )
            chars = torch.as_tensor(
                cc, dtype=torch.int32, device=self.device
            )
            labels = self._predict_tensor(x, b, chars)
            result[start:end] = labels[:end - start].cpu().numpy()
        return result
