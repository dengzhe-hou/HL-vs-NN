import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 96
_INFERENCE_BATCH = 32
_CHAR_LENGTH = 24

_TRANSLATION = str.maketrans(
    {c: " " for c in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\t\r\n"
     "“”‘’–—…•·«»"}
)

_DIGITS = str.maketrans("0123456789", "0000000000")


def _tokenize(text):
    text = text.lower()
    if "&" in text or "#" in text:
        text = (
            text.replace("&amp;", " and ")
            .replace("&quot;", " ")
            .replace("&#39;", "'")
            .replace("&#146;", "'")
            .replace("&#36;", " dollar ")
            .replace("&lt;", " ")
            .replace("&gt;", " ")
            .replace("&nbsp;", " ")
            .replace("#39;", "'")
            .replace("#36;", " dollar ")
        )
    text = (
        text.replace("u.s.a.", " usa ")
        .replace("u.s.", " usa ")
        .replace("u.n.", " un ")
        .replace("u.k.", " uk ")
        .replace("a.p.", " ap ")
        .replace("'s ", " ")
        .replace("’s ", " ")
        .replace("$", " dollar ")
        .replace("%", " percent ")
    )
    words = text.translate(_TRANSLATION).split()
    return [
        w.translate(_DIGITS) if any(c.isdigit() for c in w) else w
        for w in words[:_LENGTH]
    ]


def _chargrams(word):
    word = "<" + word[:30] + ">"
    grams = []
    for n in (3, 4, 5):
        grams.extend(word[i:i + n] for i in range(len(word) - n + 1))
    if len(word) >= 5:
        grams.append("p:" + word[1:4])
        grams.append("s:" + word[-4:-1])
    return grams


def _lookup(weight, indices):
    return weight.index_select(0, indices.reshape(-1)).reshape(
        *indices.shape, weight.shape[1]
    )


def _cosine(step, total, warmup, floor=0.06):
    if step < warmup:
        return 0.08 + 0.92 * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (1.0 - floor) * 0.5 * (
        1.0 + math.cos(math.pi * min(1.0, progress))
    )


def _optimizer(groups, lr, cuda, betas=(0.9, 0.99), decay=0.01):
    return torch.optim.AdamW(
        groups, lr=lr, betas=betas, eps=1e-8,
        weight_decay=decay, fused=cuda
    )


class _DistributionalModel(nn.Module):
    def __init__(self, size, dimension):
        super().__init__()
        self.left = nn.Parameter(torch.empty(size, dimension))
        self.right = nn.Parameter(torch.empty(size, dimension))
        nn.init.normal_(self.left, std=0.06)
        nn.init.normal_(self.right, std=0.06)

    def forward(self, center, positive, negative, valid):
        a = self.left.index_select(0, center)
        b = _lookup(self.right, positive)
        c = _lookup(self.right, negative)
        positive_score = torch.bmm(b, a.unsqueeze(2)).squeeze(2)
        negative_score = torch.bmm(c, a.unsqueeze(2)).squeeze(2)
        positive_loss = (F.softplus(-positive_score) * valid).sum()
        negative_loss = F.softplus(negative_score).sum()
        return (
            positive_loss / valid.sum().clamp_min(1.0)
            + 4.0 * negative_loss / negative.numel()
        )


class _ConvBlock(nn.Module):
    def __init__(self, width, kernel, dropout, dilation=1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width, width * 2, kernel,
            padding=dilation * (kernel // 2), dilation=dilation
        )
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, mask):
        z = self.norm(h) * mask
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        z = F.glu(z, dim=-1)
        z = self.out(self.dropout(z))
        return (h + self.dropout(z)) * mask


class _AttentionBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dimension = width // heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 3, width),
        )
        self.dropout = nn.Dropout(dropout)
        self.rate = dropout

    def forward(self, h, mask):
        batch, length, width = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(
            batch, length, 3, self.heads, self.dimension
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        valid = mask[:, None, :, 0].bool().unsqueeze(2)
        if self.training:
            z = F.scaled_dot_product_attention(
                q, k, v, attn_mask=valid, dropout_p=self.rate
            )
        else:
            scores = torch.matmul(q, k.transpose(-1, -2))
            scores = scores * (self.dimension ** -0.5)
            scores = scores.masked_fill(~valid, -1e4)
            z = torch.matmul(scores.softmax(-1), v)
        z = z.transpose(1, 2).reshape(batch, length, width)
        h = (h + self.dropout(self.out(z))) * mask
        return (h + self.dropout(self.ff(self.norm2(h)))) * mask


class _TokenEncoder(nn.Module):
    def __init__(self, initial, char_count, char_ids, word_map, width, mode):
        super().__init__()
        self.word = nn.Parameter(initial.clone())
        self.char = nn.Parameter(torch.empty(char_count, 64))
        nn.init.normal_(self.char, std=0.13)
        with torch.no_grad():
            self.char[0].zero_()
        self.register_buffer("char_ids", char_ids)
        self.register_buffer("word_map", word_map)
        self.register_buffer(
            "char_scale",
            char_ids.ne(0).sum(1).clamp_min(1).float().rsqrt()
        )
        self.projection = nn.Linear(initial.shape[1] + 64, width)
        self.norm = nn.LayerNorm(width)
        self.mode = mode

    def forward(self, x):
        words = self.word_map[x]
        w = _lookup(self.word, words)
        ids = self.char_ids[x]
        c = _lookup(self.char, ids)
        c = (c * ids.ne(0).unsqueeze(-1)).sum(-2)
        c = c * self.char_scale[x].unsqueeze(-1)
        if self.training:
            if self.mode == 2:
                drop_word, drop_char = 0.12, 0.20
            else:
                drop_word, drop_char = 0.17, 0.16
            w = w * F.dropout(
                torch.ones_like(w[..., :1]), drop_word, True
            )
            c = c * F.dropout(
                torch.ones_like(c[..., :1]), drop_char, True
            )
        h = self.projection(torch.cat((w, c), dim=-1))
        return self.norm(h)

    @torch.no_grad()
    def materialize(self):
        self.eval()
        device = self.word.device
        table = torch.cat([
            self(ids)
            for ids in torch.arange(
                self.word_map.numel(), device=device
            ).split(2048)
        ])
        table[0].zero_()
        return nn.Embedding.from_pretrained(table, freeze=True, padding_idx=0)


class _NewsEncoder(nn.Module):
    def __init__(self, initial, char_count, char_ids, word_map, mode):
        super().__init__()
        width = 192
        self.mode = mode
        self.tokens = _TokenEncoder(
            initial, char_count, char_ids, word_map, width, mode
        )
        self.position = nn.Parameter(torch.randn(1, _LENGTH, width) * 0.035)
        self.position_bias = nn.Parameter(torch.zeros(1, _LENGTH, 4))
        self.blocks = nn.ModuleList()

        if mode == 0:
            self.blocks.extend([
                _ConvBlock(width, 3, 0.16),
                _ConvBlock(width, 3, 0.16),
                _ConvBlock(width, 3, 0.16, dilation=2),
            ])
        elif mode == 1:
            self.blocks.extend([
                _ConvBlock(width, 3, 0.14),
                _AttentionBlock(width, 4, 0.14),
                _AttentionBlock(width, 4, 0.14),
            ])
        elif mode == 2:
            self.blocks.extend([
                _ConvBlock(width, 5, 0.18),
                _ConvBlock(width, 3, 0.18),
            ])
        else:
            self.blocks.extend([
                _AttentionBlock(width, 4, 0.15),
                _ConvBlock(width, 3, 0.15),
                _AttentionBlock(width, 4, 0.15),
            ])

        self.final_norm = nn.LayerNorm(width)
        self.attention = nn.Sequential(
            nn.Linear(width, 96),
            nn.Tanh(),
            nn.Linear(96, 4),
        )
        self.pool_projection = nn.Linear(width, 48)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Dropout(0.32),
            nn.Linear(width * 4, 256),
            nn.GELU(),
            nn.Dropout(0.27),
            nn.Linear(256, 4),
        )
        self.auxiliary = nn.Linear(width, 4)

    def forward(self, x):
        valid = x.ne(0)
        if self.training:
            keep = torch.rand(x.shape, device=x.device) >= (
                0.12 if self.mode != 2 else 0.16
            )
            keep[:, 0] = True
            valid = valid & keep

        mask = valid.unsqueeze(-1)
        h = self.tokens(x)
        if self.training:
            h = h * F.dropout(
                torch.ones_like(h[:, :1, :]), 0.22, True
            )
        h = h * mask
        den = mask.sum(1).clamp_min(1).to(h.dtype)
        original_mean = h.sum(1) / den
        h = (h + self.position[:, :x.shape[1]]) * mask

        for block in self.blocks:
            h = block(h, mask)

        h = self.final_norm(h)
        mean = (h * mask).sum(1) / den
        maximum = h.masked_fill(~mask, -1e4).amax(1)
        score = self.attention(h) + self.position_bias[:, :x.shape[1]]
        score = score.masked_fill(~mask, -1e4)
        weights = score.softmax(1)
        attended = torch.bmm(
            weights.transpose(1, 2), self.pool_projection(h)
        ).flatten(1)

        features = torch.cat((original_mean, mean, maximum, attended), dim=1)
        logits = self.head(features)
        if self.training:
            return logits, self.auxiliary(original_mean)
        return logits


class _NgramNetwork(nn.Module):
    def __init__(self, size, width=64):
        super().__init__()
        self.table = nn.Parameter(torch.empty(size, width))
        nn.init.normal_(self.table, std=0.035)
        with torch.no_grad():
            self.table[0].zero_()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, 4)
        self.mlp = nn.Sequential(
            nn.Dropout(0.28),
            nn.Linear(width, 128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128, 4),
        )

    def forward(self, ids, weights):
        if self.training:
            weights = F.dropout(weights, 0.38, True)
        h = (_lookup(self.table, ids) * weights.unsqueeze(-1)).sum(1)
        h = self.norm(h)
        return self.linear(h) + self.mlp(h)


class Classifier:
    def __init__(self):
        self.models = []
        self.sparse_models = []

    def _prepare_vocabulary(self, X):
        tokenized = [_tokenize(t) for t in X]
        counts = Counter()
        for words in tokenized:
            counts.update(words)
        ordered = counts.most_common(150000)
        self.vocab = {word: i + 2 for i, (word, _) in enumerate(ordered)}
        self.vocab_size = len(ordered) + 2

        frequencies = np.zeros(self.vocab_size, dtype=np.int64)
        frequencies[1] = 1
        for i, (_, count) in enumerate(ordered, 2):
            frequencies[i] = count

        x = np.zeros((len(X), _LENGTH), dtype=np.int32)
        for i, words in enumerate(tokenized):
            ids = [self.vocab.get(w, 1) for w in words] or [1]
            x[i, :len(ids)] = ids
        del tokenized

        char_counts = Counter()
        for word, count in ordered:
            if count >= 2:
                char_counts.update(_chargrams(word))
        char_vocab = {
            g: i + 1
            for i, (g, _) in enumerate(char_counts.most_common(100000))
        }
        char_ids = np.zeros(
            (self.vocab_size, _CHAR_LENGTH), dtype=np.int32
        )
        for i, (word, _) in enumerate(ordered, 2):
            grams = _chargrams(word)
            ids = [char_vocab[g] for g in grams if g in char_vocab]
            if len(ids) > _CHAR_LENGTH:
                ids = ids[:12] + ids[-12:]
            char_ids[i, :len(ids)] = ids

        known = np.flatnonzero(frequencies >= 3)
        word_map = np.ones(self.vocab_size, dtype=np.int64)
        word_map[0] = 0
        word_map[known] = np.arange(len(known), dtype=np.int64) + 2
        word_freq = np.zeros(len(known) + 2, dtype=np.float64)
        word_freq[2:] = frequencies[known]
        word_freq[1] = max(1, frequencies[word_map == 1].sum())

        return (
            x, word_map, word_freq, char_ids, len(char_vocab) + 1
        )

    def _encode(self, X):
        x = np.zeros((len(X), _LENGTH), dtype=np.int32)
        get = self.vocab.get
        for i, text in enumerate(X):
            ids = [get(w, 1) for w in _tokenize(text)] or [1]
            x[i, :len(ids)] = ids
        return x

    def _pretrain(self, x, word_map, frequencies, deadline):
        device = self.device
        size = len(frequencies)
        model = _DistributionalModel(size, 128).to(device)
        mapped = word_map[x]
        rows, cols = np.nonzero(mapped >= 2)
        words = torch.as_tensor(
            mapped[rows, cols], dtype=torch.long, device=device
        )
        documents = torch.as_tensor(rows, dtype=torch.int32, device=device)
        del mapped, rows, cols

        if words.numel() < 16:
            return torch.randn(size, 256, device=device) * 0.12

        freq = torch.as_tensor(
            frequencies, dtype=torch.float32, device=device
        )
        relative = freq / freq.sum().clamp_min(1.0)
        threshold = 0.0006
        keep_prob = (
            (threshold / relative.clamp_min(1e-12)).sqrt()
            + threshold / relative.clamp_min(1e-12)
        ).clamp_max(1.0)
        noise = freq.pow(0.75)
        noise[:2] = 0
        noise = noise / noise.sum()
        cdf = noise.cumsum(0)
        cdf[-1] = 1.0

        opt = _optimizer(
            model.parameters(), 0.005, self.cuda,
            betas=(0.9, 0.99), decay=0.001
        )
        batch_size = 4096
        epochs = 14
        expected = max(
            1, int((keep_prob * freq).sum().item() / batch_size)
        )
        total_steps = epochs * expected
        offsets = torch.tensor(
            [-3, -2, -1, 1, 2, 3], device=device
        )
        directions = torch.tensor([-1, 1], device=device)
        steps = 0
        finished = False

        for epoch in range(epochs):
            keep = torch.rand(words.shape, device=device) < keep_prob[words]
            tokens = words[keep]
            docs = documents[keep]
            length = tokens.numel()
            if length < 8:
                break
            permutation = torch.randperm(length, device=device)
            for idx in permutation.split(batch_size):
                if idx.numel() < 8:
                    continue
                if steps % 64 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        finished = True
                        break

                n = idx.numel()
                near = idx[:, None] + offsets
                far = idx[:, None] + torch.randint(
                    4, 16, (n, 2), device=device
                ) * directions
                context = torch.cat((near, far), dim=1)
                valid = (context >= 0) & (context < length)
                context.clamp_(0, length - 1)
                valid = valid & (docs[context] == docs[idx, None])
                valid = valid.float()
                valid[:, 6:] *= 0.65

                neg = torch.searchsorted(
                    cdf, torch.rand((n, 24), device=device)
                ).clamp_(2, size - 1)

                lr = 0.005 * _cosine(
                    steps, total_steps, min(400, expected), 0.10
                )
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                loss = model(tokens[idx], tokens[context], neg, valid)
                loss.backward()
                opt.step()
                steps += 1
            if finished:
                break

        with torch.no_grad():
            vectors = []
            for matrix in (model.left, model.right):
                weights = freq[2:].sqrt()
                center = (
                    matrix[2:] * weights[:, None]
                ).sum(0) / weights.sum().clamp_min(1)
                vec = F.normalize(matrix - center, dim=1) * 1.65
                vec[0].zero_()
                vec[1] = vec[2:].mean(0)
                vectors.append(vec)
            return torch.cat(vectors, dim=1).contiguous()

    def _fit_ngrams(self, x):
        n = len(x)
        base = self.vocab_size
        left = x[:, :-1].astype(np.int64)
        right = x[:, 1:].astype(np.int64)
        pairs = left * base + right
        valid = (left >= 2) & (right >= 2)
        keys, counts = np.unique(pairs[valid], return_counts=True)
        selected = counts >= 2
        keys = keys[selected]
        counts = counts[selected]
        if len(keys) > 350000:
            chosen = np.argpartition(counts, -350000)[-350000:]
            keys = np.sort(keys[chosen])
        self.pair_keys = keys
        del left, right, pairs, valid, counts, selected
        ids = self._ngram_ids(x)
        size = base + len(keys)

        df = np.zeros(size, dtype=np.int64)
        for row in ids:
            df[np.unique(row)] += 1
        idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
        idf = np.power(idf, 0.72).astype(np.float32)
        idf[base:] *= 0.80
        idf[0] = 0.0
        idf[1] = 0.0
        self.ngram_idf = idf
        return ids, self._ngram_weights(ids)

    def _ngram_ids(self, x):
        base = self.vocab_size
        left = x[:, :-1].astype(np.int64)
        right = x[:, 1:].astype(np.int64)
        pairs = left * base + right
        keys = self.pair_keys
        bigrams = np.zeros_like(x[:, :-1])
        if keys.size:
            positions = np.searchsorted(keys, pairs)
            positions = np.minimum(positions, len(keys) - 1)
            valid = (
                (left >= 2) & (right >= 2) & (keys[positions] == pairs)
            )
            bigrams[valid] = positions[valid] + base
        return np.concatenate((x, bigrams), axis=1)

    def _ngram_weights(self, ids):
        weights = self.ngram_idf[ids].copy()
        order = np.argsort(ids, axis=1, kind="stable")
        sorted_ids = np.take_along_axis(ids, order, axis=1)
        repeats = np.zeros_like(sorted_ids, dtype=bool)
        repeats[:, 1:] = sorted_ids[:, 1:] == sorted_ids[:, :-1]
        sorted_weights = np.take_along_axis(weights, order, axis=1)
        sorted_weights[repeats] *= 0.33
        np.put_along_axis(weights, order, sorted_weights, axis=1)
        scale = np.sqrt(
            np.maximum((weights * weights).sum(1, keepdims=True), 1e-8)
        )
        weights /= scale
        return weights

    def _train_sparse(self, ids, weights, y, deadline, variant):
        model = _NgramNetwork(
            len(self.ngram_idf), 64 if variant == 0 else 96
        ).to(self.device)
        opt = _optimizer(
            [
                {"params": [model.table], "lr": 0.010},
                {
                    "params": [
                        p for name, p in model.named_parameters()
                        if name != "table"
                    ],
                    "lr": 0.003,
                },
            ],
            0.003, self.cuda, decay=0.025
        )
        batch_size = 512
        epochs = 10
        n = len(y)
        batches = (n + batch_size - 1) // batch_size
        steps = 0

        for epoch in range(epochs):
            model.train()
            stop = False
            for idx in torch.randperm(n, device=self.device).split(batch_size):
                if steps % 40 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        stop = True
                        break
                factor = _cosine(steps, epochs * batches, batches // 2)
                opt.param_groups[0]["lr"] = 0.010 * factor
                opt.param_groups[1]["lr"] = 0.003 * factor
                opt.zero_grad(set_to_none=True)
                logits = model(ids[idx], weights[idx])
                loss = F.cross_entropy(
                    logits, y[idx], label_smoothing=0.025
                )
                loss.backward()
                opt.step()
                steps += 1
            if stop:
                break

        if steps >= min(batches, 20):
            model.eval()
            model.requires_grad_(False)
            self.sparse_models.append(model)

    def _train_encoder(
        self, x, y, initial, char_count, char_ids, word_map,
        mode, deadline, variant
    ):
        model = _NewsEncoder(
            initial, char_count, char_ids, word_map, mode
        ).to(self.device)

        word_lr = 0.0015 if variant == 0 else 0.0024
        char_lr = 0.0032
        body_lr = 0.0012 if mode in (0, 2) else 0.00085

        groups = [
            {"params": [model.tokens.word], "lr": word_lr,
             "weight_decay": 0.008},
            {"params": [model.tokens.char], "lr": char_lr,
             "weight_decay": 0.012},
            {
                "params": [
                    p for name, p in model.named_parameters()
                    if name not in ("tokens.word", "tokens.char")
                ],
                "lr": body_lr,
                "weight_decay": 0.035,
            },
        ]
        opt = _optimizer(groups, body_lr, self.cuda)
        batch_size = 256
        epochs = 11 if mode in (0, 2) else 12
        n = len(y)
        batches = (n + batch_size - 1) // batch_size
        total = epochs * batches
        warmup = max(1, int(0.9 * batches))
        steps = 0
        averaged = None
        average_count = 0
        stop = False

        for epoch in range(epochs):
            model.train()
            permutation = torch.randperm(n, device=self.device)
            for idx in permutation.split(batch_size):
                if steps % 32 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        stop = True
                        break

                factor = _cosine(steps, total, warmup, 0.045)
                opt.param_groups[0]["lr"] = word_lr * factor
                opt.param_groups[1]["lr"] = char_lr * factor
                opt.param_groups[2]["lr"] = body_lr * factor
                opt.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda
                ):
                    logits, aux = model(x[idx])
                    target = y[idx]
                    loss = F.cross_entropy(
                        logits.float(), target, label_smoothing=0.025
                    )
                    loss = loss + 0.16 * F.cross_entropy(
                        aux.float(), target, label_smoothing=0.035
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                steps += 1

            if stop:
                break

            if epoch >= epochs - 4:
                with torch.no_grad():
                    if averaged is None:
                        averaged = [
                            p.detach().clone() for p in model.parameters()
                        ]
                    else:
                        torch._foreach_add_(
                            averaged, [p.detach() for p in model.parameters()]
                        )
                    average_count += 1

        if steps < min(batches, 40):
            return

        if average_count >= 2:
            with torch.no_grad():
                for p, avg in zip(model.parameters(), averaged):
                    p.copy_(avg.div_(average_count))
        del averaged, opt
        model.eval()
        model.tokens = model.tokens.materialize()
        model.requires_grad_(False)
        self.models.append(model)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4110.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.models = []
        self.sparse_models = []

        if self.cuda:
            device_index = torch.cuda.current_device()
            self.device = torch.device("cuda", device_index)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            properties = torch.cuda.get_device_properties(device_index)
            total_memory = int(properties.total_memory)
            limit = min(
                36 * 1024 ** 3,
                total_memory - 4 * 1024 ** 3
            )
            if limit > 0:
                torch.cuda.set_per_process_memory_fraction(
                    float(limit / total_memory),
                    device_index
                )
        else:
            self.device = torch.device("cpu")

        x_np, word_map_np, frequencies, chars_np, char_count = (
            self._prepare_vocabulary(X_train)
        )

        y_np = np.array(
            y_train, dtype=np.int64, order="C", copy=True
        ).reshape(-1)
        y = torch.from_numpy(y_np).to(
            device=self.device, dtype=torch.long
        )
        x = torch.from_numpy(x_np).to(
            device=self.device, dtype=torch.long
        )
        char_ids = torch.from_numpy(chars_np).to(
            device=self.device, dtype=torch.long
        )
        word_map = torch.from_numpy(word_map_np).to(
            device=self.device, dtype=torch.long
        )
        del chars_np, y_np

        initial = self._pretrain(
            x_np, word_map_np, frequencies,
            min(deadline, start + 850.0)
        )

        ids_np, weights_np = self._fit_ngrams(x_np)
        sparse_ids = torch.from_numpy(ids_np).to(
            device=self.device, dtype=torch.long
        )
        sparse_weights = torch.from_numpy(weights_np).to(
            device=self.device, dtype=torch.float32
        )
        del ids_np, weights_np, x_np

        self._train_sparse(
            sparse_ids, sparse_weights, y,
            min(deadline, time.monotonic() + 300.0), 0
        )

        configurations = [
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 1),
            (0, 1),
            (1, 1),
        ]

        for i, (mode, variant) in enumerate(configurations):
            now = time.monotonic()
            remaining = deadline - now
            if remaining < 80.0:
                break
            left = len(configurations) - i
            allowance = min(
                remaining,
                max(180.0, remaining / max(1, left) * 1.35)
            )
            self._train_encoder(
                x, y, initial, char_count, char_ids, word_map,
                mode, min(deadline, now + allowance), variant
            )
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        if time.monotonic() + 90.0 < deadline:
            self._train_sparse(
                sparse_ids, sparse_weights, y, deadline, 1
            )

        if self.cuda:
            torch.cuda.synchronize()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.cuda.empty_cache()

        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        output = np.empty(n, dtype=np.int64)
        device = self.device

        for start in range(0, n, 1024):
            end = min(n, start + 1024)
            encoded = self._encode(X[start:end])
            count = len(encoded)
            padded_count = (
                (count + _INFERENCE_BATCH - 1) // _INFERENCE_BATCH
            ) * _INFERENCE_BATCH

            padded = np.zeros(
                (padded_count, _LENGTH), dtype=np.int32
            )
            padded[:, 0] = 1
            padded[:count] = encoded
            tokens = torch.as_tensor(
                padded, dtype=torch.long, device=device
            )

            if self.sparse_models:
                ids_np = self._ngram_ids(padded)
                weights_np = self._ngram_weights(ids_np)
                ids = torch.as_tensor(
                    ids_np, dtype=torch.long, device=device
                )
                weights = torch.as_tensor(
                    weights_np, dtype=torch.float32, device=device
                )

            predictions = []
            for offset in range(0, padded_count, _INFERENCE_BATCH):
                sl = slice(offset, offset + _INFERENCE_BATCH)
                score = torch.zeros(
                    (_INFERENCE_BATCH, 4),
                    dtype=torch.float32, device=device
                )

                if self.models:
                    dense_score = torch.zeros_like(score)
                    for model in self.models:
                        logits = model(tokens[sl]).float()
                        dense_score.add_(F.log_softmax(logits / 1.18, dim=1))
                    score.add_(
                        dense_score,
                        alpha=(0.79 if self.sparse_models else 1.0)
                        / len(self.models)
                    )

                if self.sparse_models:
                    sparse_score = torch.zeros_like(score)
                    for model in self.sparse_models:
                        logits = model(ids[sl], weights[sl]).float()
                        sparse_score.add_(
                            F.log_softmax(logits / 1.12, dim=1)
                        )
                    score.add_(
                        sparse_score,
                        alpha=(0.21 if self.models else 1.0)
                        / len(self.sparse_models)
                    )

                predictions.append(score.argmax(1))

            output[start:end] = (
                torch.cat(predictions)[:count].cpu().numpy()
            )

        return output
