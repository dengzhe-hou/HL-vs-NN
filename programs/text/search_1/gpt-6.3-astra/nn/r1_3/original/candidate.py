import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_MAX_LEN = 88
_SUB_LEN = 18
_BATCH = 256
_PRED_BATCH = 32

_TRANSLATE = str.maketrans({
    chr(i): " " for i in range(128)
    if not chr(i).isalnum()
})
_TRANSLATE.update(str.maketrans({
    c: " " for c in "“”‘’–—…•· \ufeff"
}))


def _tokenize(text):
    text = (
        text.replace("U.S.", "US")
        .replace("U.K.", "UK")
        .replace("u.s.", "us")
        .replace("u.k.", "uk")
        .replace("&#39;", "'")
        .replace("#39;", "'")
        .replace("&quot;", " ")
        .replace("&amp;", " ")
        .replace("&lt;", " ")
        .replace("&gt;", " ")
        .replace("\\n", " ")
        .replace("\\r", " ")
    )
    raw = text.translate(_TRANSLATE).split()
    words = []
    shapes = []
    for token in raw:
        if token.isdigit():
            if len(token) == 4 and token[:2] in ("19", "20"):
                word = token
            else:
                word = "<n%d>" % min(len(token), 5)
            shape = 4
        else:
            word = token.lower()
            if token.isupper():
                shape = 3
            elif token[0].isupper():
                shape = 2
            elif token.islower():
                shape = 1
            else:
                shape = 5
        words.append(word)
        shapes.append(shape)
        if len(words) == _MAX_LEN:
            break
    if not words:
        return ["<empty>"], [1]
    return words, shapes


def _substrings(word):
    word = "^" + word[:32] + "$"
    n = len(word)
    result = []
    for width in (3, 4, 5):
        if n >= width:
            result.append(word[:width])
            if n > width:
                result.append(word[-width:])
    for width in (3, 4):
        for i in range(1, n - width):
            result.append(word[i:i + width])
            if len(result) >= _SUB_LEN:
                return tuple(result)
    return tuple(result)


def _normalized_vectors(x, counts):
    x = x.float()
    weights = counts.float().sqrt()
    weights[:2] = 0
    center = (x * weights[:, None]).sum(0) / weights.sum().clamp_min(1)
    x = F.normalize(x - center, dim=1) * math.sqrt(x.size(1))
    x[:2] = 0
    return x


def _pretrain(words, counts, dimension, mode, epochs, deadline):
    device = words.device
    n_words = counts.numel()
    n_samples = words.size(0)
    use_cuda = device.type == "cuda"
    batch_size = 256
    length = min(64, words.size(1))
    negatives = 64
    left = nn.Embedding(n_words, dimension, padding_idx=0, device=device)
    right = nn.Embedding(n_words, dimension, padding_idx=0, device=device)
    nn.init.normal_(left.weight, std=0.055)
    nn.init.normal_(right.weight, std=0.035)
    with torch.no_grad():
        left.weight[0].zero_()
        right.weight[0].zero_()

    optimizer = torch.optim.AdamW(
        [left.weight, right.weight],
        lr=0.009,
        betas=(0.9, 0.98),
        weight_decay=0.025,
        fused=use_cuda,
    )

    freq = counts.float().clamp_min(1)
    freq = freq / freq.sum()
    threshold = 0.00035 if mode == "skip" else 0.00065
    keep = ((threshold / freq).sqrt() + threshold / freq).clamp_max(1)
    keep[:2] = 0

    noise = counts.float().pow(0.75)
    noise[:2] = 0
    cdf = noise.cumsum(0)
    cdf = cdf / cdf[-1].clamp_min(1)
    cdf[-1] = 1

    pos = torch.arange(length, device=device)
    distance = (pos[:, None] - pos[None, :]).abs().float()
    if mode == "skip":
        proximity = (1 + distance / 5).reciprocal()
        proximity = proximity * (distance <= 30)
    else:
        proximity = (1 + distance / 3).reciprocal()
        proximity = proximity * (distance <= 10)
    proximity.fill_diagonal_(0)

    source_pos = torch.arange(words.size(1), device=device)[None, :]
    steps = math.ceil(n_samples / batch_size)
    total_steps = max(1, epochs * steps)
    step = 0

    for epoch in range(epochs):
        if time.monotonic() >= deadline:
            break
        order = torch.randperm(n_samples, device=device)
        for indices in order.split(batch_size):
            if step % 64 == 0 and time.monotonic() >= deadline:
                break
            x = words[indices].long()
            b = x.size(0)
            accepted = torch.rand(x.shape, device=device) < keep[x]
            sort_key = source_pos + (~accepted).long() * words.size(1)
            selected = sort_key.argsort(dim=1)[:, :length]
            x = x.gather(1, selected)
            x = x.masked_fill(~accepted.gather(1, selected), 0)
            valid = x.ne(0)
            neg = torch.searchsorted(
                cdf, torch.rand((b, negatives), device=device), right=True
            ).clamp_max_(n_words - 1)

            progress = step / total_steps
            warm = min(1.0, (step + 1) / 120)
            lr = 0.009 * warm * (0.15 + 0.85 * 0.5 *
                                  (1 + math.cos(math.pi * progress)))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)

            a = left(x)
            targets = right(x)
            negative_vectors = right(neg)
            weights = (
                proximity[None, :, :]
                * valid[:, None, :]
                * valid[:, :, None]
            )

            if mode == "skip":
                weights = weights * torch.where(
                    x[:, :, None].eq(x[:, None, :]), 0.35, 1.0
                )
                mass = weights.sum(2)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=use_cuda
                ):
                    positive_logits = torch.bmm(a, targets.transpose(1, 2))
                    negative_logits = torch.bmm(
                        a, negative_vectors.transpose(1, 2)
                    )
                positive_loss = (
                    F.softplus(-positive_logits.float()) * weights
                ).sum()
                negative_loss = (
                    F.softplus(negative_logits.float()).mean(2) * mass
                ).sum()
                loss = (positive_loss + 5.0 * negative_loss) / (
                    mass.sum().clamp_min(1)
                )
            else:
                mass = weights.sum(2)
                norm = weights.square().sum(2).clamp_min(1e-4).sqrt()
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=use_cuda
                ):
                    context = torch.bmm(weights, a)
                context = context.float() / norm[:, :, None]
                positive_logits = (context * targets).sum(2)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=use_cuda
                ):
                    negative_logits = torch.bmm(
                        context, negative_vectors.transpose(1, 2)
                    )
                active = (mass > 0).float()
                loss = (
                    (
                        F.softplus(-positive_logits)
                        + 8.0 * F.softplus(
                            negative_logits.float()
                        ).mean(2)
                    ) * active
                ).sum() / active.sum().clamp_min(1)

            loss.backward()
            optimizer.step()
            step += 1

    with torch.no_grad():
        a = _normalized_vectors(left.weight.detach(), counts)
        b = _normalized_vectors(right.weight.detach(), counts)
        if mode == "skip":
            result = F.normalize(a + b, dim=1) * math.sqrt(dimension)
        else:
            result = F.normalize(0.65 * a + b, dim=1) * math.sqrt(dimension)
        result[:2] = 0
        return result.contiguous()


class _SubwordEmbedding(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n, dim, mode="sum", padding_idx=0
        )
        nn.init.normal_(self.embedding.weight, std=0.45)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, sub):
        b, l, s = sub.shape
        x = self.embedding(sub.reshape(b * l, s))
        scale = sub.ne(0).sum(-1).clamp_min(1).float().rsqrt()
        return x.view(b, l, -1) * scale.unsqueeze(-1)


class _ConvBlock(nn.Module):
    def __init__(self, dim, kernel, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim, dim * 2, kernel,
            padding=dilation * (kernel // 2), dilation=dilation
        )
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x, valid):
        y = self.norm(x) * valid
        y = self.conv(y.transpose(1, 2)).transpose(1, 2)
        y = F.glu(y, dim=-1)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.ff(x))
        return x * valid


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.attn_dropout = dropout * 0.65
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, dim),
        )

    def forward(self, x, valid):
        b, l, d = x.shape
        qkv = self.qkv(self.norm(x))
        qkv = qkv.view(b, l, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mask = valid.squeeze(-1).bool()[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(b, l, d)
        x = x + self.drop(self.out(y))
        x = x + self.drop(self.ff(x))
        return x * valid


class _SequenceModel(nn.Module):
    def __init__(self, n_words, n_sub, pretrained, kind, variant):
        super().__init__()
        dim = 192
        self.kind = kind
        self.variant = variant
        self.register_buffer("pretrained", pretrained)
        self.word = nn.Embedding(n_words, 96, padding_idx=0)
        self.sub = _SubwordEmbedding(n_sub, 64)
        self.shape = nn.Embedding(6, 12, padding_idx=0)
        self.position = nn.Parameter(
            torch.randn(1, _MAX_LEN, dim) * 0.045
        )
        self.word_drop = 0.10 + 0.025 * (variant % 3)
        self.input_drop = nn.Dropout(0.22)
        self.project = nn.Sequential(
            nn.Linear(pretrained.size(1) + 96 + 64 + 12, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        if kind == "cnn":
            kernels = (3, 5, 3) if variant % 2 == 0 else (5, 3, 3)
            dilations = (1, 1, 2) if variant % 2 == 0 else (1, 2, 1)
            self.blocks = nn.ModuleList([
                _ConvBlock(dim, k, d, 0.16)
                for k, d in zip(kernels, dilations)
            ])
        elif kind == "hybrid":
            self.blocks = nn.ModuleList([
                _ConvBlock(dim, 3 if variant % 2 == 0 else 5, 1, 0.15),
                _AttentionBlock(dim, 6, 0.16),
                _AttentionBlock(dim, 6, 0.16),
            ])
        else:
            self.blocks = nn.ModuleList([
                _AttentionBlock(dim, 6, 0.17),
                _AttentionBlock(dim, 6, 0.17),
            ])
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.Sequential(
            nn.Linear(dim, 80),
            nn.Tanh(),
            nn.Linear(80, 1, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(0.32),
            nn.Linear(dim * 3, 192),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(192, 4),
        )
        nn.init.normal_(self.word.weight, std=0.35)
        with torch.no_grad():
            self.word.weight[0].zero_()

    def forward(self, features):
        words, shapes, subs, pairs = features
        valid = words.ne(0).unsqueeze(-1)
        lexical = self.word(words)
        prior = F.embedding(words, self.pretrained)
        sub = self.sub(subs)
        shape = self.shape(shapes)
        if self.training:
            keep = (
                torch.rand(words.shape, device=words.device)
                >= self.word_drop
            ).unsqueeze(-1)
            lexical = lexical * keep
            prior = prior * keep
            sub = F.dropout(sub, 0.12, True)
        x = torch.cat((prior, lexical, sub, shape), dim=-1)
        x = self.project(self.input_drop(x))
        x = (x + self.position[:, :x.size(1)]) * valid
        if self.training:
            x = F.dropout1d(
                x.transpose(1, 2), p=0.10, training=True
            ).transpose(1, 2)
        for block in self.blocks:
            x = block(x, valid)
        x = self.norm(x).float()
        mean = (x * valid).sum(1) / valid.sum(1).clamp_min(1)
        maximum = x.masked_fill(~valid, -1e4).amax(1)
        scores = self.attention(x).float().masked_fill(~valid, -1e4)
        pooled = (scores.softmax(1) * x).sum(1)
        return self.head(torch.cat((mean, maximum, pooled), dim=1))


class _BagModel(nn.Module):
    def __init__(self, n_words, n_sub, n_pairs, pretrained,
                 word_idf, pair_idf, variant):
        super().__init__()
        self.register_buffer("pretrained", pretrained)
        self.register_buffer("word_idf", word_idf)
        self.register_buffer("pair_idf", pair_idf)
        self.word = nn.Embedding(n_words, 128, padding_idx=0)
        self.pair = nn.Embedding(n_pairs, 80, padding_idx=0)
        self.sub = _SubwordEmbedding(n_sub, 80)
        self.variant = variant
        self.pre_proj = nn.Linear(pretrained.size(1), 128, bias=False)
        self.branch_norms = nn.ModuleList([
            nn.LayerNorm(128),
            nn.LayerNorm(80),
            nn.LayerNorm(80),
            nn.LayerNorm(128),
        ])
        size = 416
        self.hidden = nn.Sequential(
            nn.Dropout(0.36),
            nn.Linear(size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 4),
        )
        self.direct = nn.Linear(size, 4)
        self.dropout = nn.Dropout(0.28)
        for emb in (self.word, self.pair):
            nn.init.normal_(emb.weight, std=0.12)
            with torch.no_grad():
                emb.weight[0].zero_()

    def forward(self, features):
        words, shapes, subs, pairs = features
        w = self.word_idf[words]
        p = self.pair_idf[pairs]
        if self.training:
            w = F.dropout(w, 0.22 + 0.025 * (self.variant % 2), True)
            p = F.dropout(p, 0.35, True)
        w = w.unsqueeze(-1)
        p = p.unsqueeze(-1)
        word = (self.word(words) * w).sum(1)
        pair = (self.pair(pairs) * p).sum(1)
        char = (self.sub(subs) * w).sum(1)
        prior = (F.embedding(words, self.pretrained) * w).sum(1)
        prior = self.pre_proj(prior)
        x = torch.cat([
            norm(value)
            for norm, value in zip(
                self.branch_norms, (word, pair, char, prior)
            )
        ], dim=1)
        return self.hidden(x) + self.direct(self.dropout(x))


class Classifier:
    def __init__(self):
        self.models = []

    def _prepare_training_data(self, X):
        documents = []
        shapes = np.zeros((len(X), _MAX_LEN), dtype=np.int32)
        word_counts = Counter()
        pair_counts = Counter()
        document_counts = Counter()

        for i, text in enumerate(X):
            words, shape = _tokenize(text)
            documents.append(words)
            shapes[i, :len(shape)] = shape
            word_counts.update(words)
            document_counts.update(set(words))
            pair_counts.update(zip(words, words[1:]))

        self.vocab = {
            word: i + 2
            for i, (word, count) in enumerate(
                (item for item in word_counts.most_common(125000)
                 if item[1] >= 2)
            )
        }
        self.pair_vocab = {
            pair: i + 1
            for i, (pair, count) in enumerate(
                (item for item in pair_counts.most_common(240000)
                 if item[1] >= 3)
            )
        }

        sub_counts = Counter()
        raw_sub = {}
        for word, count in word_counts.items():
            pieces = _substrings(word)
            raw_sub[word] = pieces
            if count >= 2:
                for piece in pieces:
                    sub_counts[piece] += min(count, 100)

        self.sub_vocab = {
            piece: i + 1
            for i, (piece, count) in enumerate(
                (item for item in sub_counts.most_common(110000)
                 if item[1] >= 4)
            )
        }
        del sub_counts

        all_words = list(word_counts)
        all_index = {word: i + 1 for i, word in enumerate(all_words)}
        sub_table = np.zeros(
            (len(all_words) + 1, _SUB_LEN), dtype=np.int32
        )
        word_table = np.zeros(len(all_words) + 1, dtype=np.int32)
        for i, word in enumerate(all_words, 1):
            pieces = [
                self.sub_vocab[p] for p in raw_sub[word]
                if p in self.sub_vocab
            ]
            sub_table[i, :len(pieces)] = pieces
            word_table[i] = self.vocab.get(word, 1)
        del raw_sub

        token_indices = np.zeros(
            (len(X), _MAX_LEN), dtype=np.int32
        )
        pairs = np.zeros_like(token_indices)
        for i, words in enumerate(documents):
            token_indices[i, :len(words)] = [
                all_index[word] for word in words
            ]
            if len(words) > 1:
                pairs[i, :len(words) - 1] = [
                    self.pair_vocab.get(pair, 0)
                    for pair in zip(words, words[1:])
                ]

        del documents, all_index
        self.known_sub = {
            word: tuple(int(v) for v in sub_table[i] if v)
            for i, word in enumerate(all_words, 1)
            if word in self.vocab
        }
        del all_words

        counts = np.zeros(len(self.vocab) + 2, dtype=np.float32)
        word_idf = np.zeros_like(counts)
        word_idf[1] = 1.0
        for word, idx in self.vocab.items():
            counts[idx] = word_counts[word]
            word_idf[idx] = math.sqrt(
                math.log((len(X) + 1) / (document_counts[word] + 1))
                + 0.25
            )
        pair_idf = np.zeros(len(self.pair_vocab) + 1, dtype=np.float32)
        for pair, idx in self.pair_vocab.items():
            pair_idf[idx] = math.sqrt(
                max(0.25, math.log(
                    (len(X) + 1) / (pair_counts[pair] + 1)
                ) + 0.25)
            )

        del word_counts, pair_counts, document_counts

        device = self.device
        words_gpu = torch.as_tensor(
            word_table[token_indices], device=device
        )
        shapes_gpu = torch.as_tensor(shapes, device=device)
        pairs_gpu = torch.as_tensor(pairs, device=device)
        indices_gpu = torch.as_tensor(token_indices, device=device)
        table_gpu = torch.as_tensor(sub_table, device=device)
        subs_gpu = table_gpu[indices_gpu.long()]

        self.word_idf = torch.as_tensor(word_idf, device=device)
        self.pair_idf = torch.as_tensor(pair_idf, device=device)
        return (
            (words_gpu, shapes_gpu, subs_gpu, pairs_gpu),
            torch.as_tensor(counts, device=device),
        )

    def _encode_prediction(self, X):
        words = np.zeros((_PRED_BATCH, _MAX_LEN), dtype=np.int32)
        shapes = np.zeros_like(words)
        pairs = np.zeros_like(words)
        subs = np.zeros(
            (_PRED_BATCH, _MAX_LEN, _SUB_LEN), dtype=np.int32
        )
        for i, text in enumerate(X):
            tokens, shape = _tokenize(text)
            n = len(tokens)
            shapes[i, :n] = shape
            words[i, :n] = [
                self.vocab.get(token, 1) for token in tokens
            ]
            if n > 1:
                pairs[i, :n - 1] = [
                    self.pair_vocab.get(pair, 0)
                    for pair in zip(tokens, tokens[1:])
                ]
            for j, token in enumerate(tokens):
                pieces = self.known_sub.get(token)
                if pieces is None:
                    pieces = tuple(
                        self.sub_vocab[p] for p in _substrings(token)
                        if p in self.sub_vocab
                    )
                if pieces:
                    subs[i, j, :len(pieces)] = pieces

        if len(X) < _PRED_BATCH:
            words[len(X):, 0] = 1
            shapes[len(X):, 0] = 1

        return tuple(
            torch.as_tensor(array, device=self.device)
            for array in (words, shapes, subs, pairs)
        )

    def _build_model(self, kind, variant):
        n_words = len(self.vocab) + 2
        n_sub = len(self.sub_vocab) + 1
        if kind == "bag":
            return _BagModel(
                n_words, n_sub, len(self.pair_vocab) + 1,
                self.pretrained, self.word_idf, self.pair_idf, variant
            ).to(self.device)
        return _SequenceModel(
            n_words, n_sub, self.pretrained, kind, variant
        ).to(self.device)

    @staticmethod
    def _slice(data, indices):
        return tuple(t[indices] for t in data)

    def _optimizer(self, model, kind):
        embeddings = []
        decay = []
        no_decay = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if (
                name.startswith("word.")
                or name.startswith("pair.")
                or name.startswith("sub.embedding.")
            ):
                embeddings.append(parameter)
            elif parameter.ndim <= 1 or name == "position":
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        if kind == "bag":
            base_lr = 0.0022
            embedding_lr = 0.007
        elif kind == "cnn":
            base_lr = 0.00165
            embedding_lr = 0.008
        else:
            base_lr = 0.00125
            embedding_lr = 0.007

        groups = [
            {
                "params": embeddings,
                "lr": embedding_lr,
                "base_lr": embedding_lr,
                "weight_decay": 0.025,
            },
            {
                "params": decay,
                "lr": base_lr,
                "base_lr": base_lr,
                "weight_decay": 0.045,
            },
            {
                "params": no_decay,
                "lr": base_lr,
                "base_lr": base_lr,
                "weight_decay": 0.0,
            },
        ]
        return torch.optim.AdamW(
            groups, betas=(0.9, 0.98), eps=1e-8,
            fused=self.device.type == "cuda"
        )

    @torch.no_grad()
    def _validation(self, model, data, labels, indices):
        model.eval()
        logits = []
        for idx in indices.split(_BATCH):
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
                enabled=self.device.type == "cuda"
            ):
                out = model(self._slice(data, idx))
            logits.append(out.float())
        logits = torch.cat(logits)
        target = labels[indices]
        accuracy = logits.argmax(1).eq(target).float().mean()
        temperatures = torch.tensor(
            [0.55, 0.65, 0.75, 0.85, 0.95, 1.05,
             1.15, 1.30, 1.45, 1.65, 1.85, 2.10, 2.40],
            device=self.device
        )
        scores = logits.unsqueeze(0) / temperatures[:, None, None]
        log_probs = scores.log_softmax(-1)
        nll = -log_probs.gather(
            2, target[None, :, None].expand(temperatures.numel(), -1, 1)
        ).mean((1, 2))
        index = nll.argmin()
        stats = torch.stack([
            accuracy, nll[index], temperatures[index]
        ]).cpu().tolist()
        return stats

    def _train_model(self, kind, variant, data, labels, train_idx,
                     val_idx, epochs, deadline, schedule_epochs):
        model = self._build_model(kind, variant)
        optimizer = self._optimizer(model, kind)
        use_cuda = self.device.type == "cuda"
        steps_per_epoch = math.ceil(train_idx.numel() / _BATCH)
        total_steps = schedule_epochs * steps_per_epoch
        warmup = max(40, int(0.45 * steps_per_epoch))
        step = 0
        best_metric = -float("inf")
        best_state = None
        best_epoch = 0
        best_stats = None
        completed = 0
        smooth = 0.035 if kind == "bag" else 0.045
        if variant % 3 == 2:
            smooth = 0.02

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            model.train()
            perm = train_idx[
                torch.randperm(train_idx.numel(), device=self.device)
            ]
            finished = True
            for idx in perm.split(_BATCH):
                if step % 48 == 0 and time.monotonic() >= deadline:
                    finished = False
                    break

                progress = min(1.0, step / max(1, total_steps - 1))
                scale = min(1.0, (step + 1) / warmup)
                scale *= 0.10 + 0.90 * 0.5 * (
                    1 + math.cos(math.pi * progress)
                )
                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"] * scale

                features = self._slice(data, idx)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(features)
                    loss = F.cross_entropy(
                        logits.float(), labels[idx],
                        label_smoothing=smooth
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=2.0, foreach=True
                )
                optimizer.step()
                step += 1

            if not finished:
                break
            completed = epoch + 1
            if val_idx is not None:
                stats = self._validation(model, data, labels, val_idx)
                acc, nll, temperature = stats
                metric = acc - 0.12 * nll
                if metric > best_metric:
                    best_metric = metric
                    best_epoch = completed
                    best_stats = stats
                    best_state = {
                        name: parameter.detach().clone()
                        for name, parameter in model.named_parameters()
                    }

        if best_state is not None:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(best_state[name])
        else:
            best_epoch = completed
        model.eval()
        model.requires_grad_(False)
        return model, best_epoch, best_stats

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4040.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        data, counts = self._prepare_training_data(X_train)
        labels = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        n = len(X_train)
        all_indices = torch.arange(n, device=self.device)

        if self.device.type == "cuda":
            skip_epochs = 18
            cbow_epochs = 16
        else:
            skip_epochs = 3
            cbow_epochs = 3

        skip = _pretrain(
            data[0], counts, 128, "skip", skip_epochs,
            min(deadline, start + 650.0)
        )
        cbow = _pretrain(
            data[0], counts, 128, "cbow", cbow_epochs,
            min(deadline, start + 1150.0)
        )
        self.pretrained = torch.cat((skip, cbow), dim=1).contiguous()
        del skip, cbow, counts

        train_parts = []
        val_parts = []
        y_np = np.asarray(y_train)
        for label in range(4):
            part = rng.permutation(np.flatnonzero(y_np == label))
            size = max(1, int(round(0.055 * len(part))))
            val_parts.append(part[:size])
            train_parts.append(part[size:])
        train_idx = torch.as_tensor(
            rng.permutation(np.concatenate(train_parts)),
            dtype=torch.long, device=self.device
        )
        val_idx = torch.as_tensor(
            np.concatenate(val_parts),
            dtype=torch.long, device=self.device
        )

        plans = {
            "bag": 10,
            "cnn": 11,
            "hybrid": 10,
            "attention": 10,
        }
        if self.device.type == "cpu":
            plans = {"bag": 6, "cnn": 5}

        selections = {}
        durations = {}
        pilot_models = []
        for j, (kind, epochs) in enumerate(plans.items()):
            if time.monotonic() > deadline - 20:
                break
            torch.manual_seed(int(seed) + 1201 + j * 977)
            before = time.monotonic()
            model, selected, stats = self._train_model(
                kind, 0, data, labels, train_idx, val_idx,
                epochs, deadline, epochs
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            durations[kind] = time.monotonic() - before
            if selected > 0 and stats is not None:
                selections[kind] = (selected, stats)
                pilot_models.append((kind, model, stats))
            else:
                del model

        if selections:
            best_acc = max(v[1][0] for v in selections.values())
            best_nll = min(v[1][1] for v in selections.values())
            weights = {}
            for kind, (epoch, stats) in selections.items():
                acc, nll, temp = stats
                weights[kind] = max(
                    0.28,
                    math.exp(42.0 * (acc - best_acc)
                             - 3.5 * (nll - best_nll))
                )
            for kind, model, stats in pilot_models:
                self.models.append(
                    (model, 0.75 * weights[kind], stats[2])
                )

            ranking = sorted(
                selections,
                key=lambda k: selections[k][1][0]
                - 0.12 * selections[k][1][1],
                reverse=True
            )
            rounds = 3 if self.device.type == "cuda" else 1
            for variant in range(1, rounds + 1):
                for j, kind in enumerate(ranking):
                    selected, stats = selections[kind]
                    epochs = max(2, selected)
                    if variant == 2:
                        epochs = min(plans[kind], epochs + 1)
                    elif variant == 3 and epochs > 4:
                        epochs -= 1
                    estimated = (
                        durations[kind] * epochs / plans[kind] * 1.15
                    )
                    if time.monotonic() + estimated + 12 > deadline:
                        continue
                    torch.manual_seed(
                        int(seed) + 10007 * variant + 1709 * j + 37
                    )
                    model, completed, _ = self._train_model(
                        kind, variant, data, labels, all_indices, None,
                        epochs, deadline, plans[kind]
                    )
                    if completed >= max(1, epochs - 1):
                        temperature = stats[2]
                        if variant % 3 == 2:
                            temperature *= 1.10
                        self.models.append(
                            (model, weights[kind], temperature)
                        )
                    else:
                        del model

        if not self.models:
            model, _, _ = self._train_model(
                "bag", 0, data, labels, all_indices, None,
                3, deadline, 5
            )
            self.models.append((model, 1.0, 1.0))

        self.total_weight = sum(weight for _, weight, _ in self.models)
        del data, labels, all_indices, train_idx, val_idx
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, _PRED_BATCH):
            stop = min(start + _PRED_BATCH, n)
            features = self._encode_prediction(X[start:stop])
            logit_sum = torch.zeros(
                (_PRED_BATCH, 4), dtype=torch.float32, device=self.device
            )
            prob_sum = torch.zeros_like(logit_sum)
            for model, weight, temperature in self.models:
                logits = model(features).float() / temperature
                logits = logits - logits.mean(dim=1, keepdim=True)
                logit_sum.add_(logits, alpha=weight)
                prob_sum.add_(logits.softmax(dim=1), alpha=weight)
            geometric = (logit_sum / self.total_weight).softmax(dim=1)
            scores = (
                geometric * 0.65
                + prob_sum * (0.35 / self.total_weight)
            )
            result[start:stop] = (
                scores[:stop - start].argmax(1).cpu().numpy()
            )
        return result
