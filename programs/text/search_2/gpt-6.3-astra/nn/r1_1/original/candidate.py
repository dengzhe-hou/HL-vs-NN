import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 80
_SUBWORDS = 16

_SEPARATORS = str.maketrans({
    c: " " for c in (
        "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        "“”‘’«»…–—−•·\u00a0\u200b"
    )
})


def _tokenize(text):
    text = (
        text.replace("&#39;", "'")
        .replace("#39;", "'")
        .replace("&quot;", " ")
        .replace("&amp;", " and ")
        .replace("&lt;", " ")
        .replace("&gt;", " ")
        .replace("U.S.", " US ")
        .replace("U.K.", " UK ")
        .replace("U.N.", " UN ")
        .replace("U.S", " US ")
    )
    words = text.translate(_SEPARATORS).split()
    result = []
    for w in words[:_LENGTH]:
        if w == "US":
            w = "us_country"
        elif w == "UN":
            w = "un_organization"
        elif w.isdecimal():
            if len(w) == 4 and w[:2] in ("19", "20"):
                pass
            elif len(w) >= 3:
                w = "num_" + str(min(len(w), 6))
        else:
            w = w.lower()
        result.append(w)
    return result or ["<empty>"]


def _pieces(word):
    w = "^" + word[:42] + "$"
    return [
        w[i:i + n]
        for n in (3, 4, 5)
        for i in range(len(w) - n + 1)
    ]


def _piece_ids(word, vocabulary):
    ids = [vocabulary.get(p, 0) for p in _pieces(word)]
    ids = [i for i in ids if i]
    if len(ids) > _SUBWORDS:
        last = len(ids) - 1
        ids = [ids[(i * last) // (_SUBWORDS - 1)]
               for i in range(_SUBWORDS)]
    return ids + [0] * (_SUBWORDS - len(ids))


def _embedding(n, d, std):
    layer = nn.Embedding(n, d, padding_idx=0)
    with torch.no_grad():
        layer.weight.normal_(0.0, std)
        layer.weight[0].zero_()
    return layer


def _optimizer(groups, cuda):
    return torch.optim.AdamW(
        groups, betas=(0.9, 0.99), eps=1e-8,
        fused=cuda, foreach=False if not cuda else None
    )


class _DistributionalEmbedding(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.center = _embedding(n, d, 0.075)
        self.context = _embedding(n, d, 0.075)

    def forward(self, x, negatives, keep, window):
        u = self.center(x)
        v = self.context(x)
        neg = self.context(negatives)

        positive_scores = torch.bmm(u, v.transpose(1, 2)).float()
        negative_scores = torch.bmm(u, neg.transpose(1, 2)).float()

        valid = keep[x]
        valid = (torch.rand_like(valid) < valid).float()
        pair_weights = (
            window.unsqueeze(0)
            * valid.unsqueeze(2)
            * valid.unsqueeze(1)
        )
        mass = pair_weights.sum(2)
        positive_loss = (F.softplus(-positive_scores) * pair_weights).sum()
        negative_loss = (
            F.softplus(negative_scores).mean(2) * mass
        ).sum()
        return (positive_loss + 5.0 * negative_loss) / mass.sum().clamp_min(1.0)


def _learn_semantics(x, frequencies, broad, deadline, cuda):
    device = x.device
    n = len(frequencies)
    d = 160
    net = _DistributionalEmbedding(n, d).to(device)
    opt = _optimizer([{
        "params": net.parameters(),
        "lr": 0.008,
        "weight_decay": 0.0005
    }], cuda)

    freq = torch.as_tensor(frequencies, device=device, dtype=torch.float32)
    freq[:2] = 0
    p = freq / freq.sum().clamp_min(1)
    threshold = 0.00018 if broad else 0.00035
    ratio = threshold / p.clamp_min(1e-12)
    keep = (ratio.sqrt() + ratio).clamp_max(1.0)
    keep[:2] = 0

    noise = freq.pow(0.75)
    if float(noise.sum()) == 0:
        return torch.zeros((n, d), device=device)
    table = torch.multinomial(noise, 1048576, replacement=True)

    positions = torch.arange(x.size(1), device=device)
    distance = (positions[:, None] - positions[None, :]).abs().float()
    if broad:
        window = (distance > 0).float() * (1.0 + distance / 20.0).rsqrt()
    else:
        window = ((8.0 - distance) / 7.0).clamp_min(0)
        window.fill_diagonal_(0)

    batch_size = 192 if cuda else 64
    epochs = 12 if cuda else 3
    steps = math.ceil(len(x) / batch_size) * epochs
    step = 0
    done = False

    for epoch in range(epochs):
        order = torch.randperm(len(x), device=device)
        for idx in order.split(batch_size):
            fraction = step / max(steps - 1, 1)
            lr = 0.008 * (0.12 + 0.88 * (1.0 + math.cos(math.pi * fraction)) / 2.0)
            lr *= min(1.0, 0.2 + step / 120.0)
            opt.param_groups[0]["lr"] = lr

            negatives = table[torch.randint(
                len(table), (len(idx), 32), device=device
            )]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=cuda
            ):
                loss = net(x[idx], negatives, keep, window)
            loss.backward()
            opt.step()
            step += 1

            if step % 100 == 0:
                if cuda:
                    torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    done = True
                    break
        if done:
            break

    with torch.no_grad():
        z = net.center.weight.detach() + 0.65 * net.context.weight.detach()
        weights = freq.sqrt()
        weights /= weights.sum().clamp_min(1)
        z = z - (z * weights[:, None]).sum(0, keepdim=True)
        z = F.normalize(z, dim=1) * math.sqrt(d)
        z[:2].zero_()
        return z.contiguous()


class _SubwordLayer(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.embedding = _embedding(size, dim, 0.24)

    def forward(self, pieces):
        shape = pieces.shape
        flat = pieces.reshape(-1, shape[-1])
        z = F.embedding_bag(
            flat,
            self.embedding.weight,
            mode="sum",
            padding_idx=0
        )
        count = flat.ne(0).sum(1, keepdim=True).float().clamp_min(1)
        z = z * count.rsqrt()
        return z.reshape(shape[0], shape[1], -1)


class _ResidualConv(nn.Module):
    def __init__(self, d, kernel, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(
            d, d, kernel,
            dilation=dilation,
            padding=dilation * (kernel // 2)
        )
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        z = self.norm(x) * mask
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        z = self.proj(F.gelu(z))
        return (x + self.drop(z)) * mask


class _AttentionBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.output = nn.Linear(d, d)
        self.drop = nn.Dropout(0.17)
        self.heads = 4

    def forward(self, x, mask):
        batch, length, d = x.shape
        z = self.qkv(self.norm(x))
        z = z.reshape(batch, length, 3, self.heads, d // self.heads)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind(0)
        valid = mask.squeeze(-1).bool()[:, None, None, :]
        z = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=valid,
            dropout_p=0.1 if self.training else 0.0
        )
        z = z.transpose(1, 2).reshape(batch, length, d)
        return (x + self.drop(self.output(z))) * mask


class _ContextClassifier(nn.Module):
    def __init__(self, n_words, n_pieces, semantic, classes, variant):
        super().__init__()
        self.variant = variant
        self.word = _embedding(n_words, 128, 0.32)
        self.sub = _SubwordLayer(n_pieces, 64) if variant != 2 else None
        self.register_buffer("semantic", semantic, persistent=False)
        semantic_dim = 0 if semantic is None else semantic.size(1)
        input_dim = 128 + semantic_dim + (64 if self.sub is not None else 0)
        d = 192
        self.input_proj = nn.Linear(input_dim, d)
        self.input_norm = nn.LayerNorm(d)
        self.feature_drop = nn.Dropout(0.24)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, d) * 0.015)

        if variant == 0:
            self.blocks = nn.ModuleList([
                _ResidualConv(d, 3, 1, 0.18),
                _ResidualConv(d, 3, 1, 0.18),
                _ResidualConv(d, 3, 2, 0.18),
            ])
        elif variant == 1:
            self.blocks = nn.ModuleList([
                _ResidualConv(d, 5, 1, 0.18),
                _AttentionBlock(d),
                _ResidualConv(d, 3, 1, 0.18),
            ])
        elif variant == 2:
            self.blocks = nn.ModuleList([
                _ResidualConv(d, 3, 1, 0.16),
                _ResidualConv(d, 5, 1, 0.16),
            ])
        else:
            self.blocks = nn.ModuleList([
                _ResidualConv(d, 3, 1, 0.2),
                _ResidualConv(d, 5, 1, 0.2),
                _AttentionBlock(d),
            ])

        self.final_norm = nn.LayerNorm(d)
        self.attention = nn.Linear(d, 4)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * d),
            nn.Dropout(0.38),
            nn.Linear(4 * d, 256),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(256, classes)
        )
        self.direct = nn.Linear(d, classes)

    def forward(self, words, pieces, bigrams):
        valid = words.ne(0)
        if self.training:
            retained = torch.rand(words.shape, device=words.device) >= 0.10
            retained[:, 0] = True
            valid = valid & retained

        features = [self.word(words)]
        if self.sub is not None:
            features.append(self.sub(pieces))
        if self.semantic is not None:
            semantic = F.embedding(words, self.semantic)
            features.append(semantic * 0.36)

        x = torch.cat(features, dim=-1)
        x = self.feature_drop(x)
        x = F.gelu(self.input_norm(self.input_proj(x)))
        mask = valid.unsqueeze(-1).to(x.dtype)
        x = (x + self.position.to(x.dtype)) * mask
        count = mask.sum(1).clamp_min(1)
        initial = x.sum(1) / count

        for block in self.blocks:
            x = block(x, mask)

        x = self.final_norm(x)
        mean = (x * mask).sum(1) / count
        maximum = x.masked_fill(~valid.unsqueeze(-1), -1e4).amax(1)

        scores = self.attention(x).float()
        scores = scores.masked_fill(~valid.unsqueeze(-1), -1e4)
        attention = scores.softmax(dim=1).to(x.dtype)
        split = x.reshape(x.size(0), x.size(1), 4, -1)
        pooled = (split * attention.unsqueeze(-1)).sum(1).flatten(1)

        summary = torch.cat((mean, maximum, pooled, initial), dim=1)
        return self.head(summary) + 0.35 * self.direct(initial)


class _BagClassifier(nn.Module):
    def __init__(self, n_words, n_pieces, n_bigrams, semantic,
                 idf, classes, use_subwords):
        super().__init__()
        self.word = _embedding(n_words, 192, 0.15)
        self.bigram = _embedding(n_bigrams, 96, 0.14)
        self.sub = _SubwordLayer(n_pieces, 80) if use_subwords else None
        self.register_buffer("idf", idf, persistent=False)
        self.register_buffer("semantic", semantic, persistent=False)
        d = 192 + 96
        if self.sub is not None:
            d += 80
        if semantic is not None:
            d += semantic.size(1)

        self.norm = nn.LayerNorm(d)
        self.linear = nn.Linear(d, classes)
        self.mlp = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(d, 256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, classes)
        )
        self.dropout = nn.Dropout(0.25)

    def forward(self, words, pieces, bigrams):
        weights = self.idf[words]
        if self.training:
            keep = torch.rand(words.shape, device=words.device) >= 0.16
            keep[:, 0] = True
            weights = weights * keep
        weights = weights / weights.square().sum(
            1, keepdim=True
        ).clamp_min(1e-6).sqrt()
        weights = weights.unsqueeze(-1)

        vectors = [(self.word(words) * weights).sum(1)]
        if self.sub is not None:
            vectors.append((self.sub(pieces) * weights).sum(1) * 0.65)

        bmask = bigrams.ne(0).float()
        if self.training:
            bmask = bmask * (
                torch.rand(bigrams.shape, device=bigrams.device) >= 0.22
            )
        bmask = bmask / bmask.sum(1, keepdim=True).clamp_min(1).sqrt()
        vectors.append((self.bigram(bigrams) * bmask.unsqueeze(-1)).sum(1))

        if self.semantic is not None:
            vectors.append(
                (F.embedding(words, self.semantic) * weights).sum(1) * 0.11
            )

        h = self.norm(torch.cat(vectors, dim=1))
        return self.linear(self.dropout(h)) + self.mlp(h)


class Classifier:
    def __init__(self):
        self.models = []

    def _training_features(self, X):
        documents = [_tokenize(t) for t in X]
        counts = Counter(w for doc in documents for w in doc)
        ordered = counts.most_common()
        self.vocab = {w: i + 2 for i, (w, _) in enumerate(ordered)}
        self.n_words = 2 + sum(c >= 2 for _, c in ordered)

        raw = np.zeros((len(documents), _LENGTH), dtype=np.int32)
        for i, doc in enumerate(documents):
            raw[i, :len(doc)] = [self.vocab[w] for w in doc]
        del documents

        piece_counts = Counter()
        for w, _ in ordered:
            piece_counts.update(set(_pieces(w)))
        frequent_pieces = [
            p for p, c in piece_counts.items() if c >= 2
        ]
        frequent_pieces.sort(key=lambda p: (-piece_counts[p], p))
        self.piece_vocab = {
            p: i + 1 for i, p in enumerate(frequent_pieces[:125000])
        }
        del piece_counts, frequent_pieces

        self.piece_table = np.zeros(
            (len(self.vocab) + 2, _SUBWORDS), dtype=np.int32
        )
        for i, (w, _) in enumerate(ordered):
            self.piece_table[i + 2] = _piece_ids(w, self.piece_vocab)

        words = raw.copy()
        words[words >= self.n_words] = 1
        frequencies = np.bincount(
            words.ravel(), minlength=self.n_words
        ).astype(np.float32)
        frequencies[0] = 0

        left = words[:, :-1]
        right = words[:, 1:]
        keys = left.astype(np.int64) * self.n_words + right
        keys[(left < 2) | (right < 2)] = 0
        unique, inverse, freq = np.unique(
            keys.ravel(), return_inverse=True, return_counts=True
        )
        selected = (freq >= 3) & (unique != 0)
        mapping = np.zeros(len(unique), dtype=np.int32)
        mapping[selected] = np.arange(1, selected.sum() + 1, dtype=np.int32)
        bigrams = mapping[inverse].reshape(keys.shape)
        self.bigram_vocab = {
            int(k): int(v)
            for k, v in zip(unique[selected], mapping[selected])
        }

        document_freq = np.zeros(self.n_words, dtype=np.float32)
        for row in words:
            document_freq[np.unique(row)] += 1
        idf = np.log((len(X) + 1.0) / (document_freq + 1.0))
        idf = np.clip(idf, 0.35, 7.5) ** 0.78
        idf[0] = 0
        idf[1] = 0.5

        return (
            torch.as_tensor(words, device=self.device, dtype=torch.long),
            torch.as_tensor(raw, device=self.device, dtype=torch.long),
            torch.as_tensor(bigrams, device=self.device, dtype=torch.long),
            torch.as_tensor(self.piece_table, device=self.device, dtype=torch.long),
            torch.as_tensor(idf, device=self.device, dtype=torch.float32),
            frequencies
        )

    def _train_model(self, model, data, y, epochs, deadline):
        words, raw, bigrams, piece_table = data
        model.to(self.device)
        is_bag = isinstance(model, _BagClassifier)
        embedding_params = []
        main_params = []
        for name, param in model.named_parameters():
            if name in ("word.weight", "bigram.weight", "sub.embedding.weight"):
                embedding_params.append(param)
            else:
                main_params.append(param)

        embedding_lr = 0.014 if is_bag else 0.012
        main_lr = 0.0025 if is_bag else 0.0017
        opt = _optimizer([
            {
                "params": embedding_params,
                "lr": embedding_lr,
                "weight_decay": 0.005,
            },
            {
                "params": main_params,
                "lr": main_lr,
                "weight_decay": 0.025,
            }
        ], self.cuda)

        batch_size = 256 if self.cuda else 64
        steps_per_epoch = math.ceil(len(y) / batch_size)
        total_steps = steps_per_epoch * epochs
        warmup = max(1, int(steps_per_epoch * 0.55))
        step = 0
        average = None
        snapshots = 0
        finished = False

        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(y), device=self.device)
            for idx in order.split(batch_size):
                if step < warmup:
                    factor = 0.10 + 0.90 * step / warmup
                else:
                    progress = (step - warmup) / max(1, total_steps - warmup)
                    factor = 0.055 + 0.945 * (
                        1.0 + math.cos(math.pi * progress)
                    ) / 2.0

                opt.param_groups[0]["lr"] = embedding_lr * factor
                opt.param_groups[1]["lr"] = main_lr * factor

                w = words[idx]
                b = bigrams[idx]
                p = piece_table[raw[idx]] if model.sub is not None else None
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda
                ):
                    logits = model(w, p, b)
                    loss = F.cross_entropy(
                        logits.float(), y[idx],
                        label_smoothing=0.018 if is_bag else 0.025
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                step += 1

                if step % 100 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        finished = True
                        break

            if epoch >= max(2, epochs // 2 - 1) and not finished:
                with torch.no_grad():
                    if average is None:
                        average = [p.detach().clone() for p in model.parameters()]
                    else:
                        for avg, param in zip(average, model.parameters()):
                            avg.lerp_(param.detach(), 1.0 / (snapshots + 1))
                    snapshots += 1
            if finished:
                break

        if average is not None:
            with torch.no_grad():
                for param, avg in zip(model.parameters(), average):
                    param.copy_(avg)

        model.eval()
        model.requires_grad_(False)
        return step >= min(steps_per_epoch * 2, total_steps)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = False

        self.models = []
        self.classes = int(np.max(y_train)) + 1
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        words, raw, bigrams, piece_table, idf, frequencies = (
            self._training_features(X_train)
        )
        data = (words, raw, bigrams, piece_table)
        n_pieces = len(self.piece_vocab) + 1
        n_bigrams = len(self.bigram_vocab) + 1
        deadline = start + 4060.0

        local = _learn_semantics(
            words, frequencies.copy(), False,
            min(deadline, start + 640.0), self.cuda
        )
        broad = None
        combined = None

        configurations = [
            ("context", 0, "local", 9, 1.10),
            ("bag", 1, "local", 10, 0.85),
            ("context", 1, "local", 8, 1.05),
            ("context", 2, "broad", 9, 1.00),
            ("bag", 0, "broad", 10, 0.80),
            ("context", 3, "combined", 9, 1.15),
            ("context", 0, "broad", 9, 1.10),
            ("bag", 1, "none", 10, 0.70),
            ("context", 2, "combined", 9, 1.00),
            ("context", 1, "combined", 8, 1.05),
            ("context", 0, "none", 8, 0.85),
            ("context", 3, "local", 9, 1.00),
        ]

        if not self.cuda:
            configurations = configurations[:2]

        durations = []
        for kind, variant, source, epochs, weight in configurations:
            now = time.monotonic()
            if self.models and now >= deadline - 20.0:
                break

            if source in ("broad", "combined") and broad is None:
                remaining = deadline - now
                if remaining < 180.0:
                    break
                broad = _learn_semantics(
                    words, frequencies.copy(), True,
                    min(deadline - 90.0, now + min(650.0, remaining * 0.30)),
                    self.cuda
                )

            if source == "combined" and combined is None:
                combined = torch.cat((local, broad), dim=1) * (2.0 ** -0.5)

            semantic = {
                "local": local,
                "broad": broad,
                "combined": combined,
                "none": None
            }[source]

            now = time.monotonic()
            if self.models and durations:
                expected = sum(durations[-3:]) / len(durations[-3:])
                if deadline - now < max(25.0, expected * 0.75):
                    break

            if kind == "bag":
                model = _BagClassifier(
                    self.n_words, n_pieces, n_bigrams, semantic,
                    idf, self.classes, bool(variant)
                )
            else:
                model = _ContextClassifier(
                    self.n_words, n_pieces, semantic, self.classes, variant
                )

            if not self.cuda:
                epochs = min(epochs, 5)

            trained = self._train_model(model, data, y, epochs, deadline)
            if self.cuda:
                torch.cuda.synchronize()
            durations.append(time.monotonic() - now)
            if trained or not self.models:
                self.models.append((model, weight))
            if time.monotonic() >= deadline:
                break

        self.total_weight = sum(weight for _, weight in self.models)
        self.inference_batch = 32 if self.cuda else 1
        self._graph = None

        if self.cuda:
            self._prepare_inference()

        return self

    def _prediction_features(self, texts):
        size = self.inference_batch
        words = np.zeros((size, _LENGTH), dtype=np.int64)
        raw = np.zeros((size, _LENGTH), dtype=np.int32)
        bigrams = np.zeros((size, _LENGTH - 1), dtype=np.int64)
        unknown = []

        for i, text in enumerate(texts):
            tokens = _tokenize(text)
            previous = 0
            for j, token in enumerate(tokens):
                token_id = self.vocab.get(token, 1)
                raw[i, j] = token_id
                if token_id == 1:
                    unknown.append((i, j, token))
                word_id = token_id if token_id < self.n_words else 1
                words[i, j] = word_id
                if previous >= 2 and word_id >= 2:
                    bigrams[i, j - 1] = self.bigram_vocab.get(
                        previous * self.n_words + word_id, 0
                    )
                previous = word_id

        pieces = self.piece_table[raw].astype(np.int64)
        for i, j, token in unknown:
            pieces[i, j] = _piece_ids(token, self.piece_vocab)

        if len(texts) < size:
            words[len(texts):, 0] = 1

        return (
            torch.from_numpy(words),
            torch.from_numpy(pieces),
            torch.from_numpy(bigrams)
        )

    def _ensemble(self, words, pieces, bigrams):
        result = None
        for model, weight in self.models:
            logits = model(words, pieces, bigrams).float()
            logits = logits - logits.mean(dim=1, keepdim=True)
            contribution = logits * weight
            result = contribution if result is None else result + contribution
        return (result / self.total_weight).argmax(dim=1)

    @torch.no_grad()
    def _prepare_inference(self):
        size = self.inference_batch
        self._input_words = torch.ones(
            (size, _LENGTH), device=self.device, dtype=torch.long
        )
        self._input_pieces = torch.zeros(
            (size, _LENGTH, _SUBWORDS), device=self.device, dtype=torch.long
        )
        self._input_bigrams = torch.zeros(
            (size, _LENGTH - 1), device=self.device, dtype=torch.long
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._ensemble(
                    self._input_words, self._input_pieces, self._input_bigrams
                )
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._output = self._ensemble(
                self._input_words, self._input_pieces, self._input_bigrams
            )

    @torch.no_grad()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        size = self.inference_batch
        for start in range(0, len(X), size):
            batch = X[start:start + size]
            words, pieces, bigrams = self._prediction_features(batch)
            if self.cuda:
                self._input_words.copy_(words)
                self._input_pieces.copy_(pieces)
                self._input_bigrams.copy_(bigrams)
                self._graph.replay()
                pred = self._output
            else:
                pred = self._ensemble(words, pieces, bigrams)
            labels[start:start + len(batch)] = pred[:len(batch)].cpu().numpy()
        return labels
