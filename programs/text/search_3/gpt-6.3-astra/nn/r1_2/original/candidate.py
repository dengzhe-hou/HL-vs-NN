import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_PUNCTUATION = str.maketrans({
    chr(i): " " for i in range(128)
    if not (48 <= i <= 57 or 97 <= i <= 122)
})

_DIGITS = str.maketrans("0123456789", "0000000000")

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", " "),
    ("&lt;", " "),
    ("&gt;", " "),
    ("&nbsp;", " "),
    ("&#39;", "'"),
    ("#39;", "'"),
    ("\\", " "),
    ("u.s.a.", " usa "),
    ("u.s.", " us "),
    ("u.k.", " uk "),
    ("u.n.", " un "),
    ("e.u.", " eu "),
    ("'s ", " "),
    ("’s ", " "),
    ("n't ", " not "),
    ("’", "'"),
    ("–", " "),
    ("—", " "),
    ("“", " "),
    ("”", " "),
    ("…", " "),
)


def _tokenize(text):
    text = text.lower()
    for a, b in _REPLACEMENTS:
        text = text.replace(a, b)
    words = text.translate(_PUNCTUATION).split()
    result = []
    for w in words:
        if len(w) > 3 and w.isdigit():
            if len(w) != 4 or not (w.startswith("19") or w.startswith("20")):
                w = w.translate(_DIGITS)[:8]
        elif len(w) > 32:
            w = w[:32]
        result.append(w)
    return result or ["<empty>"]


def _substrings(word):
    s = "^" + word + "$"
    n = len(s)
    for width in (3, 4, 5):
        for j in range(n - width + 1):
            yield s[j:j + width]
    if n < 5:
        yield s


def _subword_ids(word, vocabulary, size):
    result = []
    seen = set()
    for piece in _substrings(word):
        index = vocabulary.get(piece)
        if index is not None and index not in seen:
            result.append(index)
            seen.add(index)
    if len(result) > size:
        result = [result[(i * (len(result) - 1)) // (size - 1)]
                  for i in range(size)]
    return result


def _optimizer(parameters, lr, device, decay=0.01):
    return torch.optim.AdamW(
        parameters,
        lr=lr,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=decay,
        fused=device.type == "cuda",
    )


def _learning_rate(step, total, peak, warmup, floor=0.06):
    if step < warmup:
        return peak * (0.1 + 0.9 * (step + 1) / warmup)
    progress = (step - warmup) / max(1, total - warmup - 1)
    progress = min(1.0, progress)
    return peak * (floor + (1.0 - floor) * 0.5 *
                   (1.0 + math.cos(math.pi * progress)))


def _set_lr(optimizer, value):
    for group in optimizer.param_groups:
        group["lr"] = value


class _SkipGram(nn.Module):
    def __init__(self, nwords, npieces, dim):
        super().__init__()
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.piece = nn.Embedding(npieces, dim, padding_idx=0)
        self.context = nn.Embedding(nwords, dim, padding_idx=0)
        nn.init.normal_(self.word.weight, std=0.045)
        nn.init.normal_(self.piece.weight, std=0.035)
        nn.init.normal_(self.context.weight, std=0.035)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.piece.weight[0].zero_()
            self.context.weight[0].zero_()

    def source(self, words, pieces):
        sub = self.piece(pieces).sum(dim=1)
        length = pieces.ne(0).sum(dim=1, keepdim=True).float()
        return self.word(words) + 0.75 * sub * length.clamp_min(1).rsqrt()

    def forward(self, words, pieces, positive, negative):
        source = self.source(words, pieces)
        target = self.context(positive)
        pos_logits = (source.unsqueeze(1) * target).sum(dim=-1)
        groups = negative.size(0)
        negative_vectors = self.context(negative)
        neg_logits = torch.bmm(
            source.reshape(groups, -1, source.size(-1)),
            negative_vectors.transpose(1, 2),
        )
        pos_loss = F.softplus(1.6094379124341003 - pos_logits).mean()
        neg_loss = F.softplus(neg_logits - 1.6094379124341003).mean()
        return pos_loss + 5.0 * neg_loss


class _TextModel(nn.Module):
    def __init__(self, nwords, npieces, nbigrams, static_dim, kind,
                 use_pieces, dropout, word_dim=128):
        super().__init__()
        self.kind = kind
        self.use_pieces = use_pieces
        self.dropout = dropout
        self.word = nn.Embedding(nwords, word_dim, padding_idx=0)
        nn.init.normal_(self.word.weight, std=0.045)
        with torch.no_grad():
            self.word.weight[0].zero_()

        input_dim = word_dim + static_dim

        if use_pieces:
            self.piece = nn.Embedding(npieces, 64, padding_idx=0)
            nn.init.normal_(self.piece.weight, std=0.045)
            with torch.no_grad():
                self.piece.weight[0].zero_()
            input_dim += 64

        self.static_scale = nn.Parameter(torch.tensor(0.7))

        if kind == "bag":
            self.bigram = nn.Embedding(nbigrams, 96, padding_idx=0)
            nn.init.normal_(self.bigram.weight, std=0.035)
            with torch.no_grad():
                self.bigram.weight[0].zero_()
            self.bag_projection = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
            )
            pooled_dim = input_dim + 256 + 96
            self.head = nn.Sequential(
                nn.LayerNorm(pooled_dim),
                nn.Dropout(dropout),
                nn.Linear(pooled_dim, 256),
                nn.GELU(),
                nn.Dropout(dropout * 0.8),
                nn.Linear(256, 4),
            )
            self.direct = nn.Linear(pooled_dim, 4)
            return

        width = 192
        self.projection = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )

        if kind == "cnn":
            self.convolutions = nn.ModuleList([
                nn.Conv1d(width, 128, k, padding=k // 2)
                for k in (1, 3, 5, 7)
            ])
            encoded_dim = 512
        elif kind == "gru":
            self.recurrent = nn.GRU(
                width, 128, batch_first=True, bidirectional=True
            )
            encoded_dim = 256
        elif kind == "res":
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.Conv1d(width, width * 2, 3, padding=d, dilation=d),
                    nn.GLU(dim=1),
                    nn.Dropout(dropout * 0.55),
                    nn.Conv1d(width, width, 1),
                )
                for d in (1, 1, 2, 3)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in self.blocks])
            encoded_dim = width
        else:
            raise ValueError(kind)

        self.attention = nn.Sequential(
            nn.Linear(encoded_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 1, bias=False),
        )
        pooled_dim = encoded_dim * 3 + width
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(256, 4),
        )
        self.shortcut = nn.Linear(width, 4)

    def forward(self, words, pieces, bigrams, static, idf):
        mask = words.ne(0)
        valid = mask.unsqueeze(-1)
        batch, length = words.shape

        word = self.word(words) * 12.0
        components = [word, static * self.static_scale]

        if self.use_pieces:
            sub = self.piece(pieces).sum(dim=2)
            denom = pieces.ne(0).sum(dim=2, keepdim=True).float()
            sub = sub * denom.clamp_min(1).rsqrt() * 10.0
            components.append(sub)

        x = torch.cat(components, dim=-1)
        x = x * valid

        if self.training:
            feature_mask = F.dropout(
                x.new_ones(batch, 1, x.size(-1)),
                p=0.16,
                training=True,
            )
            token_mask = F.dropout(
                x.new_ones(batch, length, 1),
                p=0.075 if self.kind != "bag" else 0.12,
                training=True,
            )
            x = x * feature_mask * token_mask

        weights = idf.unsqueeze(-1) * valid
        weights = weights * weights.square().sum(
            dim=1, keepdim=True
        ).clamp_min(1e-6).rsqrt()

        if self.kind == "bag":
            raw = (x * weights).sum(dim=1)
            transformed = self.bag_projection(x) * valid
            transformed = (transformed * weights).sum(dim=1)

            bigram_vectors = self.bigram(bigrams) * 13.0
            if self.training:
                bigram_vectors = F.dropout(
                    bigram_vectors, p=0.25, training=True
                )
            bigram_count = bigrams.ne(0).sum(dim=1, keepdim=True).float()
            bigram_pool = bigram_vectors.sum(dim=1)
            bigram_pool = bigram_pool * bigram_count.clamp_min(1).rsqrt()

            pooled = torch.cat((raw, transformed, bigram_pool), dim=1)
            return self.head(pooled) + 0.35 * self.direct(pooled)

        x = self.projection(x) * valid
        base = (x * weights).sum(dim=1)
        x = F.dropout(x, p=0.15, training=self.training)

        if self.kind == "cnn":
            channels = x.transpose(1, 2)
            h = torch.cat(
                [F.gelu(conv(channels)) for conv in self.convolutions],
                dim=1,
            ).transpose(1, 2)
        elif self.kind == "gru":
            h, _ = self.recurrent(x)
        else:
            h = x
            for block, norm in zip(self.blocks, self.norms):
                update = block(h.transpose(1, 2)).transpose(1, 2)
                h = norm(h + update) * valid

        h = h * valid
        maximum = h.masked_fill(~valid, -1e4).amax(dim=1)
        mean = h.sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        logits = self.attention(h).masked_fill(~valid, -1e4)
        attention = torch.softmax(logits, dim=1)
        attended = (h * attention).sum(dim=1)
        pooled = torch.cat((maximum, mean, attended, base), dim=1)
        return self.head(pooled) + 0.20 * self.shortcut(base)


class Classifier:
    def __init__(self):
        self.max_length = 80
        self.max_pieces = 20
        self.models = []

    def _make_vocabulary(self, X):
        counts = Counter()
        for text in X:
            counts.update(_tokenize(text)[:self.max_length])

        ordered = counts.most_common(115000)
        self.vocab = {w: i + 2 for i, (w, _) in enumerate(ordered)}
        self.nwords = len(self.vocab) + 2

        piece_counts = Counter()
        for w, count in ordered:
            piece_counts.update(set(_substrings(w)))

        selected = [
            (p, c) for p, c in piece_counts.items() if c >= 2
        ]
        selected.sort(key=lambda item: (-item[1], item[0]))
        self.piece_vocab = {
            p: i + 1 for i, (p, _) in enumerate(selected[:135000])
        }
        self.npieces = len(self.piece_vocab) + 1
        del selected, piece_counts

        self.piece_table_np = np.zeros(
            (self.nwords, self.max_pieces), dtype=np.int32
        )
        for w, index in self.vocab.items():
            ids = _subword_ids(w, self.piece_vocab, self.max_pieces)
            self.piece_table_np[index, :len(ids)] = ids

        words = np.zeros((len(X), self.max_length), dtype=np.int32)
        document_frequency = np.zeros(self.nwords, dtype=np.int64)
        bigram_counts = Counter()
        stride = self.nwords

        for i, text in enumerate(X):
            tokens = _tokenize(text)[:self.max_length]
            ids = [self.vocab.get(w, 1) for w in tokens]
            words[i, :len(ids)] = ids
            for w in set(ids):
                document_frequency[w] += 1
            bigram_counts.update(
                a * stride + b for a, b in zip(ids, ids[1:])
                if a > 1 and b > 1
            )

        self.bigram_vocab = {
            key: i + 1
            for i, (key, count) in enumerate(
                (item for item in bigram_counts.most_common(220000)
                 if item[1] >= 3)
            )
        }
        self.nbigrams = len(self.bigram_vocab) + 1
        del bigram_counts, counts, ordered

        bigrams = np.zeros_like(words)
        for i, row in enumerate(words):
            ids = row[row != 0].tolist()
            values = [
                self.bigram_vocab.get(a * stride + b, 0)
                for a, b in zip(ids, ids[1:])
            ]
            bigrams[i, :len(values)] = values

        idf = np.log((len(X) + 1.0) / (document_frequency + 1.0)) + 1.0
        idf = np.clip(idf, 1.0, 9.0) ** 0.65
        idf[0] = 0.0
        idf[1] = 2.6
        self.idf_np = idf.astype(np.float32)

        return words, bigrams

    def _train_embeddings(self, words_np, piece_table, seed, deadline):
        rng = np.random.default_rng(seed + 11939)
        device = self.device
        dim = 128

        frequencies = np.bincount(
            words_np.reshape(-1), minlength=self.nwords
        ).astype(np.float64)
        frequencies[0] = 0
        total_words = frequencies.sum()
        relative = frequencies / max(1.0, total_words)
        keep = np.ones_like(relative)
        nonzero = relative > 0
        threshold = 0.00035
        keep[nonzero] = np.minimum(
            1.0,
            np.sqrt(threshold / relative[nonzero]) +
            threshold / relative[nonzero],
        )
        keep[0] = 0.0

        sampled = rng.random(words_np.shape, dtype=np.float32)
        selected = sampled < keep[words_np]
        del sampled
        lengths = selected.sum(axis=1).astype(np.int64)
        selected[lengths < 2] = False
        lengths = selected.sum(axis=1).astype(np.int64)
        flat = words_np[selected].astype(np.int64)
        starts = np.cumsum(lengths) - lengths
        start_flat = np.repeat(starts, lengths)
        length_flat = np.repeat(lengths, lengths)
        del selected, starts, lengths

        corpus = torch.as_tensor(flat, device=device, dtype=torch.long)
        starts = torch.as_tensor(start_flat, device=device, dtype=torch.long)
        lengths = torch.as_tensor(length_flat, device=device, dtype=torch.long)
        del flat, start_flat, length_flat

        negatives = frequencies ** 0.75
        negatives[0] = 0.0
        negatives /= max(1.0, negatives.sum())
        table_size = 2 ** 21
        neg_table_np = rng.choice(
            self.nwords, size=table_size, replace=True, p=negatives
        )
        neg_table = torch.as_tensor(
            neg_table_np, dtype=torch.long, device=device
        )
        del neg_table_np

        model = _SkipGram(self.nwords, self.npieces, dim).to(device)
        optimizer = _optimizer(model.parameters(), 0.004, device, 0.002)

        batch_size = 4096
        group_size = 128
        neg_count = 192
        epochs = 12
        steps_per_epoch = corpus.numel() // batch_size
        total_steps = max(1, steps_per_epoch * epochs)
        warmup = min(500, max(1, total_steps // 12))
        step = 0
        stop = False

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            order = torch.randperm(corpus.numel(), device=device)
            for start in range(0, steps_per_epoch * batch_size, batch_size):
                if step % 64 == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        stop = True
                        break

                idx = order[start:start + batch_size]
                center = corpus[idx]
                begin = starts[idx]
                size = lengths[idx]
                position = idx - begin

                left = (position - 5).clamp_min(0)
                right = torch.minimum(position + 5, size - 1)
                local_range = (right - left).clamp_min(1)

                random_local = torch.rand(
                    batch_size, 2, device=device
                )
                local = left[:, None] + (
                    random_local * local_range[:, None]
                ).long()
                local = local + (local >= position[:, None]).long()

                random_global = torch.rand(
                    batch_size, 2, device=device
                )
                distant = (
                    random_global * (size - 1)[:, None]
                ).long()
                distant = distant + (distant >= position[:, None]).long()

                context_positions = torch.cat((local, distant), dim=1)
                positive = corpus[begin[:, None] + context_positions]

                negatives_idx = torch.randint(
                    table_size,
                    (batch_size // group_size, neg_count),
                    device=device,
                )
                negative = neg_table[negatives_idx]

                lr = _learning_rate(
                    step, total_steps, 0.0045, warmup, 0.12
                )
                _set_lr(optimizer, lr)
                optimizer.zero_grad(set_to_none=True)
                loss = model(
                    center, piece_table[center], positive, negative
                )
                loss.backward()
                optimizer.step()
                step += 1

            if stop:
                break

        del optimizer, corpus, starts, lengths, neg_table

        with torch.no_grad():
            inputs = []
            for indices in torch.arange(
                self.nwords, device=device
            ).split(4096):
                inputs.append(model.source(indices, piece_table[indices]))
            source = torch.cat(inputs, dim=0)
            context = model.context.weight.detach().clone()

            common_np = np.flatnonzero(frequencies >= 5)
            common = torch.as_tensor(
                common_np, dtype=torch.long, device=device
            )
            if common.numel() == 0:
                common = torch.arange(2, self.nwords, device=device)

            source_mean = source[common].mean(dim=0, keepdim=True)
            context_mean = context[common].mean(dim=0, keepdim=True)
            source = F.normalize(source - source_mean, dim=1) * math.sqrt(dim)
            context = F.normalize(context - context_mean, dim=1) * math.sqrt(dim)

            count_tensor = torch.as_tensor(
                frequencies, device=device, dtype=torch.float32
            )
            confidence = (
                count_tensor / (count_tensor + 3.0)
            ).sqrt().unsqueeze(1)
            context = context * confidence
            static = torch.cat((source, context), dim=1)
            static[:2].zero_()

            self.oov_piece_vectors = (
                model.piece.weight.detach().float().cpu().numpy().copy()
            )
            self.oov_source_mean = (
                source_mean.squeeze(0).float().cpu().numpy().copy()
            )

        del model, source, context, inputs
        return static.contiguous()

    def _new_model(self, kind, use_pieces, dropout, word_dim):
        return _TextModel(
            self.nwords, self.npieces, self.nbigrams,
            self.static_dim, kind, use_pieces, dropout, word_dim,
        ).to(self.device)

    @torch.no_grad()
    def _validate(self, model, X, B, y, indices, pieces, static, idf):
        model.eval()
        logits = []
        for idx in indices.split(384):
            words = X[idx]
            p = pieces[words] if model.use_pieces else None
            logits.append(
                model(words, p, B[idx], static[words], idf[words]).float()
            )
        output = torch.cat(logits, dim=0)
        target = y[indices]
        temperatures = torch.tensor(
            [0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.3, 1.5, 1.75, 2.0],
            device=self.device,
        )
        scaled = output.unsqueeze(0) / temperatures[:, None, None]
        log_probs = F.log_softmax(scaled, dim=-1)
        losses = -log_probs.gather(
            2, target[None, :, None].expand(len(temperatures), -1, 1)
        ).mean(dim=(1, 2))
        best = int(losses.argmin().item())
        return float(losses[best].item()), float(temperatures[best].item())

    def _train_model(self, config, X, B, y, pieces, static, idf,
                     train_indices, val_indices, deadline):
        kind, use_pieces, dropout, word_dim, epochs, peak_lr, smoothing = config
        model = self._new_model(kind, use_pieces, dropout, word_dim)
        optimizer = _optimizer(
            model.parameters(), peak_lr, self.device, 0.015
        )
        batch_size = 256 if kind != "gru" else 192
        steps_per_epoch = math.ceil(train_indices.numel() / batch_size)
        total_steps = steps_per_epoch * epochs
        warmup = max(1, int(0.7 * steps_per_epoch))

        best_loss = float("inf")
        best_temperature = 1.0
        best_state = None
        step = 0
        stop = False

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break

            model.train()
            order = train_indices[
                torch.randperm(train_indices.numel(), device=self.device)
            ]

            for idx in order.split(batch_size):
                if step % 40 == 0:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        stop = True
                        break

                lr = _learning_rate(
                    step, total_steps, peak_lr, warmup, 0.055
                )
                _set_lr(optimizer, lr)

                words = X[idx]
                p = pieces[words] if use_pieces else None
                optimizer.zero_grad(set_to_none=True)

                logits = model(
                    words, p, B[idx], static[words], idf[words]
                )
                loss = F.cross_entropy(
                    logits, y[idx], label_smoothing=smoothing
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=3.0
                )
                optimizer.step()
                step += 1

            if stop and best_state is not None:
                break

            val_loss, temperature = self._validate(
                model, X, B, y, val_indices, pieces, static, idf
            )
            if val_loss < best_loss:
                best_loss = val_loss
                best_temperature = temperature
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }

            if stop:
                break

        del optimizer

        if best_state is None:
            return None

        model.load_state_dict(best_state)
        del best_state
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        return model, best_temperature, best_loss

    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        deadline = start_time + 4070.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.models = []
        words_np, bigrams_np = self._make_vocabulary(X_train)
        pieces = torch.as_tensor(
            self.piece_table_np, dtype=torch.long, device=self.device
        )

        embedding_deadline = min(
            start_time + 1050.0,
            time.monotonic() + 940.0,
        )
        static = self._train_embeddings(
            words_np, pieces, int(seed), embedding_deadline
        )
        self.static_dim = static.shape[1]

        X = torch.as_tensor(
            words_np, device=self.device, dtype=torch.long
        )
        B = torch.as_tensor(
            bigrams_np, device=self.device, dtype=torch.long
        )
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            device=self.device,
            dtype=torch.long,
        )
        idf = torch.as_tensor(
            self.idf_np, device=self.device, dtype=torch.float32
        )

        self.static_table = static
        self.piece_table = pieces
        self.idf_table = idf

        configs = [
            ("cnn", True, 0.45, 128, 11, 0.0026, 0.025),
            ("bag", True, 0.43, 160, 13, 0.0030, 0.020),
            ("gru", False, 0.40, 128, 10, 0.0025, 0.025),
            ("res", True, 0.42, 128, 11, 0.0022, 0.025),
            ("cnn", False, 0.48, 160, 12, 0.0026, 0.015),
            ("bag", True, 0.48, 128, 15, 0.0026, 0.035),
            ("gru", True, 0.43, 128, 11, 0.0022, 0.020),
            ("res", False, 0.45, 160, 12, 0.0023, 0.020),
            ("cnn", True, 0.40, 160, 10, 0.0024, 0.030),
            ("bag", False, 0.42, 192, 14, 0.0028, 0.020),
        ]

        rng = np.random.default_rng(int(seed) + 2381)
        y_np = np.asarray(y_train)
        class_orders = [
            rng.permutation(np.flatnonzero(y_np == label))
            for label in range(4)
        ]
        n = len(y_np)
        all_indices = np.arange(n, dtype=np.int64)

        for model_number, config in enumerate(configs):
            if time.monotonic() >= deadline - 20.0 and self.models:
                break

            torch.manual_seed(int(seed) + 7919 * (model_number + 1))
            validation_parts = []
            for order in class_orders:
                size = max(1, len(order) // 24)
                offset = (model_number * size) % len(order)
                positions = (
                    np.arange(size, dtype=np.int64) + offset
                ) % len(order)
                validation_parts.append(order[positions])

            val_np = np.concatenate(validation_parts)
            active = np.ones(n, dtype=bool)
            active[val_np] = False
            train_np = all_indices[active]
            train_indices = torch.as_tensor(
                train_np, device=self.device, dtype=torch.long
            )
            val_indices = torch.as_tensor(
                val_np, device=self.device, dtype=torch.long
            )

            result = self._train_model(
                config, X, B, y, pieces, static, idf,
                train_indices, val_indices, deadline,
            )
            if result is None:
                break

            model, temperature, validation_loss = result
            self.models.append((model, temperature, validation_loss))

        del X, B, y, words_np, bigrams_np

        losses = np.array([entry[2] for entry in self.models])
        weights = np.exp(-8.0 * (losses - losses.min()))
        weights /= weights.sum()

        self.ensemble = [
            (model, float(weight), float(temperature))
            for (model, temperature, _), weight in zip(self.models, weights)
        ]

        self._has_subword_model = any(
            model.use_pieces for model, _, _ in self.ensemble
        )

        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        with torch.inference_mode():
            self._predict_chunk(X_train[:1])

        return self

    def _encode_prediction(self, X):
        batch = len(X)
        words = np.zeros((batch, self.max_length), dtype=np.int64)
        bigrams = np.zeros_like(words)
        unseen = {}

        for i, text in enumerate(X):
            tokens = _tokenize(text)[:self.max_length]
            ids = [self.vocab.get(token, 1) for token in tokens]
            words[i, :len(ids)] = ids

            if len(ids) > 1:
                bigrams[i, :len(ids) - 1] = [
                    self.bigram_vocab.get(a * self.nwords + b, 0)
                    for a, b in zip(ids, ids[1:])
                ]

            for j, (token, word_id) in enumerate(zip(tokens, ids)):
                if word_id == 1:
                    unseen.setdefault(token, []).append((i, j))

        word_tensor = torch.as_tensor(
            words, device=self.device, dtype=torch.long
        )
        bigram_tensor = torch.as_tensor(
            bigrams, device=self.device, dtype=torch.long
        )
        static = self.static_table[word_tensor]
        idf = self.idf_table[word_tensor]
        pieces = (
            self.piece_table[word_tensor]
            if self._has_subword_model else None
        )

        if unseen:
            rows = []
            cols = []
            unknown_pieces = []
            unknown_static = []

            for token, locations in unseen.items():
                ids = _subword_ids(
                    token, self.piece_vocab, self.max_pieces
                )
                if not ids:
                    continue

                vector = self.oov_piece_vectors[ids].sum(axis=0)
                vector = vector * (0.75 / math.sqrt(len(ids)))
                vector = vector - self.oov_source_mean
                magnitude = max(float(np.linalg.norm(vector)), 1e-8)
                vector = vector * (math.sqrt(len(vector)) / magnitude)
                padded = ids + [0] * (self.max_pieces - len(ids))

                for i, j in locations:
                    rows.append(i)
                    cols.append(j)
                    unknown_pieces.append(padded)
                    unknown_static.append(vector)

            if rows:
                row_tensor = torch.as_tensor(
                    rows, dtype=torch.long, device=self.device
                )
                col_tensor = torch.as_tensor(
                    cols, dtype=torch.long, device=self.device
                )
                unknown_vectors = torch.as_tensor(
                    np.asarray(unknown_static, dtype=np.float32),
                    device=self.device,
                )
                static[row_tensor, col_tensor, :unknown_vectors.size(1)] = (
                    unknown_vectors
                )
                if pieces is not None:
                    pieces[row_tensor, col_tensor] = torch.as_tensor(
                        unknown_pieces,
                        dtype=torch.long,
                        device=self.device,
                    )

        return word_tensor, pieces, bigram_tensor, static, idf

    @torch.inference_mode()
    def _predict_chunk(self, X):
        words, pieces, bigrams, static, idf = self._encode_prediction(X)
        predictions = []

        for i in range(len(X)):
            w = words[i:i + 1]
            b = bigrams[i:i + 1]
            s = static[i:i + 1]
            f = idf[i:i + 1]
            p = pieces[i:i + 1] if pieces is not None else None

            total = None
            for model, weight, temperature in self.ensemble:
                logits = model(w, p if model.use_pieces else None, b, s, f)
                calibrated = logits.float() / temperature
                probabilities = torch.softmax(calibrated, dim=-1)
                contribution = weight * (
                    0.75 * probabilities +
                    0.25 * torch.softmax(calibrated * 0.60, dim=-1)
                )
                total = contribution if total is None else total + contribution

            predictions.append(total.argmax(dim=-1))

        return torch.cat(predictions).cpu().numpy()

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        return np.concatenate([
            self._predict_chunk(X[i:i + 256])
            for i in range(0, len(X), 256)
        ]).astype(np.int64, copy=False)
