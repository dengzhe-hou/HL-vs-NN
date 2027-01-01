import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_LENGTH = 80
_SUBWORDS = 24
_DIM = 160

_TRANSLATE = str.maketrans(
    {c: " " for c in
     " \t\n\r\f\v.,;:!?\"'`~@#$%^&*()-_=+[]{}|\\/<>"
     "“”‘’«»…–—•·\u00a0"}
)


def _tokenize(text):
    text = text.lower()
    if "&" in text or "#" in text:
        text = (text.replace("&amp;", " and ")
                    .replace("&quot;", " ")
                    .replace("&#39;", "'")
                    .replace("#39;", "'")
                    .replace("quot;", " ")
                    .replace("&lt;", " ")
                    .replace("&gt;", " ")
                    .replace("&#x27;", "'"))
    text = (text.replace("u.s.a.", " usa ")
                .replace("u.s.", " us ")
                .replace("u.k.", " uk ")
                .replace("'s ", " ")
                .replace("’s ", " "))
    words = text.translate(_TRANSLATE).split()
    result = []
    for w in words:
        if w.isdigit():
            if len(w) == 4 and w[:2] in ("19", "20"):
                w = "<year>"
            elif len(w) > 1:
                w = "<num>"
        result.append(w[:40])
        if len(result) == _LENGTH:
            break
    return result or ["<empty>"]


def _ngrams(word):
    w = "^" + word + "$"
    size = len(w)
    for n in (3, 4, 5):
        for i in range(size - n + 1):
            yield w[i:i + n]


def _subword_row(word, vocabulary):
    grams = [vocabulary.get(g, 0) for g in _ngrams(word)]
    grams = [g for g in grams if g]
    if len(grams) > _SUBWORDS:
        step = (len(grams) - 1) / (_SUBWORDS - 1)
        grams = [grams[round(i * step)] for i in range(_SUBWORDS)]
    return grams + [0] * (_SUBWORDS - len(grams))


class _SkipGram(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.center = nn.Embedding(size, dim, padding_idx=0)
        self.context = nn.Embedding(size, dim, padding_idx=0)
        nn.init.normal_(self.center.weight, std=0.045)
        nn.init.normal_(self.context.weight, std=0.045)
        with torch.no_grad():
            self.center.weight[0].zero_()
            self.context.weight[0].zero_()

    def forward(self, centers, neighbors, valid, negatives):
        h = self.center(centers)
        c = self.context(neighbors)
        positive = torch.bmm(c, h.unsqueeze(2)).squeeze(2) - 1.6
        negative = h @ self.context(negatives).t() - 1.6
        mask = valid.float()
        pos_loss = (F.softplus(-positive) * mask).sum(1)
        pos_loss = pos_loss / mask.sum(1).clamp_min(1)
        neg_loss = F.softplus(negative).mean(1)
        return (pos_loss + 5.0 * neg_loss).mean()


class _ResidualConv(nn.Module):
    def __init__(self, width, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width, width, kernel, padding=kernel // 2, bias=False
        )
        self.proj = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        z = self.norm(x) * mask
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        z = self.proj(self.drop(F.gelu(z)))
        return (x + self.drop(z)) * mask


class _NewsNet(nn.Module):
    def __init__(self, initial, n_subwords, n_bigrams, variant):
        super().__init__()
        self.variant = variant
        self.use_bigrams = variant in (0, 2, 3)
        self.word_drop = (0.10, 0.08, 0.07, 0.13)[variant]
        width = 192
        char_dim = 64
        bigram_dim = 48

        self.word = nn.Embedding.from_pretrained(
            initial.clone(), freeze=False, padding_idx=0
        )
        self.subword = nn.Embedding(n_subwords, char_dim, padding_idx=0)
        nn.init.normal_(self.subword.weight, std=0.13)
        with torch.no_grad():
            self.subword.weight[0].zero_()

        input_dim = initial.shape[1] + char_dim
        if self.use_bigrams:
            self.bigram = nn.Embedding(
                n_bigrams, bigram_dim, padding_idx=0
            )
            nn.init.normal_(self.bigram.weight, std=0.10)
            with torch.no_grad():
                self.bigram.weight[0].zero_()
            input_dim += bigram_dim

        self.input_drop = nn.Dropout(
            (0.25, 0.22, 0.22, 0.30)[variant]
        )
        self.input_proj = nn.Linear(input_dim, width)
        self.input_norm = nn.LayerNorm(width)

        if variant == 0:
            self.blocks = nn.ModuleList()
            self.token_mlp = nn.Sequential(
                nn.Linear(width, width),
                nn.GELU(),
                nn.Dropout(0.18),
                nn.Linear(width, width),
            )
        elif variant == 1:
            self.blocks = nn.ModuleList([
                _ResidualConv(width, 3, 0.20),
                _ResidualConv(width, 3, 0.20),
            ])
        elif variant == 2:
            self.blocks = nn.ModuleList([
                _ResidualConv(width, 3, 0.18),
            ])
        else:
            self.blocks = nn.ModuleList([
                _ResidualConv(width, 5, 0.22),
            ])

        self.out_norm = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 3, bias=False)
        self.mean_norm = nn.LayerNorm(width)
        self.max_norm = nn.LayerNorm(width)
        self.attn_norm = nn.LayerNorm(width)
        self.head = nn.Sequential(
            nn.Dropout((0.48, 0.40, 0.43, 0.48)[variant]),
            nn.Linear(width * 5, 192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 4),
        )
        self.direct = nn.Linear(width, 4)

    def forward(self, words, subwords, bigrams):
        valid = words.ne(0)
        if self.training:
            keep = torch.rand(words.shape, device=words.device)
            keep = keep.ge(self.word_drop)
            keep[:, 0] = True
            valid = valid & keep

        mask = valid.unsqueeze(-1)
        word_features = self.word(words)
        sub_features = self.subword(subwords).sum(dim=2)
        count = subwords.ne(0).sum(dim=2, keepdim=True)
        sub_features = sub_features * count.clamp_min(1).float().rsqrt()

        pieces = [word_features, sub_features]
        if self.use_bigrams:
            pieces.append(self.bigram(bigrams))

        h = self.input_drop(torch.cat(pieces, dim=-1))
        h = F.gelu(self.input_norm(self.input_proj(h))) * mask

        if self.variant == 0:
            h = (h + self.token_mlp(h)) * mask
        else:
            for block in self.blocks:
                h = block(h, mask)

        h = self.out_norm(h)
        length = mask.sum(dim=1).clamp_min(1)
        mean = (h * mask).sum(dim=1) / length
        maximum = h.masked_fill(~mask, -1e4).amax(dim=1)

        scores = self.attention(h).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        attended = torch.bmm(weights.transpose(1, 2), h)

        avg = self.mean_norm(mean)
        features = torch.cat(
            [
                avg,
                self.max_norm(maximum),
                self.attn_norm(attended).flatten(1),
            ],
            dim=1,
        )
        return self.head(features) + 0.4 * self.direct(avg)


class Classifier:
    def __init__(self):
        self.models = []

    def _prepare(self, X):
        documents = [_tokenize(t) for t in X]
        counts = Counter(w for doc in documents for w in doc)

        self.vocab = {
            w: i + 2
            for i, (w, count) in enumerate(
                (item for item in counts.most_common() if item[1] >= 2)
            )
        }
        self.word_size = len(self.vocab) + 2

        type_vocab = {w: i + 1 for i, w in enumerate(counts)}
        self.type_vocab = type_vocab

        gram_counts = Counter()
        for word in counts:
            gram_counts.update(set(_ngrams(word)))
        selected = [
            (g, n) for g, n in gram_counts.items() if n >= 2
        ]
        selected.sort(key=lambda p: (-p[1], p[0]))
        self.gram_vocab = {
            g: i + 1 for i, (g, _) in enumerate(selected[:180000])
        }
        del gram_counts, selected

        self.sub_table = np.zeros(
            (len(type_vocab) + 1, _SUBWORDS), dtype=np.int32
        )
        self.word_table = np.zeros(len(type_vocab) + 1, dtype=np.int32)
        for word, index in type_vocab.items():
            self.word_table[index] = self.vocab.get(word, 1)
            self.sub_table[index] = _subword_row(word, self.gram_vocab)

        types = np.zeros((len(documents), _LENGTH), dtype=np.int32)
        for i, doc in enumerate(documents):
            types[i, :len(doc)] = [type_vocab[w] for w in doc]
        del documents

        words = self.word_table[types]
        pairs = self._pair_keys(words)
        keys, frequencies = np.unique(
            pairs[pairs != 0], return_counts=True
        )
        self.bigram_keys = keys[frequencies >= 3]
        if len(self.bigram_keys) > 220000:
            eligible = np.flatnonzero(frequencies >= 3)
            order = np.argsort(-frequencies[eligible], kind="stable")
            self.bigram_keys = np.sort(keys[eligible[order[:220000]]])

        bigrams = self._lookup_pairs(pairs)
        del pairs, keys, frequencies, counts

        return (
            torch.as_tensor(words, device=self.device, dtype=torch.long),
            torch.as_tensor(types, device=self.device, dtype=torch.long),
            torch.as_tensor(bigrams, device=self.device, dtype=torch.long),
            torch.as_tensor(
                self.sub_table, device=self.device, dtype=torch.int32
            ),
        )

    def _pair_keys(self, words):
        pairs = np.zeros(words.shape, dtype=np.int64)
        left = words[:, :-1]
        right = words[:, 1:]
        pairs[:, :-1] = (
            left.astype(np.int64) * self.word_size + right
        ) * ((left > 1) & (right > 1))
        return pairs

    def _lookup_pairs(self, pairs):
        keys = self.bigram_keys
        if len(keys) == 0:
            return np.zeros(pairs.shape, dtype=np.int32)
        positions = np.searchsorted(keys, pairs)
        positions = np.minimum(positions, len(keys) - 1)
        return np.where(
            keys[positions] == pairs, positions + 1, 0
        ).astype(np.int32)

    def _pretrain(self, words, radius, epochs, deadline):
        device = self.device
        size = self.word_size
        net = _SkipGram(size, _DIM).to(device)
        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=0.007,
            betas=(0.9, 0.98),
            weight_decay=0.001,
            fused=device == "cuda",
        )

        freq = torch.bincount(words.flatten(), minlength=size).float()
        freq[:2] = 0
        total = freq.sum().clamp_min(1)
        relative = freq / total
        threshold = 0.00015 if radius <= 5 else 0.00008
        ratio = threshold / relative.clamp_min(1e-12)
        keep_prob = (ratio.sqrt() + ratio).clamp_max(1)
        keep_prob[:2] = 0

        noise = freq.pow(0.75)
        cdf = noise.cumsum(0)
        cdf = cdf / cdf[-1].clamp_min(1)
        cdf[-1] = 1

        offsets = torch.cat([
            torch.arange(-radius, 0, device=device),
            torch.arange(1, radius + 1, device=device),
        ])
        max_context = min(12, radius * 2)
        batch_size = 4096
        doc_ids = torch.arange(
            len(words), device=device
        ).unsqueeze(1).expand_as(words)

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            selected = torch.rand(
                words.shape, device=device
            ) < keep_prob[words]
            sequence = words[selected]
            documents = doc_ids[selected]
            n = sequence.numel()
            if n < 2:
                break

            order = torch.randperm(n, device=device)
            batches = order.split(batch_size)
            for step, idx in enumerate(batches):
                if step % 100 == 0 and time.monotonic() >= deadline:
                    break

                progress = (epoch + step / len(batches)) / epochs
                lr = 0.0008 + 0.0062 * (
                    0.5 + 0.5 * math.cos(math.pi * progress)
                )
                optimizer.param_groups[0]["lr"] = lr

                if radius * 2 > max_context:
                    chosen = torch.randint(
                        0, 2 * radius, (len(idx), max_context),
                        device=device,
                    )
                    delta = offsets[chosen]
                else:
                    delta = offsets.unsqueeze(0)

                locations = idx.unsqueeze(1) + delta
                inside = (locations >= 0) & (locations < n)
                locations = locations.clamp(0, n - 1)
                valid = inside & (
                    documents[locations] == documents[idx].unsqueeze(1)
                )

                centers = sequence[idx]
                neighbors = sequence[locations]
                neighbors = neighbors.masked_fill(~valid, 0)
                negatives = torch.searchsorted(
                    cdf, torch.rand(512, device=device), right=True
                ).clamp_max(size - 1)

                optimizer.zero_grad(set_to_none=True)
                loss = net(centers, neighbors, valid, negatives)
                loss.backward()
                optimizer.step()

            if device == "cuda":
                torch.cuda.synchronize()

        with torch.no_grad():
            vectors = net.center.weight + net.context.weight
            vectors = vectors - vectors[2:].mean(dim=0, keepdim=True)
            vectors = F.normalize(vectors, dim=1) * (0.22 * math.sqrt(_DIM))
            vectors[0].zero_()
            vectors[1].normal_(0, 0.10)
            result = vectors.detach().clone()

        del net, optimizer
        return result

    def _train_model(
        self, initial, variant, data, labels, epochs, deadline
    ):
        words, types, bigrams, sub_table = data
        net = _NewsNet(
            initial,
            len(self.gram_vocab) + 1,
            len(self.bigram_keys) + 1,
            variant,
        ).to(self.device)

        embedding_parameters = [net.subword.weight]
        if net.use_bigrams:
            embedding_parameters.append(net.bigram.weight)

        excluded = {id(p) for p in embedding_parameters}
        excluded.add(id(net.word.weight))
        body_parameters = [
            p for p in net.parameters() if id(p) not in excluded
        ]

        base_lrs = [
            (0.0028, 0.0018, 0.0022, 0.0025)[variant],
            (0.008, 0.006, 0.007, 0.008)[variant],
            (0.0016, 0.0014, 0.0015, 0.0015)[variant],
        ]
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [net.word.weight],
                    "lr": base_lrs[0],
                    "weight_decay": 0.003,
                },
                {
                    "params": embedding_parameters,
                    "lr": base_lrs[1],
                    "weight_decay": 0.002,
                },
                {
                    "params": body_parameters,
                    "lr": base_lrs[2],
                    "weight_decay": 0.025,
                },
            ],
            betas=(0.9, 0.99),
            eps=1e-8,
            fused=self.device == "cuda",
        )

        batch_size = 256
        steps_per_epoch = (len(labels) + batch_size - 1) // batch_size
        total_steps = epochs * steps_per_epoch
        warmup = max(1, int(0.07 * total_steps))
        smoothing = (0.025, 0.035, 0.025, 0.04)[variant]
        step = 0
        completed = 0
        average = None
        snapshots = 0

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            net.train()
            order = torch.randperm(len(labels), device=self.device)
            finished = True

            for idx in order.split(batch_size):
                if step % 50 == 0 and time.monotonic() >= deadline:
                    finished = False
                    break

                if step < warmup:
                    scale = 0.12 + 0.88 * (step + 1) / warmup
                else:
                    progress = (step - warmup) / max(
                        1, total_steps - warmup
                    )
                    scale = 0.06 + 0.94 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                for group, base in zip(optimizer.param_groups, base_lrs):
                    group["lr"] = base * scale

                w = words[idx]
                s = sub_table[types[idx]]
                b = bigrams[idx]
                target = labels[idx]

                optimizer.zero_grad(set_to_none=True)
                logits = net(w, s, b)
                loss = F.cross_entropy(
                    logits, target, label_smoothing=smoothing
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 3.0, foreach=True
                )
                optimizer.step()
                step += 1

            if self.device == "cuda":
                torch.cuda.synchronize()

            if not finished:
                break

            completed += 1
            if completed >= max(3, epochs - 4):
                with torch.no_grad():
                    if average is None:
                        average = [
                            p.detach().clone() for p in net.parameters()
                        ]
                    else:
                        torch._foreach_lerp_(
                            average,
                            [p.detach() for p in net.parameters()],
                            1.0 / (snapshots + 1),
                        )
                    snapshots += 1

        if average is not None:
            with torch.no_grad():
                for p, avg in zip(net.parameters(), average):
                    p.copy_(avg)

        del optimizer, average
        net.eval()
        net.requires_grad_(False)
        return net, completed

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 3990.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.models = []
        self.model_weights = []
        data = self._prepare(X_train)
        labels = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            device=self.device,
            dtype=torch.long,
        )

        plans = [
            (4, 12, [(2, 9), (0, 8), (1, 9), (3, 8)]),
            (13, 12, [(1, 9), (2, 9), (0, 8), (3, 8)]),
        ]

        for phase, (radius, pre_epochs, variants) in enumerate(plans):
            now = time.monotonic()
            if phase and deadline - now < 300:
                break

            pre_deadline = min(
                deadline - 180,
                now + (700 if phase == 0 else 650),
            )
            initial = self._pretrain(
                data[0], radius, pre_epochs, pre_deadline
            )

            for variant, epochs in variants:
                if self.models and deadline - time.monotonic() < 80:
                    break

                net, completed = self._train_model(
                    initial, variant, data, labels, epochs, deadline
                )
                if completed >= 3 or not self.models:
                    self.models.append(net)
                    self.model_weights.append(
                        (0.95, 1.05, 1.10, 0.95)[variant]
                        * min(1.0, max(0.3, completed / 5.0))
                    )
                else:
                    del net

                if time.monotonic() >= deadline:
                    break

            del initial
            if time.monotonic() >= deadline:
                break

        del data, labels
        if self.device == "cuda":
            torch.cuda.empty_cache()

        self.model_weights = np.asarray(
            self.model_weights, dtype=np.float64
        )
        self.model_weights /= self.model_weights.sum()
        self.model_weights = self.model_weights.tolist()
        return self

    def _encode_prediction(self, X, batch_size):
        words = np.zeros((batch_size, _LENGTH), dtype=np.int32)
        types = np.zeros((batch_size, _LENGTH), dtype=np.int32)
        unknown = []

        for i, text in enumerate(X):
            tokens = _tokenize(text)
            for j, word in enumerate(tokens):
                t = self.type_vocab.get(word, 0)
                if t:
                    types[i, j] = t
                    words[i, j] = self.word_table[t]
                else:
                    words[i, j] = 1
                    unknown.append((i, j, word))

        subwords = self.sub_table[types]
        for i, j, word in unknown:
            subwords[i, j] = _subword_row(word, self.gram_vocab)

        bigrams = self._lookup_pairs(self._pair_keys(words))

        if len(X) < batch_size:
            words[len(X):, 0] = 1

        return (
            torch.as_tensor(words, device=self.device, dtype=torch.long),
            torch.as_tensor(
                subwords, device=self.device, dtype=torch.int32
            ),
            torch.as_tensor(
                bigrams, device=self.device, dtype=torch.long
            ),
        )

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        batch_size = 32

        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            inputs = self._encode_prediction(
                X[start:stop], batch_size
            )
            scores = None
            for net, weight in zip(self.models, self.model_weights):
                logits = net(*inputs)
                probabilities = F.softmax(logits / 1.15, dim=1)
                if scores is None:
                    scores = probabilities * weight
                else:
                    scores.add_(probabilities, alpha=weight)

            result[start:stop] = (
                scores[:stop - start].argmax(dim=1).cpu().numpy()
            )

        return result
