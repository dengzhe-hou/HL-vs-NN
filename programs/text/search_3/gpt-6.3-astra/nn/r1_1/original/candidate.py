import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_TRANSLATION = str.maketrans({
    chr(i): " " for i in range(128)
    if not chr(i).isalnum() and chr(i) not in "$%&"
})
_TRANSLATION.update(str.maketrans({
    "’": " ", "‘": " ", "“": " ", "”": " ",
    "–": " ", "—": " ", "…": " ", "•": " ",
    "\u00a0": " ", "\u200b": " ", "／": " ",
    "$": " $ ", "%": " % ", "&": " & ",
}))


def _tokenize(text):
    text = str(text)
    text = (
        text.replace("&amp;", " & ")
        .replace("&quot;", " ")
        .replace("&apos;", " ")
        .replace("&#39;", " ")
        .replace("#39;", " ")
        .replace("&lt;", " ")
        .replace("&gt;", " ")
        .replace("quot;", " ")
        .replace("\\n", " ")
    )
    raw = text.translate(_TRANSLATION).split()[:112]
    if not raw:
        return ("<empty>",), (1,)
    words = tuple(w.lower() for w in raw)
    shapes = tuple(
        4 if w.isdigit() else
        5 if not w.isalpha() else
        3 if w.isupper() and len(w) > 1 else
        2 if w[0].isupper() else
        1
        for w in raw
    )
    return words, shapes


def _phrases(words, shapes):
    for i in range(len(words) - 1):
        yield words[i] + " " + words[i + 1]
    for w, s in zip(words, shapes):
        if s == 3:
            yield "^" + w
        elif s == 2:
            yield "~" + w


def _characters(words):
    text = " " + " ".join(words) + " "
    size = len(text)
    for n in (3, 4, 5):
        for i in range(size - n + 1):
            yield text[i:i + n]


def _make_vocab(counts, minimum, maximum, n_docs):
    vocab = {}
    idf = [0.0]
    for token, count in counts.most_common(maximum):
        if count < minimum:
            break
        vocab[token] = len(idf)
        idf.append(math.log((n_docs + 1.0) / (count + 1.0)) + 1.0)
    return vocab, np.asarray(idf, dtype=np.float32)


class _TextFeatures:
    length = 80
    sub_length = 18
    widths = (80, 128, 896)

    def fit(self, documents):
        n = len(documents)
        word_df = Counter()
        phrase_df = Counter()
        for words, shapes in documents:
            word_df.update(dict.fromkeys(words).keys())
            phrase_df.update(dict.fromkeys(_phrases(words, shapes)).keys())

        self.word_vocab, self.word_idf = _make_vocab(
            word_df, 1, 180000, n
        )
        self.sequence_vocab = {
            word: i + 2
            for i, (word, count) in enumerate(
                (item for item in word_df.most_common(110000)
                 if item[1] >= 2)
            )
        }
        self.phrase_vocab, self.phrase_idf = _make_vocab(
            phrase_df, 2, 280000, n
        )
        del word_df, phrase_df

        char_df = Counter()
        for words, _ in documents:
            char_df.update(dict.fromkeys(_characters(words)).keys())
        self.char_vocab, self.char_idf = _make_vocab(
            char_df, 3, 360000, n
        )
        del char_df

        self.sub_table = np.zeros(
            (len(self.sequence_vocab) + 2, self.sub_length),
            dtype=np.int32,
        )
        for word, index in self.sequence_vocab.items():
            ids = self._subword_ids(word)
            self.sub_table[index, :len(ids)] = ids

        return self

    def _subword_ids(self, word):
        text = " " + word + " "
        lookup = self.char_vocab.get
        ids = []
        for n in (3, 4, 5):
            for i in range(len(text) - n + 1):
                index = lookup(text[i:i + n])
                if index is not None:
                    ids.append(index)
        if len(ids) > self.sub_length:
            last = len(ids) - 1
            ids = [
                ids[i * last // (self.sub_length - 1)]
                for i in range(self.sub_length)
            ]
        return ids

    def sequence(self, documents, include_subwords=False):
        size = len(documents)
        tokens = np.zeros((size, self.length), dtype=np.int32)
        shapes = np.zeros((size, self.length), dtype=np.int32)
        lookup = self.sequence_vocab.get
        unknown = []

        for i, (words, codes) in enumerate(documents):
            words = words[:self.length]
            count = len(words)
            row = [lookup(w, 1) for w in words]
            tokens[i, :count] = row
            shapes[i, :count] = codes[:count]
            if include_subwords:
                for j, index in enumerate(row):
                    if index == 1:
                        unknown.append((i, j, words[j]))

        if not include_subwords:
            return tokens, shapes

        subwords = self.sub_table[tokens]
        for i, j, word in unknown:
            ids = self._subword_ids(word)
            subwords[i, j, :len(ids)] = ids
        return tokens, shapes, subwords

    def _bag(self, documents, group):
        width = self.widths[group]
        ids = np.zeros((len(documents), width), dtype=np.int32)
        values = np.zeros((len(documents), width), dtype=np.float32)
        vocab = (
            self.word_vocab, self.phrase_vocab, self.char_vocab
        )[group]
        idf = (
            self.word_idf, self.phrase_idf, self.char_idf
        )[group]
        lookup = vocab.get

        for i, (words, shapes) in enumerate(documents):
            if group == 0:
                terms = words
            elif group == 1:
                terms = _phrases(words, shapes)
            else:
                terms = _characters(words)

            counts = Counter(terms)
            pairs = []
            for term, count in counts.items():
                index = lookup(term)
                if index is not None:
                    pairs.append((index, count))

            if len(pairs) > width:
                pairs.sort(
                    key=lambda p: float(idf[p[0]]) * math.sqrt(p[1]),
                    reverse=True,
                )
                pairs = pairs[:width]

            if pairs:
                indices, frequencies = zip(*pairs)
                count = len(pairs)
                ids[i, :count] = indices
                values[i, :count] = frequencies

        np.sqrt(values, out=values)
        return ids, values

    def bags(self, documents):
        return tuple(self._bag(documents, i) for i in range(3))


class _BagProjection(nn.Module):
    def __init__(self, size, dimension, dropout):
        super().__init__()
        self.embedding = nn.Embedding(size, dimension, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.025)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.dropout = dropout
        self.norm = nn.LayerNorm(dimension)

    def forward(self, indices, weights):
        if self.training:
            weights = F.dropout(weights, self.dropout, True)
        vectors = self.embedding(indices)
        pooled = torch.bmm(
            weights.unsqueeze(1).to(vectors.dtype), vectors
        ).squeeze(1)
        return self.norm(pooled)


class _NgramNetwork(nn.Module):
    def __init__(self, sizes, variant):
        super().__init__()
        dimensions = (
            (128, 96, 96),
            (96, 96, 128),
            (128, 128, 96),
        )[variant]
        dropouts = (
            (0.32, 0.42, 0.40),
            (0.38, 0.48, 0.48),
            (0.25, 0.35, 0.35),
        )[variant]
        self.branches = nn.ModuleList([
            _BagProjection(size, dim, drop)
            for size, dim, drop in zip(sizes, dimensions, dropouts)
        ])
        total = sum(dimensions)
        self.input_dropout = nn.Dropout(0.30)
        self.hidden = nn.Sequential(
            nn.Linear(total, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(192, 4),
        )
        self.linear = nn.Linear(total, 4)
        self.variant = variant

    def forward(self, bags):
        features = [
            branch(indices, weights)
            for branch, (indices, weights) in zip(self.branches, bags)
        ]
        joined = self.input_dropout(torch.cat(features, dim=1))
        return self.hidden(joined) + self.linear(joined)


class _ResidualConv(nn.Module):
    def __init__(self, dimension, kernel, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.conv = nn.Conv1d(
            dimension,
            2 * dimension,
            kernel_size=kernel,
            padding=(kernel // 2) * dilation,
            dilation=dilation,
        )
        self.output = nn.Linear(dimension, dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid):
        h = self.norm(x) * valid
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        a, b = h.chunk(2, dim=-1)
        h = a * torch.sigmoid(b)
        return (x + self.dropout(self.output(h))) * valid


class _AttentionBlock(nn.Module):
    def __init__(self, dimension, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = dimension // heads
        self.norm1 = nn.LayerNorm(dimension)
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.proj = nn.Linear(dimension, dimension)
        self.norm2 = nn.LayerNorm(dimension)
        self.ff = nn.Sequential(
            nn.Linear(dimension, dimension * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension * 2, dimension),
        )
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = dropout

    def forward(self, x, valid):
        batch, length, dimension = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(
            batch, length, 3, self.heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mask = valid.squeeze(-1).bool()[:, None, None, :]
        h = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        h = h.transpose(1, 2).reshape(batch, length, dimension)
        x = (x + self.dropout(self.proj(h))) * valid
        return (x + self.dropout(self.ff(self.norm2(x)))) * valid


class _SequenceNetwork(nn.Module):
    def __init__(self, word_size, char_size, variant, length):
        super().__init__()
        self.variant = variant
        self.use_subwords = variant != 0
        dimension = 192
        word_dim = 160 if self.use_subwords else 192
        self.word = nn.Embedding(word_size, word_dim, padding_idx=0)
        self.shape = nn.Embedding(6, 16, padding_idx=0)
        nn.init.normal_(self.word.weight, std=0.06)
        nn.init.normal_(self.shape.weight, std=0.04)
        input_dim = word_dim + 16

        if self.use_subwords:
            self.char = nn.Embedding(char_size, 64, padding_idx=0)
            nn.init.normal_(self.char.weight, std=0.055)
            input_dim += 64

        with torch.no_grad():
            self.word.weight[0].zero_()
            self.shape.weight[0].zero_()
            if self.use_subwords:
                self.char.weight[0].zero_()

        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, dimension)
        self.position = nn.Parameter(
            torch.randn(1, length, dimension) * 0.018
        )
        self.channel_dropout = nn.Dropout1d(
            0.20 if variant != 2 else 0.25
        )
        self.token_dropout = (0.12, 0.10, 0.13, 0.09)[variant]

        if variant == 0:
            blocks = [
                _ResidualConv(dimension, 3, 1, 0.20),
                _ResidualConv(dimension, 3, 1, 0.20),
            ]
        elif variant == 1:
            blocks = [
                _ResidualConv(dimension, 3, 1, 0.18),
                _ResidualConv(dimension, 3, 2, 0.18),
                _ResidualConv(dimension, 3, 1, 0.18),
            ]
        elif variant == 2:
            blocks = [
                _ResidualConv(dimension, 5, 1, 0.20),
                _ResidualConv(dimension, 3, 1, 0.20),
            ]
        else:
            blocks = [
                _ResidualConv(dimension, 3, 1, 0.16),
                _AttentionBlock(dimension, 4, 0.16),
                _AttentionBlock(dimension, 4, 0.16),
            ]

        self.blocks = nn.ModuleList(blocks)
        self.output_norm = nn.LayerNorm(dimension)
        self.attention = nn.Sequential(
            nn.Linear(dimension, 96),
            nn.Tanh(),
            nn.Linear(96, 4, bias=False),
        )
        self.pool_norm = nn.LayerNorm(dimension * 3)
        self.head = nn.Sequential(
            nn.Dropout(0.40),
            nn.Linear(dimension * 3, 192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 4),
        )
        self.direct = nn.Linear(dimension * 3, 4)

    def forward(self, tokens, shapes, subwords=None):
        mask = tokens.ne(0)
        word = self.word(tokens)
        shape = self.shape(shapes)

        if self.training:
            keep = torch.rand(
                tokens.shape, device=tokens.device
            ).ge(self.token_dropout)
            keep[:, 0] = True
            word = word * keep.unsqueeze(-1)

        parts = [word, shape]
        if self.use_subwords:
            char = self.char(subwords)
            count = subwords.ne(0).sum(-1, keepdim=True)
            char = char.sum(dim=2) * count.clamp_min(1).float().rsqrt()
            if self.training:
                char = F.dropout(char, 0.15, True)
            parts.append(char)

        x = self.input_proj(self.input_norm(torch.cat(parts, dim=-1)))
        x = x + self.position
        x = self.channel_dropout(x.transpose(1, 2)).transpose(1, 2)
        valid = mask.unsqueeze(-1).to(x.dtype)
        x = x * valid

        for block in self.blocks:
            x = block(x, valid)

        x = self.output_norm(x)
        mean = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        maximum = x.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)

        scores = self.attention(x)
        scores = scores.masked_fill(~mask.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores.float(), dim=1).to(x.dtype)
        grouped = x.reshape(x.size(0), x.size(1), 4, -1)
        attended = (grouped * weights.unsqueeze(-1)).sum(dim=1)
        attended = attended.reshape(x.size(0), -1)

        pooled = self.pool_norm(torch.cat([mean, maximum, attended], dim=1))
        return self.head(pooled) + self.direct(F.dropout(
            pooled, 0.35, self.training
        ))


class _WeightAverage:
    def __init__(self):
        self.values = None
        self.count = 0

    @torch.no_grad()
    def update(self, model):
        self.count += 1
        if self.values is None:
            self.values = [p.detach().clone() for p in model.parameters()]
        else:
            factor = 1.0 / self.count
            for average, parameter in zip(self.values, model.parameters()):
                average.lerp_(parameter.detach(), factor)

    @torch.no_grad()
    def apply(self, model):
        if self.values is not None:
            for parameter, average in zip(model.parameters(), self.values):
                parameter.copy_(average)
            self.values = None


class Classifier:
    def __init__(self):
        self.device = None
        self.bag_models = []
        self.sequence_models = []
        self.batch_size = 64

    def _tensor(self, array):
        return torch.from_numpy(array).to(self.device)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _prepare_bags(self, raw_bags, variant):
        powers = (
            (0.85, 0.80, 0.85),
            (1.15, 1.00, 1.10),
            (0.60, 0.65, 0.70),
        )[variant]
        result = []
        for (indices, frequencies), idf, power in zip(
            raw_bags, self.idfs, powers
        ):
            table = idf.pow(power)
            values = frequencies * table[indices.long()]
            values = F.normalize(values, p=2, dim=1, eps=1e-8)
            result.append((indices, values))
        return tuple(result)

    def _optimizer(self, model, bag):
        embeddings = []
        regular = []
        unregularized = []
        for name, parameter in model.named_parameters():
            if (
                "embedding.weight" in name
                or name in ("word.weight", "char.weight", "shape.weight")
            ):
                embeddings.append(parameter)
            elif parameter.ndim < 2 or name == "position":
                unregularized.append(parameter)
            else:
                regular.append(parameter)

        embed_lr = 0.0040 if bag else 0.0032
        main_lr = 0.0025 if bag else 0.0015
        groups = [
            {
                "params": embeddings,
                "lr": embed_lr,
                "weight_decay": 0.015,
                "base_lr": embed_lr,
            },
            {
                "params": regular,
                "lr": main_lr,
                "weight_decay": 0.035,
                "base_lr": main_lr,
            },
            {
                "params": unregularized,
                "lr": main_lr,
                "weight_decay": 0.0,
                "base_lr": main_lr,
            },
        ]
        return torch.optim.AdamW(
            groups,
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device.type == "cuda",
        )

    def _train(self, model, data, labels, bag, epochs, batch, seed):
        torch.manual_seed(seed)
        model.train()
        optimizer = self._optimizer(model, bag)
        n = labels.numel()
        steps_per_epoch = (n + batch - 1) // batch
        total_steps = steps_per_epoch * epochs
        warmup = max(1, int(steps_per_epoch * 0.65))
        step = 0
        average = _WeightAverage()
        smoothing = 0.025 if bag else 0.035
        completed = 0
        previous_duration = None
        stop = False

        for epoch in range(epochs):
            if (
                completed > 0
                and previous_duration is not None
                and self._remaining() < previous_duration * 1.15 + 5
            ):
                break

            start = time.monotonic()
            permutation = torch.randperm(n, device=self.device)

            for index in permutation.split(batch):
                if step < warmup:
                    factor = 0.10 + 0.90 * (step + 1) / warmup
                else:
                    progress = (step - warmup) / max(
                        1, total_steps - warmup
                    )
                    factor = 0.075 + 0.925 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )

                for group in optimizer.param_groups:
                    group["lr"] = group["base_lr"] * factor

                optimizer.zero_grad(set_to_none=True)

                if bag:
                    inputs = tuple(
                        (ids.index_select(0, index),
                         weights.index_select(0, index))
                        for ids, weights in data
                    )
                else:
                    tokens = data[0].index_select(0, index)
                    shapes = data[1].index_select(0, index)
                    if model.use_subwords:
                        subwords = data[2].index_select(0, index)
                    else:
                        subwords = None

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    if bag:
                        logits = model(inputs)
                    else:
                        logits = model(tokens, shapes, subwords)
                    loss = F.cross_entropy(
                        logits.float(),
                        labels.index_select(0, index),
                        label_smoothing=smoothing,
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, foreach=True
                )
                optimizer.step()
                step += 1

                if step % 100 == 0:
                    self._sync()
                    if self._remaining() < 8:
                        stop = True
                        break

            if stop:
                break

            completed += 1
            if epoch >= max(2, epochs // 2 - 1):
                average.update(model)

            self._sync()
            previous_duration = time.monotonic() - start

        average.apply(model)
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        return completed

    def _build_training_bags(self, documents):
        result = []
        for group in range(3):
            ids, values = self.features._bag(documents, group)
            result.append((self._tensor(ids), self._tensor(values)))
            del ids, values
        return tuple(result)

    def _build_training_sequence(self, documents):
        tokens, shapes = self.features.sequence(documents)
        token_tensor = self._tensor(tokens)
        shape_tensor = self._tensor(shapes)
        table = self._tensor(self.features.sub_table)

        subwords = torch.empty(
            (
                len(documents),
                self.features.length,
                self.features.sub_length,
            ),
            dtype=torch.int32,
            device=self.device,
        )

        for start in range(0, len(documents), 1024):
            end = min(len(documents), start + 1024)
            subwords[start:end] = table[token_tensor[start:end].long()]

        unknown_rows, unknown_columns = np.nonzero(tokens == 1)
        if len(unknown_rows):
            unknown_subwords = np.zeros(
                (len(unknown_rows), self.features.sub_length),
                dtype=np.int32,
            )
            for k, (i, j) in enumerate(zip(unknown_rows, unknown_columns)):
                ids = self.features._subword_ids(documents[i][0][j])
                unknown_subwords[k, :len(ids)] = ids

            subwords[
                self._tensor(unknown_rows),
                self._tensor(unknown_columns),
            ] = self._tensor(unknown_subwords)

        return token_tensor, shape_tensor, subwords

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.deadline = start + 4110.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.bag_models = []
        self.sequence_models = []

        documents = [_tokenize(text) for text in X_train]
        labels = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            dtype=torch.long,
            device=self.device,
        )

        self.features = _TextFeatures().fit(documents)
        self.idfs = tuple(
            self._tensor(a)
            for a in (
                self.features.word_idf,
                self.features.phrase_idf,
                self.features.char_idf,
            )
        )

        sizes = (
            len(self.features.word_vocab) + 1,
            len(self.features.phrase_vocab) + 1,
            len(self.features.char_vocab) + 1,
        )
        raw_bags = self._build_training_bags(documents)
        sequence_data = None

        plan = (
            ("bag", 0, 9, 256),
            ("sequence", 1, 10, 256),
            ("bag", 1, 9, 256),
            ("sequence", 0, 10, 256),
            ("sequence", 3, 10, 256),
            ("bag", 2, 9, 256),
            ("sequence", 2, 10, 256),
        )

        durations = {}
        for position, (kind, variant, epochs, batch) in enumerate(plan):
            if self.bag_models or self.sequence_models:
                estimate = durations.get(kind, 75.0)
                if self._remaining() < max(25.0, estimate * 0.75):
                    continue

            model_seed = int(seed) + 1009 * (position + 1)
            torch.manual_seed(model_seed)
            training_start = time.monotonic()

            if kind == "bag":
                data = self._prepare_bags(raw_bags, variant)
                model = _NgramNetwork(sizes, variant).to(self.device)
                completed = self._train(
                    model, data, labels, True, epochs, batch, model_seed + 1
                )
                if completed >= 2 or not (
                    self.bag_models or self.sequence_models
                ):
                    self.bag_models.append((variant, model))
                del data

            else:
                if sequence_data is None:
                    sequence_data = self._build_training_sequence(documents)
                model = _SequenceNetwork(
                    len(self.features.sequence_vocab) + 2,
                    len(self.features.char_vocab) + 1,
                    variant,
                    self.features.length,
                ).to(self.device)
                completed = self._train(
                    model, sequence_data, labels, False,
                    epochs, batch, model_seed + 1,
                )
                if completed >= 3:
                    self.sequence_models.append((variant, model))

            self._sync()
            duration = time.monotonic() - training_start
            if completed:
                durations[kind] = duration * epochs / completed
            del model

            if self._remaining() < 15:
                break

        del raw_bags, sequence_data, documents, labels

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        for _, model in self.bag_models + self.sequence_models:
            model.eval()
            model.requires_grad_(False)

        return self

    @torch.inference_mode()
    def _predict_batch(self, documents):
        size = len(documents)
        padded = documents + [(("<empty>",), (1,))] * (
            self.batch_size - size
        )

        bag_score = None
        sequence_score = None

        if self.bag_models:
            raw_bags = []
            for group in range(3):
                ids, values = self.features._bag(documents, group)
                width = self.features.widths[group]
                padded_ids = np.zeros(
                    (self.batch_size, width), dtype=np.int32
                )
                padded_values = np.zeros(
                    (self.batch_size, width), dtype=np.float32
                )
                padded_ids[:size] = ids
                padded_values[:size] = values
                raw_bags.append((
                    self._tensor(padded_ids),
                    self._tensor(padded_values),
                ))

            bag_score = torch.zeros(
                (self.batch_size, 4),
                dtype=torch.float32,
                device=self.device,
            )
            for variant, model in self.bag_models:
                bags = self._prepare_bags(raw_bags, variant)
                logits = model(bags).float()
                logits = logits - logits.mean(dim=1, keepdim=True)
                bag_score.add_(logits)

            bag_score.div_(len(self.bag_models))

        if self.sequence_models:
            need_subwords = any(
                model.use_subwords for _, model in self.sequence_models
            )
            arrays = self.features.sequence(
                padded, include_subwords=need_subwords
            )
            tokens = self._tensor(arrays[0])
            shapes = self._tensor(arrays[1])
            subwords = self._tensor(arrays[2]) if need_subwords else None

            sequence_score = torch.zeros(
                (self.batch_size, 4),
                dtype=torch.float32,
                device=self.device,
            )
            total_weight = 0.0
            for variant, model in self.sequence_models:
                weight = (0.9, 1.1, 1.0, 1.0)[variant]
                logits = model(
                    tokens,
                    shapes,
                    subwords if model.use_subwords else None,
                ).float()
                logits = logits - logits.mean(dim=1, keepdim=True)
                sequence_score.add_(logits, alpha=weight)
                total_weight += weight

            sequence_score.div_(total_weight)

        if bag_score is None:
            score = sequence_score
        elif sequence_score is None:
            score = bag_score
        else:
            score = 0.53 * bag_score + 0.47 * sequence_score

        return score[:size].argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)

        outputs = []
        for start in range(0, count, self.batch_size):
            documents = [
                _tokenize(text)
                for text in X[start:start + self.batch_size]
            ]
            outputs.append(self._predict_batch(documents))

        return torch.cat(outputs).cpu().numpy().astype(
            np.int64, copy=False
        )
