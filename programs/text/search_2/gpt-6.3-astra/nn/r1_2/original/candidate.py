import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_TRANSLATION = str.maketrans({
    c: " " for c in
    "!\"'()*+,./:;<=>?@[\\]^_`{|}~-&"
    "\u2018\u2019\u201c\u201d\u2013\u2014\u2026\u00a0"
})
_TRANSLATION.update({
    ord("$"): " $ ",
    ord("%"): " % ",
    ord("#"): " # ",
    ord("\u00a3"): " $ ",
    ord("\u20ac"): " $ ",
})


def _tokenize(text):
    text = (text.replace("&#39;", "'")
            .replace("#39;", "'")
            .replace("&quot;", " ")
            .replace("&amp;", " and ")
            .replace("&lt;", " ")
            .replace("&gt;", " ")
            .replace("&nbsp;", " ")
            .replace("\\n", " "))
    return text.translate(_TRANSLATION).split()


def _shape(word):
    if word.isdigit():
        return 1
    if word.isupper():
        return 2
    if word[0].isupper():
        return 3
    if not word.isalpha():
        return 4
    return 5


def _grams(word):
    word = "^" + word[:28] + "$"
    n = len(word)
    return [word[i:i + k] for k in (3, 4, 5)
            for i in range(n - k + 1)]


class _Vocabulary:
    length = 80
    ngram_length = 18

    def fit(self, X):
        docs = []
        counts = Counter()
        for text in X:
            tokens = _tokenize(text)[:self.length]
            doc = [(w.lower(), _shape(w)) for w in tokens]
            if not doc:
                doc = [("<empty>", 5)]
            docs.append(doc)
            counts.update(w for w, _ in doc)

        ordered = counts.most_common()
        self.words = {w: i + 2 for i, (w, _) in enumerate(ordered)}
        self.nwords = len(self.words) + 2
        self.nlearned = 2 + sum(c >= 2 for _, c in ordered)
        self.npretrain = 2 + sum(c >= 3 for _, c in ordered)

        self.freq = np.zeros(self.nwords, dtype=np.float32)
        self.freq[1] = 1
        for i, (_, c) in enumerate(ordered, 2):
            self.freq[i] = c

        gram_counts = Counter()
        for word, count in ordered:
            if count < 2:
                break
            gram_counts.update(set(_grams(word)))
        self.grams = {
            g: i + 1 for i, (g, c) in enumerate(
                (pair for pair in gram_counts.most_common(120000)
                 if pair[1] >= 2))
        }
        self.ngrams = len(self.grams) + 1
        del gram_counts

        self.char_table = np.zeros(
            (self.nwords, self.ngram_length), dtype=np.int32)
        for word, idx in self.words.items():
            self.char_table[idx] = self.char_ids(word)

        n = len(docs)
        words = np.zeros((n, self.length), dtype=np.int32)
        shapes = np.zeros_like(words)
        pairs = Counter()
        df = np.zeros(self.nwords, dtype=np.int32)
        for i, doc in enumerate(docs):
            ids = [self.words[w] for w, _ in doc]
            words[i, :len(ids)] = ids
            shapes[i, :len(ids)] = [s for _, s in doc]
            df[list(set(ids))] += 1
            pairs.update(a * self.nwords + b
                         for a, b in zip(ids, ids[1:])
                         if a < self.nlearned and b < self.nlearned)

        self.pairs = {
            p: i + 1 for i, (p, c) in enumerate(
                (pair for pair in pairs.most_common(180000)
                 if pair[1] >= 2))
        }
        self.npairs = len(self.pairs) + 1
        del pairs, docs

        self.idf = np.clip(
            np.log((n + 1.0) / (df.astype(np.float32) + 1.0)),
            0.25, 9.0).astype(np.float32)
        self.idf[0] = 0
        self.idf[1] = 7.0

        bigrams = self.make_pairs(words)
        return words, shapes, bigrams

    def char_ids(self, word):
        out = np.zeros(self.ngram_length, dtype=np.int32)
        ids = [self.grams.get(g, 0) for g in _grams(word)]
        ids = list(dict.fromkeys(i for i in ids if i))
        if len(ids) > self.ngram_length:
            ids.sort()
            ids = ids[:self.ngram_length]
        out[:len(ids)] = ids
        return out

    def make_pairs(self, words):
        out = np.zeros_like(words)
        base = self.nwords
        lookup = self.pairs.get
        for i, row in enumerate(words):
            ids = row[:np.count_nonzero(row)].tolist()
            if len(ids) > 1:
                out[i, :len(ids) - 1] = [
                    lookup(a * base + b, 0)
                    for a, b in zip(ids, ids[1:])
                ]
        return out

    def transform(self, X):
        n = len(X)
        words = np.zeros((n, self.length), dtype=np.int32)
        shapes = np.zeros_like(words)
        chars = np.zeros(
            (n, self.length, self.ngram_length), dtype=np.int32)
        for i, text in enumerate(X):
            tokens = _tokenize(text)[:self.length]
            if not tokens:
                tokens = ["<empty>"]
            for j, token in enumerate(tokens):
                word = token.lower()
                idx = self.words.get(word, 1)
                words[i, j] = idx
                shapes[i, j] = _shape(token)
                if idx == 1:
                    chars[i, j] = self.char_ids(word)
                else:
                    chars[i, j] = self.char_table[idx]
        return words, shapes, self.make_pairs(words), chars


def _pretrain(words, vocab, device, deadline):
    size = vocab.npretrain
    dim = 96
    freq = torch.as_tensor(
        vocab.freq[:size], device=device, dtype=torch.float32)
    keep_prob = (0.0015 * freq.sum() / freq.clamp_min(1)).sqrt().clamp_max(1)
    keep_prob[:2] = 0

    inp = nn.Embedding(size, dim, padding_idx=0).to(device)
    out = nn.Embedding(size, dim, padding_idx=0).to(device)
    nn.init.normal_(inp.weight, std=0.08)
    nn.init.normal_(out.weight, std=0.08)
    with torch.no_grad():
        inp.weight[:2].zero_()
        out.weight[:2].zero_()

    optimizer = torch.optim.AdamW(
        [inp.weight, out.weight], lr=0.0035,
        betas=(0.9, 0.98), weight_decay=0.015,
        fused=(device.type == "cuda"))

    x = words.long()
    x = torch.where(x < size, x, 0)
    batch = 2048 if device.type == "cuda" else 512
    labels = torch.arange(batch, device=device)
    epochs = 12 if device.type == "cuda" else 2
    for epoch in range(epochs):
        if time.monotonic() > deadline:
            break
        for group in optimizer.param_groups:
            group["lr"] = 0.0035 * (
                0.15 + 0.85 * 0.5 *
                (1 + math.cos(math.pi * epoch / epochs)))
        mask = torch.rand(x.shape, device=device) < keep_prob[x]
        lengths = mask.sum(1)
        mask = mask & (lengths[:, None] >= 3)
        lengths = mask.sum(1)
        positions = mask.long().cumsum(1) - 1
        rows, cols = mask.nonzero(as_tuple=True)
        compact = torch.zeros_like(x)
        compact[rows, positions[rows, cols]] = x[rows, cols]
        order = torch.randperm(rows.numel(), device=device)
        for step, indices in enumerate(order.split(batch)):
            if indices.numel() != batch:
                continue
            if step % 200 == 0 and time.monotonic() > deadline:
                break
            r = rows[indices]
            p = positions[r, cols[indices]]
            length = lengths[r]
            target = compact[r, p]
            offset = (torch.rand((batch, 10), device=device)
                      * (length[:, None] - 1)).long() + 1
            context_pos = (p[:, None] + offset) % length[:, None]
            context = compact[r[:, None], context_pos]
            h = F.normalize(inp(context).sum(1), dim=1)
            t = F.normalize(out(target), dim=1)
            logits = (h @ t.T) * 14.0
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        vectors = torch.cat([
            F.normalize(inp.weight, dim=1),
            F.normalize(out.weight, dim=1)
        ], dim=1)
        vectors[:2].zero_()
        return vectors.detach().clone()


def _embedding(n, d, std=0.08):
    layer = nn.Embedding(n, d, padding_idx=0)
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    with torch.no_grad():
        layer.weight[0].zero_()
    return layer


class _TokenEncoder(nn.Module):
    def __init__(self, vocab, pretrained, word_dim, char_dim, pair_dim,
                 dropout):
        super().__init__()
        self.word = _embedding(vocab.nlearned, word_dim)
        self.char = _embedding(vocab.ngrams, char_dim)
        self.shape = _embedding(6, 8)
        self.pair = _embedding(vocab.npairs, pair_dim) if pair_dim else None
        self.pre = None
        self.drop = dropout
        self.dim = word_dim + char_dim + 8 + pair_dim
        if pretrained is not None:
            self.pre = nn.Embedding.from_pretrained(
                pretrained.clone(), freeze=False, padding_idx=0)
            self.dim += pretrained.shape[1]
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, words, shapes, pairs, chars):
        valid = words.ne(0)
        w = torch.where(words < self.word.num_embeddings, words, 1)
        if self.training:
            dropped = (torch.rand(w.shape, device=w.device) < self.drop)
            w = torch.where(dropped & valid, 1, w)
        pieces = [self.word(w)]
        c = self.char(chars)
        count = chars.ne(0).sum(-1, keepdim=True).clamp_min(1)
        c = c.sum(-2) * torch.rsqrt(count.float())
        pieces.append(c)
        pieces.append(self.shape(shapes))
        if self.pair is not None:
            p = self.pair(pairs)
            if self.training:
                p = p * (torch.rand(
                    (*p.shape[:2], 1), device=p.device) > 0.15)
            pieces.append(p)
        if self.pre is not None:
            ids = torch.where(words < self.pre.num_embeddings, words, 1)
            pre = self.pre(ids)
            if self.training:
                pre = pre * (torch.rand(
                    (*ids.shape, 1), device=ids.device) > 0.08)
            pieces.append(pre)
        x = self.norm(torch.cat(pieces, dim=-1))
        return x * valid.unsqueeze(-1)


class _ConvBlock(nn.Module):
    def __init__(self, dim, kernel, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim, dim * 2, kernel,
            padding=(kernel // 2) * dilation, dilation=dilation)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.norm(x) * mask
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.proj(F.glu(h, dim=-1))
        return (x + self.dropout(h)) * mask


class _SequenceClassifier(nn.Module):
    def __init__(self, vocab, pretrained, kind, variant):
        super().__init__()
        self.kind = kind
        dim = 192
        self.encoder = _TokenEncoder(
            vocab, pretrained, 128, 64, 32 if variant else 0,
            0.07 if variant else 0.10)
        self.project = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(self.encoder.dim, dim),
            nn.GELU())
        self.position = nn.Parameter(
            torch.randn(1, vocab.length, dim) * 0.025)
        self.input_drop = nn.Dropout(0.15)
        if kind == "cnn":
            self.blocks = nn.ModuleList([
                _ConvBlock(dim, 3, 1, 0.19),
                _ConvBlock(dim, 5 if variant else 3, 1, 0.19),
                _ConvBlock(dim, 3, 2, 0.19)
            ])
        else:
            self.rnn = nn.GRU(
                dim, dim // 2, batch_first=True, bidirectional=True)
            self.rnn_out = nn.Linear(dim, dim)
            self.block = _ConvBlock(dim, 3, 1, 0.15)
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.Sequential(
            nn.Linear(dim, 64), nn.Tanh(), nn.Linear(64, 2))
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 5),
            nn.Dropout(0.36),
            nn.Linear(dim * 5, 192),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(192, 4))
        self.aux = nn.Linear(dim, 4)

    def forward(self, words, shapes, pairs, chars, idf):
        valid = words.ne(0)
        mask = valid.unsqueeze(-1)
        length = mask.sum(1).clamp_min(1)
        x = self.encoder(words, shapes, pairs, chars)
        x = self.project(x) * mask
        original = x.sum(1) / length
        x = self.input_drop(x + self.position) * mask
        if self.kind == "cnn":
            for block in self.blocks:
                x = block(x, mask)
        else:
            h, _ = self.rnn(x)
            x = (x + self.rnn_out(h)) * mask
            x = self.block(x, mask)
        h = self.norm(x)
        mean = (h * mask).sum(1) / length
        maximum = h.masked_fill(~mask, -10000.0).amax(1)
        scores = self.attention(h).masked_fill(~mask, -10000.0)
        weights = scores.softmax(1)
        attended = torch.bmm(weights.transpose(1, 2), h).flatten(1)
        features = torch.cat([mean, maximum, attended, original], dim=1)
        return self.head(features) + 0.35 * self.aux(mean)


class _BagClassifier(nn.Module):
    def __init__(self, vocab, pretrained, variant):
        super().__init__()
        self.variant = variant
        self.word = _embedding(vocab.nlearned, 128, 0.035)
        self.char = _embedding(vocab.ngrams, 64, 0.035)
        self.pair = _embedding(vocab.npairs, 80, 0.035)
        self.pre = None
        dim = 128 + 64 + 80
        if pretrained is not None:
            self.pre = nn.Embedding.from_pretrained(
                pretrained.clone(), freeze=False, padding_idx=0)
            dim += pretrained.shape[1]
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, 4)
        self.mlp = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.Dropout(0.40),
            nn.Linear(256, 4))
        self.dropout = nn.Dropout(0.18)

    def forward(self, words, shapes, pairs, chars, idf):
        w = torch.where(words < self.word.num_embeddings, words, 1)
        valid = words.ne(0)
        weight = idf.clamp_min(0.1).pow(
            0.70 if self.variant else 0.40) * valid
        if self.training:
            weight = weight * (
                torch.rand(weight.shape, device=words.device) > 0.17)
        weight = weight.unsqueeze(-1)
        scale = weight.square().sum(1).clamp_min(1).rsqrt()
        word = (self.word(w) * weight).sum(1) * scale
        count = chars.ne(0).sum(-1, keepdim=True).clamp_min(1)
        char = self.char(chars).sum(-2) * count.float().rsqrt()
        char = (char * weight).sum(1) * scale

        pair_weight = pairs.ne(0).unsqueeze(-1).float()
        if self.training:
            pair_weight = pair_weight * (
                torch.rand(pair_weight.shape, device=words.device) > 0.22)
        pair = (self.pair(pairs) * pair_weight).sum(1)
        pair = pair * pair_weight.sum(1).clamp_min(1).rsqrt()
        pieces = [word, char, pair]
        if self.pre is not None:
            p = torch.where(words < self.pre.num_embeddings, words, 1)
            pre = (self.pre(p) * weight).sum(1) * scale
            pieces.append(pre * 0.4)
        h = self.norm(torch.cat(pieces, dim=1))
        return self.linear(self.dropout(h)) + self.mlp(h)


class Classifier:
    def __init__(self):
        self.models = []

    def _train_model(self, model, data, y, epochs, lr, batch,
                     smoothing, deadline):
        device = self.device
        model = model.to(device)
        pretrained_params = []
        regular_params = []
        for name, param in model.named_parameters():
            if name.endswith("pre.weight"):
                pretrained_params.append(param)
            else:
                regular_params.append(param)
        groups = [{"params": regular_params, "base": lr}]
        if pretrained_params:
            groups.append({"params": pretrained_params, "base": lr * 0.28})
        optimizer = torch.optim.AdamW(
            groups, lr=lr, betas=(0.9, 0.99),
            weight_decay=0.025, fused=(device.type == "cuda"))
        words, shapes, pairs = data
        steps = (len(y) + batch - 1) // batch
        total = epochs * steps
        warm = max(1, int(total * 0.08))
        step = 0
        averaged = None
        average_count = 0
        finished = 0
        stop = False
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(y), device=device)
            for indices in order.split(batch):
                if step % 64 == 0 and time.monotonic() >= deadline:
                    stop = True
                    break
                if step < warm:
                    factor = 0.12 + 0.88 * (step + 1) / warm
                else:
                    progress = (step - warm) / max(1, total - warm)
                    factor = 0.08 + 0.92 * 0.5 * (
                        1.0 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = group["base"] * factor
                w = words[indices]
                s = shapes[indices]
                p = pairs[indices]
                c = self._char_table[w.long()]
                idf = self._idf[w.long()]
                optimizer.zero_grad(set_to_none=True)
                logits = model(w, s, p, c, idf)
                loss = F.cross_entropy(
                    logits, y[indices], label_smoothing=smoothing)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 3.0, foreach=True)
                optimizer.step()
                step += 1
            if stop:
                break
            finished += 1
            if epoch >= epochs // 2:
                with torch.no_grad():
                    if averaged is None:
                        averaged = [p.detach().clone()
                                    for p in model.parameters()]
                    else:
                        torch._foreach_lerp_(
                            averaged, list(model.parameters()),
                            1.0 / (average_count + 1))
                    average_count += 1
            if device.type == "cuda":
                torch.cuda.synchronize()
        if averaged is not None:
            with torch.no_grad():
                for p, avg in zip(model.parameters(), averaged):
                    p.copy_(avg)
        model.eval()
        return model, finished

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4040.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.models = []
        self.vocab = _Vocabulary()
        arrays = self.vocab.fit(X_train)
        data = tuple(torch.as_tensor(
            a, dtype=torch.int32, device=self.device) for a in arrays)
        del arrays
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            dtype=torch.long, device=self.device)
        self._char_table = torch.as_tensor(
            self.vocab.char_table, dtype=torch.int32, device=self.device)
        self._idf = torch.as_tensor(
            self.vocab.idf, dtype=torch.float32, device=self.device)

        gpu = self.device.type == "cuda"
        batch = 256 if gpu else 96
        first = _BagClassifier(self.vocab, None, False)
        first, _ = self._train_model(
            first, data, y, 9 if gpu else 5,
            0.0030, batch, 0.025, deadline)
        self.models.append((first, 0.85))

        pretrained = None
        if time.monotonic() < deadline - 150:
            pretrained = _pretrain(
                data[0], self.vocab, self.device,
                min(deadline - 100, time.monotonic() + 620))

        plans = [
            ("cnn", True, True, 9, 0.00165, 0.035, 1.25),
            ("gru", False, True, 8, 0.00155, 0.030, 1.20),
            ("bag", True, True, 10, 0.00260, 0.020, 1.00),
            ("cnn", False, False, 9, 0.00180, 0.030, 1.05),
            ("gru", True, True, 8, 0.00145, 0.035, 1.20),
            ("cnn", False, True, 10, 0.00155, 0.025, 1.20),
        ]
        if not gpu:
            plans = plans[:1]
        for kind, variant, use_pre, epochs, lr, smoothing, weight in plans:
            if time.monotonic() >= deadline - 25:
                break
            pre = pretrained if use_pre else None
            if kind == "bag":
                model = _BagClassifier(self.vocab, pre, variant)
            else:
                model = _SequenceClassifier(
                    self.vocab, pre, kind, variant)
            model, completed = self._train_model(
                model, data, y, epochs if gpu else 4,
                lr, batch, smoothing, deadline)
            if completed >= 2:
                self.models.append((model, weight))
            if time.monotonic() >= deadline:
                break

        del self._char_table
        del data, y, pretrained
        for model, _ in self.models:
            model.eval()
            model.requires_grad_(False)
        if gpu:
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        if n == 0:
            return result

        batch = 32
        for begin in range(0, n, batch):
            end = min(begin + batch, n)
            size = end - begin
            arrays = self.vocab.transform(X[begin:end])
            inputs = []
            for a in arrays:
                if size < batch:
                    padded = np.zeros(
                        (batch,) + a.shape[1:], dtype=np.int32)
                    padded[:size] = a
                    a = padded
                inputs.append(torch.as_tensor(
                    a, dtype=torch.int32, device=self.device))
            words, shapes, pairs, chars = inputs
            idf = self._idf[words.long()]
            scores = torch.zeros(
                (batch, 4), dtype=torch.float32, device=self.device)
            for model, weight in self.models:
                logits = model(words, shapes, pairs, chars, idf)
                scores.add_(logits, alpha=weight)
            result[begin:end] = scores[:size].argmax(1).cpu().numpy()
        return result
