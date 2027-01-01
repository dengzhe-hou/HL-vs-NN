import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_PUNCTUATION = str.maketrans({
    c: " " for c in
    ".,;:!?\"'`()[]{}<>/\\|@#$%^&*+=~_-"
    "\u2013\u2014\u2018\u2019\u201c\u201d\u2026"
})


def _tokenize(text):
    text = text.lower().replace("&amp;", " and ").replace("&quot;", " ")
    text = text.replace("&#39;", "'").replace("&lt;", " ").replace("&gt;", " ")
    words = text.translate(_PUNCTUATION).split()
    if len(words) > 112:
        words = words[:96] + words[-16:]
    return [("0" if w.isdecimal() and len(w) != 4 else w[:64])
            for w in words] or ["<empty>"]


def _lexical_features(words):
    features = list(words)
    features.extend(a + "\x01" + b for a, b in zip(words, words[1:]))
    features.extend("\x02" + w[:5] for w in words if len(w) >= 6)
    features.extend("\x03" + w[-4:] for w in words if len(w) >= 5)
    return dict.fromkeys(features)


class _LexicalNet(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weights = nn.Embedding(size, 4, padding_idx=0)
        self.residual = nn.Embedding(size, 4, padding_idx=0)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.residual.weight)
        self.scale = nn.Parameter(torch.tensor(0.35))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, ratios):
        present = ids.ne(0)
        adjustment = 1.0 + self.weights(ids)
        evidence = ratios * adjustment + self.residual(ids)
        if self.training:
            keep = torch.rand(ids.shape, device=ids.device) >= 0.15
            evidence = evidence * keep.unsqueeze(-1) / 0.85
        length = present.sum(1, keepdim=True).clamp_min(1)
        return (self.scale.exp() * evidence.sum(1) /
                length.float().pow(0.45) + self.bias)


class _NewsNet(nn.Module):
    def __init__(self, word_count, prefix_count, suffix_count, width, kernel):
        super().__init__()
        self.word = nn.Embedding(word_count, width, padding_idx=0)
        self.prefix = nn.Embedding(prefix_count, 40, padding_idx=0)
        self.suffix = nn.Embedding(suffix_count, 24, padding_idx=0)
        for embedding in (self.word, self.prefix, self.suffix):
            nn.init.normal_(embedding.weight, std=0.10)
            with torch.no_grad():
                embedding.weight[0].zero_()
        self.project = nn.Linear(width + 64, width)
        self.context = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 1)
        self.hidden = nn.Linear(width * 4, width)
        self.output = nn.Linear(width, 4)
        self.dropout = nn.Dropout(0.4)

    def forward(self, ids):
        words, prefixes, suffixes = ids.unbind(-1)
        valid = words.ne(0)
        if self.training:
            replace = torch.rand(words.shape, device=words.device) < 0.075
            words = words.masked_fill(replace & valid, 1)
        token = torch.cat((self.word(words), self.prefix(prefixes),
                           self.suffix(suffixes)), dim=-1)
        h = F.gelu(self.project(token)) * valid.unsqueeze(-1)
        context = self.context(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h + F.gelu(context))
        mask = valid.unsqueeze(-1)
        scores = self.attention(h).masked_fill(~mask, -10000.0)
        attended = (scores.softmax(1) * h).sum(1)
        mean = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        maximum = h.masked_fill(~mask, -10000.0).amax(1)
        title_mask = mask[:, :12]
        title = ((h[:, :12] * title_mask).sum(1) /
                 title_mask.sum(1).clamp_min(1))
        pooled = torch.cat((mean, maximum, attended, title), dim=-1)
        return self.output(self.dropout(F.gelu(self.hidden(self.dropout(pooled)))))


class Classifier:
    def _encode(self, words, seq, lex):
        for pos, word in enumerate(words):
            seq[pos, 0] = self.words.get(word, 1)
            seq[pos, 1] = self.prefixes.get(word[:4], 1)
            seq[pos, 2] = self.suffixes.get(word[-3:], 1)
        pos = 0
        for feature in _lexical_features(words):
            index = self.lexicon.get(feature)
            if index is not None:
                lex[pos] = index
                pos += 1
        return pos

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4050
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        n = len(X_train)
        labels = np.asarray(y_train, dtype=np.int64)
        word_freq = Counter()
        feature_freq = Counter()
        prefix_freq = Counter()
        suffix_freq = Counter()
        for text in X_train:
            words = _tokenize(text)
            word_freq.update(words)
            prefix_freq.update(w[:4] for w in words)
            suffix_freq.update(w[-3:] for w in words)
            feature_freq.update(_lexical_features(words).keys())

        def vocabulary(counts, limit, minimum, offset):
            return {key: i + offset
                    for i, (key, count) in enumerate(counts.most_common(limit))
                    if count >= minimum}

        self.words = vocabulary(word_freq, 95000, 2, 2)
        self.prefixes = vocabulary(prefix_freq, 32000, 2, 2)
        self.suffixes = vocabulary(suffix_freq, 16000, 2, 2)
        self.lexicon = vocabulary(feature_freq, 320000, 2, 1)
        del feature_freq, word_freq, prefix_freq, suffix_freq

        size = len(self.lexicon) + 1
        rng = np.random.RandomState(int(seed))
        fold = rng.permutation(n) % 4
        counts = np.zeros((4, size, 4), dtype=np.int32)
        class_counts = np.zeros((4, 4), dtype=np.int64)
        seq = np.zeros((n, 112, 3), dtype=np.int32)
        lex = np.zeros((n, 448), dtype=np.int32)
        for i, text in enumerate(X_train):
            used = self._encode(_tokenize(text), seq[i], lex[i])
            f, c = fold[i], labels[i]
            counts[f, lex[i, :used], c] += 1
            class_counts[f, c] += 1

        def ratios(count, totals):
            count = count.astype(np.float32)
            other = count.sum(1, keepdims=True) - count
            prior = (totals / (totals.sum() - totals).clip(min=1)).astype(np.float32)
            result = np.log((count + 0.75) / (other * prior + 0.75))
            result -= result.mean(1, keepdims=True)
            result[0] = 0
            return torch.from_numpy(result).to(self.device)

        all_counts = counts.sum(0, dtype=np.int32)
        totals = class_counts.sum(0)
        self.ratios = ratios(all_counts, totals)
        train_ratios = torch.stack([
            ratios(all_counts - counts[f], totals - class_counts[f])
            for f in range(4)
        ])
        del counts, all_counts
        seq = torch.from_numpy(seq).to(self.device)
        lex = torch.from_numpy(lex).to(self.device)
        folds = torch.from_numpy(fold).to(self.device)
        y = torch.as_tensor(labels, device=self.device)
        self.lex_model = _LexicalNet(size).to(self.device)
        opt = torch.optim.AdamW([
            {"params": [self.lex_model.weights.weight,
                        self.lex_model.residual.weight], "lr": 0.009},
            {"params": [self.lex_model.scale, self.lex_model.bias], "lr": 0.002}
        ], weight_decay=0.02)
        for epoch in range(9):
            for index in torch.randperm(n, device=self.device).split(384):
                ids = lex[index]
                evidence = train_ratios[folds[index, None], ids.long()]
                logits = self.lex_model(ids, evidence)
                loss = F.cross_entropy(logits, y[index], label_smoothing=0.025)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch == 5:
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            if time.monotonic() > start + 1200:
                break
        self.lex_model.eval()
        del train_ratios, folds, lex, opt

        self.models = []
        for width, kernel in ((144, 3), (128, 5)):
            if time.monotonic() >= deadline:
                break
            model = _NewsNet(len(self.words) + 2, len(self.prefixes) + 2,
                             len(self.suffixes) + 2, width, kernel).to(self.device)
            embeddings = [model.word.weight, model.prefix.weight, model.suffix.weight]
            dense = [p for p in model.parameters()
                     if all(p is not embedding for embedding in embeddings)]
            opt = torch.optim.AdamW([
                {"params": embeddings, "lr": 0.0035},
                {"params": dense, "lr": 0.001}
            ], weight_decay=0.018)
            epochs = 12
            trained = 0
            for epoch in range(epochs):
                factor = 0.16 + 0.84 * (1 + math.cos(math.pi * epoch / epochs)) / 2
                opt.param_groups[0]["lr"] = 0.0035 * factor
                opt.param_groups[1]["lr"] = 0.001 * factor
                for index in torch.randperm(n, device=self.device).split(256):
                    if time.monotonic() >= deadline:
                        break
                    logits = model(seq[index])
                    loss = F.cross_entropy(logits, y[index], label_smoothing=0.055)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    trained += len(index)
                if time.monotonic() >= deadline:
                    break
            if trained >= min(n, 10000):
                self.models.append(model.eval())
            del opt
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i, text in enumerate(X):
            words = _tokenize(text)
            seq = np.zeros((len(words), 3), dtype=np.int32)
            lex = np.zeros(4 * len(words), dtype=np.int32)
            used = self._encode(words, seq, lex)
            ids = torch.from_numpy(lex[:max(used, 1)]).to(self.device)[None]
            logits = self.lex_model(ids, self.ratios[ids.long()])
            if self.models:
                tokens = torch.from_numpy(seq).to(self.device)[None]
                neural = self.models[0](tokens)
                for model in self.models[1:]:
                    neural = neural + model(tokens)
                logits = 0.43 * logits + (0.57 / len(self.models)) * neural
            result[i] = logits.argmax(1).item()
        return result
