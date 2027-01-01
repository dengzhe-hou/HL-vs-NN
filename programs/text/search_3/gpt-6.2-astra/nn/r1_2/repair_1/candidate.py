import math
import time
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from torch import nn
from torch.nn import functional as F


def _clean(text):
    return (
        text.lower()
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&#36;", "$")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("\\", " ")
    )


class _LexicalNet(nn.Module):
    def __init__(self, ratios):
        super().__init__()
        self.register_buffer("ratios", ratios)
        self.coef = nn.Parameter(torch.full_like(ratios, 0.32))
        self.bias = nn.Parameter(torch.zeros(ratios.shape[1], device=ratios.device))

    def forward(self, indices, offsets):
        values = self.ratios[indices] * self.coef[indices]
        totals = F.embedding_bag(
            torch.arange(indices.numel(), device=indices.device),
            values,
            offsets,
            mode="sum",
            include_last_offset=True,
        )
        lengths = (offsets[1:] - offsets[:-1]).float().clamp_min(1)
        return totals * lengths.rsqrt().unsqueeze(1) + self.bias


class _ContextNet(nn.Module):
    def __init__(self, vocab_sizes, width):
        super().__init__()
        self.word = nn.Embedding(vocab_sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(vocab_sizes[1], width, padding_idx=0)
        self.suffix = nn.Embedding(vocab_sizes[2], width, padding_idx=0)
        self.position = nn.Embedding(96, width)
        self.norm = nn.LayerNorm(width)
        self.convs = nn.ModuleList(
            nn.Conv1d(width, 96, kernel, padding=kernel // 2)
            for kernel in (1, 3, 5)
        )
        self.attention = nn.Linear(288, 1)
        self.hidden = nn.Linear(864, 160)
        self.head = nn.Linear(160, 4)
        self.dropout = nn.Dropout(0.35)
        for emb in (self.word, self.prefix, self.suffix):
            nn.init.normal_(emb.weight, std=0.08)
            with torch.no_grad():
                emb.weight[0].zero_()
        nn.init.normal_(self.position.weight, std=0.012)

    def forward(self, x):
        word, prefix, suffix = x.unbind(-1)
        valid = word.ne(0)
        if self.training:
            word = torch.where(
                valid & (torch.rand(word.shape, device=x.device) < 0.09), 1, word
            )
        h = self.word(word) + 0.5 * (self.prefix(prefix) + self.suffix(suffix))
        h = self.norm(h + self.position.weight[:x.shape[1]])
        h = F.dropout(h, 0.16, self.training) * valid.unsqueeze(-1)
        h = h.transpose(1, 2).contiguous()
        h = F.gelu(torch.cat([conv(h) for conv in self.convs], dim=1))
        h = h.transpose(1, 2)
        mask = valid.unsqueeze(-1)
        peak = h.masked_fill(~mask, -10000.0).amax(1)
        mean = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        scores = self.attention(h).masked_fill(~mask, -10000.0)
        weighted = (scores.softmax(1) * h).sum(1)
        pooled = torch.cat((peak, mean, weighted), dim=1)
        return self.head(self.dropout(F.gelu(self.hidden(self.dropout(pooled)))))


class Classifier:
    def _tokens(self, text):
        words = self.tokenize(text)
        if len(words) > 96:
            words = words[:80] + words[-16:]
        return words or ["<empty>"]

    def _make_vocab(self, texts):
        counts = Counter()
        for text in texts:
            counts.update(self._tokens(text))
        prefixes = Counter()
        suffixes = Counter()
        for word, count in counts.items():
            prefixes[word[:4]] += count
            suffixes[word[-4:]] += count
        self.vocabs = []
        for counter, minimum in ((counts, 2), (prefixes, 2), (suffixes, 2)):
            self.vocabs.append({
                token: i + 2
                for i, token in enumerate(t for t, n in counter.items() if n >= minimum)
            })

    def _encode(self, texts):
        result = np.zeros((len(texts), 96, 3), dtype=np.int32)
        words, prefixes, suffixes = self.vocabs
        for i, text in enumerate(texts):
            tokens = self._tokens(text)
            result[i, :len(tokens)] = [
                (words.get(t, 1), prefixes.get(t[:4], 1), suffixes.get(t[-4:], 1))
                for t in tokens
            ]
        return torch.from_numpy(result).to(self.device)

    def _csr_inputs(self, matrix):
        return (
            torch.as_tensor(matrix.indices, device=self.device, dtype=torch.long),
            torch.as_tensor(matrix.indptr, device=self.device, dtype=torch.long),
        )

    def _fit_lexical(self, vectorizer, texts, labels, rng, epochs, deadline):
        matrix = vectorizer.transform(texts)
        matrix.sort_indices()
        n_features = matrix.shape[1]
        dfs = np.empty((n_features, 4), dtype=np.float32)
        sizes = np.bincount(labels, minlength=4).astype(np.float32)
        for k in range(4):
            part = matrix[labels == k]
            dfs[:, k] = np.bincount(part.indices, minlength=n_features)
            del part
        outside = dfs.sum(axis=1, keepdims=True) - dfs
        prior = (sizes + 1) / (len(labels) - sizes + 1)
        ratios = np.log((dfs + 1.5) / (outside * prior + 1.5))
        ratios *= np.minimum(1.0, dfs.sum(axis=1, keepdims=True) / 4.0)
        model = _LexicalNet(torch.from_numpy(ratios).to(self.device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.018, weight_decay=0.015)
        targets = torch.as_tensor(labels, device=self.device)
        batch = 256
        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            order = rng.permutation(len(labels))
            optimizer.param_groups[0]["lr"] = 0.018 * (
                0.3 + 0.7 * (1 + math.cos(math.pi * epoch / epochs)) / 2
            )
            for start in range(0, len(order), batch):
                if start % (32 * batch) == 0 and time.monotonic() >= deadline:
                    break
                rows = order[start:start + batch]
                indices, offsets = self._csr_inputs(matrix[rows])
                logits = model(indices, offsets)
                loss = F.cross_entropy(
                    logits, targets[torch.as_tensor(rows, device=self.device)],
                    label_smoothing=0.035,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            model.ratios.mul_(model.coef)
        return vectorizer, model.ratios.detach(), model.bias.detach()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(36 * 1024**3, total - 4 * 1024**3) / total, self.device
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
        texts = [_clean(t) for t in X_train]
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        pattern = r"(?u)[^\W_]+(?:'[^\W_]+)?|[$%]"
        self.tokenize = CountVectorizer(token_pattern=pattern).build_tokenizer()
        common = dict(
            binary=True, norm=None, alternate_sign=False, lowercase=False,
            dtype=np.float32,
        )
        word_vectorizer = HashingVectorizer(
            n_features=2**20, token_pattern=pattern, ngram_range=(1, 2), **common
        )
        char_vectorizer = HashingVectorizer(
            n_features=2**19, analyzer="char_wb", ngram_range=(3, 5), **common
        )
        self.lexical = []
        for vec, cutoff in ((word_vectorizer, 650), (char_vectorizer, 1550)):
            self.lexical.append(
                self._fit_lexical(vec, texts, labels, rng, 13, started + cutoff)
            )
        self._make_vocab(texts)
        x = self._encode(texts)
        y = torch.from_numpy(labels).to(self.device)
        self.context = []
        finish = started + 4150
        remaining = finish - time.monotonic()
        for run in range(2):
            if time.monotonic() >= finish - 10:
                break
            model = _ContextNet([len(v) + 2 for v in self.vocabs], 96).to(self.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.0015, weight_decay=0.012
            )
            limit = finish - remaining * 0.48 if run == 0 else finish
            epochs = 14
            steps = math.ceil(len(y) / 192)
            updates = 0
            for epoch in range(epochs):
                if time.monotonic() >= limit:
                    break
                for rows in torch.randperm(len(y), device=self.device).split(192):
                    if updates % 24 == 0 and time.monotonic() >= limit:
                        break
                    progress = updates / (steps * epochs)
                    lr = 0.0015 * (0.10 + 0.90 * (1 + math.cos(math.pi * progress)) / 2)
                    optimizer.param_groups[0]["lr"] = lr * min(1, (updates + 1) / 80)
                    logits = model(x[rows])
                    loss = F.cross_entropy(logits, y[rows], label_smoothing=0.055)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                    optimizer.step()
                    updates += 1
            if updates >= min(steps, 100):
                self.context.append(model.eval())
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 32):
            texts = [_clean(t) for t in X[start:start + 32]]
            n = len(texts)
            logits = None
            for vec, weights, bias in self.lexical:
                matrix = vec.transform(texts)
                matrix.sort_indices()
                ids, offsets = self._csr_inputs(matrix)
                summed = F.embedding_bag(
                    ids, weights, offsets, mode="sum", include_last_offset=True
                )
                lengths = (offsets[1:] - offsets[:-1]).float().clamp_min(1)
                scores = summed * lengths.rsqrt().unsqueeze(1) + bias
                logits = scores * 0.58 if logits is None else logits + scores * 0.42
            if self.context:
                x = self._encode(texts)
                if n < 32:
                    x = torch.cat((x, x[-1:].expand(32 - n, -1, -1)), dim=0)
                scores = sum(model(x)[:n] for model in self.context) / len(self.context)
                logits = logits * 0.52 + scores * 0.48
            result[start:start + n] = logits.argmax(1).cpu().numpy()
        return result
