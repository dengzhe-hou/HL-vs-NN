import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from torch import nn
from torch.nn import functional as F


def _clean(text):
    return (text.lower().replace("&amp;", "&").replace("&quot;", '"')
            .replace("&#39;", "'").replace("&#36;", "$")
            .replace("&lt;", "<").replace("&gt;", ">").replace("\\", " "))


def _matrix(vectorizer, texts):
    blocks = []
    for start in range(0, len(texts), 1024):
        part = vectorizer.transform(texts[start:start + 1024])
        part.sort_indices()
        blocks.append(part)
    return sp.vstack(blocks, format="csr")


def _ratio(counts, sizes):
    total = counts.sum(axis=1, keepdims=True)
    scale = (sizes + 1) / (sizes.sum() - sizes + 1)
    result = np.log((counts + 0.8) / ((total - counts) * scale + 0.8))
    return (result * np.minimum(total / 3, 1)).astype(np.float32)


class _Lexical(nn.Module):
    def __init__(self, size, device):
        super().__init__()
        self.coef = nn.Parameter(torch.full((size, 4), 0.35, device=device))
        self.bias = nn.Parameter(torch.zeros(4, device=device))

    def forward(self, ids, offsets, ratios):
        values = self.coef[ids] * ratios[ids]
        positions = torch.arange(len(ids), device=ids.device)
        pooled = F.embedding_bag(positions, values, offsets, mode="sum",
                                 include_last_offset=True)
        scale = offsets.diff().clamp_min(1).float().rsqrt()
        return pooled * scale[:, None] + self.bias


class _Context(nn.Module):
    def __init__(self, initial, sizes, wide):
        super().__init__()
        width = initial.shape[1]
        self.word = nn.Embedding.from_pretrained(initial.clone(), freeze=False, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], width, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], width, padding_idx=0)
        self.position = nn.Parameter(torch.randn(96, width) * 0.035)
        self.norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, 160, 3 if not wide else 5, padding=1 if not wide else 2)
        self.point = nn.Linear(width, 96)
        self.score = nn.Linear(256, 4)
        self.hidden = nn.Linear(256 * 7, 192)
        self.out = nn.Linear(192, 4)
        for table in (self.prefix, self.suffix):
            nn.init.normal_(table.weight, std=0.20)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, x):
        w, p, s = x.unbind(-1)
        mask = w.ne(0)
        if self.training:
            w = w.masked_fill(mask & (torch.rand(w.shape, device=w.device) < 0.07), 1)
        h = self.word(w) + self.prefix(p) + self.suffix(s)
        h = self.norm(h + self.position[:x.shape[1]])
        h = F.dropout(h, 0.15, self.training) * mask.unsqueeze(-1)
        conv = self.local(h.transpose(1, 2).contiguous()).transpose(1, 2)
        h = F.gelu(torch.cat((conv, self.point(h)), dim=-1))
        valid = mask.unsqueeze(-1)
        peak = h.masked_fill(~valid, -10000).amax(1)
        avg = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        title = h[:, :10].masked_fill(~valid[:, :10], -10000).amax(1)
        attention = self.score(h).masked_fill(~valid, -10000).softmax(1)
        weighted = attention.transpose(1, 2).bmm(h).flatten(1)
        pooled = torch.cat((avg, peak, title, weighted), dim=1)
        hidden = F.gelu(self.hidden(F.dropout(pooled, 0.35, self.training)))
        return self.out(F.dropout(hidden, 0.4, self.training))


class Classifier:
    def _tokens(self, text):
        tokens = self.tokenizer(text)
        if len(tokens) > 96:
            tokens = tokens[:80] + tokens[-16:]
        return tokens or ["<empty>"]

    def _vocabulary(self, texts):
        counts = Counter()
        for t in texts:
            counts.update(self._tokens(t))
        prefixes, suffixes = Counter(), Counter()
        for w, n in counts.items():
            prefixes[w[:4]] += n
            suffixes[w[-4:]] += n
        self.vocabs = [
            {w: i + 2 for i, w in enumerate(w for w, n in c.items() if n >= 2)}
            for c in (counts, prefixes, suffixes)
        ]
        freq = np.zeros(len(self.vocabs[0]) + 2, dtype=np.float32)
        for w, n in counts.items():
            freq[self.vocabs[0].get(w, 1)] += n
        return freq

    def _encode(self, texts):
        data = np.zeros((len(texts), 96, 3), dtype=np.int32)
        words, prefixes, suffixes = self.vocabs
        for i, text in enumerate(texts):
            tokens = self._tokens(text)
            data[i, :len(tokens)] = [(words.get(w, 1), prefixes.get(w[:4], 1),
                                      suffixes.get(w[-4:], 1)) for w in tokens]
        return torch.from_numpy(data).to(self.device)

    def _lexical(self, vectorizer, texts, labels, deadline):
        matrix = _matrix(vectorizer, texts)
        n, d = matrix.shape
        folds = np.empty(n, dtype=np.int8)
        folds[self.rng.permutation(n)] = np.arange(n) % 4
        counts = np.empty((4, d, 4), dtype=np.float32)
        sizes = np.empty((4, 4), dtype=np.float32)
        for f in range(4):
            for k in range(4):
                rows = np.flatnonzero((folds == f) & (labels == k))
                sizes[f, k] = len(rows)
                counts[f, :, k] = np.bincount(matrix[rows].indices, minlength=d)
        total, size = counts.sum(0), sizes.sum(0)
        ratios = [torch.from_numpy(_ratio(total - counts[f], size - sizes[f])).to(self.device)
                  for f in range(4)]
        full = torch.from_numpy(_ratio(total, size)).to(self.device)
        del counts, total
        model = _Lexical(d, self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.017, weight_decay=0.02)
        targets = torch.from_numpy(labels).to(self.device)
        groups = [np.flatnonzero(folds == f) for f in range(4)]
        for epoch in range(14):
            if time.monotonic() >= deadline:
                break
            batches = []
            for f, rows in enumerate(groups):
                perm = self.rng.permutation(rows)
                batches.extend((f, perm[i:i + 384]) for i in range(0, len(rows), 384))
            opt.param_groups[0]["lr"] = 0.017 * (0.25 + 0.75 * (1 + math.cos(epoch * math.pi / 14)) / 2)
            for j in self.rng.permutation(len(batches)):
                if time.monotonic() >= deadline:
                    break
                f, rows = batches[j]
                part = matrix[rows]
                ids = torch.as_tensor(part.indices, device=self.device, dtype=torch.long)
                offsets = torch.as_tensor(part.indptr, device=self.device, dtype=torch.long)
                logits = model(ids, offsets, ratios[f])
                loss = F.cross_entropy(logits, targets[torch.from_numpy(rows).to(self.device)],
                                       label_smoothing=0.035)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        return vectorizer, (full * model.coef.detach()).cpu(), model.bias.detach().cpu()

    def _pretrain(self, x, freq, deadline):
        device = self.device
        width = 128
        words = x[:, :, 0].long().contiguous()
        lens = words.ne(0).sum(1)
        inputs = nn.Embedding(len(freq), width, padding_idx=0, device=device)
        outputs = nn.Embedding(len(freq), width, device=device)
        nn.init.normal_(inputs.weight, std=0.08)
        nn.init.normal_(outputs.weight, std=0.025)
        opt = torch.optim.AdamW([inputs.weight, outputs.weight], lr=0.003, weight_decay=0.003)
        probabilities = torch.from_numpy(freq).to(device).pow(0.75)
        probabilities[1] = 0
        if not probabilities.any():
            probabilities[1] = 1
        probabilities /= probabilities.sum()
        noise_cdf = probabilities.cumsum(0)
        noise_cdf[-1] = 1
        correction = (probabilities * 384).clamp_min(1e-8).log()
        shifts = torch.tensor([-5, -3, -2, -1, 1, 2, 3, 5], device=device)
        for epoch in range(30):
            if time.monotonic() >= deadline:
                break
            for rows in torch.randperm(len(x), device=device).split(384):
                if time.monotonic() >= deadline:
                    break
                seq, lengths = words[rows], lens[rows, None]
                center = (torch.rand((len(rows), 16), device=device) * lengths).long()
                target = seq.gather(1, center).reshape(-1)
                pos = center.unsqueeze(-1) + shifts
                valid = (pos >= 0) & (pos < lengths.unsqueeze(-1))
                ctx = seq.gather(1, pos.clamp(0, 95).flatten(1)).reshape_as(pos)
                ctx = ctx.masked_fill(~valid, 0)
                h = inputs(ctx).sum(2) / ctx.ne(0).sum(2, keepdim=True).clamp_min(1).sqrt()
                h = h.reshape(-1, width)
                neg = torch.searchsorted(noise_cdf, torch.rand(384, device=device), right=True).clamp_max(len(freq) - 1)
                positive = (h * outputs(target)).sum(1) - correction[target]
                distractors = h @ outputs(neg).T - correction[neg]
                distractors = distractors.masked_fill(target[:, None] == neg, -10000)
                loss = (torch.logaddexp(positive, distractors.logsumexp(1)) - positive)
                loss = (loss * target.gt(1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            combined = F.normalize(inputs.weight, dim=1) + F.normalize(outputs.weight, dim=1)
            combined = F.normalize(combined, dim=1) * 5
            combined[0].zero_()
        return combined

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(seed)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(36 * 1024**3, total - 4 * 1024**3) / total)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        texts = [_clean(t) for t in X_train]
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        pattern = r"(?u)[^\W_]+(?:'[^\W_]+)?|[$%]"
        self.tokenizer = CountVectorizer(token_pattern=pattern).build_tokenizer()
        common = dict(binary=True, alternate_sign=False, norm=None, lowercase=False, dtype=np.float32)
        word = HashingVectorizer(n_features=2**20, token_pattern=pattern, ngram_range=(1, 2), **common)
        char = HashingVectorizer(n_features=2**19, analyzer="char_wb", ngram_range=(3, 5), **common)
        self.lex = []
        for vectorizer, cutoff in ((word, 500), (char, 1120)):
            self.lex.append(self._lexical(vectorizer, texts, labels, start + cutoff))
        freq = self._vocabulary(texts)
        x = self._encode(texts)
        del texts
        now = time.monotonic()
        finish = start + 4140
        initial = self._pretrain(x, freq, now + max(0, finish - now) * 0.36)
        y = torch.from_numpy(labels).to(self.device)
        sizes = [len(v) + 2 for v in self.vocabs]
        self.models = []
        for run in range(2):
            now = time.monotonic()
            if now >= finish:
                break
            deadline = now + (finish - now) / (2 - run)
            model = _Context(initial, sizes, bool(run)).to(self.device)
            opt = torch.optim.AdamW([
                {"params": [model.word.weight]},
                {"params": [p for name, p in model.named_parameters() if name != "word.weight"]}
            ], lr=0.0014, weight_decay=0.015)
            steps = math.ceil(len(x) / 192)
            updates = 0
            for epoch in range(16):
                if time.monotonic() >= deadline:
                    break
                for rows in torch.randperm(len(x), device=self.device).split(192):
                    elapsed = time.monotonic()
                    if elapsed >= deadline:
                        break
                    progress = max(updates / (16 * steps), (elapsed - now) / (deadline - now))
                    rate = (0.12 + 0.88 * (1 + math.cos(math.pi * progress)) / 2)
                    rate *= min(1.0, (updates + 1) / 64)
                    opt.param_groups[0]["lr"] = 0.0024 * rate
                    opt.param_groups[1]["lr"] = 0.0014 * rate
                    loss = F.cross_entropy(model(x[rows]), y[rows], label_smoothing=0.055)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4)
                    opt.step()
                    updates += 1
            if updates >= min(100, steps):
                self.models.append(model.eval())
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            texts = [_clean(t) for t in X[i:i + 16]]
            n = len(texts)
            logits = torch.zeros(n, 4)
            for weight, (vec, table, bias) in zip((0.6, 0.4), self.lex):
                mat = vec.transform(texts)
                mat.sort_indices()
                ids = torch.from_numpy(mat.indices)
                offsets = torch.from_numpy(mat.indptr)
                pooled = F.embedding_bag(ids, table, offsets, mode="sum", include_last_offset=True)
                logits += weight * (pooled * offsets.diff().clamp_min(1).float().rsqrt()[:, None] + bias)
            if self.models:
                x = self._encode(texts)
                if n < 16:
                    x = torch.cat((x, x[-1:].expand(16 - n, -1, -1)), dim=0)
                contextual = sum(m(x)[:n] for m in self.models).cpu() / len(self.models)
                logits = 0.44 * logits + 0.56 * contextual
            result[i:i + n] = logits.argmax(1).numpy()
        return result
