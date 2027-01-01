import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_TRANSLATE = str.maketrans({
    c: " " for c in
    ".,!?;:\"()[]{}<>|/\\=*+~`_^@#$%&-—–…“”‘’•\t\r\n"
})
_DIGITS = str.maketrans("0123456789", "0000000000")


def _tokens(text):
    text = (text.lower().replace("&amp;", " and ").replace("&quot;", " ")
            .replace("&#39;", "'").replace("&lt;", " ").replace("&gt;", " "))
    words = text.translate(_TRANSLATE).split()
    if len(words) > 96:
        words = words[:80] + words[-16:]
    return words or ["<empty>"]


class _NewsNet(nn.Module):
    def __init__(self, sizes, width, kernel):
        super().__init__()
        self.words = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], 32, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], 32, padding_idx=0)
        self.morph = nn.Linear(64, width, bias=False)
        self.position = nn.Parameter(torch.randn(96, width) * 0.025)
        self.input_norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.context = nn.Conv1d(width, width, 3, padding=1)
        self.local_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 1)
        self.dropout = nn.Dropout(0.22)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * width), nn.Dropout(0.35),
            nn.Linear(4 * width, 192), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(192, 4)
        )
        for table in (self.words, self.prefix, self.suffix):
            nn.init.normal_(table.weight, std=0.09)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, x):
        w, p, s = x.unbind(-1)
        valid = w.ne(0).unsqueeze(-1)
        if self.training:
            drop = torch.rand(w.shape, device=w.device) < 0.065
            w = torch.where(drop & w.gt(1), 1, w)
        h = self.words(w) + self.morph(torch.cat((self.prefix(p), self.suffix(s)), -1))
        h = self.input_norm(h + self.position[:w.size(1)]) * valid
        z = self.local(self.dropout(h).transpose(1, 2)).transpose(1, 2)
        z = self.local_norm(h + F.gelu(z)) * valid
        v = self.context(self.dropout(z).transpose(1, 2)).transpose(1, 2)
        v = self.context_norm(z + F.gelu(v)) * valid
        score = self.attention(v).float().masked_fill(~valid, -1e4)
        pooled = (score.softmax(1) * v).sum(1)
        features = torch.cat((
            h.sum(1) / valid.sum(1).clamp_min(1),
            z.masked_fill(~valid, -1e4).amax(1),
            v.masked_fill(~valid, -1e4).amax(1), pooled
        ), -1)
        return self.head(features)


class _BayesHead(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.scale = nn.Embedding(n, 4, padding_idx=0)
        nn.init.constant_(self.scale.weight, 0.45)
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, ratios):
        weights = self.scale(ids)
        return ((weights * ratios).sum(1)
                / ids.ne(0).sum(1, keepdim=True).clamp_min(1).float().sqrt()
                + self.bias)


class Classifier:
    def _make_vocab(self, counts, minimum, limit):
        return {w: i + 2 for i, (w, c) in enumerate(counts.most_common(limit))
                if c >= minimum}

    def _encode(self, texts):
        n = len(texts)
        dense = np.zeros((n, 96, 3), dtype=np.int32)
        lexical = np.zeros((n, 480), dtype=np.int32)
        cache = {}
        for i, text in enumerate(texts):
            words = _tokens(text)
            features = []
            rows = []
            previous = 0
            for word in words:
                record = cache.get(word)
                if record is None:
                    normalized = word.translate(_DIGITS)
                    a = self.word.get(normalized, 1)
                    b = self.pre.get(normalized[:4], 1)
                    c = self.suf.get(normalized[-4:], 1)
                    record = (a, b, c)
                    cache[word] = record
                a, b, c = record
                rows.append(record)
                if a > 1:
                    features.append(a)
                    if previous > 1:
                        pair = ((previous * 1000003) ^ (a * 91771)) % self.buckets
                        features.append(self.pair_offset + pair)
                    if len(rows) <= 9:
                        features.append(self.title_offset + a)
                if b > 1:
                    features.append(self.pre_offset + b)
                if c > 1:
                    features.append(self.suf_offset + c)
                previous = a
            dense[i, :len(rows)] = rows
            unique = list(dict.fromkeys(features))
            lexical[i, :len(unique)] = unique
        return (torch.as_tensor(dense, device=self.device),
                torch.as_tensor(lexical, device=self.device))

    def _counts(self, ids, y, indices):
        counts = torch.zeros(self.nlex * 4, device=self.device)
        for idx in indices.split(512):
            keys = ids[idx].long() * 4 + y[idx, None]
            keys = keys.flatten()
            counts.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.float32))
        counts = counts.view(-1, 4)
        counts[0].zero_()
        return counts

    def _ratios(self, counts, totals):
        other = counts.sum(-1, keepdim=True) - counts
        odds = (totals.sum() - totals) / totals.clamp_min(1)
        ratio = ((counts + 1.0) / (other / odds + 1.0)).log()
        return ratio.clamp(-5, 5)

    def _train_lexical(self, ids, y):
        order = torch.randperm(len(y), device=self.device)
        folds = order.tensor_split(4)
        counts = [self._counts(ids, y, f) for f in folds]
        totals = [torch.bincount(y[f], minlength=4).float() for f in folds]
        full = sum(counts)
        total = sum(totals)
        self.ratios = self._ratios(full, total)
        tables = torch.stack([self._ratios(full - c, total - t)
                              for c, t in zip(counts, totals)])
        assignment = torch.empty_like(y)
        for j, f in enumerate(folds):
            assignment[f] = j
        self.lex = _BayesHead(self.nlex).to(self.device)
        opt = torch.optim.AdamW(self.lex.parameters(), lr=0.014, weight_decay=0.025,
                                fused=self.device.type == "cuda")
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.014 * (0.3 + 0.7 * (1 + math.cos(epoch * math.pi / 8)) / 2)
            for idx in torch.randperm(len(y), device=self.device).split(512):
                x = ids[idx]
                r = tables[assignment[idx, None], x.long()]
                logits = self.lex(x, r)
                loss = F.cross_entropy(logits, y[idx], label_smoothing=0.035)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.lex.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        counts = Counter()
        for text in X_train:
            counts.update(w.translate(_DIGITS) for w in _tokens(text))
        prefixes, suffixes = Counter(), Counter()
        for w, c in counts.items():
            prefixes[w[:4]] += c
            suffixes[w[-4:]] += c
        self.word = self._make_vocab(counts, 2, 95000)
        self.pre = self._make_vocab(prefixes, 2, 30000)
        self.suf = self._make_vocab(suffixes, 2, 30000)
        sizes = tuple(len(v) + 2 for v in (self.word, self.pre, self.suf))
        self.title_offset = sizes[0]
        self.pre_offset = self.title_offset + sizes[0]
        self.suf_offset = self.pre_offset + sizes[1]
        self.pair_offset = self.suf_offset + sizes[2]
        self.buckets = 524288
        self.nlex = self.pair_offset + self.buckets
        x, ids = self._encode(X_train)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        self._train_lexical(ids, y)
        del ids
        self.models = []
        for width, kernel in ((128, 3), (144, 5)):
            if time.monotonic() - start > 3980:
                break
            model = _NewsNet(sizes, width, kernel).to(self.device)
            opt = torch.optim.AdamW(
                [{"params": [model.words.weight, model.prefix.weight, model.suffix.weight],
                  "lr": 0.0035},
                 {"params": [p for name, p in model.named_parameters()
                             if name not in ("words.weight", "prefix.weight", "suffix.weight")],
                  "lr": 0.0011}], weight_decay=0.012,
                fused=self.device.type == "cuda"
            )
            epochs = 16
            steps = math.ceil(len(y) / 192)
            averaged = None
            snapshots = 0
            stop = False
            for epoch in range(epochs):
                model.train()
                for j, idx in enumerate(torch.randperm(len(y), device=self.device).split(192)):
                    step = epoch * steps + j
                    fraction = step / (epochs * steps)
                    factor = min(1.0, (step + 1) / 120) * (
                        0.10 + 0.90 * (1 + math.cos(math.pi * fraction)) / 2)
                    for group, base in zip(opt.param_groups, (0.0035, 0.0011)):
                        group["lr"] = base * factor
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                        enabled=self.device.type == "cuda"):
                        logits = model(x[idx])
                    loss = F.cross_entropy(logits.float(), y[idx], label_smoothing=0.045)
                    loss.backward()
                    opt.step()
                    if j % 32 == 0:
                        if self.device.type == "cuda":
                            torch.cuda.synchronize()
                        if time.monotonic() - start > 4130:
                            stop = True
                            break
                if epoch >= 7 and not stop:
                    with torch.no_grad():
                        snapshots += 1
                        if averaged is None:
                            averaged = [p.detach().clone() for p in model.parameters()]
                        else:
                            for avg, param in zip(averaged, model.parameters()):
                                avg.lerp_(param, 1.0 / snapshots)
                if stop:
                    break
            if averaged is not None:
                with torch.no_grad():
                    for param, avg in zip(model.parameters(), averaged):
                        param.copy_(avg)
            self.models.append(model.eval())
            del opt, averaged
            if stop:
                break
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 32):
            part = X[i:i + 32]
            x, ids = self._encode(part)
            n = len(part)
            if n < 32:
                x = torch.cat((x, x[-1:].expand(32 - n, -1, -1)))
                ids = torch.cat((ids, ids[-1:].expand(32 - n, -1)))
            lexical = self.lex(ids, self.ratios[ids.long()])
            if self.models:
                neural = sum(model(x).float() for model in self.models) / len(self.models)
                scores = 0.64 * neural + 0.36 * lexical
            else:
                scores = lexical
            labels[i:i + n] = scores[:n].argmax(-1).cpu().numpy()
        return labels
