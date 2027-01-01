import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_PUNCT = str.maketrans({
    c: " " for c in
    ".,!?;:\"()[]{}<>/\\|~`@#$%^&*+=_-'\t\r\n"
    "“”‘’—–…•"
})
_LENGTH = 96


def _tokens(text):
    text = text.lower()
    for source, replacement in (
        ("&amp;", " and "), ("&quot;", " "), ("&lt;", " "),
        ("&gt;", " "), ("&#39;", "'"), ("&apos;", "'"),
        ("\\n", " "), ("\\t", " "),
    ):
        text = text.replace(source, replacement)
    words = text.translate(_PUNCT).split()[:_LENGTH]
    return [
        ("<year>" if len(w) == 4 else "<num>") if w.isdecimal() else w
        for w in words
    ] or ["<empty>"]


def _stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        root = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        root = w[:-2]
    elif len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    else:
        return w
    if len(root) > 2 and root[-1] == root[-2] and root[-1] not in "lsz":
        root = root[:-1]
    return root


def _vocab(count, minimum, maximum):
    return {
        key: i + 2 for i, (key, n) in enumerate(count.most_common(maximum))
        if n >= minimum
    }


class _NewsNet(nn.Module):
    def __init__(self, sizes, width, dropout):
        super().__init__()
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.root = nn.Embedding(sizes[1], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[2], width, padding_idx=0)
        self.suffix = nn.Embedding(sizes[3], width, padding_idx=0)
        self.position = nn.Parameter(torch.zeros(1, _LENGTH, width))
        self.conv1 = nn.Conv1d(width, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, padding=2, dilation=2)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 4)
        self.hidden = nn.Linear(7 * width, 192)
        self.out = nn.Linear(192, 4)
        self.drop = nn.Dropout(dropout)
        self.nb = nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            self.nb.weight.copy_(torch.cat((torch.eye(4), torch.eye(4)), 1) * 0.5)
            for table in (self.word, self.root, self.prefix, self.suffix):
                nn.init.normal_(table.weight, std=0.12)
                table.weight[0].zero_()

    def forward(self, ids, evidence):
        words, roots, prefixes, suffixes, _ = ids.unbind(-1)
        mask = words.ne(0)
        active = mask.unsqueeze(-1)
        x = (self.word(words) + self.root(roots) +
             0.65 * (self.prefix(prefixes) + self.suffix(suffixes)))
        x = self.drop(x + self.position) * active
        h = F.gelu(self.conv1(x.transpose(1, 2)).transpose(1, 2)) + x
        h = h * active
        h = self.norm(h + F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2)))
        weights = self.attention(h).masked_fill(~active, -10000)
        pooled = torch.bmm(weights.softmax(1).transpose(1, 2), h).flatten(1)
        count = mask.sum(1, keepdim=True).clamp_min(1)
        mean = (h * active).sum(1) / count
        lead = (h[:, :10] * active[:, :10]).sum(1) / count.clamp_max(10)
        peak = h.masked_fill(~active, -10000).amax(1)
        features = torch.cat((pooled, mean, lead, peak), 1)
        logits = self.out(self.drop(F.gelu(self.hidden(self.drop(features)))))
        return logits + self.nb(evidence)


class Classifier:
    def _make_vocab(self, texts):
        counts = Counter()
        pairs = Counter()
        for text in texts:
            words = _tokens(text)
            counts.update(words)
            roots = [_stem(w) for w in words]
            pairs.update(zip(roots, roots[1:]))
        roots = Counter()
        prefixes = Counter()
        suffixes = Counter()
        for w, n in counts.items():
            roots[_stem(w)] += n
            prefixes[w[:4]] += n
            suffixes[w[-4:]] += n
        self.maps = (
            _vocab(counts, 2, 110000), _vocab(roots, 2, 100000),
            _vocab(prefixes, 2, 40000), _vocab(suffixes, 2, 40000),
            _vocab(pairs, 2, 320000),
        )
        self.sizes = [len(v) + 2 for v in self.maps]

    def _encode(self, texts):
        word, root, prefix, suffix, pair = self.maps
        data = np.zeros((len(texts), _LENGTH, 5), dtype=np.int32)
        for i, text in enumerate(texts):
            words = _tokens(text)
            roots = [_stem(w) for w in words]
            n = len(words)
            data[i, :n, 0] = [word.get(w, 1) for w in words]
            data[i, :n, 1] = [root.get(w, 1) for w in roots]
            data[i, :n, 2] = [prefix.get(w[:4], 1) for w in words]
            data[i, :n, 3] = [suffix.get(w[-4:], 1) for w in words]
            data[i, 1:n, 4] = [pair.get(p, 1) for p in zip(roots, roots[1:])]
        return torch.from_numpy(data).to(self.device)

    def _ratios(self, totals, priors):
        result = []
        for table in totals:
            others = table.sum(1, keepdim=True) - table
            scale = priors / (priors.sum() - priors).clamp_min(1)
            ratios = ((table + 1.25) / (others * scale + 1.25)).log()
            ratios[:2].zero_()
            result.append(ratios)
        return result

    def _evidence(self, ids, ratios):
        length = ids[:, :, 0].ne(0).sum(1, keepdim=True).float().sqrt()
        parts = []
        for column, ratio in zip((1, 4), ratios):
            values = F.embedding(ids[:, :, column], ratio)
            parts.append((values.sum(1) + 0.5 * values[:, :10].sum(1)) / length)
        return torch.cat(parts, 1)

    def _fit_evidence(self, x, y):
        n = len(y)
        folds = torch.randperm(n, device=self.device).tensor_split(5)
        totals = []
        for indices in folds:
            tables = []
            for column in (1, 4):
                size = self.sizes[column]
                table = torch.zeros(size * 4, device=self.device)
                for chunk in indices.split(1024):
                    keys = x[chunk, :, column].long() * 4 + y[chunk, None]
                    table += torch.bincount(keys.flatten(), minlength=size * 4)
                tables.append(table.view(size, 4))
            totals.append(tables)
        full = [sum(t[j] for t in totals) for j in range(2)]
        priors = torch.bincount(y, minlength=4).float()
        evidence = torch.empty(n, 8, device=self.device)
        for indices, held in zip(folds, totals):
            ratios = self._ratios(
                [a - b for a, b in zip(full, held)],
                priors - torch.bincount(y[indices], minlength=4),
            )
            for chunk in indices.split(512):
                evidence[chunk] = self._evidence(x[chunk], ratios)
        self.ratios = self._ratios([t * 0.8 for t in full], priors)
        return evidence

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.89, self.device.index if self.device.index is not None else torch.cuda.current_device())
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self._make_vocab(X_train)
        x = self._encode(X_train)
        labels = np.array(y_train, dtype=np.int64, order="C", copy=True)
        y = torch.from_numpy(labels).to(self.device)
        evidence = self._fit_evidence(x, y)
        self.models = []
        batch_size = 192
        steps = math.ceil(len(y) / batch_size)
        deadline = started + 4120
        for width, dropout in ((128, 0.35), (160, 0.4), (128, 0.4)):
            if self.models and time.monotonic() + 100 > deadline:
                break
            model = _NewsNet(self.sizes, width, dropout).to(self.device)
            embedding_params = [
                module.weight for module in
                (model.word, model.root, model.prefix, model.suffix)
            ]
            embedding_ids = {id(p) for p in embedding_params}
            dense_params = [p for p in model.parameters() if id(p) not in embedding_ids]
            optimizer = torch.optim.AdamW(
                [{"params": embedding_params}, {"params": dense_params}],
                lr=0.001, weight_decay=0.012, fused=self.device.type == "cuda",
            )
            epochs = 12
            step = 0
            for epoch in range(epochs):
                model.train()
                for idx in torch.randperm(len(y), device=self.device).split(batch_size):
                    factor = min(1.0, (step + 1) / max(1, steps // 3))
                    factor *= 0.08 + 0.92 * (1 + math.cos(math.pi * step / (epochs * steps))) / 2
                    optimizer.param_groups[0]["lr"] = 0.0025 * factor
                    optimizer.param_groups[1]["lr"] = 0.00085 * factor
                    ids = x[idx]
                    if epoch < epochs - 2:
                        missing = torch.rand(ids.shape[:2], device=self.device) < 0.08
                        ids[:, :, :2].masked_fill_(
                            (missing & ids[:, :, 0].ne(0)).unsqueeze(-1), 1
                        )
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(ids, evidence[idx])
                    loss = F.cross_entropy(logits, y[idx], label_smoothing=0.035)
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step % 32 == 0:
                        if self.device.type == "cuda":
                            torch.cuda.synchronize()
                        if time.monotonic() >= deadline:
                            break
                if time.monotonic() >= deadline:
                    break
            if not self.models or step >= 3 * steps:
                self.models.append(model.eval())
            del optimizer
            if time.monotonic() >= deadline:
                break
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        batch_size = 32
        for start in range(0, len(X), batch_size):
            ids = self._encode(X[start:start + batch_size])
            n = ids.shape[0]
            if n < batch_size:
                ids = torch.cat((ids, ids[:1].expand(batch_size - n, -1, -1)), 0)
            evidence = self._evidence(ids, self.ratios)
            logits = self.models[0](ids, evidence)
            for model in self.models[1:]:
                logits += model(ids, evidence)
            result[start:start + n] = logits[:n].argmax(1).cpu().numpy()
        return result
