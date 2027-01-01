import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


_PUNCT = str.maketrans({c: " " for c in
                        ".,!?;:\"()[]{}<>|/\\=*+~`_^@#$%&-—–…“”•\t\r\n"})
_DIGITS = str.maketrans("0123456789", "0000000000")
_LENGTH = 96
_FEATURES = 4 * _LENGTH + 12


def _words(text):
    text = (text.lower().replace("&amp;", " and ").replace("&quot;", " ")
            .replace("&#39;", "'").replace("’", "'").replace("&lt;", " ")
            .replace("&gt;", " ").replace("\\n", " "))
    words = text.translate(_PUNCT).split()
    if len(words) > _LENGTH:
        words = words[:80] + words[-16:]
    return words or ["<empty>"]


def _vocabulary(counts, limit, minimum):
    return {word: i + 2 for i, (word, count) in enumerate(counts.most_common(limit))
            if count >= minimum}


class _Encoder(nn.Module):
    def __init__(self, sizes, width, kernel):
        super().__init__()
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], 32, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], 32, padding_idx=0)
        self.project = nn.Linear(64, width, bias=False)
        self.position = nn.Parameter(torch.randn(_LENGTH, width) * 0.02)
        self.input_norm = nn.LayerNorm(width)
        self.conv1 = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 4)
        self.dropout = nn.Dropout(0.18)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 5), nn.Dropout(0.32),
            nn.Linear(width * 5, 192), nn.GELU(), nn.Dropout(0.32),
            nn.Linear(192, 4)
        )
        for table in (self.word, self.prefix, self.suffix):
            nn.init.normal_(table.weight, std=0.09)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, x):
        word, prefix, suffix = x.unbind(-1)
        valid = word.ne(0).unsqueeze(-1)
        if self.training:
            drop = torch.rand(word.shape, device=x.device) < 0.055
            word = word.masked_fill(drop & word.gt(1), 1)
        h = self.word(word) + self.project(torch.cat((self.prefix(prefix),
                                                     self.suffix(suffix)), -1))
        h = self.input_norm(h + self.position[:x.shape[1]]) * valid
        z = self.conv1(self.dropout(h).transpose(1, 2)).transpose(1, 2)
        z = self.norm1(h + F.gelu(z)) * valid
        v = self.conv2(self.dropout(z).transpose(1, 2)).transpose(1, 2)
        v = self.norm2(z + F.gelu(v)) * valid
        att = self.attention(v).float().masked_fill(~valid, -1e4).softmax(1)
        pooled = (att.unsqueeze(-1) * v.reshape(*v.shape[:2], 4, -1)).sum(1).flatten(1)
        title = valid[:, :10]
        return self.head(torch.cat((
            h.sum(1) / valid.sum(1).clamp_min(1),
            z.masked_fill(~valid, -1e4).amax(1),
            v.masked_fill(~valid, -1e4).amax(1),
            v[:, :10].masked_fill(~title, -1e4).amax(1), pooled
        ), -1))


class _Lexical(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.scale = nn.Embedding(size, 4, padding_idx=0)
        nn.init.constant_(self.scale.weight, 0.45)
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, x, ratio):
        return (self.scale(x) * ratio).sum(1) / x.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt() + self.bias


class Classifier:
    def _encode(self, texts):
        dense = np.zeros((len(texts), _LENGTH, 3), np.int32)
        lexical = np.zeros((len(texts), _FEATURES), np.int32)
        cache = {}
        for i, text in enumerate(texts):
            rows = []
            features = []
            previous = 0
            for j, token in enumerate(_words(text)):
                record = cache.get(token)
                if record is None:
                    normalized = token.translate(_DIGITS)
                    record = (self.word.get(normalized, 1),
                              self.prefix.get(normalized[:4], 1),
                              self.suffix.get(normalized[-4:], 1))
                    cache[token] = record
                w, p, s = record
                rows.append(record)
                if w > 1:
                    features.append(w)
                    if j < 12:
                        features.append(self.title_offset + w)
                    if previous > 1:
                        pair = ((previous * 1000003) ^ (w * 91771)) % self.buckets
                        features.append(self.pair_offset + pair)
                if p > 1:
                    features.append(self.prefix_offset + p)
                if s > 1:
                    features.append(self.suffix_offset + s)
                previous = w
            dense[i, :len(rows)] = rows
            unique = list(dict.fromkeys(features))
            lexical[i, :len(unique)] = unique
        return dense, lexical

    def _sparse_rows(self, ids):
        lengths = np.count_nonzero(ids, axis=1)
        indptr = np.empty(len(ids) + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(lengths, out=indptr[1:])
        columns = ids[ids != 0]
        values = self.idf[columns]
        matrix = sp.csr_matrix((values, columns, indptr), shape=(len(ids), self.nlex))
        matrix.sort_indices()
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        matrix.data *= np.repeat(1.0 / np.maximum(norms, 1e-8), lengths)
        return matrix

    def _build_index(self, ids, labels):
        frequency = np.zeros(self.nlex, dtype=np.int32)
        for start in range(0, len(ids), 2048):
            part = ids[start:start + 2048]
            np.add.at(frequency, part[part != 0], 1)
        self.idf = np.log1p(len(ids) / (frequency.astype(np.float32) + 1.0))
        self.idf[self.title_offset:self.prefix_offset] *= 0.74
        self.idf[self.prefix_offset:self.pair_offset] *= 0.38
        self.idf[self.pair_offset:] *= 0.58
        parts = [self._sparse_rows(ids[start:start + 2048])
                 for start in range(0, len(ids), 2048)]
        self.index = sp.vstack(parts, format="csr").T.tocsr()
        self.targets = np.array(labels, dtype=np.int64, copy=True)

    def _neighbor_adjustment(self, ids):
        similarities = (self._sparse_rows(ids) @ self.index).toarray()
        k = min(48, len(self.targets))
        nearest = np.argpartition(similarities, -k, axis=1)[:, -k:]
        sim = np.take_along_axis(similarities, nearest, axis=1)
        weights = sim.astype(np.float64) ** 5
        labels = self.targets[nearest]
        votes = np.stack([(weights * (labels == c)).sum(axis=1) for c in range(4)], axis=1)
        peak = sim.max(axis=1, keepdims=True)
        prior = 0.004 + 0.035 * votes.sum(axis=1, keepdims=True)
        evidence = np.log(votes + prior)
        strength = np.clip((peak - 0.10) * 1.45, 0, 1.15)
        return strength * (evidence - evidence.mean(axis=1, keepdims=True))

    def _ratios(self, counts, total):
        odds = (total.sum() - total).clamp_min(1) / total.clamp_min(1)
        other = counts.sum(1, keepdim=True) - counts
        return ((counts + 1) / (other / odds + 1)).log().clamp(-5, 5)

    def _train_lexical(self, ids, y):
        folds = torch.randperm(len(y), device=self.device).tensor_split(4)
        assignment = torch.empty_like(y)
        counts, totals = [], []
        for j, fold in enumerate(folds):
            assignment[fold] = j
            flat = torch.zeros(self.nlex * 4, device=self.device)
            for idx in fold.split(512):
                keys = (ids[idx].long() * 4 + y[idx, None]).flatten()
                flat.scatter_add_(0, keys, torch.ones_like(keys, dtype=flat.dtype))
            flat[:4].zero_()
            counts.append(flat.view(-1, 4))
            totals.append(torch.bincount(y[fold], minlength=4).float())
        full, total = sum(counts), sum(totals)
        self.ratios = self._ratios(full, total)
        tables = torch.stack([self._ratios(full - c, total - t)
                              for c, t in zip(counts, totals)])
        self.lex = _Lexical(self.nlex).to(self.device)
        opt = torch.optim.AdamW(self.lex.parameters(), lr=0.014, weight_decay=0.025,
                                fused=self.cuda)
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.014 * (0.65 + 0.35 * math.cos(math.pi * epoch / 8))
            for idx in torch.randperm(len(y), device=self.device).split(512):
                batch = ids[idx]
                logits = self.lex(batch, tables[assignment[idx, None], batch.long()])
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(logits, y[idx], label_smoothing=0.035).backward()
                opt.step()
        self.lex.eval()

    def _train_encoder(self, x, y, width, kernel, deadline):
        model = _Encoder(self.sizes, width, kernel).to(self.device)
        embeddings = [model.word.weight, model.prefix.weight, model.suffix.weight]
        rest = [p for p in model.parameters() if all(p is not e for e in embeddings)]
        opt = torch.optim.AdamW([{"params": embeddings}, {"params": rest}],
                                lr=0.001, weight_decay=0.012, fused=self.cuda)
        batch = 192
        steps = math.ceil(len(y) / batch)
        epochs = 16
        average = None
        snapshots = 0
        completed = 0
        for epoch in range(epochs):
            for j, idx in enumerate(torch.randperm(len(y), device=self.device).split(batch)):
                step = epoch * steps + j
                rate = min(1., (step + 1) / 100) * (
                    0.55 + 0.45 * math.cos(math.pi * step / (epochs * steps)))
                for group, base in zip(opt.param_groups, (0.0035, 0.0011)):
                    group["lr"] = base * rate
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.cuda):
                    logits = model(x[idx])
                F.cross_entropy(logits.float(), y[idx], label_smoothing=0.04).backward()
                opt.step()
                if j % 32 == 0:
                    if self.cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            else:
                completed += 1
                if completed >= 7:
                    with torch.no_grad():
                        snapshots += 1
                        if average is None:
                            average = [p.detach().clone() for p in model.parameters()]
                        else:
                            for avg, p in zip(average, model.parameters()):
                                avg.lerp_(p, 1.0 / snapshots)
                continue
            break
        if average is not None:
            with torch.no_grad():
                for p, avg in zip(model.parameters(), average):
                    p.copy_(avg)
        if completed >= 2:
            self.models.append(model.eval())

    def fit(self, X_train, y_train, seed):
        deadline = time.monotonic() + 4130
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        if self.cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        counts = Counter()
        for text in X_train:
            counts.update(w.translate(_DIGITS) for w in _words(text))
        prefixes, suffixes = Counter(), Counter()
        for w, count in counts.items():
            prefixes[w[:4]] += count
            suffixes[w[-4:]] += count
        self.word = _vocabulary(counts, 130000, 1)
        self.prefix = _vocabulary(prefixes, 30000, 2)
        self.suffix = _vocabulary(suffixes, 30000, 2)
        del counts, prefixes, suffixes
        self.sizes = tuple(len(v) + 2 for v in (self.word, self.prefix, self.suffix))
        self.title_offset = self.sizes[0]
        self.prefix_offset = self.title_offset + self.sizes[0]
        self.suffix_offset = self.prefix_offset + self.sizes[1]
        self.pair_offset = self.suffix_offset + self.sizes[2]
        self.buckets = 1048576
        self.nlex = self.pair_offset + self.buckets
        dense, lexical = self._encode(X_train)
        self._build_index(lexical, y_train)
        x = torch.as_tensor(dense, device=self.device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        ids = torch.as_tensor(lexical, device=self.device)
        del dense, lexical
        self._train_lexical(ids, y)
        del ids
        self.models = []
        now = time.monotonic()
        self._train_encoder(x, y, 128, 3, now + 0.54 * (deadline - now))
        if time.monotonic() < deadline - 40:
            self._train_encoder(x, y, 144, 5, deadline)
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 16):
            dense, lexical = self._encode(X[start:start + 16])
            n = len(dense)
            adjustment = self._neighbor_adjustment(lexical)
            x = torch.as_tensor(dense, device=self.device)
            ids = torch.as_tensor(lexical, device=self.device)
            if n < 16:
                x = torch.cat((x, x[-1:].expand(16 - n, -1, -1)))
                ids = torch.cat((ids, ids[-1:].expand(16 - n, -1)))
            scores = self.lex(ids, self.ratios[ids.long()])
            if self.models:
                neural = sum(model(x).float() for model in self.models) / len(self.models)
                scores = 0.66 * neural + 0.34 * scores
            labels[start:start + n] = (scores[:n].cpu().numpy() + adjustment).argmax(axis=1)
        return labels
