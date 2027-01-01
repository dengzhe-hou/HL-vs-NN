import math
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.utils.extmath import randomized_svd
from torch import nn
from torch.nn import functional as F


_PUNCT = str.maketrans({
    c: " " for c in
    ".,!?;:/\\|()[]{}<>\"`~@#$%^&*=+_\t\r\n-\u2013\u2014\u2026"
})


def _clean(text):
    text = text.lower().replace("\\n", " ").replace("&amp;", " and ")
    text = text.replace("&quot;", " ").replace("&#39;", "'").replace("’", "'")
    return " ".join(text.translate(_PUNCT).split()) or "emptydocument"


def _sequences(texts, vocab):
    rows = np.zeros((len(texts), 96), dtype=np.int32)
    for i, text in enumerate(texts):
        words = text.split()
        if len(words) > 96:
            words = words[:80] + words[-16:]
        rows[i, :len(words)] = [vocab.get(word, 1) for word in words]
    return rows


def _distributional_vectors(rows, size, seed):
    contexts = min(size, 10002)
    counts = sp.csr_matrix((size, contexts), dtype=np.float32)
    for start in range(0, len(rows), 2048):
        block = rows[start:start + 2048]
        rr, cc, vv = [], [], []
        for distance in (1, 2, 3, 5):
            left, right = block[:, :-distance], block[:, distance:]
            for center, neighbor in ((left, right), (right, left)):
                valid = (center > 1) & (neighbor > 1) & (neighbor < contexts)
                r = center[valid]
                rr.append(r)
                cc.append(neighbor[valid])
                vv.append(np.full(len(r), 1 / math.sqrt(distance), np.float32))
        part = sp.coo_matrix(
            (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
            shape=counts.shape
        )
        counts = counts + part.tocsr()
    dim = min(96, contexts - 1)
    if counts.nnz == 0:
        return np.zeros((size, dim), np.float32)
    column = np.maximum(np.asarray(counts.sum(axis=0)).ravel(), 1) ** 0.75
    row = np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1)
    counts.data *= column.sum()
    counts.data /= np.repeat(row, np.diff(counts.indptr))
    counts.data /= column[counts.indices]
    np.log(counts.data, out=counts.data)
    np.maximum(counts.data, 0, out=counts.data)
    counts.eliminate_zeros()
    u, s, _ = randomized_svd(counts, n_components=dim, n_iter=5,
                              random_state=seed)
    vectors = u * np.sqrt(s)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
    return np.ascontiguousarray(vectors * math.sqrt(dim), dtype=np.float32)


class _NewsEncoder(nn.Module):
    def __init__(self, vectors):
        super().__init__()
        size, width = vectors.shape
        self.semantic = nn.Embedding.from_pretrained(
            torch.from_numpy(vectors.copy()), freeze=False, padding_idx=0
        )
        self.lexical = nn.Embedding(size, 64, padding_idx=0)
        self.project = nn.Linear(width + 64, 144)
        self.context = nn.Conv1d(144, 144, 3, padding=1)
        self.norm = nn.LayerNorm(144)
        self.attention = nn.Linear(144, 1)
        self.head = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(144 * 4, 192), nn.LayerNorm(192),
            nn.GELU(), nn.Dropout(0.4), nn.Linear(192, 4)
        )

    def forward(self, ids):
        mask = ids.ne(0)
        if self.training:
            drop = torch.rand(ids.shape, device=ids.device) < 0.08
            ids = ids.masked_fill(drop & mask, 1)
        x = torch.cat((self.semantic(ids), self.lexical(ids)), dim=-1)
        x = F.gelu(self.project(F.dropout(x, 0.15, self.training)))
        x = x * mask.unsqueeze(-1)
        h = self.norm(x + F.gelu(self.context(x.transpose(1, 2)).transpose(1, 2)))
        valid = mask.unsqueeze(-1)
        mean = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        early = (h[:, :10] * valid[:, :10]).sum(1)
        early = early / valid[:, :10].sum(1).clamp_min(1)
        peak = h.masked_fill(~valid, -1e4).amax(1)
        score = self.attention(h).masked_fill(~valid, -1e4).softmax(1)
        return self.head(torch.cat((mean, early, peak, (score * h).sum(1)), dim=1))


def _ratio(counts, class_sizes):
    present = counts.sum(0)
    other = present[None, :] - counts
    other_sizes = class_sizes.sum() - class_sizes
    prior = np.log((other_sizes + 1) / (class_sizes + 1))
    ratio = np.log((counts + 0.5) / (other + 1.5)) + prior[:, None]
    ratio[:, present == 0] = 0
    return np.ascontiguousarray(np.clip(ratio.T, -5, 5), dtype=np.float32)


class _Evidence(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, 4))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, offsets, lengths, ratio):
        values = (0.35 + self.weight[ids]) * ratio[ids]
        if self.training:
            values = F.dropout(values, 0.35, True)
        prefix = torch.cat((offsets, offsets[-1:] + lengths[-1:]))
        scores = torch.segment_reduce(values, "sum", offsets=prefix)
        return scores / lengths.clamp_min(1).float().sqrt()[:, None] + self.bias


class Classifier:
    def _matrix(self, texts, fitting=False):
        if fitting:
            self.vectorizers = [
                CountVectorizer(tokenizer=str.split, token_pattern=None,
                                lowercase=False, binary=True, ngram_range=(1, 2),
                                min_df=2, max_features=480000, dtype=np.float32),
                CountVectorizer(analyzer="char_wb", lowercase=False, binary=True,
                                ngram_range=(3, 5), min_df=3, max_features=260000,
                                dtype=np.float32)
            ]
        blocks = []
        for vectorizer in self.vectorizers:
            matrix = (vectorizer.fit_transform(texts) if fitting else
                      vectorizer.transform(texts))
            blocks.append(matrix)
        matrix = sp.hstack(blocks, format="csr")
        matrix.sort_indices()
        return matrix

    def _packed(self, matrix):
        ids = torch.as_tensor(matrix.indices, dtype=torch.int32, device=self.device)
        pointers = torch.as_tensor(matrix.indptr, dtype=torch.long, device=self.device)
        return ids, pointers

    def _train_sparse(self, texts, labels, seed):
        matrix = self._matrix(texts, fitting=True)
        size = matrix.shape[1]
        rng = np.random.RandomState(seed)
        folds = np.array_split(rng.permutation(len(labels)), 5)
        counts = np.zeros((5, 4, size), np.float32)
        sizes = np.zeros((5, 4), np.float32)
        for f, fold in enumerate(folds):
            for k in range(4):
                selected = fold[labels[fold] == k]
                sizes[f, k] = len(selected)
                counts[f, k] = np.bincount(matrix[selected].indices, minlength=size)
        totals = counts.sum(0)
        population = sizes.sum(0)
        ratios = [
            torch.from_numpy(_ratio(totals - counts[f], population - sizes[f]))
            .to(self.device) for f in range(5)
        ]
        self.ratio = torch.from_numpy(_ratio(totals, population)).to(self.device)
        ids, ptr = self._packed(matrix)
        self.evidence = _Evidence(size).to(self.device)
        opt = torch.optim.AdamW(self.evidence.parameters(), lr=0.014,
                                weight_decay=0.025)
        y = torch.as_tensor(labels, device=self.device)
        for epoch in range(8):
            for group in opt.param_groups:
                group["lr"] = 0.014 * (0.3 + 0.7 * (1 + math.cos(math.pi * epoch / 8)) / 2)
            batches = []
            for f, fold in enumerate(folds):
                order = rng.permutation(fold)
                batches.extend((f, order[i:i + 256]) for i in range(0, len(order), 256))
            rng.shuffle(batches)
            for f, batch in batches:
                idx = torch.as_tensor(batch, device=self.device)
                starts = ptr[idx]
                lengths = ptr[idx + 1] - starts
                offsets = lengths.cumsum(0) - lengths
                gather = (starts - offsets).repeat_interleave(lengths)
                gather += torch.arange(gather.numel(), device=self.device)
                logits = self.evidence(ids[gather], offsets, lengths, ratios[f])
                loss = F.cross_entropy(logits, y[idx], label_smoothing=0.025)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.evidence.eval()

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        texts = [_clean(t) for t in X_train]
        self._train_sparse(texts, labels, int(seed))
        counts = Counter(w for t in texts for w in t.split())
        self.vocab = {w: i + 2 for i, (w, n) in enumerate(counts.most_common(90000))
                      if n >= 2}
        rows = _sequences(texts, self.vocab)
        vectors = _distributional_vectors(rows, len(self.vocab) + 2, int(seed))
        x = torch.from_numpy(rows).to(self.device)
        y = torch.from_numpy(labels).to(self.device)
        self.encoders = []
        for member in range(2):
            torch.manual_seed(int(seed) + 101 + member)
            model = _NewsEncoder(vectors).to(self.device)
            opt = torch.optim.AdamW([
                {"params": model.semantic.parameters(), "lr": 0.004},
                {"params": model.lexical.parameters(), "lr": 0.006},
                {"params": [p for name, p in model.named_parameters()
                            if not name.startswith(("semantic.", "lexical."))],
                 "lr": 0.0012}
            ], weight_decay=0.012)
            epochs = 13
            steps = math.ceil(len(labels) / 192)
            schedule = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=[0.004, 0.006, 0.0012], epochs=epochs,
                steps_per_epoch=steps, pct_start=0.11, div_factor=8
            )
            for _ in range(epochs):
                for idx in torch.randperm(len(y), device=self.device).split(192):
                    opt.zero_grad(set_to_none=True)
                    logits = model(x[idx])
                    loss = F.cross_entropy(logits, y[idx], label_smoothing=0.045)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    schedule.step()
            self.encoders.append(model.eval())
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 32):
            texts = [_clean(t) for t in X[i:i + 32]]
            rows = _sequences(texts, self.vocab)
            fixed = np.zeros((32, rows.shape[1]), dtype=np.int32)
            fixed[:, 0] = 1
            fixed[:len(rows)] = rows
            x = torch.from_numpy(fixed).to(self.device)
            ids, ptr = self._packed(self._matrix(texts))
            evidence = self.evidence(ids, ptr[:-1], ptr.diff(), self.ratio)
            neural = sum(model(x)[:len(rows)] for model in self.encoders)
            logits = 0.42 * evidence + 0.58 * neural / len(self.encoders)
            result[i:i + len(rows)] = logits.argmax(1).cpu().numpy()
        return result
