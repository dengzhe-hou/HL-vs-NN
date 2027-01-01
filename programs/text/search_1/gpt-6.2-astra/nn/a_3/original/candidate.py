import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from torch import nn
from torch.nn import functional as F


_SPACE = str.maketrans({c: " " for c in
                        ".,!?;:/\\|()[]{}<>\"`~@#^&*=+_\t\r\n-–—…"})
_LENGTH = 96


def _clean(text):
    text = text.lower().replace("&amp;", " and ").replace("&quot;", " ")
    text = text.replace("&#39;", "'").replace("’", "'").replace("\\n", " ")
    text = text.replace("$", " dollar ").replace("%", " percent ")
    return " ".join(text.translate(_SPACE).split()) or "emptydocument"


def _rows(texts, vocab):
    result = np.zeros((len(texts), _LENGTH), np.int32)
    for i, text in enumerate(texts):
        words = text.split()
        if len(words) > _LENGTH:
            words = words[:80] + words[-16:]
        result[i, :len(words)] = [vocab.get(w, 1) for w in words]
    return result


def _torch_sparse(a, device):
    a = a.tocsr()
    a.sort_indices()
    return torch.sparse_csr_tensor(
        torch.from_numpy(a.indptr).to(device),
        torch.from_numpy(a.indices).to(device),
        torch.from_numpy(a.data).to(device),
        size=a.shape, device=device
    )


@torch.no_grad()
def _semantic_vectors(rows, size, device):
    # Factor a word-by-document matrix and a local-context matrix jointly.
    n = len(rows)
    width = min(128, size, n)
    nctx = min(size, 10000)
    context = sp.csr_matrix((size, nctx), dtype=np.float32)
    for start in range(0, n, 2048):
        block = rows[start:start + 2048]
        centers, neighbors, weights = [], [], []
        for d in (1, 2, 3, 5):
            for a, b in ((block[:, :-d], block[:, d:]),
                         (block[:, d:], block[:, :-d])):
                valid = (a > 1) & (b > 1) & (b < nctx)
                r = a[valid]
                centers.append(r)
                neighbors.append(b[valid])
                weights.append(np.full(len(r), d ** -0.5, np.float32))
        part = sp.coo_matrix(
            (np.concatenate(weights), (np.concatenate(centers), np.concatenate(neighbors))),
            shape=context.shape
        )
        context += part.tocsr()
    col = np.maximum(1, np.asarray(context.sum(0)).ravel()) ** 0.75
    row = np.maximum(1, np.asarray(context.sum(1)).ravel())
    context.data *= col.sum()
    context.data /= np.repeat(row, np.diff(context.indptr)) * col[context.indices]
    np.log(context.data, out=context.data)
    np.maximum(context.data, 0, out=context.data)
    context.eliminate_zeros()

    docs, positions = np.nonzero(rows > 1)
    words = rows[docs, positions]
    term_doc = sp.csr_matrix(
        (np.ones(len(words), np.float32), (words, docs)), shape=(size, n)
    )
    term_doc.data = 1 + np.log(term_doc.data)
    doc_scale = np.asarray(term_doc.power(2).sum(0)).ravel().clip(1) ** -0.5
    term_doc.data *= doc_scale[term_doc.indices]

    def scaled(a):
        norm = np.sqrt(np.asarray(a.power(2).sum(1)).ravel()).clip(1e-5)
        # Partial normalization retains frequency information while allowing
        # rare entities to influence the latent dimensions.
        a.data /= np.repeat(norm ** 0.75, np.diff(a.indptr))
        a.data /= max(float(np.linalg.norm(a.data)), 1e-5)
        return a

    joint = sp.hstack((scaled(context), scaled(term_doc)), format="csr")
    a = _torch_sparse(joint, device)
    at = _torch_sparse(joint.T, device)
    rank = min(width + 24, size, joint.shape[1])
    q = torch.randn((size, rank), device=device)
    for _ in range(5):
        q = torch.linalg.qr(a @ (at @ q), mode="reduced")[0]
    b = at @ q
    _, s, vh = torch.linalg.svd(b, full_matrices=False)
    h = (q @ vh[:width].T) * s[:width].clamp_min(0).sqrt()
    h = F.normalize(h, dim=1) * math.sqrt(width)
    h[:2] = 0
    return h.contiguous()


class _Encoder(nn.Module):
    def __init__(self, vectors, contextual):
        super().__init__()
        size, dim = vectors.shape
        self.semantic = nn.Embedding.from_pretrained(vectors.clone(), freeze=False,
                                                     padding_idx=0)
        self.lexical = nn.Embedding(size, 64, padding_idx=0)
        self.project = nn.Linear(dim + 64, 144)
        self.local = nn.Conv1d(144, 144, 3, padding=1)
        self.norm = nn.LayerNorm(144)
        self.position = nn.Parameter(torch.randn(1, _LENGTH, 144) * 0.025)
        self.global_context = None
        if contextual:
            self.global_context = nn.TransformerEncoderLayer(
                144, 4, 320, dropout=0.13, activation="gelu",
                batch_first=True, norm_first=True
            )
        self.attend = nn.Linear(144, 2)
        self.head = nn.Sequential(nn.Dropout(0.32), nn.Linear(720, 224),
                                  nn.LayerNorm(224), nn.GELU(), nn.Dropout(0.40),
                                  nn.Linear(224, 4))

    def forward(self, ids):
        valid = ids.ne(0)
        if self.training:
            ids = ids.masked_fill(valid & (torch.rand(ids.shape, device=ids.device) < 0.07), 1)
        x = torch.cat((self.semantic(ids), self.lexical(ids)), -1)
        x = F.gelu(self.project(F.dropout(x, 0.15, self.training)))
        x = (x + self.position[:, :ids.size(1)]) * valid.unsqueeze(-1)
        h = self.norm(x + F.gelu(self.local(x.transpose(1, 2)).transpose(1, 2)))
        if self.global_context is not None:
            h = self.global_context(h, src_key_padding_mask=~valid)
        mask = valid.unsqueeze(-1)
        summed = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        title = (h[:, :10] * mask[:, :10]).sum(1) / mask[:, :10].sum(1).clamp_min(1)
        peak = h.masked_fill(~mask, -1e4).amax(1)
        weights = self.attend(h).masked_fill(~mask, -1e4).softmax(1)
        attended = torch.bmm(weights.transpose(1, 2), h).flatten(1)
        return self.head(torch.cat((summed, title, peak, attended), 1))


def _ratio(counts, population):
    total = counts.sum(0)
    prior = np.log((population.sum() - population + 1) / (population + 1))
    values = np.log((counts + 0.5) / (total - counts + 1.5)) + prior[:, None]
    values[:, total == 0] = 0
    return np.ascontiguousarray(values.T.clip(-5, 5), dtype=np.float32)


class _Evidence(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, 4))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, ptr, ratio):
        values = (0.35 + self.weight[ids]) * ratio[ids]
        values = F.dropout(values, 0.35, self.training)
        summed = torch.segment_reduce(values, "sum", offsets=ptr)
        return summed / ptr.diff().clamp_min(1).float().sqrt()[:, None] + self.bias


class Classifier:
    def _tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def _word_weights(self, matrix):
        matrix = matrix.copy()
        matrix.data *= self.idf[matrix.indices]
        lengths = np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel()).clip(1e-6)
        matrix.data /= np.repeat(lengths, np.diff(matrix.indptr))
        return matrix

    def _fit_sparse(self, texts, labels, seed):
        self.words = CountVectorizer(tokenizer=str.split, token_pattern=None,
                                     lowercase=False, binary=True, ngram_range=(1, 2),
                                     min_df=2, max_features=500000, dtype=np.float32)
        self.chars = CountVectorizer(analyzer="char_wb", lowercase=False, binary=True,
                                     ngram_range=(3, 5), min_df=3, max_features=260000,
                                     dtype=np.float32)
        word = self.words.fit_transform(texts).tocsr()
        df = np.bincount(word.indices, minlength=word.shape[1])
        self.idf = (np.log((len(labels) + 1) / (df + 1)) + 0.5).astype(np.float32)
        self.index = self._word_weights(word).T.tocsr()
        char = self.chars.fit_transform(texts)
        matrix = sp.hstack((word, char), format="csr")
        del word, char
        matrix.sort_indices()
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
        ratios = [self._tensor(_ratio(totals - c, population - s))
                  for c, s in zip(counts, sizes)]
        self.ratio = self._tensor(_ratio(totals, population))
        ids = self._tensor(matrix.indices)
        ptr = self._tensor(matrix.indptr.astype(np.int64))
        del counts, matrix
        self.evidence = _Evidence(size).to(self.device)
        opt = torch.optim.AdamW(self.evidence.parameters(), lr=0.014,
                                weight_decay=0.025, fused=self.device.type == "cuda")
        y = self._tensor(labels)
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.014 * (0.65 + 0.35 * math.cos(math.pi * epoch / 8))
            batches = []
            for f, fold in enumerate(folds):
                order = rng.permutation(fold)
                batches.extend((f, order[i:i + 256]) for i in range(0, len(order), 256))
            rng.shuffle(batches)
            for f, batch in batches:
                idx = self._tensor(batch)
                starts = ptr[idx]
                lengths = ptr[idx + 1] - starts
                ends = lengths.cumsum(0)
                gather = (starts - ends + lengths).repeat_interleave(lengths)
                gather += torch.arange(gather.numel(), device=self.device)
                offsets = F.pad(ends, (1, 0))
                loss = F.cross_entropy(self.evidence(ids[gather], offsets, ratios[f]),
                                       y[idx], label_smoothing=0.025)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.evidence.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            cap = min(40 * 2**30, torch.cuda.mem_get_info()[0] - 4 * 2**30)
            torch.cuda.set_per_process_memory_fraction(min(1.0, cap / props.total_memory))
        texts = [_clean(t) for t in X_train]
        self.labels = np.array(y_train, dtype=np.int64, copy=True)
        self._fit_sparse(texts, self.labels, int(seed))
        freq = Counter(w for t in texts for w in t.split())
        self.vocab = {w: i + 2 for i, (w, n) in enumerate(freq.most_common(100000))
                      if n >= 2}
        rows = _rows(texts, self.vocab)
        vectors = _semantic_vectors(rows, len(self.vocab) + 2, self.device)
        x = self._tensor(rows)
        y = self._tensor(self.labels)
        self.encoders = []
        torch.set_float32_matmul_precision("high")
        for member in range(2):
            now = time.monotonic()
            remaining = start + 4140 - now
            if remaining < 20:
                break
            deadline = now + remaining * (0.46 if member == 0 else 1.0)
            torch.manual_seed(int(seed) + 101 + member)
            model = _Encoder(vectors, contextual=bool(member)).to(self.device)
            groups = [
                {"params": model.semantic.parameters()},
                {"params": model.lexical.parameters()},
                {"params": [p for name, p in model.named_parameters()
                            if not name.startswith(("semantic.", "lexical."))]}
            ]
            rates = [0.003, 0.0055, 0.0012 if member == 0 else 0.00085]
            opt = torch.optim.AdamW(groups, weight_decay=0.015,
                                    fused=self.device.type == "cuda")
            batch_size = 192
            steps = math.ceil(len(y) / batch_size)
            epochs = 14
            iteration = 0
            for epoch in range(epochs):
                for idx in torch.randperm(len(y), device=self.device).split(batch_size):
                    progress = max(iteration / (steps * epochs),
                                   (time.monotonic() - now) / (deadline - now))
                    if progress >= 1:
                        break
                    scale = (0.12 + 0.88 * progress / 0.08 if progress < 0.08 else
                             0.04 + 0.96 * (1 + math.cos(math.pi * (progress - 0.08) / 0.92)) / 2)
                    for group, rate in zip(opt.param_groups, rates):
                        group["lr"] = scale * rate
                    opt.zero_grad(set_to_none=True)
                    scores = model(x[idx])
                    loss = F.cross_entropy(scores, y[idx], label_smoothing=0.045)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    iteration += 1
                    if iteration % 32 == 0 and self.device.type == "cuda":
                        torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    break
            if iteration:
                self.encoders.append(model.eval())
        return self

    def _nearby(self, word):
        similarities = (self._word_weights(word) @ self.index).tocsr()
        result = np.zeros((word.shape[0], 4), np.float32)
        for i in range(word.shape[0]):
            lo, hi = similarities.indptr[i:i + 2]
            scores = similarities.data[lo:hi]
            if not len(scores):
                continue
            n = min(40, len(scores))
            top = np.argpartition(scores, len(scores) - n)[-n:]
            best = scores[top].max()
            weights = (scores[top] / best) ** 6
            votes = np.bincount(self.labels[similarities.indices[lo:hi][top]],
                                weights=weights, minlength=4)
            probs = (votes / votes.sum() + 0.025) / 1.1
            strength = np.clip(2.5 * (best - 0.15), 0.0, 2.0)
            result[i] = np.log(probs) * strength
        return result

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            texts = [_clean(t) for t in X[i:i + 16]]
            word = self.words.transform(texts)
            mat = sp.hstack((word, self.chars.transform(texts)), format="csr")
            mat.sort_indices()
            evidence = self.evidence(self._tensor(mat.indices),
                                     self._tensor(mat.indptr.astype(np.int64)), self.ratio)
            logits = evidence
            if self.encoders:
                rows = np.zeros((16, _LENGTH), np.int32)
                rows[:, 0] = 1
                rows[:len(texts)] = _rows(texts, self.vocab)
                x = self._tensor(rows)
                neural = sum(model(x)[:len(texts)] for model in self.encoders)
                logits = 0.39 * evidence + (0.61 / len(self.encoders)) * neural
            scores = logits.cpu().numpy() + self._nearby(word)
            result[i:i + len(texts)] = scores.argmax(axis=1)
        return result
