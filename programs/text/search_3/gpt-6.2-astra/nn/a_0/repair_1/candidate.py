import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F


def _clean(text):
    return (text.lower().replace("&amp;", "&").replace("&quot;", '"')
            .replace("&#39;", "'").replace("&#36;", "$").replace("&lt;", "<")
            .replace("&gt;", ">").replace("\\", " "))


def _tensor(array, device):
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


class _Lexical(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.scale = nn.Embedding(n, 4)
        nn.init.constant_(self.scale.weight, 0.55)
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, offsets, ratios):
        values = self.scale(ids) * ratios[ids]
        rows = torch.arange(len(ids), device=ids.device)
        pooled = F.embedding_bag(rows, values, offsets, mode="sum",
                                 include_last_offset=True)
        size = (offsets[1:] - offsets[:-1]).float().clamp_min(1)
        return pooled * size.rsqrt()[:, None] + self.bias


class _Reader(nn.Module):
    def __init__(self, sizes, semantic, variant):
        super().__init__()
        width = 128
        self.variant = variant
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], 48, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], 48, padding_idx=0)
        self.affix = nn.Linear(96, width, bias=False)
        self.semantic = nn.Embedding.from_pretrained(semantic, freeze=True,
                                                     padding_idx=0)
        self.project = nn.Linear(semantic.shape[1], width, bias=False)
        self.position = nn.Embedding(96, width)
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, 192, 3, padding=1)
        self.skip = nn.Linear(width, 192)
        self.refine = nn.Conv1d(192, 192, 3, padding=2, dilation=2)
        self.norm2 = nn.LayerNorm(192)
        if variant:
            self.attn = nn.MultiheadAttention(192, 4, dropout=0.08,
                                              batch_first=True)
            self.norm3 = nn.LayerNorm(192)
        self.gate = nn.Linear(192, 2)
        self.output = nn.Sequential(nn.Dropout(0.32), nn.Linear(768, 192),
                                    nn.LayerNorm(192), nn.GELU(),
                                    nn.Dropout(0.35), nn.Linear(192, 4))
        for emb in (self.word, self.prefix, self.suffix):
            nn.init.normal_(emb.weight, std=0.12)
            with torch.no_grad():
                emb.weight[0].zero_()
        nn.init.normal_(self.position.weight, std=0.025)

    def forward(self, x):
        words, pre, suf = x.unbind(-1)
        valid = words.ne(0)
        mask = valid.unsqueeze(-1)
        lexical = words
        if self.training:
            drop = torch.rand(words.shape, device=x.device) < 0.10
            lexical = words.masked_fill(drop & valid, 1)
        morph = self.affix(torch.cat((self.prefix(pre), self.suffix(suf)), -1))
        h = self.word(lexical) + morph + self.project(self.semantic(words))
        h = self.norm(h + self.position.weight[:x.shape[1]])
        h = F.dropout(h, 0.18, self.training) * mask
        z = F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2) + self.skip(h))
        z = z * mask
        h = self.norm2(z + self.refine(z.transpose(1, 2)).transpose(1, 2))
        if self.variant:
            q = self.attn(h, h, h, key_padding_mask=~valid, need_weights=False)[0]
            h = self.norm3(h + q)
        peak = h.masked_fill(~mask, -10000).amax(1)
        mean = (h * mask).sum(1) / mask.sum(1)
        gate = self.gate(h).masked_fill(~mask, -10000).softmax(1)
        attended = torch.bmm(gate.transpose(1, 2), h).flatten(1)
        return self.output(torch.cat((peak, mean, attended), 1))


class Classifier:
    def _words(self, text):
        words = self.tokenize(text)
        if len(words) > 96:
            words = words[:80] + words[-16:]
        return words or ["<empty>"]

    def _vocabulary(self, texts):
        counts = Counter()
        for text in texts:
            counts.update(self._words(text))
        pre, suf = Counter(), Counter()
        for word, count in counts.items():
            pre[word[:4]] += count
            suf[word[-4:]] += count
        self.vocabs = [
            {t: i + 2 for i, (t, _) in enumerate(
                (item for item in counter.most_common() if item[1] >= 2))}
            for counter in (counts, pre, suf)
        ]

    def _encode(self, texts):
        out = np.zeros((len(texts), 96, 3), np.int32)
        words, pre, suf = self.vocabs
        for i, text in enumerate(texts):
            tokens = self._words(text)
            out[i, :len(tokens)] = [(words.get(w, 1), pre.get(w[:4], 1),
                                     suf.get(w[-4:], 1)) for w in tokens]
        return out

    def _semantics(self, encoded):
        # Context counts from short passages preserve local word associations.
        blocks = encoded[:, :, 0].reshape(-1, 12)
        rows, cols = np.nonzero(blocks > 1)
        ids = blocks[rows, cols]
        vocab = len(self.vocabs[0]) + 2
        passages = sp.coo_matrix((np.ones(ids.size, np.float32), (rows, ids)),
                                 shape=(len(blocks), vocab)).tocsr()
        passages.data.fill(1)
        num_contexts = min(vocab, 16000)
        context = passages[:, :num_contexts]
        co = (passages.T.tocsr() @ context).tocsr()
        co.setdiag(0)
        co.eliminate_zeros()
        co.sort_indices()
        freq = np.asarray(co.sum(axis=0)).ravel().clip(1) ** 0.75
        rowsum = np.asarray(co.sum(axis=1)).ravel().clip(1)
        for start in range(0, vocab, 2048):
            stop = min(vocab, start + 2048)
            lo, hi = co.indptr[[start, stop]]
            row_mass = np.repeat(rowsum[start:stop], np.diff(co.indptr[start:stop + 1]))
            values = co.data[lo:hi]
            count_weight = values / (values + 3)
            values[:] = count_weight * np.maximum(
                0, np.log(values * freq.sum() / (row_mass * freq[co.indices[lo:hi]])))
        co.eliminate_zeros()

        def sparse_tensor(mat):
            return torch.sparse_csr_tensor(_tensor(mat.indptr, self.device),
                                           _tensor(mat.indices, self.device),
                                           _tensor(mat.data, self.device),
                                           size=mat.shape, device=self.device)

        a = sparse_tensor(co)
        at = sparse_tensor(co.T.tocsr())
        dimension = min(144, *co.shape)
        omega = torch.randn(num_contexts, dimension, device=self.device)
        q = torch.linalg.qr(a @ omega, mode="reduced").Q
        for _ in range(3):
            z = torch.linalg.qr(at @ q, mode="reduced").Q
            q = torch.linalg.qr(a @ z, mode="reduced").Q
        b = (at @ q).T.contiguous()
        u, s, _ = torch.linalg.svd(b, full_matrices=False)
        d = min(128, dimension)
        vectors = (q @ u[:, :d]) * s[:d].sqrt()
        vectors = F.normalize(vectors, dim=1) * 4
        vectors[:2].zero_()
        return vectors.detach()

    def _index_articles(self, matrix, df, labels):
        self.idf = np.log((1 + len(labels)) / (1 + df)).astype(np.float32)
        # Store postings for close training articles in normalized TF-IDF space.
        scaled = matrix.copy()
        scaled.data *= self.idf[scaled.indices]
        normalize(scaled, copy=False)
        self.postings = scaled.T.tocsr()
        self.article_labels = labels.copy()

    def _nearby(self, matrix):
        query = matrix.copy()
        query.data *= self.idf[query.indices]
        normalize(query, copy=False)
        similarity = (query @ self.postings).tocsr()
        correction = np.zeros((matrix.shape[0], 4), dtype=np.float32)
        for row in range(matrix.shape[0]):
            lo, hi = similarity.indptr[row:row + 2]
            vals = similarity.data[lo:hi]
            if not len(vals):
                continue
            best = float(vals.max())
            threshold = max(0.13, best * 0.56)
            use = vals >= threshold
            if not use.any():
                continue
            weights = vals[use] ** 6
            votes = np.bincount(self.article_labels[similarity.indices[lo:hi][use]],
                                weights=weights, minlength=4)
            votes /= max(votes.sum(), 1e-15)
            strength = min(5.0, max(0.0, (best - 0.15) * 6))
            correction[row] = strength * votes
        return correction

    def _fit_lexical(self, vec, texts, labels, rng, deadline, articles):
        matrix = vec.transform(texts)
        matrix.sort_indices()
        n, p = matrix.shape
        folds = np.empty(n, dtype=np.int8)
        folds[rng.permutation(n)] = np.arange(n) % 5
        total = np.zeros((p, 4), np.float32)
        held = []
        for fold in range(5):
            counts = np.empty_like(total)
            for k in range(4):
                group = matrix[(labels == k) & (folds == fold)]
                counts[:, k] = np.bincount(group.indices, minlength=p)
            total += counts
            held.append(counts)
        del group
        if articles:
            self._index_articles(matrix, total.sum(1), labels)

        def ratios(counts, sizes):
            outside = counts.sum(1, keepdims=True) - counts
            prior = ((sizes + 1) / (sizes.sum() - sizes + 1)).astype(np.float32)
            values = np.log((counts + 1.0) / (outside * prior + 1.0))
            values *= np.minimum(1.0, counts.sum(1, keepdims=True) / 3)
            return _tensor(values, self.device)

        tables = [ratios(total - held[f], np.bincount(labels[folds != f], minlength=4))
                  for f in range(5)]
        del held
        full = ratios(total, np.bincount(labels, minlength=4))
        net = _Lexical(p).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.025)
        batch = 384
        groups = [np.flatnonzero(folds == f) for f in range(5)]
        for epoch in range(12):
            if time.monotonic() >= deadline:
                break
            batches = []
            for f, group in enumerate(groups):
                order = rng.permutation(group)
                batches.extend((f, order[j:j + batch]) for j in range(0, len(order), batch))
            rng.shuffle(batches)
            opt.param_groups[0]["lr"] = 0.002 + 0.010 * (1 + math.cos(epoch * math.pi / 12)) / 2
            for j, (f, rows) in enumerate(batches):
                if j % 16 == 0 and time.monotonic() >= deadline:
                    break
                part = matrix[rows]
                ids = _tensor(part.indices, self.device).long()
                offsets = _tensor(part.indptr, self.device).long()
                logits = net(ids, offsets, tables[f])
                loss = F.cross_entropy(logits, _tensor(labels[rows], self.device),
                                       label_smoothing=0.04)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        weights = (net.scale.weight.detach() * full).cpu().numpy()
        return vec, weights, net.bias.detach().cpu().numpy()

    def fit(self, X_train, y_train, seed=0):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(36 * 1024**3, total - 4 * 1024**3) / total, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        texts = [_clean(t) for t in X_train]
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        pattern = r"(?u)[^\W_]+(?:'[^\W_]+)?|[$%]"
        self.tokenize = CountVectorizer(token_pattern=pattern).build_tokenizer()
        common = dict(norm=None, alternate_sign=False, binary=True, lowercase=False,
                      dtype=np.float32)
        word = HashingVectorizer(n_features=2**21, ngram_range=(1, 2),
                                 token_pattern=pattern, **common)
        char = HashingVectorizer(n_features=2**19, ngram_range=(3, 5),
                                 analyzer="char_wb", **common)
        self.lexical = [
            self._fit_lexical(word, texts, labels, rng, start + 560, True),
            self._fit_lexical(char, texts, labels, rng, start + 1280, False),
        ]
        self._vocabulary(texts)
        encoded = self._encode(texts)
        semantic = self._semantics(encoded)
        x = _tensor(encoded, self.device)
        del encoded, texts
        y = _tensor(labels, self.device)
        self.readers = []
        finish = start + 4155
        midpoint = time.monotonic() + (finish - time.monotonic()) * 0.46
        sizes = [len(v) + 2 for v in self.vocabs]
        batch = 192
        steps = math.ceil(len(y) / batch)
        for variant, deadline in enumerate((midpoint, finish)):
            if time.monotonic() >= deadline:
                continue
            model = _Reader(sizes, semantic, variant).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0014, weight_decay=0.018)
            updates = 0
            epochs = 15
            for epoch in range(epochs):
                if time.monotonic() >= deadline:
                    break
                order = torch.randperm(len(y), device=self.device)
                for rows in order.split(batch):
                    if updates % 16 == 0 and time.monotonic() >= deadline:
                        break
                    phase = updates / (steps * epochs)
                    lr = 0.0014 * (0.12 + 0.88 * (1 + math.cos(math.pi * phase)) / 2)
                    opt.param_groups[0]["lr"] = lr * min(1, (updates + 1) / 100)
                    opt.zero_grad(set_to_none=True)
                    logits = model(x[rows])
                    loss = F.cross_entropy(logits, y[rows], label_smoothing=0.06)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3)
                    opt.step()
                    updates += 1
            if updates >= min(steps, 100):
                self.readers.append(model.eval())
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        batch = 16
        for start in range(0, len(X), batch):
            texts = [_clean(t) for t in X[start:start + batch]]
            n = len(texts)
            lexical = np.zeros((n, 4), np.float32)
            for i, (vec, weights, bias) in enumerate(self.lexical):
                matrix = vec.transform(texts)
                matrix.sort_indices()
                lengths = np.maximum(1, np.diff(matrix.indptr)).astype(np.float32)
                scores = (matrix @ weights) / np.sqrt(lengths[:, None]) + bias
                lexical += (0.60 if i == 0 else 0.40) * scores
                if i == 0:
                    nearby = self._nearby(matrix)
            if self.readers:
                x = _tensor(self._encode(texts), self.device)
                if n < batch:
                    x = torch.cat((x, x[-1:].expand(batch - n, -1, -1)))
                context = sum(model(x)[:n] for model in self.readers)
                scores = 0.45 * lexical + (0.55 / len(self.readers)) * context.cpu().numpy()
            else:
                scores = lexical
            result[start:start + n] = (scores + nearby).argmax(axis=1)
        return result
