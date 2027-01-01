import math
import time
from collections import Counter

import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from torch import nn
from torch.nn import functional as F


def _clean(text):
    return (text.lower().replace("&amp;", "&").replace("&quot;", '"')
            .replace("&#39;", "'").replace("&#36;", "$").replace("&lt;", "<")
            .replace("&gt;", ">").replace("\\", " "))


class _ArticleNet(nn.Module):
    def __init__(self, sizes, semantic, kernel):
        super().__init__()
        width = 128
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], 48, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], 48, padding_idx=0)
        self.affix = nn.Linear(96, width, bias=False)
        self.register_buffer("semantic", semantic)
        self.semantic_projection = nn.Linear(semantic.shape[1], width, bias=False)
        self.position = nn.Parameter(torch.randn(96, width) * 0.025)
        self.normalization = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.second = nn.Conv1d(width, width, 3, padding=1)
        self.attention = nn.Linear(2 * width, 4)
        self.hidden = nn.Linear(6 * width, 192)
        self.output = nn.Linear(192, 4)
        for embedding in (self.word, self.prefix, self.suffix):
            nn.init.normal_(embedding.weight, std=0.075)
            with torch.no_grad():
                embedding.weight[0].zero_()

    def forward(self, inputs):
        words, prefixes, suffixes = inputs.unbind(-1)
        valid = words.ne(0)
        word_ids = words
        if self.training:
            drop = torch.rand(words.shape, device=words.device) < 0.10
            word_ids = words.masked_fill(valid & drop, 1)
        affixes = torch.cat((self.prefix(prefixes), self.suffix(suffixes)), -1)
        h = self.word(word_ids) + self.affix(affixes)
        h = h + self.semantic_projection(F.embedding(words, self.semantic))
        h = self.normalization(h + self.position[:words.shape[1]])
        mask = valid.unsqueeze(-1)
        h = F.dropout(h, 0.18, self.training) * mask
        local = F.gelu(self.local(h.transpose(1, 2))).transpose(1, 2) * mask
        deep = F.gelu(self.second(local.transpose(1, 2))).transpose(1, 2)
        features = torch.cat((local, deep + local), -1)
        scores = self.attention(features).masked_fill(~mask, -10000.0)
        chunks = features.reshape(*words.shape, 4, -1)
        attended = (scores.softmax(1).unsqueeze(-1) * chunks).sum(1).flatten(1)
        peak = features.masked_fill(~mask, -10000.0).amax(1)
        mean = (features * mask).sum(1) / mask.sum(1).clamp_min(1)
        pooled = F.dropout(torch.cat((peak, attended, mean), -1), 0.35, self.training)
        return self.output(F.dropout(F.gelu(self.hidden(pooled)), 0.4, self.training))


class Classifier:
    def _tokens(self, text):
        tokens = self.tokenize(text)
        if len(tokens) > 96:
            tokens = tokens[:80] + tokens[-16:]
        return tokens or ["<empty>"]

    def _vocabulary(self, texts):
        counts = Counter()
        for text in texts:
            counts.update(self._tokens(text))
        prefixes, suffixes = Counter(), Counter()
        for word, count in counts.items():
            prefixes[word[:4]] += count
            suffixes[word[-4:]] += count
        self.vocabs = [
            {w: i + 2 for i, w in enumerate(w for w, n in counter.items() if n >= 2)}
            for counter in (counts, prefixes, suffixes)
        ]

    def _encode(self, texts):
        words, prefixes, suffixes = self.vocabs
        data = np.zeros((len(texts), 96, 3), dtype=np.int32)
        for row, text in enumerate(texts):
            tokens = self._tokens(text)
            data[row, :len(tokens)] = [
                (words.get(w, 1), prefixes.get(w[:4], 1), suffixes.get(w[-4:], 1))
                for w in tokens
            ]
        return data

    def _semantics(self, encoded, size):
        # Factor the training-set TF-IDF matrix to share context across rare words.
        tokens = encoded[:, :, 0]
        lengths = (tokens != 0).sum(1, dtype=np.int32)
        pointers = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
        cols = tokens[tokens != 0]
        mat = sparse.csr_matrix(
            (np.ones(len(cols), np.float32), cols, pointers), shape=(len(tokens), size)
        )
        mat.sum_duplicates()
        df = np.bincount(mat.indices, minlength=size)
        idf = np.log1p(len(tokens) / (df + 1)).astype(np.float32)
        mat.data = (1 + np.log(mat.data)) * idf[mat.indices]
        norms = np.sqrt(np.asarray(mat.multiply(mat).sum(1)).ravel()).clip(1e-6)
        mat.data /= np.repeat(norms, np.diff(mat.indptr))

        def gpu_csr(matrix):
            return torch.sparse_csr_tensor(
                torch.from_numpy(matrix.indptr).to(self.device),
                torch.from_numpy(matrix.indices).to(self.device),
                torch.from_numpy(matrix.data).to(self.device),
                size=matrix.shape, device=self.device,
            )

        a = gpu_csr(mat)
        at = gpu_csr(mat.T.tocsr())
        rank = min(160, min(mat.shape))
        q = torch.randn((size, rank), device=self.device)
        for _ in range(4):
            q = torch.linalg.qr(torch.sparse.mm(a, q), mode="reduced")[0]
            q = torch.linalg.qr(torch.sparse.mm(at, q), mode="reduced")[0]
        projected = torch.sparse.mm(a, q)
        _, vectors = torch.linalg.eigh(projected.T @ projected)
        embedded = q @ vectors[:, -min(128, rank):]
        embedded = F.normalize(embedded, dim=1) * 2.5
        embedded[:2].zero_()
        return embedded.contiguous()

    @staticmethod
    def _counts(matrix, labels):
        return np.stack([
            np.bincount(matrix[labels == k].indices, minlength=matrix.shape[1])
            for k in range(4)
        ], axis=1).astype(np.float32)

    def _ratios(self, counts, sizes):
        total = counts.sum(axis=1, keepdims=True)
        odds = (sizes + 1) / (sizes.sum() - sizes + 1)
        values = np.log((counts + 1.2) / ((total - counts) * odds + 1.2))
        return torch.from_numpy((values * np.minimum(total / 3, 1)).astype(np.float32)).to(self.device)

    def _lexical_fit(self, matrix, labels, rng, deadline):
        # Each training row uses class frequencies estimated without its fold.
        folds = np.array_split(rng.permutation(len(labels)), 4)
        counts = self._counts(matrix, labels)
        sizes = np.bincount(labels, minlength=4)
        full = self._ratios(counts, sizes)
        held_out = [
            self._ratios(counts - self._counts(matrix[rows], labels[rows]),
                         sizes - np.bincount(labels[rows], minlength=4))
            for rows in folds
        ]
        coef = nn.Parameter(torch.full_like(full, 0.45))
        bias = nn.Parameter(torch.zeros(4, device=self.device))
        optimizer = torch.optim.AdamW([coef, bias], lr=0.013, weight_decay=0.025)
        for epoch in range(10):
            optimizer.param_groups[0]["lr"] = 0.013 * (
                0.25 + 0.75 * (1 + math.cos(math.pi * epoch / 10)) / 2
            )
            for fold in rng.permutation(4):
                order = rng.permutation(folds[fold])
                for start in range(0, len(order), 384):
                    if time.monotonic() >= deadline:
                        return (full * coef.detach()).cpu().numpy(), bias.detach().cpu().numpy()
                    rows = order[start:start + 384]
                    part = matrix[rows]
                    ids = torch.as_tensor(part.indices, device=self.device, dtype=torch.long)
                    offsets = torch.as_tensor(part.indptr, device=self.device, dtype=torch.long)
                    values = coef[ids] * held_out[fold][ids]
                    sums = F.embedding_bag(
                        torch.arange(len(ids), device=self.device), values, offsets,
                        mode="sum", include_last_offset=True,
                    )
                    scale = offsets.diff().clamp_min(1).float().rsqrt().unsqueeze(1)
                    targets = torch.from_numpy(labels[rows]).to(self.device)
                    loss = F.cross_entropy(sums * scale + bias, targets, label_smoothing=0.04)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
        return (full * coef.detach()).cpu().numpy(), bias.detach().cpu().numpy()

    def _make_index(self, matrix):
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        self.idf = np.log((len(self.labels) + 1) / (df + 1)).astype(np.float32)
        self.idf[df < 2] = 0
        weighted = self._weighted(matrix)
        self.index = weighted.T.tocsr()

    def _weighted(self, matrix):
        values = self.idf[matrix.indices]
        weighted = sparse.csr_matrix((values, matrix.indices, matrix.indptr), shape=matrix.shape)
        norm = np.sqrt(np.asarray(weighted.multiply(weighted).sum(1)).ravel()).clip(1e-8)
        weighted.data /= np.repeat(norm, np.diff(weighted.indptr))
        return weighted

    def _neighbors(self, matrix):
        sims = (self._weighted(matrix) @ self.index).tocsr()
        result = np.zeros((matrix.shape[0], 4), dtype=np.float32)
        for row in range(len(result)):
            lo, hi = sims.indptr[row:row + 2]
            scores = sims.data[lo:hi]
            docs = sims.indices[lo:hi]
            if scores.size > 64:
                best = np.argpartition(scores, -64)[-64:]
                scores, docs = scores[best], docs[best]
            if scores.size:
                weights = scores.astype(np.float64) ** 4
                votes = np.bincount(self.labels[docs], weights=weights, minlength=4)
                prior = 0.0005 + 0.015 * votes.sum()
                result[row] = np.log(votes + prior) - math.log(prior)
        return result

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        if torch.cuda.is_available():
            device_index = torch.cuda.current_device()
            self.device = torch.device("cuda", device_index)
            total = torch.cuda.get_device_properties(device_index).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(total - 4 * 1024**3, 36 * 1024**3) / total, device_index
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
        else:
            self.device = torch.device("cpu")
        texts = [_clean(text) for text in X_train]
        self.labels = np.array(y_train, dtype=np.int64, copy=True)
        pattern = r"(?u)[^\W_]+(?:'[^\W_]+)?|[$%]"
        self.tokenize = CountVectorizer(token_pattern=pattern).build_tokenizer()
        shared = dict(binary=True, alternate_sign=False, lowercase=False,
                      norm=None, dtype=np.float32)
        self.vectorizers = [
            HashingVectorizer(token_pattern=pattern, ngram_range=(1, 2),
                              n_features=2**20, **shared),
            HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                              n_features=2**19, **shared),
        ]
        self.lexical = []
        for i, vec in enumerate(self.vectorizers):
            parts = [vec.transform(texts[j:j + 1024]) for j in range(0, len(texts), 1024)]
            matrix = sparse.vstack(parts, format="csr")
            del parts
            matrix.sort_indices()
            if i == 0:
                self._make_index(matrix)
            self.lexical.append(self._lexical_fit(
                matrix, self.labels, rng, started + (540 if i == 0 else 1350)
            ))
            del matrix

        self._vocabulary(texts)
        encoded = self._encode(texts)
        sizes = [len(v) + 2 for v in self.vocabs]
        semantic = self._semantics(encoded, sizes[0])
        inputs = torch.from_numpy(encoded).to(self.device)
        targets = torch.from_numpy(self.labels).to(self.device)
        del encoded
        self.context = []
        finish = started + 4150
        for kernel in (3, 5):
            now = time.monotonic()
            deadline = (now + finish) / 2 if kernel == 3 else finish
            if deadline <= now + 5:
                continue
            model = _ArticleNet(sizes, semantic, kernel).to(self.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.0015, weight_decay=0.015,
                fused=self.device.type == "cuda",
            )
            batch = 192
            steps = math.ceil(len(targets) / batch)
            updates = 0
            for epoch in range(15):
                if time.monotonic() >= deadline:
                    break
                for rows in torch.randperm(len(targets), device=self.device).split(batch):
                    if updates % 24 == 0:
                        if self.device.type == "cuda":
                            torch.cuda.synchronize()
                        if time.monotonic() >= deadline:
                            break
                    progress = min(1, max(updates / (15 * steps),
                                          (time.monotonic() - now) / (deadline - now)))
                    rate = 0.0015 * (0.08 + 0.92 * (1 + math.cos(math.pi * progress)) / 2)
                    optimizer.param_groups[0]["lr"] = rate * min(1, (updates + 1) / 80)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                        enabled=self.device.type == "cuda"):
                        scores = model(inputs[rows])
                        loss = F.cross_entropy(scores.float(), targets[rows], label_smoothing=0.055)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                    optimizer.step()
                    updates += 1
            if updates >= min(100, steps):
                self.context.append(model.eval())
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 16):
            texts = [_clean(text) for text in X[start:start + 16]]
            n = len(texts)
            lexical = np.zeros((n, 4), dtype=np.float32)
            for i, (vec, (weights, bias)) in enumerate(zip(self.vectorizers, self.lexical)):
                matrix = vec.transform(texts)
                matrix.sort_indices()
                scale = np.sqrt(np.maximum(1, np.diff(matrix.indptr))).astype(np.float32)
                scores = (matrix @ weights) / scale[:, None] + bias
                lexical += (0.60 if i == 0 else 0.40) * scores
                if i == 0:
                    neighbors = self._neighbors(matrix)
            logits = lexical
            if self.context:
                inputs = torch.from_numpy(self._encode(texts)).to(self.device)
                if n < 16:
                    inputs = torch.cat((inputs, inputs[-1:].expand(16 - n, -1, -1)))
                contextual = sum(model(inputs)[:n] for model in self.context)
                logits = 0.47 * lexical + (0.53 / len(self.context)) * contextual.cpu().numpy()
            result[start:start + n] = (logits + 0.48 * neighbors).argmax(1)
        return result
