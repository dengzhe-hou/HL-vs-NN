import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def _clean(text):
    return (text.lower()
            .replace("&amp;", " and ")
            .replace("&#39;", "'")
            .replace("&apos;", "'")
            .replace("&quot;", '"')
            .replace("\\", " "))


def _word_features(text):
    words = "".join(c if c.isalnum() else " " for c in _clean(text)).split()
    for i, word in enumerate(words):
        yield word
        if i:
            yield words[i - 1] + ":" + word
        if i >= 2:
            yield words[i - 2] + "::" + word
            yield ":".join(words[i - 2:i + 1])
        if i >= 3:
            yield ":".join(words[i - 3:i + 1])
        if i < 9:
            yield "^" + word
            if i:
                yield "^" + words[i - 1] + ":" + word
        if len(word) >= 5:
            yield "~" + word[:5]
        if word.isdecimal():
            yield "#" + str(min(len(word), 5))
            if i:
                yield words[i - 1] + ":#"


class _LexicalModel:
    def __init__(self, vectorizer, strength, pairwise=False):
        self.vectorizer = vectorizer
        self.strength = strength
        self.pairwise = pairwise

    def _matrix(self, texts):
        matrix = self.vectorizer.transform(texts)
        matrix.sum_duplicates()
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1.0
        return matrix

    def _weight(self, matrix):
        matrix.data *= self.idf[matrix.indices]
        return normalize(matrix, copy=False)

    def fit(self, texts, labels, seed):
        matrix = self._matrix(texts)
        size = matrix.shape[1]
        frequency = np.bincount(matrix.indices, minlength=size).astype(np.float32)
        self.idf = 1.0 + np.log((1.0 + len(labels)) / (1.0 + frequency))
        totals = np.empty((4, size), dtype=np.float32)
        for k in range(4):
            subset = matrix[labels == k]
            totals[k] = np.bincount(subset.indices, minlength=size)
            del subset
        self._weight(matrix)
        pairs = [(0, 2), (0, 3), (2, 3)] if self.pairwise else []
        self.pairs = pairs
        self.weights = np.empty((size, 4 + len(pairs)), dtype=np.float32)
        self.bias = np.empty(4 + len(pairs), dtype=np.float32)
        for column in range(self.weights.shape[1]):
            if column < 4:
                positive = totals[column]
                target = labels == column
                negative = frequency - positive
                weighted = matrix.copy()
            else:
                a, b = pairs[column - 4]
                selected = (labels == a) | (labels == b)
                target = labels[selected] == a
                positive = totals[a]
                negative = totals[b]
                weighted = matrix[selected]
            odds = (len(target) - target.sum()) / target.sum()
            ratio = np.log((2.0 + positive) / (2.0 + negative / odds))
            scale = (0.65 + np.minimum(np.abs(ratio), 4.0)).astype(np.float32)
            weighted.data *= scale[weighted.indices]
            model = LinearSVC(C=self.strength, dual=True, tol=0.001,
                              max_iter=400, random_state=seed)
            model.fit(weighted, target)
            self.weights[:, column] = model.coef_[0] * scale
            self.bias[column] = model.intercept_[0]
            del weighted
        return self

    def scores(self, texts):
        matrix = self._weight(self._matrix(texts))
        values = matrix @ self.weights + self.bias
        scores = values[:, :4].copy()
        for column, (a, b) in enumerate(self.pairs, 4):
            competition = np.maximum(values[:, a], values[:, b])
            other = np.max(values[:, [k for k in range(4) if k not in (a, b)]],
                           axis=1)
            gate = np.clip(competition - other + 0.4, 0, 1)
            adjustment = 0.24 * gate * (
                values[:, column] - 0.5 * (values[:, a] - values[:, b]))
            scores[:, a] += adjustment
            scores[:, b] -= adjustment
        return scores


class _SemanticModel:
    def _vectors(self, matrix):
        vectors = matrix @ self.embedding
        normalize(vectors, copy=False)
        return torch.from_numpy(vectors).to(self.device)

    def _kernel(self, vectors):
        dots = (vectors @ self.anchors.T).clamp_(-1.0, 1.0)
        return (dots - 1.0).mul_(3.0).exp_().add_(dots, alpha=0.15)

    def _retrieval_matrix(self, matrix):
        weighted = matrix.copy()
        weighted.data *= self.retrieval_idf[weighted.indices]
        weighted.eliminate_zeros()
        return normalize(weighted, copy=False)

    def fit(self, texts, labels, seed):
        self.device = torch.device("cuda")
        self.vectorizer = CountVectorizer(
            preprocessor=_clean, ngram_range=(1, 2), min_df=2,
            max_features=110000, dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b")
        matrix = self.vectorizer.fit_transform(texts).tocsr()
        matrix.sort_indices()
        matrix.data.fill(1)
        freq = np.bincount(matrix.indices, minlength=matrix.shape[1])
        self.labels = labels.copy()
        self.retrieval_idf = np.log((1.0 + len(labels)) /
                                    (1.0 + freq)).astype(np.float32)
        self.retrieval_idf[freq > len(labels) * 0.035] = 0.0
        self.postings = self._retrieval_matrix(matrix).T.tocsr()
        terms = self.vectorizer.get_feature_names_out()
        unigram = np.fromiter((" " not in term for term in terms), dtype=bool)
        candidates = np.flatnonzero(unigram)
        contexts = candidates[np.argsort(freq[candidates])[::-1][:6144]]
        context_matrix = matrix[:, contexts].tocsr()
        term_docs = matrix.T.tocsr()
        rows = matrix.shape[1]
        columns = len(contexts)
        association = torch.empty((rows, columns), device=self.device)
        expected_factor = freq[contexts].astype(np.float32) / len(labels)
        for start in range(0, rows, 1024):
            end = min(start + 1024, rows)
            observed = (term_docs[start:end] @ context_matrix).toarray()
            expected = freq[start:end, None].astype(np.float32) * expected_factor
            value = np.maximum(np.log((observed + 1.0) / (expected + 1.0)), 0.0)
            value *= observed / (observed + 4.0)
            association[start:end].copy_(torch.from_numpy(value))
        del term_docs, context_matrix
        rank = min(320, rows, columns)
        u, s, _ = torch.svd_lowrank(
            association, q=min(rank + 24, rows, columns), niter=3)
        del association
        emb = (u[:, :rank] * s[:rank].sqrt()).contiguous()
        emb /= emb.norm(dim=1, keepdim=True).clamp_min_(1e-8)
        self.embedding = emb.cpu().numpy()
        importance = np.log1p(len(labels) / (freq + 1)).astype(np.float32)
        importance *= np.where(unigram, 1.0, 0.65).astype(np.float32)
        self.embedding *= importance[:, None]
        vectors = self._vectors(matrix)
        del matrix
        rng = np.random.RandomState(seed)
        idx = np.concatenate([
            rng.choice(np.flatnonzero(labels == k),
                       min(3584, np.count_nonzero(labels == k)), replace=False)
            for k in range(4)])
        self.anchors = vectors[torch.from_numpy(idx).to(self.device)].contiguous()
        anchor_count = len(idx)
        gram = torch.zeros((anchor_count, anchor_count), device=self.device,
                           dtype=torch.float64)
        rhs = gram.new_zeros((anchor_count, 4))
        targets = torch.from_numpy(np.eye(4, dtype=np.float64)[labels]).to(self.device)
        for start in range(0, len(labels), 2048):
            kernel = self._kernel(vectors[start:start + 2048]).double()
            gram.addmm_(kernel.T, kernel)
            rhs.addmm_(kernel.T, targets[start:start + 2048])
        for start in range(0, anchor_count, 1024):
            gram[start:start + 1024].add_(
                self._kernel(self.anchors[start:start + 1024]), alpha=0.8)
        gram.diagonal().add_(0.03)
        self.coefficients = torch.cholesky_solve(
            rhs, torch.linalg.cholesky(gram)).float().contiguous()
        return self

    def scores(self, texts):
        matrix = self.vectorizer.transform(texts)
        matrix.sort_indices()
        matrix.data.fill(1)
        vectors = self._vectors(matrix)
        semantic = torch.cat([
            self._kernel(row.view(1, -1)) @ self.coefficients
            for row in vectors.unbind()
        ]).cpu().numpy()
        similarities = self._retrieval_matrix(matrix) @ self.postings
        votes = np.zeros_like(semantic)
        for i in range(len(texts)):
            start, end = similarities.indptr[i:i + 2]
            values = similarities.data[start:end]
            if values.size == 0:
                continue
            indices = similarities.indices[start:end]
            threshold = max(0.10, float(values.max()) - 0.20)
            if values.size > 32:
                threshold = max(threshold, np.partition(values, -32)[-32])
            selected = values >= threshold
            if not selected.any():
                continue
            close = values[selected]
            weights = np.exp(18.0 * (close - close.max()))
            counts = np.bincount(self.labels[indices[selected]], weights, minlength=4)
            strength = np.interp(close.max(), [0.10, 0.28, 0.55, 0.85, 1.0],
                                 [0.0, 0.12, 0.48, 1.25, 1.75])
            votes[i] = strength * counts / counts.sum()
        return semantic, votes


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        words = HashingVectorizer(
            analyzer=_word_features, n_features=2**22, norm=None,
            alternate_sign=False, dtype=np.float32)
        chars = HashingVectorizer(
            analyzer="char_wb", preprocessor=_clean, ngram_range=(3, 5),
            n_features=2**20, norm=None, alternate_sign=False, dtype=np.float32)
        self.words = _LexicalModel(words, 1.0, pairwise=True).fit(
            X_train, labels, seed)
        self.chars = _LexicalModel(chars, 0.7).fit(X_train, labels, seed)
        self.semantic = _SemanticModel().fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 64):
            texts = X[start:start + 64]
            semantic, retrieval = self.semantic.scores(texts)
            scores = (0.48 * self.words.scores(texts)
                      + 0.24 * self.chars.scores(texts)
                      + 0.56 * semantic + retrieval)
            result[start:start + len(texts)] = scores.argmax(axis=1)
        return result
