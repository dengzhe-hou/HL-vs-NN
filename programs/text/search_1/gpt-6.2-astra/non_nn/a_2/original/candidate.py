import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def _clean(text):
    return (text.lower().replace("&amp;", " and ")
            .replace("&#39;", "'").replace("&apos;", "'")
            .replace("&quot;", '"').replace("\\", " "))


def _word_features(text):
    words = "".join(c if c.isalnum() else " " for c in _clean(text)).split()
    for i, word in enumerate(words):
        yield word
        if i:
            phrase = words[i - 1] + ":" + word
            yield phrase
            if i < 9:
                yield "^" + phrase
        if i >= 2:
            yield words[i - 2] + "::" + word
            yield ":".join(words[i - 2:i + 1])
        if i >= 3:
            yield ":".join(words[i - 3:i + 1])
        if i < 9:
            yield "^" + word


class _LexicalModel:
    def __init__(self, vectorizer, strength):
        self.vectorizer = vectorizer
        self.strength = strength

    def fit(self, texts, labels, seed):
        matrix = self.vectorizer.transform(texts)
        matrix.sum_duplicates()
        matrix.data[:] = 1.0 + np.log(matrix.data)
        size = matrix.shape[1]
        totals = np.empty((4, size), dtype=np.float32)
        for k in range(4):
            subset = matrix[labels == k]
            totals[k] = np.bincount(subset.indices, minlength=size)
            del subset
        total = totals.sum(axis=0)
        self.idf = (1.0 + np.log((1.0 + len(labels)) / (1.0 + total))).astype(np.float32)
        matrix.data *= self.idf[matrix.indices]
        normalize(matrix, copy=False)
        self.weights = np.empty((size, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        for k in range(4):
            target = labels == k
            prior_odds = (len(labels) - target.sum()) / target.sum()
            ratio = np.log((2.0 + totals[k]) /
                           (2.0 + (total - totals[k]) / prior_odds))
            scale = 0.65 + np.minimum(np.abs(ratio), 4.0)
            weighted = matrix.copy()
            weighted.data *= scale[weighted.indices]
            model = LinearSVC(C=self.strength, dual=True, tol=0.001,
                              max_iter=300, random_state=seed)
            model.fit(weighted, target)
            self.weights[:, k] = model.coef_[0] * scale
            self.bias[k] = model.intercept_[0]
            del weighted
        return self

    def scores(self, texts):
        matrix = self.vectorizer.transform(texts)
        matrix.sum_duplicates()
        matrix.data[:] = (1.0 + np.log(matrix.data)) * self.idf[matrix.indices]
        normalize(matrix, copy=False)
        return matrix @ self.weights + self.bias


class _DocumentModel:
    def _vectors(self, matrix):
        vectors = matrix @ self.embedding
        normalize(vectors, copy=False)
        return torch.from_numpy(vectors).cuda()

    def _kernel(self, vectors):
        dots = (vectors @ self.anchors.T).clamp_(-1.0, 1.0)
        return (dots - 1.0).mul_(3.5).exp_().add_(dots, alpha=0.15)

    def _weight_terms(self, matrix):
        matrix.data[:] = (1.0 + np.log(matrix.data)) * self.retrieval_idf[matrix.indices]
        normalize(matrix, copy=False)

    def fit(self, texts, labels, seed):
        self.vectorizer = CountVectorizer(
            preprocessor=_clean, ngram_range=(1, 2), min_df=2,
            max_features=135000, dtype=np.float32, token_pattern=r"(?u)\b\w+\b")
        matrix = self.vectorizer.fit_transform(texts).tocsr()
        matrix.sort_indices()
        freq = np.bincount(matrix.indices, minlength=matrix.shape[1])
        terms = self.vectorizer.get_feature_names_out()
        unigram = np.fromiter((" " not in term for term in terms), dtype=bool)
        candidates = np.flatnonzero(unigram)
        contexts = candidates[np.argsort(freq[candidates])[::-1][:7168]]
        self.retrieval_idf = np.log((len(labels) + 1.0) / (1.0 + freq)).astype(np.float32)
        self.labels = np.array(labels, copy=True)
        indexed = matrix.copy()
        self._weight_terms(indexed)
        self.postings = indexed.T.tocsr()
        del indexed

        matrix.data.fill(1)
        context_matrix = matrix[:, contexts]
        term_docs = matrix.T.tocsr()
        rows, columns = matrix.shape[1], len(contexts)
        association = torch.empty((rows, columns), device="cuda", dtype=torch.float32)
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
        u, s, v = torch.svd_lowrank(
            association, q=min(rank + 32, rows, columns), niter=3)
        del association, v
        emb = (u[:, :rank] * s[:rank].sqrt()).contiguous()
        del u
        emb /= emb.norm(dim=1, keepdim=True).clamp_min_(1e-8)
        self.embedding = emb.cpu().numpy()
        importance = np.log1p(len(labels) / (freq + 1)).astype(np.float32)
        importance[~unigram] *= 0.65
        self.embedding *= importance[:, None]
        vectors = self._vectors(matrix)
        del matrix, emb
        rng = np.random.RandomState(seed)
        idx = np.concatenate([
            rng.choice(np.flatnonzero(labels == k),
                       min(3584, np.count_nonzero(labels == k)), replace=False)
            for k in range(4)])
        self.anchors = vectors[torch.from_numpy(idx).cuda()].contiguous()
        count = len(idx)
        gram = torch.zeros((count, count), device="cuda", dtype=torch.float64)
        rhs = gram.new_zeros((count, 4))
        targets = torch.from_numpy(np.eye(4, dtype=np.float64)[labels]).cuda()
        for start in range(0, len(labels), 2048):
            kernel = self._kernel(vectors[start:start + 2048]).double()
            gram.addmm_(kernel.T, kernel)
            rhs.addmm_(kernel.T, targets[start:start + 2048])
        del kernel, vectors
        for start in range(0, count, 1024):
            gram[start:start + 1024].add_(
                self._kernel(self.anchors[start:start + 1024]), alpha=0.8)
        gram.diagonal().add_(0.03)
        self.coefficients = torch.cholesky_solve(
            rhs, torch.linalg.cholesky(gram)).float().contiguous()
        return self

    def _local_scores(self, matrix):
        self._weight_terms(matrix)
        overlaps = matrix @ self.postings
        result = np.zeros((matrix.shape[0], 4), dtype=np.float32)
        for i in range(matrix.shape[0]):
            start, end = overlaps.indptr[i:i + 2]
            similarities = overlaps.data[start:end]
            indices = overlaps.indices[start:end]
            if len(similarities) > 48:
                cutoff = np.partition(similarities, -48)[-48]
                keep = similarities >= cutoff
                similarities = similarities[keep]
                indices = indices[keep]
            if len(indices):
                votes = np.bincount(self.labels[indices],
                                    weights=similarities.astype(np.float64) ** 5,
                                    minlength=4)
                result[i] = votes / (0.018 + votes.sum())
        return result

    def scores(self, texts):
        matrix = self.vectorizer.transform(texts)
        matrix.sort_indices()
        binary = matrix.copy()
        binary.data.fill(1)
        vectors = self._vectors(binary)
        semantic = torch.cat([
            self._kernel(row.view(1, -1)) @ self.coefficients
            for row in vectors.unbind()
        ]).cpu().numpy()
        return 0.63 * semantic + 0.48 * self._local_scores(matrix)


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        word_vectorizer = HashingVectorizer(
            analyzer=_word_features, n_features=2**22, norm=None,
            alternate_sign=False, dtype=np.float32)
        char_vectorizer = HashingVectorizer(
            analyzer="char_wb", preprocessor=_clean, ngram_range=(3, 5),
            n_features=2**20, norm=None, alternate_sign=False, dtype=np.float32)
        self.words = _LexicalModel(word_vectorizer, 1.0).fit(X_train, labels, seed)
        self.chars = _LexicalModel(char_vectorizer, 0.7).fit(X_train, labels, seed)
        self.documents = _DocumentModel().fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 32):
            texts = X[start:start + 32]
            scores = (0.47 * self.words.scores(texts)
                      + 0.22 * self.chars.scores(texts)
                      + self.documents.scores(texts))
            result[start:start + len(texts)] = scores.argmax(axis=1)
        return result
