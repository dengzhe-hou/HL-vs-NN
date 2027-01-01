import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def _clean(text):
    return (text.lower()
            .replace("&amp;", "&")
            .replace("&#39;", "'")
            .replace("&apos;", "'")
            .replace("&quot;", '"')
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("\\", " "))


def _word_features(text):
    clean = _clean(text)
    words = "".join(c if c.isalnum() else " " for c in clean).split()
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
        if len(word) > 4 and word.isalpha():
            yield "~" + word[:5]

    for token in text.split():
        entity = token.strip(".,:;!?()[]{}\"'")
        if len(entity) >= 2 and entity[0].isupper():
            yield "@" + entity


class _LexicalModel:
    def __init__(self, vectorizer, strength):
        self.vectorizer = vectorizer
        self.strength = strength

    def fit(self, texts, labels, seed):
        matrix = self.vectorizer.transform(texts)
        matrix.sum_duplicates()
        size = matrix.shape[1]
        frequency = np.bincount(matrix.indices, minlength=size)
        self.idf = (1.0 + np.log((1.0 + len(labels)) /
                                 (1.0 + frequency))).astype(np.float32)
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1
        matrix.data *= self.idf[matrix.indices]
        normalize(matrix, copy=False)
        self.weights = np.empty((size, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        for k in range(4):
            target = labels == k
            subset = matrix[target]
            positives = np.bincount(subset.indices, minlength=size)
            del subset
            prior_odds = (len(labels) - target.sum()) / target.sum()
            ratio = np.log((2.0 + positives) /
                           (2.0 + (frequency - positives) / prior_odds))
            scale = (0.65 + np.minimum(np.abs(ratio), 4.0)).astype(np.float32)
            del positives, ratio
            weighted = matrix.copy()
            for start in range(0, weighted.nnz, 1048576):
                part = slice(start, start + 1048576)
                weighted.data[part] *= scale[weighted.indices[part]]
            model = LinearSVC(C=self.strength, dual=True, tol=0.001,
                              max_iter=350, random_state=seed)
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
        return torch.from_numpy(vectors).to(self.device)

    def _kernel(self, vectors):
        dots = (vectors @ self.anchors.T).clamp_(-1.0, 1.0)
        return (dots - 1.0).mul_(3.5).exp_().add_(dots, alpha=0.15)

    def _retrieval_matrix(self, matrix):
        weighted = matrix.multiply(self.search_idf).tocsr()
        weighted.eliminate_zeros()
        normalize(weighted, copy=False)
        return weighted

    def fit(self, texts, labels, seed):
        self.device = torch.device("cuda")
        self.vectorizer = CountVectorizer(
            preprocessor=_clean, ngram_range=(1, 2), min_df=2,
            max_features=150000, dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b")
        matrix = self.vectorizer.fit_transform(texts).tocsr()
        matrix.sort_indices()
        matrix.data.fill(1)
        freq = np.bincount(matrix.indices, minlength=matrix.shape[1])
        terms = self.vectorizer.get_feature_names_out()
        unigram = np.fromiter((" " not in term for term in terms), dtype=bool)
        candidates = np.flatnonzero(unigram)
        contexts = candidates[np.argsort(-freq[candidates], kind="stable")[:8192]]
        context_matrix = matrix[:, contexts]
        term_docs = matrix.T.tocsr()
        rows = matrix.shape[1]
        columns = len(contexts)
        association = torch.empty((rows, columns), dtype=torch.float32,
                                  device=self.device)
        expected_factor = freq[contexts].astype(np.float32) / len(labels)
        for start in range(0, rows, 768):
            end = min(start + 768, rows)
            observed = (term_docs[start:end] @ context_matrix).toarray()
            expected = freq[start:end, None].astype(np.float32) * expected_factor
            value = np.maximum(np.log((observed + 1.0) / (expected + 1.0)), 0.0)
            value *= observed / (observed + 4.0)
            association[start:end].copy_(torch.from_numpy(value))
        del term_docs, context_matrix
        rank = min(320, rows, columns)
        u, singular, right = torch.svd_lowrank(
            association, q=min(rank + 32, rows, columns), niter=3)
        del association, right
        emb = (u[:, :rank] * singular[:rank].sqrt()).contiguous()
        del u, singular
        emb /= emb.norm(dim=1, keepdim=True).clamp_min_(1e-8)
        self.embedding = emb.cpu().numpy()
        del emb
        importance = np.log1p(len(labels) / (freq + 1)).astype(np.float32)
        importance[~unigram] *= 0.65
        self.embedding *= importance[:, None]
        vectors = self._vectors(matrix)

        self.search_idf = np.log((len(labels) + 1) / (freq + 1)).astype(np.float32)
        self.search_idf[~unigram] *= 0.78
        self.search_idf[freq > 0.075 * len(labels)] = 0
        self.postings = self._retrieval_matrix(matrix).T.tocsr()
        self.labels = labels.copy()
        del matrix

        rng = np.random.RandomState(seed)
        idx = np.concatenate([
            rng.choice(np.flatnonzero(labels == k),
                       min(4096, np.count_nonzero(labels == k)), replace=False)
            for k in range(4)])
        self.anchors = vectors[torch.from_numpy(idx).to(self.device)].contiguous()
        count = len(idx)
        gram = torch.zeros((count, count), device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros((count, 4))
        targets = torch.from_numpy(np.eye(4, dtype=np.float64)[labels]).to(self.device)
        for start in range(0, len(labels), 2048):
            kernel = self._kernel(vectors[start:start + 2048]).double()
            gram.addmm_(kernel.T, kernel)
            rhs.addmm_(kernel.T, targets[start:start + 2048])
        for start in range(0, count, 1024):
            gram[start:start + 1024].add_(
                self._kernel(self.anchors[start:start + 1024]), alpha=0.75)
        gram.diagonal().add_(0.025)
        self.coefficients = torch.cholesky_solve(
            rhs, torch.linalg.cholesky(gram)).float().contiguous()
        return self

    def _neighbor_scores(self, matrix):
        similarities = self._retrieval_matrix(matrix) @ self.postings
        output = np.zeros((matrix.shape[0], 4), dtype=np.float64)
        for row in range(matrix.shape[0]):
            start, end = similarities.indptr[row:row + 2]
            values = similarities.data[start:end]
            docs = similarities.indices[start:end]
            if values.size == 0:
                continue
            threshold = 0.10
            if values.size > 32:
                threshold = max(threshold, np.partition(values, -32)[-32])
            selected = values >= threshold
            if not selected.any():
                continue
            weights = values[selected].astype(np.float64) ** 4
            votes = np.bincount(self.labels[docs[selected]], weights=weights,
                                minlength=4)
            output[row] = votes / (0.045 + votes.sum())
        return output

    def scores(self, texts):
        matrix = self.vectorizer.transform(texts)
        matrix.sort_indices()
        matrix.data.fill(1)
        vectors = self._vectors(matrix)
        semantic = torch.cat([
            self._kernel(row.view(1, -1)) @ self.coefficients
            for row in vectors.unbind()
        ]).cpu().numpy()
        return 0.64 * semantic + 0.49 * self._neighbor_scores(matrix)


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
        for start in range(0, len(X), 64):
            texts = X[start:start + 64]
            scores = (0.46 * self.words.scores(texts)
                      + 0.23 * self.chars.scores(texts)
                      + self.documents.scores(texts))
            result[start:start + len(texts)] = scores.argmax(axis=1)
        return result
