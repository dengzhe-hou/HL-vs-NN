import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize


_tokenize = HashingVectorizer(token_pattern=r"(?u)\b[\w]+\b").build_tokenizer()


def _clean(text):
    return (text.lower().replace("&amp;", " and ").replace("&quot;", " ")
            .replace("&#39;", "'").replace(" #39;", "'").replace("\\", " "))


def _words(text):
    tokens = _tokenize(_clean(text))
    for i, word in enumerate(tokens):
        yield word
        if i < 8:
            yield "h:" + word
        if word.isdecimal():
            yield "d:" + str(min(len(word), 5))
        if i:
            yield tokens[i - 1] + " " + word
        if i >= 2:
            yield tokens[i - 2] + " " + tokens[i - 1] + " " + word
            yield "s:" + tokens[i - 2] + " " + word


def _counts(vectorizer, texts):
    blocks = []
    for start in range(0, len(texts), 512):
        block = vectorizer.transform(texts[start:start + 512])
        block.sort_indices()
        blocks.append(block)
    if len(blocks) == 1:
        return blocks[0]
    return sp.vstack(blocks, format="csr")


def _scale(matrix, weights):
    for start in range(0, matrix.nnz, 1000000):
        end = start + 1000000
        matrix.data[start:end] *= weights[matrix.indices[start:end]]


def _tfidf(matrix, idf):
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1.0
    _scale(matrix, idf)
    return normalize(matrix, copy=False)


class _View:
    def __init__(self, vectorizer, c):
        self.vectorizer = vectorizer
        self.c = c

    def fit(self, texts, labels, seed):
        matrix = _counts(self.vectorizer, texts)
        n, width = matrix.shape
        df = np.bincount(matrix.indices, minlength=width)
        self.idf = (1.0 + np.log((n + 1.0) / (df + 1.0))).astype(np.float32)
        by_class = []
        for k in range(4):
            rows = matrix[labels == k]
            by_class.append(np.bincount(rows.indices, minlength=width))
            del rows
        matrix = _tfidf(matrix, self.idf)
        self.coef = np.empty((width, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        for k, pos in enumerate(by_class):
            nk = np.count_nonzero(labels == k)
            odds = np.log((pos + 1.0) / (df - pos + 3.0))
            odds += np.log((n - nk + 3.0) / (nk + 1.0))
            weight = (0.55 + np.minimum(np.abs(odds), 5.0)).astype(np.float32)
            weighted = matrix.copy()
            _scale(weighted, weight)
            model = LinearSVC(C=self.c, dual=True, tol=0.0005,
                              max_iter=500, random_state=seed)
            model.fit(weighted, labels == k)
            self.coef[:, k] = model.coef_[0] * weight
            self.bias[k] = model.intercept_[0]
            del weighted
        return matrix

    def transform(self, texts):
        return _tfidf(_counts(self.vectorizer, texts), self.idf)


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        labels = np.asarray(y_train)
        word = HashingVectorizer(analyzer=_words, n_features=2 ** 21,
                                 alternate_sign=False, norm=None, dtype=np.float32)
        char = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 preprocessor=_clean, n_features=2 ** 19,
                                 alternate_sign=False, norm=None, dtype=np.float32)
        self.views = [_View(word, 1.4), _View(char, 2.0)]
        matrices = [v.fit(X_train, labels, seed) for v in self.views]

        rng = np.random.RandomState(seed)
        anchors = rng.choice(len(labels), min(8192, len(labels)), replace=False)
        self.anchors = [matrix[anchors].T.tocsr() for matrix in matrices]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        size = len(anchors)
        gram = torch.zeros((size, size), dtype=torch.float64, device=device)
        rhs = torch.zeros((size, 4), dtype=torch.float64, device=device)
        targets = np.eye(4, dtype=np.float64)[labels] * 2.0 - 1.0
        for start in range(0, len(labels), 512):
            sl = slice(start, start + 512)
            values = self._kernel([matrix[sl] for matrix in matrices])
            features = torch.as_tensor(values, dtype=torch.float64, device=device)
            target = torch.as_tensor(targets[sl], device=device)
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, target)
        for start in range(0, size, 512):
            sl = slice(start, start + 512)
            values = self._kernel([matrix[anchors[sl]] for matrix in matrices])
            gram[sl].add_(torch.as_tensor(values, device=device), alpha=0.12)
        gram.diagonal().add_(0.001)
        factor = torch.linalg.cholesky(gram)
        self.kernel_coef = torch.cholesky_solve(rhs, factor).cpu().numpy()
        return self

    def _kernel(self, matrices):
        similarity = (matrices[0] @ self.anchors[0]).toarray()
        similarity *= 0.55
        similarity += 0.45 * (matrices[1] @ self.anchors[1]).toarray()
        return similarity * (0.65 + similarity * (1.5 + similarity)) + 0.025

    def predict(self, X):
        answer = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            sl = slice(start, start + 256)
            matrices = [view.transform(X[sl]) for view in self.views]
            linear = [matrix @ view.coef + view.bias
                      for matrix, view in zip(matrices, self.views)]
            kernel = np.einsum("ij,jk->ik", self._kernel(matrices),
                               self.kernel_coef, optimize=False)
            scores = 0.46 * linear[0] + 0.34 * linear[1] + 0.35 * kernel
            answer[sl] = np.argmax(scores, axis=1)
        return answer
