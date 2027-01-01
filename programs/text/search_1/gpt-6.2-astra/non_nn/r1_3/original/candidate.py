import math
from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_WORDS = HashingVectorizer(
    token_pattern=r"(?u)\b\w+\b",
    strip_accents="unicode",
).build_analyzer()

_TRANSLATION = str.maketrans({
    "&": " and ",
    "\\": " ",
    "_": " ",
    "’": "'",
    "‘": "'",
    "–": "-",
    "—": "-",
})


def _clean(text):
    return (text.replace("&amp;", "&")
                .replace("&quot;", '"')
                .replace("&#39;", "'")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .translate(_TRANSLATION))


def _root(word):
    n = len(word)
    if word.isdecimal():
        if n == 4 and word[:2] in ("19", "20"):
            return word
        return "#" + str(min(n, 5))
    if n > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if n > 5 and word.endswith(("sses", "ches", "shes", "xes")):
        return word[:-2]
    if n > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    if n > 6 and word.endswith("ing"):
        stem = word[:-3]
    elif n > 5 and word.endswith("ed"):
        stem = word[:-2]
    else:
        return word
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] in "bdgmnprt":
        return stem[:-1]
    return stem


def _lexical(text):
    words = _WORDS(_clean(text))
    roots = [_root(w) for w in words]
    for i, (word, root) in enumerate(zip(words, roots)):
        yield "w " + word
        if word != root:
            yield "r " + root
        if i < 10:
            yield "h " + root
        if i:
            yield "b " + roots[i - 1] + " " + root
        if i >= 2:
            yield "s " + roots[i - 2] + " " + root
            yield "t " + roots[i - 2] + " " + roots[i - 1] + " " + root


def _characters(text):
    for word, count in Counter(_WORDS(_clean(text))).items():
        padded = "^" + word + "$"
        grams = []
        for size in (3, 4, 5):
            grams.extend(padded[i:i + size]
                         for i in range(len(padded) - size + 1))
        for _ in range(min(count, 4)):
            yield from grams


class Classifier:
    def __init__(self):
        self.vectorizers = [
            HashingVectorizer(analyzer=_lexical, n_features=2**22,
                              alternate_sign=False, norm=None, dtype=np.float32),
            HashingVectorizer(analyzer=_characters, n_features=2**20,
                              alternate_sign=False, norm=None, dtype=np.float32),
        ]

    def _matrix(self, texts, fitting=False):
        blocks = []
        for j, vec in enumerate(self.vectorizers):
            block = vec.transform(texts).tocsr()
            if fitting:
                freq = np.bincount(block.indices, minlength=vec.n_features)
                idf = np.log((1.0 + len(texts)) / (1.0 + freq)) + 1.0
                self.idfs.append(np.sqrt(idf).astype(np.float32))
            np.log(block.data, out=block.data)
            block.data += 1.0
            block.data *= self.idfs[j][block.indices]
            normalize(block, copy=False)
            block.data *= (1.0 if j == 0 else 0.72)
            blocks.append(block)
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def fit(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int64)
        self.idfs = []
        x = self._matrix(X_train, fitting=True)
        n, width = x.shape
        self.weights = np.zeros((width, 4), dtype=np.float32)
        self.bias = np.zeros(4, dtype=np.float64)

        # Document presence gives each article one vote per feature.
        total = np.bincount(x.indices, minlength=width).astype(np.float32)
        for label in range(4):
            positive = y == label
            npos = int(positive.sum())
            pos = np.bincount(x[positive].indices,
                              minlength=width).astype(np.float32)
            neg = total - pos
            prior_odds = npos / (n - npos)
            # Spread the smoothing mass in proportion to the class sizes.
            # An unseen feature then has zero log odds after prior correction.
            odds = (pos + 2.0) / (neg * prior_odds + 2.0)
            scale = np.abs(np.log(odds))
            np.minimum(scale, 4.0, out=scale)
            scale *= 0.85
            scale += 0.45

            weighted = x.copy()
            for start in range(0, weighted.nnz, 2000000):
                section = slice(start, start + 2000000)
                weighted.data[section] *= scale[weighted.indices[section]]
            model = LinearSVC(C=1.6, dual=True, tol=0.002, max_iter=350,
                              random_state=seed)
            model.fit(weighted, positive)
            self.weights[:, label] = model.coef_[0] * scale
            self.bias[label] = model.intercept_[0]
            del weighted, model, pos, neg, odds, scale

        plain = LinearSVC(C=1.8, dual=True, tol=0.002, max_iter=350,
                          random_state=seed)
        plain.fit(x, y)
        self.weights *= 0.77
        for k, label in enumerate(plain.classes_):
            self.weights[:, label] += 0.23 * plain.coef_[k]
        self.bias = 0.77 * self.bias + 0.23 * plain.intercept_
        return self

    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 512):
            section = slice(start, start + 512)
            scores = self._matrix(X[section]) @ self.weights
            labels[section] = np.argmax(scores + self.bias, axis=1)
        return labels
