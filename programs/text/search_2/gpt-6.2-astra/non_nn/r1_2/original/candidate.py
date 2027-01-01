import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_TOKENIZE = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()
_PUNCT = str.maketrans({"’": "'", "‘": "'", "–": "-", "—": "-", "_": " "})


def _tokens(text):
    text = text.lower().translate(_PUNCT)
    for old, new in (("&amp;", "&"), ("&quot;", '"'), ("&#39;", "'"),
                     ("&lt;", "<"), ("&gt;", ">"), ("&nbsp;", " ")):
        if old in text:
            text = text.replace(old, new)
    return _TOKENIZE(text)


def _word_features(text):
    words = _tokens(text)
    previous = None
    for i, word in enumerate(words):
        yield word
        if i < 10:
            yield "h:" + word
        if previous is not None:
            yield previous + " " + word
        if i >= 2:
            yield words[i - 2] + " " + previous + " " + word
            if i < 18:
                yield words[i - 2] + "~" + word
        previous = word


def _char_features(text):
    for word in _tokens(text):
        padded = "^" + word + "$"
        length = len(padded)
        for n in (3, 4, 5):
            for i in range(length - n + 1):
                yield padded[i:i + n]


class _Branch:
    def __init__(self, analyzer, min_df, max_features, c):
        self.vectorizer = CountVectorizer(
            analyzer=analyzer, min_df=min_df, max_features=max_features,
            dtype=np.float32
        )
        self.c = c

    def fit(self, texts, labels, seed):
        matrix = self.vectorizer.fit_transform(texts).tocsr()
        matrix.sort_indices()
        n, d = matrix.shape
        df = np.bincount(matrix.indices, minlength=d)
        self.idf = (1.0 + np.log((n + 1.0) / (df + 1.0))).astype(np.float32)

        class_df = np.zeros((4, d), dtype=np.float64)
        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            for k in range(4):
                rows = np.flatnonzero(labels[start:stop] == k) + start
                if rows.size:
                    ids = matrix[rows].indices
                    np.add.at(class_df[k], ids, 1)

        np.log(matrix.data, out=matrix.data)
        matrix.data += 1
        matrix.data *= self.idf[matrix.indices]
        normalize(matrix, copy=False)
        self.weights = np.empty((d, 4), dtype=np.float64)
        self.bias = np.empty(4, dtype=np.float64)
        for k in range(4):
            target = labels == k
            positives = int(target.sum())
            prior_odds = positives / (n - positives)
            pos = class_df[k]
            neg = df - pos
            ratio = np.log((pos + 1.0) / (neg * prior_odds + 1.0))
            scale = (0.45 + np.minimum(np.abs(ratio), 4.5)).astype(np.float32)
            weighted = matrix.copy()
            for start in range(0, weighted.nnz, 1000000):
                block = slice(start, start + 1000000)
                weighted.data[block] *= scale[weighted.indices[block]]
            svm = LinearSVC(C=self.c, dual=True, tol=0.002, max_iter=400,
                            random_state=seed)
            svm.fit(weighted, target)
            self.weights[:, k] = svm.coef_[0] * scale
            self.bias[k] = svm.intercept_[0]
            del weighted

    def scores(self, texts):
        matrix = self.vectorizer.transform(texts).tocsr()
        matrix.sort_indices()
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1
        matrix.data *= self.idf[matrix.indices]
        normalize(matrix, copy=False)
        return matrix @ self.weights + self.bias


class Classifier:
    def fit(self, X_train, y_train, seed):
        labels = np.asarray(y_train)
        self.words = _Branch(_word_features, 2, 850000, 2.0)
        self.words.fit(X_train, labels, seed)
        self.chars = _Branch(_char_features, 3, 350000, 2.0)
        self.chars.fit(X_train, labels, seed)
        return self

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 512):
            block = slice(start, start + 512)
            texts = X[block]
            scores = self.words.scores(texts)
            scores += 0.65 * self.chars.scores(texts)
            result[block] = scores.argmax(axis=1)
        return result
