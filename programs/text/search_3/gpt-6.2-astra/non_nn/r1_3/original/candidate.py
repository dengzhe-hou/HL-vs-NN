import math

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_tokenize = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()


def _clean(text):
    return (
        text.lower()
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("\\n", " ")
    )


def _words(text):
    tokens = _tokenize(_clean(text))
    previous = ""
    before_previous = ""
    for i, token in enumerate(tokens):
        yield token
        if previous:
            yield previous + " " + token
        if before_previous:
            yield before_previous + " " + previous + " " + token
            yield before_previous + "~" + token
        if i < 9:
            yield "^" + token
        before_previous, previous = previous, token


class Classifier:
    def _fit_view(self, vectorizer, texts, labels, seed, strength):
        matrix = vectorizer.fit_transform(texts).tocsr()
        matrix.sort_indices()
        n_rows, n_features = matrix.shape
        document_counts = np.bincount(matrix.indices, minlength=n_features)
        transformed = matrix.copy()
        coefficients = np.empty((n_features, 4), dtype=np.float64)
        intercepts = np.empty(4, dtype=np.float64)

        for label in range(4):
            positive = labels == label
            rows = np.flatnonzero(positive)
            positive_counts = np.zeros(n_features, dtype=np.int64)
            for start in range(0, len(rows), 4096):
                subset = matrix[rows[start:start + 4096]]
                positive_counts += np.bincount(subset.indices, minlength=n_features)
                del subset

            negative_counts = document_counts - positive_counts
            balance = len(rows) / (n_rows - len(rows))
            log_ratio = np.log(
                (positive_counts + 1.0) / (negative_counts * balance + 1.0)
            )
            weights = (0.55 + np.minimum(np.abs(log_ratio), 5.0)).astype(np.float32)

            for start in range(0, matrix.nnz, 1000000):
                part = slice(start, start + 1000000)
                transformed.data[part] = matrix.data[part] * weights[matrix.indices[part]]

            solver = LinearSVC(
                C=strength,
                dual=True,
                tol=0.0003,
                max_iter=1500,
                random_state=seed,
            )
            solver.fit(transformed, positive)
            coefficients[:, label] = solver.coef_[0] * weights
            intercepts[label] = solver.intercept_[0]

        return vectorizer, coefficients, intercepts

    def fit(self, X_train, y_train, seed):
        labels = np.asarray(y_train)
        word_vectorizer = TfidfVectorizer(
            analyzer=_words,
            min_df=2,
            max_features=850000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.word_view = self._fit_view(
            word_vectorizer, X_train, labels, seed, 1.5
        )
        char_vectorizer = TfidfVectorizer(
            preprocessor=_clean,
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=450000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.char_view = self._fit_view(
            char_vectorizer, X_train, labels, seed, 2.0
        )
        return self

    @staticmethod
    def _scores(view, texts):
        vectorizer, coefficients, intercepts = view
        matrix = vectorizer.transform(texts)
        matrix.sort_indices()
        return matrix @ coefficients + intercepts

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 512):
            part = slice(start, start + 512)
            texts = X[part]
            scores = self._scores(self.word_view, texts)
            scores += 0.65 * self._scores(self.char_view, texts)
            result[part] = np.argmax(scores, axis=1)
        return result
