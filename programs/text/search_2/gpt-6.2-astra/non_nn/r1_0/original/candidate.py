import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_csr_column_scale


_tokenize = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()


def _clean(text):
    return (text.lower()
            .replace("&amp;", "&")
            .replace("&quot;", '"')
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("#39;", "'")
            .replace("#36;", "$")
            .replace("\\", " "))


def _word_features(text):
    words = _tokenize(_clean(text))
    previous = ""
    older = ""
    for i, token in enumerate(words):
        if token.isdecimal() and len(token) >= 3:
            yield "num:" + str(min(len(token), 6))
            if len(token) != 4 or not token.startswith(("19", "20")):
                token = "<number>"
        yield token
        if i < 9:
            yield "head:" + token
        if len(token) >= 6:
            yield "prefix:" + token[:5]
        if previous:
            yield previous + " " + token
        if older:
            yield older + " " + previous + " " + token
            yield older + " * " + token
        older, previous = previous, token


def _counts(vectorizer, texts):
    matrix = vectorizer.transform(texts).tocsr()
    matrix.sum_duplicates()
    return matrix


def _collect(vectorizer, texts):
    blocks = []
    for start in range(0, len(texts), 1024):
        blocks.append(_counts(vectorizer, texts[start:start + 1024]))
    return sparse.vstack(blocks, format="csr")


def _scale(matrix, idf):
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1.0
    inplace_csr_column_scale(matrix, idf)
    matrix.eliminate_zeros()
    normalize(matrix, norm="l2", copy=False)


class Classifier:
    def fit(self, X_train, y_train, seed):
        self.models = []
        y = np.asarray(y_train, dtype=np.int32)
        self.classes = np.unique(y)
        word = HashingVectorizer(
            analyzer=_word_features, n_features=1 << 22,
            alternate_sign=False, norm=None, dtype=np.float32
        )
        char = HashingVectorizer(
            preprocessor=_clean, analyzer="char_wb", ngram_range=(3, 5),
            n_features=1 << 20, alternate_sign=False, norm=None,
            dtype=np.float32
        )
        for vectorizer, blend, cost in ((word, 0.62, 3.0), (char, 0.38, 4.0)):
            matrix = _collect(vectorizer, X_train)
            n, width = matrix.shape
            freq = np.empty((len(self.classes), width), dtype=np.float32)
            for k, label in enumerate(self.classes):
                freq[k].fill(0)
                rows = np.flatnonzero(y == label)
                for start in range(0, len(rows), 1024):
                    block = matrix[rows[start:start + 1024]]
                    np.add.at(freq[k], block.indices, 1.0)
                del block

            total = freq.sum(axis=0)
            idf = (1.0 + np.log((n + 1.0) / (total + 1.0))) ** 0.65
            idf[total < 2] = 0
            idf = idf.astype(np.float32, copy=False)
            _scale(matrix, idf)

            coefficients = np.empty((width, len(self.classes)), dtype=np.float64)
            intercepts = np.empty(len(self.classes), dtype=np.float64)
            for k, label in enumerate(self.classes):
                target = y == label
                positives = int(target.sum())
                odds = positives / (n - positives)
                pos = freq[k]
                neg = total - pos
                ratio = np.log((pos + 2.0) / (odds * neg + 2.0))
                weight = (0.55 + np.minimum(np.abs(ratio), 5.0)).astype(np.float32)
                scaled = matrix.copy()
                inplace_csr_column_scale(scaled, weight)
                svm = LinearSVC(
                    C=cost, dual=True, tol=0.001, max_iter=350,
                    random_state=seed
                )
                svm.fit(scaled, target)
                coefficients[:, k] = svm.coef_[0] * weight
                intercepts[k] = svm.intercept_[0]
                del scaled
            self.models.append((vectorizer, idf, coefficients, intercepts, blend))
            del matrix, total, freq
        return self

    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 512):
            texts = X[start:start + 512]
            scores = np.zeros((len(texts), len(self.classes)), dtype=np.float64)
            for vectorizer, idf, coefficients, intercepts, blend in self.models:
                matrix = _counts(vectorizer, texts)
                _scale(matrix, idf)
                scores += blend * (matrix @ coefficients + intercepts)
            result[start:start + len(texts)] = self.classes[np.argmax(scores, axis=1)]
        return result
