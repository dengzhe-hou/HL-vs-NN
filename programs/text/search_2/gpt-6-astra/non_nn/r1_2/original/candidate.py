import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=450000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        word = self.word_vectorizer.fit_transform(X_train).tocsr()
        word.sort_indices()

        base = LinearSVC(
            C=1.0,
            dual=True,
            tol=1e-3,
            max_iter=2000,
            random_state=seed,
        )
        base.fit(word, y)

        n_classes = len(self.classes_)
        n_features = word.shape[1]
        nb_weights = np.empty((n_classes, n_features), dtype=np.float64)
        nb_bias = np.empty(n_classes, dtype=np.float64)
        total = np.asarray(word.sum(axis=0)).ravel().astype(np.float64)

        for k, label in enumerate(self.classes_):
            positive = y == label
            positive_sum = np.asarray(
                word[positive].sum(axis=0)
            ).ravel().astype(np.float64)

            p = positive_sum + 1.0
            q = np.maximum(total - positive_sum, 0.0) + 1.0
            p /= p.sum()
            q /= q.sum()
            ratio = np.log(p / q).astype(np.float32)

            scaled = word.copy()
            np.multiply(
                scaled.data,
                ratio[scaled.indices],
                out=scaled.data,
            )

            binary = LinearSVC(
                C=2.0,
                dual=True,
                tol=1e-3,
                max_iter=2000,
                random_state=seed + k,
            )
            binary.fit(scaled, positive.astype(np.int32))
            nb_weights[k] = binary.coef_[0] * ratio
            nb_bias[k] = binary.intercept_[0]
            del scaled, binary

        self.word_weights_ = np.ascontiguousarray(
            (0.8 * nb_weights + 0.2 * base.coef_).T
        )
        self.word_bias_ = 0.8 * nb_bias + 0.2 * base.intercept_
        del word, base, nb_weights, nb_bias, total

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_features=220000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        char = self.char_vectorizer.fit_transform(X_train).tocsr()
        char.sort_indices()

        char_model = LinearSVC(
            C=3.0,
            dual=True,
            tol=1e-3,
            max_iter=2000,
            random_state=seed,
        )
        char_model.fit(char, y)
        self.char_weights_ = np.ascontiguousarray(char_model.coef_.T)
        self.char_bias_ = char_model.intercept_.copy()
        del char, char_model
        return self

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)

        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            texts = X[start:stop]

            word = self.word_vectorizer.transform(texts)
            scores = word @ self.word_weights_
            scores += self.word_bias_
            scores *= 0.75

            char = self.char_vectorizer.transform(texts)
            char_scores = char @ self.char_weights_
            char_scores += self.char_bias_
            scores += 0.25 * char_scores

            result[start:stop] = self.classes_[np.argmax(scores, axis=1)]

        return result
