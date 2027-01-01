import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.word_weights = None
        self.word_bias = None
        self.char_weights = None
        self.char_bias = None

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        y = np.asarray(y_train, dtype=np.int32)
        self.classes_ = np.unique(y)
        self.char_vectorizer = None
        self.char_weights = None
        self.char_bias = None

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=500000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        word_x = self.word_vectorizer.fit_transform(X_train)
        word_x.sort_indices()

        base = LinearSVC(
            C=1.2,
            dual=True,
            tol=1e-3,
            max_iter=1600,
            random_state=seed,
        )
        base.fit(word_x, y)
        base_weights = base.coef_.T.astype(np.float32, copy=True)
        base_bias = base.intercept_.astype(np.float32, copy=True)
        del base

        class_mass = np.empty(
            (len(self.classes_), word_x.shape[1]), dtype=np.float64
        )
        for k, label in enumerate(self.classes_):
            class_mass[k] = np.asarray(
                word_x[y == label].sum(axis=0)
            ).ravel()

        total_mass = class_mass.sum(axis=0)
        nb_weights = np.empty_like(base_weights)
        nb_bias = np.empty_like(base_bias)
        completed = True

        for k, label in enumerate(self.classes_):
            if time.monotonic() - started > 2650:
                completed = False
                break

            positive = class_mass[k] + 1.0
            negative = total_mass - class_mass[k] + 1.0
            ratio = (
                np.log(positive)
                - np.log(negative)
                + np.log(negative.sum() / positive.sum())
            )
            ratio = np.clip(ratio, -6.0, 6.0).astype(np.float32)

            weighted_x = word_x.copy()
            weighted_x.data *= ratio[weighted_x.indices]

            binary_model = LinearSVC(
                C=0.7,
                dual=True,
                tol=1e-3,
                max_iter=1200,
                random_state=seed + k,
            )
            binary_model.fit(weighted_x, (y == label).astype(np.int32))
            nb_weights[:, k] = (
                binary_model.coef_[0].astype(np.float32) * ratio
            )
            nb_bias[k] = binary_model.intercept_[0]
            del weighted_x, binary_model, positive, negative, ratio

        if completed:
            self.word_weights = np.ascontiguousarray(
                0.35 * base_weights + 0.65 * nb_weights
            )
            self.word_bias = 0.35 * base_bias + 0.65 * nb_bias
        else:
            self.word_weights = base_weights
            self.word_bias = base_bias

        del word_x, class_mass, total_mass, nb_weights, nb_bias
        del base_weights, base_bias

        if time.monotonic() - started < 2850:
            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(3, 5),
                min_df=3,
                max_df=0.995,
                max_features=300000,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )
            char_x = self.char_vectorizer.fit_transform(X_train)
            char_x.sort_indices()

            char_model = LinearSVC(
                C=2.0,
                dual=True,
                tol=2e-3,
                max_iter=1000,
                random_state=seed,
            )
            char_model.fit(char_x, y)
            self.char_weights = np.ascontiguousarray(
                char_model.coef_.T, dtype=np.float32
            )
            self.char_bias = char_model.intercept_.astype(
                np.float32, copy=True
            )
            del char_x, char_model

        return self

    def predict(self, X):
        if isinstance(X, str):
            texts = [X]
        else:
            texts = np.asarray(X, dtype=object).reshape(-1)

        n = len(texts)
        predictions = np.empty(n, dtype=self.classes_.dtype)

        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            batch = texts[start:stop]

            word_x = self.word_vectorizer.transform(batch)
            scores = np.asarray(word_x @ self.word_weights)
            scores += self.word_bias

            if self.char_weights is not None:
                char_x = self.char_vectorizer.transform(batch)
                char_scores = np.asarray(char_x @ self.char_weights)
                char_scores += self.char_bias
                scores *= 0.78
                scores += 0.22 * char_scores

            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
