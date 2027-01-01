import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vec = None
        self.char_vec = None

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.arange(4, dtype=np.int64)

        self.word_vec = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=500000,
            dtype=np.float32,
            norm="l2",
        )
        W = self.word_vec.fit_transform(X_train).tocsr()

        base = LinearSVC(
            C=1.5,
            dual=True,
            tol=1e-4,
            max_iter=2500,
            random_state=seed,
        )
        base.fit(W, y)
        self.word_coef_ = (
            0.40 * base.coef_.T
        ).astype(np.float64, copy=True)
        self.bias_ = 0.40 * base.intercept_.astype(np.float64)
        del base

        # Document-frequency log odds provide class-specific feature scaling.
        frequencies = np.zeros((4, W.shape[1]), dtype=np.float64)
        for k in range(4):
            subset = W[y == k].copy()
            subset.data.fill(1.0)
            frequencies[k] = np.asarray(subset.sum(axis=0)).ravel()
            del subset

        total = frequencies.sum(axis=0)
        for k in range(4):
            positive = frequencies[k] + 1.0
            negative = total - frequencies[k] + 1.0
            positive /= positive.sum()
            negative /= negative.sum()
            ratio = np.log(positive / negative).astype(np.float32)

            scaled = W.copy()
            scaled.data *= ratio[scaled.indices]

            model = LinearSVC(
                C=0.75,
                dual=True,
                tol=1e-4,
                max_iter=2000,
                random_state=seed + k + 1,
            )
            model.fit(scaled, (y == k).astype(np.int32))
            self.word_coef_[:, k] += (
                0.35 * model.coef_[0] * ratio
            )
            self.bias_[k] += 0.35 * model.intercept_[0]
            del scaled, model, ratio, positive, negative

        del W, frequencies, total
        self.word_coef_ = np.ascontiguousarray(self.word_coef_)

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(3, 5),
            min_df=3,
            max_features=350000,
            dtype=np.float32,
            norm="l2",
        )
        C = self.char_vec.fit_transform(X_train).tocsr()
        char_model = LinearSVC(
            C=3.0,
            dual=True,
            tol=1e-4,
            max_iter=2500,
            random_state=seed + 10,
        )
        char_model.fit(C, y)
        self.char_coef_ = np.ascontiguousarray(
            0.25 * char_model.coef_.T, dtype=np.float64
        )
        self.bias_ += 0.25 * char_model.intercept_
        del C, char_model
        return self

    def predict(self, X):
        n = len(X)
        predictions = np.empty(n, dtype=np.int64)
        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            texts = X[start:stop]
            words = self.word_vec.transform(texts)
            scores = words @ self.word_coef_
            del words
            chars = self.char_vec.transform(texts)
            scores += chars @ self.char_coef_
            scores += self.bias_
            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]
        return predictions
