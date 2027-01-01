import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.word_weights = None
        self.word_bias = None
        self.char_weights = None
        self.char_bias = None

    @staticmethod
    def _svm(C, seed):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.001,
            max_iter=2500,
            fit_intercept=True,
            intercept_scaling=1.0,
            random_state=seed,
        )

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(labels)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=400000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        words = self.word_vectorizer.fit_transform(texts).tocsr()
        words.sort_indices()

        plain = self._svm(1.0, seed)
        plain.fit(words, labels)
        self.word_weights = (
            0.40 * plain.coef_.T
        ).astype(np.float64, copy=True)
        self.word_bias = (
            0.40 * plain.intercept_
        ).astype(np.float64, copy=True)
        del plain

        # Estimate document-presence likelihood ratios, independently of IDF.
        indicator = sparse.csr_matrix(
            (
                np.ones(len(labels), dtype=np.float32),
                (labels, np.arange(len(labels))),
            ),
            shape=(4, len(labels)),
        )
        saved_values = words.data.copy()
        words.data.fill(1.0)
        presence = (indicator @ words).toarray().astype(np.float64)
        words.data[:] = saved_values
        del saved_values, indicator

        total_presence = presence.sum(axis=0)
        feature_count = words.shape[1]
        weighted = words.copy()

        for column, label in enumerate(self.classes_):
            positive = presence[label] + 1.0
            negative = total_presence - presence[label] + 1.0
            positive /= positive.sum()
            negative /= negative.sum()

            ratio = np.log(positive / negative)
            # A floor preserves useful neutral features; clipping controls
            # the effect of rare, highly class-specific phrases.
            scale = (
                0.20 + np.minimum(np.abs(ratio), 4.0)
            ).astype(np.float32)

            np.take(scale, words.indices, out=weighted.data)
            weighted.data *= words.data

            model = self._svm(0.65, seed + column + 1)
            model.fit(weighted, (labels == label).astype(np.int32))
            self.word_weights[:, column] += (
                0.60 * model.coef_[0] * scale
            )
            self.word_bias[column] += 0.60 * model.intercept_[0]
            del model, positive, negative, ratio, scale

        del words, weighted, presence, total_presence

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.995,
            max_features=220000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        chars = self.char_vectorizer.fit_transform(texts).tocsr()
        chars.sort_indices()
        char_model = self._svm(2.0, seed + 11)
        char_model.fit(chars, labels)
        self.char_weights = char_model.coef_.T.astype(
            np.float64, copy=True
        )
        self.char_bias = char_model.intercept_.astype(
            np.float64, copy=True
        )
        del chars, char_model

        self.word_weights = np.ascontiguousarray(self.word_weights)
        self.char_weights = np.ascontiguousarray(self.char_weights)
        return self

    @staticmethod
    def _row_scores(matrix, weights, bias):
        # Explicit rowwise reductions keep arithmetic independent of batch
        # size and ordering, including for singleton predictions.
        scores = np.empty(
            (matrix.shape[0], weights.shape[1]), dtype=np.float64
        )
        for row in range(matrix.shape[0]):
            start = matrix.indptr[row]
            end = matrix.indptr[row + 1]
            indices = matrix.indices[start:end]
            values = matrix.data[start:end]
            scores[row] = (
                weights[indices] * values[:, None]
            ).sum(axis=0) + bias
        return scores

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        predictions = np.empty(len(texts), dtype=np.int64)

        for start in range(0, len(texts), 256):
            end = min(start + 256, len(texts))
            batch = texts[start:end]

            words = self.word_vectorizer.transform(batch).tocsr()
            words.sort_indices()
            word_scores = self._row_scores(
                words, self.word_weights, self.word_bias
            )

            chars = self.char_vectorizer.transform(batch).tocsr()
            chars.sort_indices()
            char_scores = self._row_scores(
                chars, self.char_weights, self.char_bias
            )

            scores = 0.78 * word_scores + 0.22 * char_scores
            predictions[start:end] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
