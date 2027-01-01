import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vec = None
        self.char_vec = None
        self.word_weights = None
        self.char_weights = None
        self.bias = None
        self.classes_ = None

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y_train)

        self.word_vec = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=450000,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
            norm="l2",
        )
        words = self.word_vec.fit_transform(X_train).tocsr()
        words.sort_indices()

        ordinary = LinearSVC(
            C=1.0,
            dual=True,
            tol=0.001,
            max_iter=2500,
            random_state=int(seed),
        )
        ordinary.fit(words, y_train)

        self.word_weights = np.asarray(
            ordinary.coef_.T, dtype=np.float64
        ).copy() * 0.25
        self.bias = np.asarray(
            ordinary.intercept_, dtype=np.float64
        ).copy() * 0.25
        del ordinary

        # Smoothed document-frequency log odds supply class-specific
        # feature weights without learning differentiable parameters.
        occurrences = words.copy()
        occurrences.data.fill(1.0)
        total = np.asarray(
            occurrences.sum(axis=0), dtype=np.float64
        ).ravel()

        positive_counts = []
        for label in self.classes_:
            positive_counts.append(
                np.asarray(
                    occurrences[y_train == label].sum(axis=0),
                    dtype=np.float64,
                ).ravel()
            )
        del occurrences

        weighted_words = words.copy()
        for column, label in enumerate(self.classes_):
            positive = positive_counts[column] + 1.0
            negative = total - positive_counts[column] + 1.0
            positive /= positive.sum()
            negative /= negative.sum()
            ratio = np.log(positive / negative)

            weighted_words.data[:] = words.data
            weighted_words.data *= ratio[words.indices].astype(
                np.float32, copy=False
            )

            binary = LinearSVC(
                C=1.5,
                dual=True,
                tol=0.001,
                max_iter=2500,
                random_state=int(seed) + column + 1,
            )
            binary.fit(
                weighted_words,
                (y_train == label).astype(np.int32),
            )
            self.word_weights[:, column] += (
                0.55 * binary.coef_[0] * ratio
            )
            self.bias[column] += 0.55 * binary.intercept_[0]
            del binary

        del words, weighted_words, positive_counts, total
        del positive, negative, ratio

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=4,
            max_features=180000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
        )
        characters = self.char_vec.fit_transform(X_train).tocsr()
        characters.sort_indices()

        character_model = LinearSVC(
            C=2.0,
            dual=True,
            tol=0.001,
            max_iter=2500,
            random_state=int(seed) + 17,
        )
        character_model.fit(characters, y_train)
        self.char_weights = (
            np.asarray(character_model.coef_.T, dtype=np.float64).copy()
            * 0.20
        )
        self.bias += 0.20 * character_model.intercept_
        return self

    def predict(self, X):
        count = len(X)
        predictions = np.empty(count, dtype=np.int64)

        # Bounded batches keep inference memory independent of input size.
        # Both vectorizers use only statistics fixed during fit.
        for start in range(0, count, 1024):
            stop = min(start + 1024, count)
            texts = X[start:stop]

            words = self.word_vec.transform(texts).tocsr()
            words.sort_indices()
            scores = words @ self.word_weights
            del words

            characters = self.char_vec.transform(texts).tocsr()
            characters.sort_indices()
            scores += characters @ self.char_weights
            scores += self.bias

            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
