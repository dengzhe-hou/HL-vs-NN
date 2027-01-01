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
        self.pair_weights = None
        self.pair_bias = None
        self.pair_columns = None

    @staticmethod
    def _svm(C, seed):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.001,
            max_iter=2500,
            random_state=int(seed),
        )

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y_train)
        self.pair_weights = None
        self.pair_bias = None
        self.pair_columns = None

        self.word_vec = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=500000,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
            norm="l2",
        )
        words = self.word_vec.fit_transform(X_train).tocsr()
        words.sort_indices()

        ordinary = self._svm(1.0, seed)
        ordinary.fit(words, y_train)
        self.word_weights = (
            np.asarray(ordinary.coef_.T, dtype=np.float64).copy() * 0.25
        )
        self.bias = (
            np.asarray(ordinary.intercept_, dtype=np.float64).copy() * 0.25
        )
        del ordinary

        feature_count = words.shape[1]
        class_counts = np.empty(
            (len(self.classes_), feature_count), dtype=np.float64
        )
        for column, label in enumerate(self.classes_):
            selected = words[y_train == label]
            class_counts[column] = np.bincount(
                selected.indices, minlength=feature_count
            )
            del selected

        total = class_counts.sum(axis=0)
        weighted_words = words.copy()

        for column, label in enumerate(self.classes_):
            positive = class_counts[column] + 1.0
            negative = total - class_counts[column] + 1.0
            ratio = np.log(positive / positive.sum())
            ratio -= np.log(negative / negative.sum())

            np.multiply(
                words.data,
                ratio[words.indices],
                out=weighted_words.data,
                casting="unsafe",
            )

            binary = self._svm(1.5, int(seed) + column + 1)
            binary.fit(
                weighted_words, (y_train == label).astype(np.int32)
            )
            self.word_weights[:, column] += (
                0.55 * binary.coef_[0] * ratio
            )
            self.bias[column] += 0.55 * binary.intercept_[0]
            del binary, positive, negative, ratio

        del weighted_words, total

        # A direct business-versus-technology comparison supplies evidence
        # that one-versus-rest frequency ratios can dilute.
        if 2 in self.classes_ and 3 in self.classes_:
            business = int(np.flatnonzero(self.classes_ == 2)[0])
            technology = int(np.flatnonzero(self.classes_ == 3)[0])
            positive = class_counts[technology] + 1.0
            negative = class_counts[business] + 1.0
            ratio = np.log(positive / positive.sum())
            ratio -= np.log(negative / negative.sum())

            pair_mask = (y_train == 2) | (y_train == 3)
            pair_words = words[pair_mask].copy()
            np.multiply(
                pair_words.data,
                ratio[pair_words.indices],
                out=pair_words.data,
                casting="unsafe",
            )
            pair_model = self._svm(1.0, int(seed) + 29)
            pair_model.fit(
                pair_words,
                (y_train[pair_mask] == 3).astype(np.int32),
            )
            self.pair_weights = (
                np.asarray(pair_model.coef_[0], dtype=np.float64) * ratio
            )
            self.pair_bias = float(pair_model.intercept_[0])
            self.pair_columns = (business, technology)
            del pair_model, pair_words, pair_mask
            del positive, negative, ratio

        del words, class_counts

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

        character_model = self._svm(2.0, int(seed) + 17)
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

        for start in range(0, count, 512):
            stop = min(start + 512, count)
            texts = X[start:stop]

            words = self.word_vec.transform(texts).tocsr()
            words.sort_indices()
            scores = words @ self.word_weights

            characters = self.char_vec.transform(texts).tocsr()
            characters.sort_indices()
            scores += characters @ self.char_weights
            scores += self.bias
            del characters

            winners = np.argmax(scores, axis=1)

            if self.pair_weights is not None:
                business, technology = self.pair_columns
                top_two = np.argsort(scores, axis=1)[:, -2:]
                eligible = (
                    np.any(top_two == business, axis=1)
                    & np.any(top_two == technology, axis=1)
                )
                rows = np.flatnonzero(eligible)
                if rows.size:
                    pair_margin = np.asarray(
                        words[rows] @ self.pair_weights
                    ).ravel()
                    pair_margin += self.pair_bias
                    base_margin = (
                        scores[rows, technology] - scores[rows, business]
                    )
                    margin = 0.80 * base_margin + 0.20 * pair_margin
                    winners[rows] = np.where(
                        margin > 0.0, technology, business
                    )

            predictions[start:stop] = self.classes_[winners]

        return predictions
