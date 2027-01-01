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
        self.pair_weights = None
        self.pair_bias = None
        self.pairs = None
        self.classes_ = None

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

    @staticmethod
    def _ratio(positive, negative, alpha=1.0):
        p = positive + alpha
        q = negative + alpha
        return np.log(p / q) + np.log(q.sum() / p.sum())

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        X_train = np.asarray(X_train, dtype=object)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.classes_, labels = np.unique(y_train, return_inverse=True)
        n_classes = len(self.classes_)

        if n_classes == 1:
            return self

        self.word_vec = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=550000,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
            norm="l2",
        )
        words = self.word_vec.fit_transform(X_train).tocsr()
        words.sort_indices()
        n_features = words.shape[1]

        ordinary = self._svm(1.0, seed)
        ordinary.fit(words, labels)

        if n_classes == 2:
            self.word_weights = np.column_stack(
                (-ordinary.coef_[0], ordinary.coef_[0])
            ) * 0.125
            self.bias = np.array(
                [-ordinary.intercept_[0], ordinary.intercept_[0]]
            ) * 0.125
        else:
            self.word_weights = ordinary.coef_.T.copy() * 0.25
            self.bias = ordinary.intercept_.copy() * 0.25
        del ordinary

        counts = np.empty((n_classes, n_features), dtype=np.float64)
        for column in range(n_classes):
            occurrences = words[labels == column].copy()
            occurrences.data.fill(1.0)
            counts[column] = np.asarray(
                occurrences.sum(axis=0), dtype=np.float64
            ).ravel()
            del occurrences
        total = counts.sum(axis=0)

        weighted_words = words.copy()
        for column in range(n_classes):
            ratio = self._ratio(counts[column], total - counts[column])
            np.multiply(
                words.data,
                ratio[words.indices],
                out=weighted_words.data,
                casting="unsafe",
            )

            binary = self._svm(1.5, int(seed) + column + 1)
            binary.fit(weighted_words, (labels == column).astype(np.int32))
            self.word_weights[:, column] += 0.55 * binary.coef_[0] * ratio
            self.bias[column] += 0.55 * binary.intercept_[0]
            del binary, ratio
        del weighted_words, total

        self.pairs = [
            (left, right)
            for left in range(n_classes)
            for right in range(left + 1, n_classes)
        ]
        self.pair_weights = np.empty(
            (n_features, len(self.pairs)), dtype=np.float64
        )
        self.pair_bias = np.empty(len(self.pairs), dtype=np.float64)

        for column, (left, right) in enumerate(self.pairs):
            selected = (labels == left) | (labels == right)
            pair_words = words[selected].copy()
            pair_labels = (labels[selected] == right).astype(np.int32)
            ratio = self._ratio(counts[right], counts[left])

            np.multiply(
                pair_words.data,
                ratio[pair_words.indices],
                out=pair_words.data,
                casting="unsafe",
            )
            model = self._svm(1.0, int(seed) + 101 + column)
            model.fit(pair_words, pair_labels)
            self.pair_weights[:, column] = model.coef_[0] * ratio
            self.pair_bias[column] = model.intercept_[0]
            del selected, pair_words, pair_labels, ratio, model

        del words, counts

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
        character_model.fit(characters, labels)
        if n_classes == 2:
            self.char_weights = np.column_stack(
                (-character_model.coef_[0], character_model.coef_[0])
            ) * 0.10
            self.bias += np.array(
                [-character_model.intercept_[0], character_model.intercept_[0]]
            ) * 0.10
        else:
            self.char_weights = character_model.coef_.T.copy() * 0.20
            self.bias += character_model.intercept_ * 0.20
        del characters, character_model

        self.word_weights = np.ascontiguousarray(self.word_weights)
        self.char_weights = np.ascontiguousarray(self.char_weights)
        self.pair_weights = np.ascontiguousarray(self.pair_weights)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=object)
        count = len(X)
        predictions = np.empty(count, dtype=np.int64)

        if len(self.classes_) == 1:
            predictions.fill(self.classes_[0])
            return predictions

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

            ranking = np.argsort(scores, axis=1, kind="stable")
            best = ranking[:, -1]
            second = ranking[:, -2]
            rows = np.arange(stop - start)
            gap = scores[rows, best] - scores[rows, second]
            ambiguous = gap < 0.8

            if np.any(ambiguous):
                pair_scores = words @ self.pair_weights
                pair_scores += self.pair_bias

                for column, (left, right) in enumerate(self.pairs):
                    selected = ambiguous & (
                        ((best == left) & (second == right))
                        | ((best == right) & (second == left))
                    )
                    if not np.any(selected):
                        continue

                    margin = (
                        0.70 * (scores[selected, right] - scores[selected, left])
                        + 0.60 * pair_scores[selected, column]
                    )
                    best[selected] = np.where(margin > 0.0, right, left)

            predictions[start:stop] = self.classes_[best]
            del words

        return predictions
