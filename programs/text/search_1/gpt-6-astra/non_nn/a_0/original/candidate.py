import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_csr_column_scale


class Classifier:
    def __init__(self):
        self.classes_ = None
        self.word_vectorizer = None
        self.char_vectorizer = None

    @staticmethod
    def _model(C, seed):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.002,
            max_iter=2000,
            random_state=int(seed),
        )

    @staticmethod
    def _coefficients(model, class_count):
        if class_count == 2:
            weights = np.column_stack((-model.coef_[0], model.coef_[0]))
            bias = np.array([-model.intercept_[0], model.intercept_[0]])
        else:
            weights = model.coef_.T.copy()
            bias = model.intercept_.copy()
        return weights, bias

    @staticmethod
    def _ratio(positive_counts, negative_counts):
        positive = positive_counts.astype(np.float64) + 1.0
        negative = negative_counts.astype(np.float64) + 1.0
        ratio = np.log(positive) - np.log(negative)
        ratio += np.log(negative.sum()) - np.log(positive.sum())
        return ratio.astype(np.float32)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)

        texts = np.asarray(X_train, dtype=object).reshape(-1)
        labels = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if len(texts) != len(labels):
            raise ValueError("X_train and y_train must have equal lengths.")
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")

        self.classes_, encoded = np.unique(labels, return_inverse=True)
        class_count = len(self.classes_)
        if class_count == 1:
            return self

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 4),
            min_df=2,
            max_df=0.995,
            max_features=500000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        words = self.word_vectorizer.fit_transform(texts).tocsr()
        words.sort_indices()
        feature_count = words.shape[1]

        model = self._model(1.25, seed)
        model.fit(words, encoded)
        weights, bias = self._coefficients(model, class_count)
        self.word_weights = 0.25 * weights
        self.word_bias = 0.25 * bias
        del model, weights, bias

        counts = np.empty((class_count, feature_count), dtype=np.float64)
        for column in range(class_count):
            subset = words[encoded == column]
            counts[column] = np.bincount(
                subset.indices, minlength=feature_count
            )
            del subset
        total_counts = counts.sum(axis=0)

        for column in range(class_count):
            ratio = self._ratio(counts[column], total_counts - counts[column])
            weighted = words.copy()
            inplace_csr_column_scale(weighted, ratio)

            model = self._model(0.8, seed + column)
            model.fit(weighted, (encoded == column).astype(np.int32))
            self.word_weights[:, column] += 0.75 * model.coef_[0] * ratio
            self.word_bias[column] += 0.75 * model.intercept_[0]
            del weighted, model, ratio

        self.pairs_ = [
            (left, right)
            for left in range(class_count)
            for right in range(left + 1, class_count)
        ]
        self.pair_weights = np.empty(
            (feature_count, len(self.pairs_)), dtype=np.float64
        )
        self.pair_bias = np.empty(len(self.pairs_), dtype=np.float64)

        for pair_index, (left, right) in enumerate(self.pairs_):
            selected = (encoded == left) | (encoded == right)
            pair_labels = (encoded[selected] == right).astype(np.int32)
            pair_matrix = words[selected].copy()

            ratio = self._ratio(counts[right], counts[left])
            np.clip(ratio, -4.0, 4.0, out=ratio)
            inplace_csr_column_scale(pair_matrix, ratio)

            model = self._model(0.65, seed + 100 + pair_index)
            model.fit(pair_matrix, pair_labels)
            self.pair_weights[:, pair_index] = model.coef_[0] * ratio
            self.pair_bias[pair_index] = model.intercept_[0]
            del selected, pair_labels, pair_matrix, model, ratio

        del words, counts, total_counts

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.995,
            max_features=220000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        characters = self.char_vectorizer.fit_transform(texts).tocsr()
        characters.sort_indices()

        model = self._model(2.0, seed)
        model.fit(characters, encoded)
        self.char_weights, self.char_bias = self._coefficients(
            model, class_count
        )
        del model, characters

        self.word_weights = np.ascontiguousarray(self.word_weights)
        self.char_weights = np.ascontiguousarray(self.char_weights)
        self.pair_weights = np.ascontiguousarray(self.pair_weights)
        return self

    def predict(self, X):
        if self.classes_ is None:
            raise ValueError("Call fit before predict.")

        texts = np.asarray(X, dtype=object).reshape(-1)
        predictions = np.empty(len(texts), dtype=np.int64)
        if len(texts) == 0:
            return predictions
        if len(self.classes_) == 1:
            predictions.fill(self.classes_[0])
            return predictions

        for start in range(0, len(texts), 512):
            stop = min(start + 512, len(texts))
            batch = texts[start:stop]

            words = self.word_vectorizer.transform(batch).tocsr()
            words.sort_indices()
            scores = words @ self.word_weights
            scores += self.word_bias
            scores *= 0.78

            characters = self.char_vectorizer.transform(batch).tocsr()
            characters.sort_indices()
            char_scores = characters @ self.char_weights
            char_scores += self.char_bias
            scores += 0.22 * char_scores

            order = np.argsort(scores, axis=1, kind="stable")
            first = order[:, -1]
            second = order[:, -2]
            winners = first.copy()

            for pair_index, (left, right) in enumerate(self.pairs_):
                relevant = (
                    ((first == left) & (second == right))
                    | ((first == right) & (second == left))
                )
                rows = np.flatnonzero(relevant)
                if rows.size == 0:
                    continue

                pair_margin = np.asarray(
                    words[rows] @ self.pair_weights[:, pair_index]
                ).reshape(-1)
                pair_margin += self.pair_bias[pair_index]
                np.clip(pair_margin, -2.5, 2.5, out=pair_margin)

                base_margin = scores[rows, right] - scores[rows, left]
                combined_margin = 0.70 * base_margin + 0.30 * pair_margin
                winners[rows] = np.where(combined_margin > 0.0, right, left)

            predictions[start:stop] = self.classes_[winners]

        return predictions
