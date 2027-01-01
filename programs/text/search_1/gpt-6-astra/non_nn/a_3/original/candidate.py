import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_csr_column_scale


class Classifier:
    def __init__(self):
        self.classes_ = None

    @staticmethod
    def _svm(C, seed):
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
    def _coefficients(model):
        if model.coef_.shape[0] == 1:
            weights = np.column_stack((-model.coef_[0], model.coef_[0]))
            bias = np.array([-model.intercept_[0], model.intercept_[0]])
        else:
            weights = model.coef_.T.copy()
            bias = model.intercept_.copy()
        return np.ascontiguousarray(weights), bias

    @staticmethod
    def _ratio(first, second):
        first = first.astype(np.float64) + 1.0
        second = second.astype(np.float64) + 1.0
        first /= first.sum()
        second /= second.sum()
        return np.log(first / second).astype(np.float32)

    def _fit_word(self, matrix, labels, seed):
        k = len(self.classes_)
        feature_count = matrix.shape[1]
        counts = np.empty((k, feature_count), dtype=np.float64)

        for c in range(k):
            subset = matrix[labels == c]
            counts[c] = np.bincount(
                subset.indices, minlength=feature_count
            )
            del subset

        plain = self._svm(1.25, seed)
        plain.fit(matrix, labels)
        weights, bias = self._coefficients(plain)
        weights *= 0.25
        bias *= 0.25
        del plain

        total = counts.sum(axis=0)
        for c in range(k):
            ratio = self._ratio(counts[c], total - counts[c])
            weighted = matrix.copy()
            inplace_csr_column_scale(weighted, ratio)
            model = self._svm(0.8, seed + c + 1)
            model.fit(weighted, (labels == c).astype(np.int32))
            weights[:, c] += 0.75 * model.coef_[0] * ratio
            bias[c] += 0.75 * model.intercept_[0]
            del weighted, model, ratio

        pair_weights = np.empty(
            (feature_count, len(self.pairs_)), dtype=np.float64
        )
        pair_bias = np.empty(len(self.pairs_), dtype=np.float64)

        for p, (first, second) in enumerate(self.pairs_):
            selected = (labels == first) | (labels == second)
            weighted = matrix[selected].copy()
            ratio = self._ratio(counts[first], counts[second])
            inplace_csr_column_scale(weighted, ratio)
            model = self._svm(0.8, seed + 31 + p)
            model.fit(
                weighted, (labels[selected] == first).astype(np.int32)
            )
            pair_weights[:, p] = model.coef_[0] * ratio
            pair_bias[p] = model.intercept_[0]
            del weighted, model, ratio

        return (
            np.ascontiguousarray(weights),
            bias,
            np.ascontiguousarray(pair_weights),
            pair_bias,
        )

    def _votes(self, scores, pair_scores, pair_weight):
        votes = np.zeros_like(scores, dtype=np.float64)
        for p, (first, second) in enumerate(self.pairs_):
            margin = np.tanh(
                0.8 * (scores[:, first] - scores[:, second])
            )
            if pair_weight:
                margin *= 1.0 - pair_weight
                margin += pair_weight * np.tanh(1.6 * pair_scores[:, p])
            votes[:, first] += margin
            votes[:, second] -= margin
        return votes

    def fit(self, X_train, y_train, seed=0):
        texts = np.asarray(X_train, dtype=object).reshape(-1)
        original_labels = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if len(texts) != len(original_labels):
            raise ValueError("X_train and y_train must have equal lengths.")
        if not len(texts):
            raise ValueError("Training data must not be empty.")

        self.classes_, labels = np.unique(
            original_labels, return_inverse=True
        )
        k = len(self.classes_)
        if k == 1:
            return self

        self.pairs_ = [
            (first, second)
            for first in range(k)
            for second in range(first + 1, k)
        ]
        rng = np.random.RandomState(int(seed))
        validation_parts = []
        training_parts = []
        for c in range(k):
            indices = np.flatnonzero(labels == c)
            rng.shuffle(indices)
            count = min(1500, max(1, len(indices) // 12))
            count = min(count, len(indices) - 1)
            validation_parts.append(indices[:count])
            training_parts.append(indices[count:])

        training = np.sort(np.concatenate(training_parts))
        validation = np.sort(np.concatenate(validation_parts))
        tune = len(validation) >= 100 and len(training) >= 500
        self.char_fraction_ = 0.22
        self.pair_fraction_ = 0.15

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2 if len(texts) >= 100 else 1,
            max_df=1.0,
            max_features=500000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        word = self.word_vectorizer.fit_transform(texts).tocsr()
        word.sort_indices()

        if tune:
            train_word = word[training]
            temporary = self._fit_word(
                train_word, labels[training], seed
            )
            del train_word
            validation_word = word[validation]
            word_scores = validation_word @ temporary[0] + temporary[1]
            pair_scores = validation_word @ temporary[2] + temporary[3]
            del temporary, validation_word

        (
            self.word_weights,
            self.word_bias,
            self.pair_weights,
            self.pair_bias,
        ) = self._fit_word(word, labels, seed)
        del word

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3 if len(texts) >= 100 else 1,
            max_df=1.0,
            max_features=240000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        character = self.char_vectorizer.fit_transform(texts).tocsr()
        character.sort_indices()

        if tune:
            train_character = character[training]
            model = self._svm(2.0, seed)
            model.fit(train_character, labels[training])
            del train_character
            weights, bias = self._coefficients(model)
            char_scores = character[validation] @ weights + bias
            del model, weights, bias

            best_correct = -1
            best_distance = np.inf
            for char_fraction in (0.12, 0.18, 0.22, 0.28, 0.34):
                combined = (
                    (1.0 - char_fraction) * word_scores
                    + char_fraction * char_scores
                )
                for pair_fraction in (0.0, 0.1, 0.2, 0.3, 0.4):
                    votes = self._votes(
                        combined, pair_scores, pair_fraction
                    )
                    correct = np.count_nonzero(
                        np.argmax(votes, axis=1) == labels[validation]
                    )
                    distance = (
                        abs(char_fraction - 0.22)
                        + abs(pair_fraction - 0.1)
                    )
                    if (
                        correct > best_correct
                        or (
                            correct == best_correct
                            and distance < best_distance
                        )
                    ):
                        best_correct = correct
                        best_distance = distance
                        self.char_fraction_ = char_fraction
                        self.pair_fraction_ = pair_fraction
            del word_scores, pair_scores, char_scores

        model = self._svm(2.0, seed)
        model.fit(character, labels)
        self.char_weights, self.char_bias = self._coefficients(model)
        del character, model
        return self

    def predict(self, X):
        if self.classes_ is None:
            raise ValueError("Call fit before predict.")

        texts = np.asarray(X, dtype=object).reshape(-1)
        result = np.empty(len(texts), dtype=np.int64)
        if len(self.classes_) == 1:
            result.fill(self.classes_[0])
            return result

        for start in range(0, len(texts), 512):
            stop = min(start + 512, len(texts))
            batch = texts[start:stop]

            word = self.word_vectorizer.transform(batch).tocsr()
            word.sort_indices()
            scores = word @ self.word_weights + self.word_bias
            pair_scores = None
            if self.pair_fraction_:
                pair_scores = word @ self.pair_weights + self.pair_bias
            del word

            character = self.char_vectorizer.transform(batch).tocsr()
            character.sort_indices()
            char_scores = character @ self.char_weights + self.char_bias
            scores *= 1.0 - self.char_fraction_
            scores += self.char_fraction_ * char_scores

            if self.pair_fraction_:
                scores = self._votes(
                    scores, pair_scores, self.pair_fraction_
                )

            result[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return result
