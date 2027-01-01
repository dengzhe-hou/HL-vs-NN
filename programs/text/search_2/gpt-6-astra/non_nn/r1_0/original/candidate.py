import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None

    @staticmethod
    def _svm(seed, c):
        return LinearSVC(
            C=c,
            dual=True,
            tol=0.001,
            max_iter=1800,
            random_state=seed,
        )

    @staticmethod
    def _scores(matrix, coefficients, intercepts):
        return np.asarray(matrix @ coefficients.T) + intercepts

    def _fit_plain(self, matrix, labels, seed, c):
        model = self._svm(seed, c)
        model.fit(matrix, labels)
        return model.coef_.copy(), model.intercept_.copy()

    def _fit_nb(self, matrix, labels, seed):
        binary = matrix.copy()
        binary.data.fill(1.0)

        total = np.asarray(binary.sum(axis=0), dtype=np.float64).ravel()
        vocabulary_size = matrix.shape[1]
        coefficients = np.empty((4, vocabulary_size), dtype=np.float64)
        intercepts = np.empty(4, dtype=np.float64)

        for label in range(4):
            positive = labels == label
            positive_counts = np.asarray(
                binary[positive].sum(axis=0), dtype=np.float64
            ).ravel()
            negative_counts = total - positive_counts

            positive_counts += 1.0
            negative_counts += 1.0
            positive_counts /= positive_counts.sum()
            negative_counts /= negative_counts.sum()

            ratio = np.log(positive_counts / negative_counts)
            ratio = (
                np.sign(ratio) * np.power(np.abs(ratio), 0.75)
            ).astype(np.float32)

            weighted = matrix.copy()
            weighted.data *= ratio[weighted.indices]

            model = self._svm(seed + label, 1.5)
            model.fit(weighted, positive.astype(np.int32))
            coefficients[label] = model.coef_[0] * ratio
            intercepts[label] = model.intercept_[0]
            del weighted, model

        return coefficients, intercepts

    @staticmethod
    def _score_scale(scores):
        centered = scores - scores.mean(axis=1, keepdims=True)
        return max(float(np.sqrt(np.mean(centered * centered))), 1e-8)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int32)
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=min(6000, max(4, int(0.0625 * len(labels)))),
            random_state=seed,
        )
        training_indices, validation_indices = next(
            splitter.split(np.zeros(len(labels), dtype=np.uint8), labels)
        )
        training_labels = labels[training_indices]
        validation_labels = labels[validation_indices]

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
        word_matrix = self.word_vectorizer.fit_transform(texts).tocsr()
        word_matrix.sort_indices()
        training_matrix = word_matrix[training_indices]
        validation_matrix = word_matrix[validation_indices]

        coefficients, intercepts = self._fit_plain(
            training_matrix, training_labels, seed, 1.0
        )
        plain_validation = self._scores(
            validation_matrix, coefficients, intercepts
        )

        coefficients, intercepts = self._fit_nb(
            training_matrix, training_labels, seed
        )
        nb_validation = self._scores(
            validation_matrix, coefficients, intercepts
        )
        del training_matrix, validation_matrix, coefficients, intercepts

        plain_coefficients, plain_intercepts = self._fit_plain(
            word_matrix, labels, seed, 1.0
        )
        nb_coefficients, nb_intercepts = self._fit_nb(
            word_matrix, labels, seed
        )
        del word_matrix

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_features=200000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        char_matrix = self.char_vectorizer.fit_transform(texts).tocsr()
        char_matrix.sort_indices()
        training_matrix = char_matrix[training_indices]
        validation_matrix = char_matrix[validation_indices]

        coefficients, intercepts = self._fit_plain(
            training_matrix, training_labels, seed, 3.0
        )
        char_validation = self._scores(
            validation_matrix, coefficients, intercepts
        )
        del training_matrix, validation_matrix, coefficients, intercepts

        self.char_coefficients, self.char_intercepts = self._fit_plain(
            char_matrix, labels, seed, 3.0
        )
        del char_matrix

        scales = np.array(
            [
                self._score_scale(plain_validation),
                self._score_scale(nb_validation),
                self._score_scale(char_validation),
            ],
            dtype=np.float64,
        )
        plain_validation /= scales[0]
        nb_validation /= scales[1]
        char_validation /= scales[2]

        best_key = None
        best_weights = None
        for char_units in range(0, 10):
            for nb_units in range(0, 21 - char_units):
                plain_units = 20 - char_units - nb_units
                weights = np.array(
                    [plain_units, nb_units, char_units], dtype=np.float64
                ) / 20.0
                scores = (
                    weights[0] * plain_validation
                    + weights[1] * nb_validation
                    + weights[2] * char_validation
                )
                correct = int(
                    np.count_nonzero(scores.argmax(axis=1) == validation_labels)
                )
                preference = -float(
                    np.sum((weights - np.array([0.30, 0.45, 0.25])) ** 2)
                )
                key = (correct, preference)
                if best_key is None or key > best_key:
                    best_key = key
                    best_weights = weights

        weights = best_weights / scales
        self.word_coefficients = (
            weights[0] * plain_coefficients + weights[1] * nb_coefficients
        )
        self.word_intercepts = (
            weights[0] * plain_intercepts + weights[1] * nb_intercepts
        )
        self.char_coefficients *= weights[2]
        self.char_intercepts *= weights[2]
        self.use_char = bool(best_weights[2] > 0)
        return self

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        predictions = np.empty(len(texts), dtype=np.int64)

        for start in range(0, len(texts), 2048):
            stop = min(start + 2048, len(texts))
            batch = texts[start:stop]
            words = self.word_vectorizer.transform(batch).tocsr()
            words.sort_indices()
            scores = self._scores(
                words, self.word_coefficients, self.word_intercepts
            )

            if self.use_char:
                characters = self.char_vectorizer.transform(batch).tocsr()
                characters.sort_indices()
                scores += self._scores(
                    characters, self.char_coefficients, self.char_intercepts
                )

            predictions[start:stop] = scores.argmax(axis=1)

        return predictions
