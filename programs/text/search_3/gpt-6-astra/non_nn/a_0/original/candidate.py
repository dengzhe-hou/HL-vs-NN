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

    @staticmethod
    def _svm(C, seed):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.001,
            max_iter=3000,
            random_state=int(seed),
        )

    @staticmethod
    def _multiclass_parameters(model):
        coefficients = np.asarray(model.coef_, dtype=np.float64)
        intercepts = np.asarray(model.intercept_, dtype=np.float64)
        if coefficients.shape[0] == 1:
            coefficients = np.vstack((-coefficients, coefficients))
            intercepts = np.concatenate((-intercepts, intercepts))
        return coefficients.T.copy(), intercepts.copy()

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y_train)
        if len(self.classes_) == 1:
            return self

        self.word_vec = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=600000,
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
            norm="l2",
        )
        words = self.word_vec.fit_transform(X_train).tocsr()
        words.sort_indices()

        ordinary = self._svm(1.25, seed)
        ordinary.fit(words, y_train)
        self.word_weights, self.bias = self._multiclass_parameters(ordinary)
        self.word_weights *= 0.25
        self.bias *= 0.25
        del ordinary

        # Document counts avoid overweighting repeated words in the
        # supervised feature transformation.
        occurrences = words.copy()
        occurrences.data.fill(1.0)
        total = np.asarray(
            occurrences.sum(axis=0), dtype=np.float64
        ).ravel()
        positive_counts = [
            np.asarray(
                occurrences[y_train == label].sum(axis=0),
                dtype=np.float64,
            ).ravel()
            for label in self.classes_
        ]
        del occurrences

        weighted_words = words.copy()
        for column, label in enumerate(self.classes_):
            positive = positive_counts[column] + 1.0
            negative = total - positive_counts[column] + 1.0
            ratio = np.log(positive / negative)
            ratio += np.log(negative.sum() / positive.sum())

            # Temper extreme odds while retaining their sign.
            ratio = np.sign(ratio) * np.abs(ratio) ** 0.85
            ratio32 = ratio.astype(np.float32)
            np.multiply(
                words.data,
                ratio32[words.indices],
                out=weighted_words.data,
            )

            binary = self._svm(2.0, int(seed) + column + 1)
            binary.fit(
                weighted_words,
                (y_train == label).astype(np.int32),
            )
            self.word_weights[:, column] += (
                0.55 * binary.coef_[0] * ratio32
            )
            self.bias[column] += 0.55 * binary.intercept_[0]
            del binary, positive, negative, ratio, ratio32

        del words, weighted_words, positive_counts, total

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 6),
            min_df=4,
            max_features=240000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
        )
        characters = self.char_vec.fit_transform(X_train).tocsr()
        characters.sort_indices()

        character_model = self._svm(2.5, int(seed) + 17)
        character_model.fit(characters, y_train)
        self.char_weights, character_bias = self._multiclass_parameters(
            character_model
        )
        self.char_weights *= 0.20
        self.bias += 0.20 * character_bias
        del characters, character_model, character_bias

        self.word_weights = np.ascontiguousarray(self.word_weights)
        self.char_weights = np.ascontiguousarray(self.char_weights)
        return self

    def predict(self, X):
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
            del words

            characters = self.char_vec.transform(texts).tocsr()
            characters.sort_indices()
            scores += characters @ self.char_weights
            scores += self.bias

            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
