import numpy as np
import torch
from scipy import sparse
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
        seed = int(seed)

        if len(self.classes_) == 1:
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
        n_word_features = words.shape[1]
        n_classes = len(self.classes_)

        self.word_weights = np.zeros(
            (n_word_features, n_classes), dtype=np.float64
        )
        self.bias = np.zeros(n_classes, dtype=np.float64)

        ordinary = LinearSVC(
            C=1.0,
            dual=True,
            tol=0.001,
            max_iter=2500,
            random_state=seed,
        )
        ordinary.fit(words, y_train)
        coef, intercept = self._multiclass_parameters(ordinary)
        self.word_weights += 0.15 * coef.T
        self.bias += 0.15 * intercept
        del ordinary, coef, intercept

        occurrences = words.copy()
        occurrences.data.fill(1.0)
        positive_counts = np.empty(
            (n_classes, n_word_features), dtype=np.float64
        )
        for column, label in enumerate(self.classes_):
            positive_counts[column] = np.asarray(
                occurrences[y_train == label].sum(axis=0),
                dtype=np.float64,
            ).ravel()
        del occurrences
        total = positive_counts.sum(axis=0)

        weighted_words = words.copy()
        for column, label in enumerate(self.classes_):
            positive = positive_counts[column] + 1.0
            negative = total - positive_counts[column] + 1.0
            ratio = np.log(positive / positive.sum())
            ratio -= np.log(negative / negative.sum())

            weighted_words.data[:] = words.data
            weighted_words.data *= ratio[words.indices].astype(
                np.float32, copy=False
            )

            binary = LinearSVC(
                C=1.5,
                dual=True,
                tol=0.001,
                max_iter=2500,
                random_state=seed + column + 1,
            )
            binary.fit(
                weighted_words,
                (y_train == label).astype(np.int32),
            )
            self.word_weights[:, column] += (
                0.55 * binary.coef_[0] * ratio
            )
            self.bias[column] += 0.55 * binary.intercept_[0]
            del binary, positive, negative, ratio

        del weighted_words, positive_counts, total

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
            random_state=seed + 17,
        )
        character_model.fit(characters, y_train)
        coef, intercept = self._multiclass_parameters(character_model)
        self.char_weights = 0.10 * coef.T.copy()
        self.bias += 0.10 * intercept
        del character_model, coef, intercept

        # Joint fitting lets character evidence complement word evidence.
        char_scale = np.float32(0.6)
        characters.data *= char_scale
        combined = sparse.hstack(
            (words, characters), format="csr", dtype=np.float32
        )
        del words, characters
        combined.sort_indices()

        joint_model = LinearSVC(
            C=1.5,
            dual=True,
            tol=0.001,
            max_iter=2500,
            random_state=seed + 29,
        )
        joint_model.fit(combined, y_train)
        coef, intercept = self._multiclass_parameters(joint_model)
        self.word_weights += 0.20 * coef[:, :n_word_features].T
        self.char_weights += (
            0.20 * float(char_scale) * coef[:, n_word_features:].T
        )
        self.bias += 0.20 * intercept
        del joint_model, combined, coef, intercept

        self.word_weights = np.ascontiguousarray(self.word_weights)
        self.char_weights = np.ascontiguousarray(self.char_weights)
        return self

    @staticmethod
    def _multiclass_parameters(model):
        coef = np.asarray(model.coef_, dtype=np.float64)
        intercept = np.asarray(model.intercept_, dtype=np.float64)
        if len(model.classes_) == 2:
            coef = np.concatenate((-coef, coef), axis=0)
            intercept = np.concatenate((-intercept, intercept))
        return coef, intercept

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
