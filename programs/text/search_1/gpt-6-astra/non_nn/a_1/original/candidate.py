import numpy as np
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
    def _parameters(model, class_count):
        if class_count == 2:
            weights = np.column_stack((-model.coef_[0], model.coef_[0]))
            bias = np.array(
                [-model.intercept_[0], model.intercept_[0]],
                dtype=np.float64,
            )
        else:
            weights = model.coef_.T.copy()
            bias = model.intercept_.copy()
        return weights, bias

    def _fit_view(
        self, matrix, labels, seed, plain_C, nb_C, nb_weight, ratio_power
    ):
        model = self._model(plain_C, seed)
        model.fit(matrix, labels)
        weights, bias = self._parameters(model, len(self.classes_))
        weights *= 1.0 - nb_weight
        bias *= 1.0 - nb_weight
        del model

        feature_count = matrix.shape[1]
        total = np.bincount(
            matrix.indices, minlength=feature_count
        ).astype(np.float64)

        for column, label in enumerate(self.classes_):
            positive = labels == label
            subset = matrix[positive]
            positive_count = np.bincount(
                subset.indices, minlength=feature_count
            ).astype(np.float64)
            del subset

            negative_count = total - positive_count
            positive_count += 1.0
            negative_count += 1.0
            positive_count /= positive_count.sum()
            negative_count /= negative_count.sum()
            ratio = np.log(positive_count / negative_count)
            if ratio_power != 1.0:
                ratio = np.sign(ratio) * np.abs(ratio) ** ratio_power
            ratio = ratio.astype(np.float32)
            del positive_count, negative_count

            weighted = matrix.copy()
            inplace_csr_column_scale(weighted, ratio)

            binary = self._model(nb_C, seed + column + 1)
            binary.fit(weighted, positive.astype(np.int32))
            weights[:, column] += nb_weight * binary.coef_[0] * ratio
            bias[column] += nb_weight * binary.intercept_[0]
            del weighted, binary, ratio

        return np.ascontiguousarray(weights), np.ascontiguousarray(bias)

    def fit(self, X_train, y_train, seed=0):
        texts = np.asarray(X_train, dtype=object).reshape(-1)
        labels = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if len(texts) != len(labels):
            raise ValueError("X_train and y_train must have equal lengths.")
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")

        self.classes_ = np.unique(labels)
        self.word_vectorizer = None
        self.char_vectorizer = None
        if len(self.classes_) == 1:
            return self

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 4),
            min_df=2,
            max_df=0.995,
            max_features=550000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        word_matrix = self.word_vectorizer.fit_transform(texts).tocsr()
        word_matrix.sort_indices()

        self.word_weights, self.word_bias = self._fit_view(
            word_matrix,
            labels,
            seed=int(seed),
            plain_C=1.25,
            nb_C=0.8,
            nb_weight=0.75,
            ratio_power=1.0,
        )
        del word_matrix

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
        char_matrix = self.char_vectorizer.fit_transform(texts).tocsr()
        char_matrix.sort_indices()

        self.char_weights, self.char_bias = self._fit_view(
            char_matrix,
            labels,
            seed=int(seed) + 17,
            plain_C=2.0,
            nb_C=1.0,
            nb_weight=0.35,
            ratio_power=0.75,
        )
        del char_matrix

        self.word_weights *= 0.78
        self.char_weights *= 0.22
        self.bias_ = 0.78 * self.word_bias + 0.22 * self.char_bias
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

            word_matrix = self.word_vectorizer.transform(batch).tocsr()
            word_matrix.sort_indices()
            scores = word_matrix @ self.word_weights
            del word_matrix

            char_matrix = self.char_vectorizer.transform(batch).tocsr()
            char_matrix.sort_indices()
            scores += char_matrix @ self.char_weights
            scores += self.bias_
            del char_matrix

            predictions[start:stop] = self.classes_[scores.argmax(axis=1)]

        return predictions
