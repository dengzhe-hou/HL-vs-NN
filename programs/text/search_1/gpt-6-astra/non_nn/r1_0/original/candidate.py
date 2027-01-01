import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_csr_column_scale


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.classes_ = None

    @staticmethod
    def _linear_model(C, seed):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.002,
            max_iter=2000,
            random_state=int(seed),
        )

    def fit(self, X_train, y_train, seed=0):
        texts = np.asarray(X_train, dtype=object).reshape(-1)
        labels = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if len(texts) != len(labels):
            raise ValueError("X_train and y_train must have equal lengths.")
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")

        self.classes_ = np.unique(labels)
        if len(self.classes_) == 1:
            return self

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

        plain = self._linear_model(C=1.25, seed=seed)
        plain.fit(word_matrix, labels)

        if len(self.classes_) == 2:
            plain_weights = np.column_stack(
                (-plain.coef_[0], plain.coef_[0])
            )
            plain_bias = np.array(
                [-plain.intercept_[0], plain.intercept_[0]]
            )
        else:
            plain_weights = plain.coef_.T.copy()
            plain_bias = plain.intercept_.copy()

        self.word_weights = 0.25 * plain_weights
        self.word_bias = 0.25 * plain_bias
        del plain, plain_weights, plain_bias

        feature_count = word_matrix.shape[1]
        total_documents = np.bincount(
            word_matrix.indices, minlength=feature_count
        ).astype(np.float64)

        for column, label in enumerate(self.classes_):
            positive = labels == label
            positive_matrix = word_matrix[positive]
            positive_documents = np.bincount(
                positive_matrix.indices, minlength=feature_count
            ).astype(np.float64)
            del positive_matrix

            negative_documents = total_documents - positive_documents
            positive_documents += 1.0
            negative_documents += 1.0
            positive_documents /= positive_documents.sum()
            negative_documents /= negative_documents.sum()

            ratio = np.log(
                positive_documents / negative_documents
            ).astype(np.float32)
            del positive_documents, negative_documents

            weighted_matrix = word_matrix.copy()
            inplace_csr_column_scale(weighted_matrix, ratio)

            binary = self._linear_model(C=0.8, seed=seed + column)
            binary.fit(weighted_matrix, positive.astype(np.int32))

            self.word_weights[:, column] += (
                0.75 * binary.coef_[0] * ratio
            )
            self.word_bias[column] += 0.75 * binary.intercept_[0]
            del weighted_matrix, binary, ratio

        del word_matrix, total_documents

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

        character_model = self._linear_model(C=2.0, seed=seed)
        character_model.fit(char_matrix, labels)

        if len(self.classes_) == 2:
            self.char_weights = np.column_stack(
                (-character_model.coef_[0], character_model.coef_[0])
            )
            self.char_bias = np.array(
                [-character_model.intercept_[0],
                 character_model.intercept_[0]]
            )
        else:
            self.char_weights = character_model.coef_.T.copy()
            self.char_bias = character_model.intercept_.copy()

        self.word_weights = np.ascontiguousarray(self.word_weights)
        self.char_weights = np.ascontiguousarray(self.char_weights)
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

        for start in range(0, len(texts), 1024):
            stop = min(start + 1024, len(texts))
            batch = texts[start:stop]

            word_matrix = self.word_vectorizer.transform(batch).tocsr()
            word_matrix.sort_indices()
            scores = word_matrix @ self.word_weights
            scores += self.word_bias
            scores *= 0.78

            char_matrix = self.char_vectorizer.transform(batch).tocsr()
            char_matrix.sort_indices()
            char_scores = char_matrix @ self.char_weights
            char_scores += self.char_bias
            scores += 0.22 * char_scores

            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
