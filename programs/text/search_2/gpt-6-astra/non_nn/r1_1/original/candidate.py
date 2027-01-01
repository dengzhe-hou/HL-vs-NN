import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.word_weights = None
        self.char_weights = None
        self.intercept = None
        self.classes = None

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes = np.unique(labels)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=450000,
            dtype=np.float32,
            norm="l2",
        )
        word_matrix = self.word_vectorizer.fit_transform(texts).tocsr()
        word_matrix.sort_indices()

        word_model = LinearSVC(
            C=1.5,
            dual=True,
            tol=1e-4,
            max_iter=2500,
            random_state=int(seed),
        )
        word_model.fit(word_matrix, labels)

        self.word_weights = (
            0.50 * word_model.coef_.T
        ).astype(np.float64, copy=True)
        self.intercept = (
            0.50 * word_model.intercept_
        ).astype(np.float64, copy=True)
        del word_model

        # Estimate class-specific log odds from document occurrence counts.
        occurrence = sparse.csr_matrix(
            (
                np.ones(word_matrix.nnz, dtype=np.float32),
                word_matrix.indices,
                word_matrix.indptr,
            ),
            shape=word_matrix.shape,
            copy=False,
        )
        membership = sparse.csr_matrix(
            (
                np.ones(labels.size, dtype=np.float32),
                (labels, np.arange(labels.size)),
            ),
            shape=(4, labels.size),
        )
        class_counts = (membership @ occurrence).toarray().astype(np.float64)
        total_counts = class_counts.sum(axis=0)
        del membership, occurrence

        nb_weights = np.empty_like(self.word_weights)
        nb_intercepts = np.empty(self.classes.size, dtype=np.float64)

        weighted = word_matrix.copy()
        chunk_size = 1000000
        for column, label in enumerate(self.classes):
            positive = class_counts[int(label)] + 1.0
            negative = total_counts - class_counts[int(label)] + 1.0
            positive /= positive.sum()
            negative /= negative.sum()
            ratio = np.log(positive / negative).astype(np.float32)

            for start in range(0, word_matrix.nnz, chunk_size):
                stop = min(start + chunk_size, word_matrix.nnz)
                weighted.data[start:stop] = (
                    word_matrix.data[start:stop]
                    * ratio[word_matrix.indices[start:stop]]
                )

            binary_model = LinearSVC(
                C=0.65,
                dual=True,
                tol=1e-4,
                max_iter=2500,
                random_state=int(seed) + column + 1,
            )
            binary_model.fit(
                weighted, (labels == label).astype(np.int32)
            )
            nb_weights[:, column] = binary_model.coef_[0] * ratio
            nb_intercepts[column] = binary_model.intercept_[0]
            del binary_model

        self.word_weights += 0.30 * nb_weights
        self.intercept += 0.30 * nb_intercepts

        del weighted, word_matrix, class_counts, total_counts
        del nb_weights, nb_intercepts, positive, negative, ratio

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(3, 5),
            min_df=3,
            max_features=180000,
            dtype=np.float32,
            norm="l2",
        )
        char_matrix = self.char_vectorizer.fit_transform(texts).tocsr()
        char_matrix.sort_indices()

        char_model = LinearSVC(
            C=3.0,
            dual=True,
            tol=1e-4,
            max_iter=2500,
            random_state=int(seed) + 11,
        )
        char_model.fit(char_matrix, labels)
        self.char_weights = (
            0.20 * char_model.coef_.T
        ).astype(np.float64, copy=True)
        self.intercept += 0.20 * char_model.intercept_

        del char_model, char_matrix
        self.word_weights = np.ascontiguousarray(self.word_weights)
        self.char_weights = np.ascontiguousarray(self.char_weights)
        return self

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        predictions = np.empty(texts.size, dtype=np.int64)

        for start in range(0, texts.size, 512):
            stop = min(start + 512, texts.size)
            batch = texts[start:stop]

            word_matrix = self.word_vectorizer.transform(batch).tocsr()
            word_matrix.sort_indices()
            scores = word_matrix @ self.word_weights
            del word_matrix

            char_matrix = self.char_vectorizer.transform(batch).tocsr()
            char_matrix.sort_indices()
            scores += char_matrix @ self.char_weights
            scores += self.intercept

            predictions[start:stop] = self.classes[
                np.argmax(scores, axis=1)
            ]

        return predictions
