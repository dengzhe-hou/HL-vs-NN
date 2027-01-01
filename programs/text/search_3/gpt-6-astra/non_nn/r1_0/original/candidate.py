import numpy as np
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
        X_train = np.asarray(X_train, dtype=object)
        y_train = np.asarray(y_train, dtype=np.int64)
        self.classes = np.unique(y_train)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.98,
            max_features=450000,
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(3, 5),
            min_df=3,
            max_features=200000,
            dtype=np.float32,
        )

        word = self.word_vectorizer.fit_transform(X_train).tocsr()
        word.sort_indices()
        n_word = word.shape[1]

        indicators = (
            y_train[:, None] == self.classes[None, :]
        ).astype(np.float64)
        positive_counts = np.asarray(word.T @ indicators)
        total_counts = np.asarray(word.sum(axis=0)).ravel().astype(np.float64)
        del indicators

        nb_weights = np.empty(
            (n_word, len(self.classes)), dtype=np.float64
        )
        nb_intercept = np.empty(len(self.classes), dtype=np.float64)

        for k, label in enumerate(self.classes):
            positive = positive_counts[:, k] + 1.0
            negative = np.maximum(
                total_counts - positive_counts[:, k], 0.0
            ) + 1.0
            ratio = (
                np.log(positive)
                - np.log(positive.sum())
                - np.log(negative)
                + np.log(negative.sum())
            )
            ratio = np.clip(ratio, -4.0, 4.0)
            ratio = (
                np.sign(ratio) * np.abs(ratio) ** 0.75
            ).astype(np.float32)

            weighted_word = word.copy()
            weighted_word.data *= ratio[weighted_word.indices]

            binary_model = LinearSVC(
                C=1.0,
                penalty="l2",
                loss="squared_hinge",
                dual=True,
                tol=1e-3,
                max_iter=1500,
                random_state=int(seed) + k,
            )
            binary_model.fit(
                weighted_word, (y_train == label).astype(np.int32)
            )
            nb_weights[:, k] = binary_model.coef_[0] * ratio
            nb_intercept[k] = binary_model.intercept_[0]
            del weighted_word, binary_model

        del positive_counts, total_counts

        char = self.char_vectorizer.fit_transform(X_train).tocsr()
        char.sort_indices()
        char_scale = 0.55
        char.data *= np.float32(char_scale)
        combined = sparse.hstack(
            (word, char), format="csr", dtype=np.float32
        )
        del word, char

        joint_model = LinearSVC(
            C=1.5,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=1e-3,
            max_iter=1800,
            random_state=int(seed),
        )
        joint_model.fit(combined, y_train)
        del combined

        joint_fraction = 0.70
        nb_fraction = 1.0 - joint_fraction
        self.word_weights = np.ascontiguousarray(
            joint_fraction * joint_model.coef_[:, :n_word].T
            + nb_fraction * nb_weights
        )
        self.char_weights = np.ascontiguousarray(
            joint_fraction
            * char_scale
            * joint_model.coef_[:, n_word:].T
        )
        self.intercept = (
            joint_fraction * joint_model.intercept_
            + nb_fraction * nb_intercept
        )
        del nb_weights, joint_model
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=object)
        result = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 1024):
            stop = min(start + 1024, len(X))
            batch = X[start:stop]

            word = self.word_vectorizer.transform(batch).tocsr()
            word.sort_indices()
            scores = np.asarray(word @ self.word_weights)
            del word

            char = self.char_vectorizer.transform(batch).tocsr()
            char.sort_indices()
            scores += char @ self.char_weights
            scores += self.intercept

            result[start:stop] = self.classes[np.argmax(scores, axis=1)]

        return result
