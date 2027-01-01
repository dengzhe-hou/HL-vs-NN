import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.word_weights = None
        self.word_intercept = None
        self.char_weights = None
        self.char_intercept = None

    @staticmethod
    def _texts(X):
        return [
            str(s).replace("&quot;", '"')
                  .replace("&amp;", "&")
                  .replace("&#39;", "'")
                  .replace("&lt;", "<")
                  .replace("&gt;", ">")
                  .replace("\\n", " ")
            for s in X
        ]

    @staticmethod
    def _svm(C, seed, max_iter=1800):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.002,
            max_iter=max_iter,
            fit_intercept=True,
            intercept_scaling=1.0,
            random_state=int(seed),
        )

    def fit(self, X_train, y_train, seed=0):
        texts = self._texts(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w[\w'-]*\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.99,
            max_features=450000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        word = self.word_vectorizer.fit_transform(texts).tocsr()
        word.sort_indices()

        regular = self._svm(1.0, seed)
        regular.fit(word, y)

        n_classes = len(self.classes_)
        n_features = word.shape[1]

        if n_classes == 1:
            self.constant_ = int(self.classes_[0])
            return self

        if n_classes == 2:
            regular_weights = np.vstack(
                (-regular.coef_[0], regular.coef_[0])
            )
            regular_intercept = np.array(
                [-regular.intercept_[0], regular.intercept_[0]]
            )
        else:
            regular_weights = regular.coef_
            regular_intercept = regular.intercept_

        combined_weights = (
            0.35 * regular_weights
        ).astype(np.float32)
        combined_intercept = (
            0.35 * regular_intercept
        ).astype(np.float64)
        del regular, regular_weights, regular_intercept

        total_counts = np.bincount(
            word.indices, minlength=n_features
        ).astype(np.float64)

        original_data = word.data.copy()

        for k, label in enumerate(self.classes_):
            positive = (y == label)
            positive_matrix = word[positive]
            positive_counts = np.bincount(
                positive_matrix.indices, minlength=n_features
            ).astype(np.float64)
            del positive_matrix

            negative_counts = total_counts - positive_counts
            positive_counts += 1.0
            negative_counts += 1.0

            ratio = (
                np.log(positive_counts)
                - np.log(negative_counts)
                + np.log(negative_counts.sum())
                - np.log(positive_counts.sum())
            )
            ratio = np.clip(ratio, -5.0, 5.0).astype(np.float32)
            del positive_counts, negative_counts

            # Chunking bounds temporary storage during feature scaling.
            chunk_size = 2000000
            for start in range(0, word.nnz, chunk_size):
                stop = min(start + chunk_size, word.nnz)
                word.data[start:stop] = (
                    original_data[start:stop]
                    * ratio[word.indices[start:stop]]
                )

            binary = self._svm(0.65, int(seed) + k + 1)
            binary.fit(word, positive.astype(np.int32))

            combined_weights[k] += (
                0.65 * binary.coef_[0] * ratio
            ).astype(np.float32)
            combined_intercept[k] += 0.65 * binary.intercept_[0]
            del binary, ratio, positive

        self.word_weights = np.ascontiguousarray(
            combined_weights.T, dtype=np.float32
        )
        self.word_intercept = combined_intercept

        del word, original_data, total_counts, combined_weights

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.99,
            max_features=220000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        chars = self.char_vectorizer.fit_transform(texts).tocsr()
        chars.sort_indices()
        del texts

        char_model = self._svm(1.0, int(seed) + 17, max_iter=1600)
        char_model.fit(chars, y)

        if n_classes == 2:
            char_weights = np.vstack(
                (-char_model.coef_[0], char_model.coef_[0])
            )
            char_intercept = np.array(
                [-char_model.intercept_[0], char_model.intercept_[0]]
            )
        else:
            char_weights = char_model.coef_
            char_intercept = char_model.intercept_

        self.char_weights = np.ascontiguousarray(
            char_weights.T, dtype=np.float32
        )
        self.char_intercept = np.asarray(
            char_intercept, dtype=np.float64
        ).copy()

        return self

    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        if len(self.classes_) == 1:
            return np.full(n, self.constant_, dtype=np.int64)

        predictions = np.empty(n, dtype=np.int64)

        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            texts = self._texts(X[start:stop])

            word = self.word_vectorizer.transform(texts)
            word.sort_indices()
            scores = np.asarray(
                word @ self.word_weights, dtype=np.float64
            )
            scores += self.word_intercept
            scores *= 0.78

            chars = self.char_vectorizer.transform(texts)
            chars.sort_indices()
            char_scores = np.asarray(
                chars @ self.char_weights, dtype=np.float64
            )
            char_scores += self.char_intercept
            scores += 0.22 * char_scores

            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
