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
        self.pair_weights = None
        self.pair_intercepts = None

    @staticmethod
    def _texts(X):
        return [
            str(s).replace("&quot;", '"')
                  .replace("&amp;", "&")
                  .replace("&#39;", "'")
                  .replace("&apos;", "'")
                  .replace("&lt;", "<")
                  .replace("&gt;", ">")
                  .replace("\\n", " ")
                  .replace("\u00a0", " ")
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

    @staticmethod
    def _parameters(model, n_classes):
        if n_classes == 2:
            weights = np.vstack((-model.coef_[0], model.coef_[0]))
            intercept = np.array(
                [-model.intercept_[0], model.intercept_[0]],
                dtype=np.float64,
            )
        else:
            weights = model.coef_
            intercept = model.intercept_
        return weights, intercept

    @staticmethod
    def _ratio(positive_counts, negative_counts):
        positive = positive_counts.astype(np.float64) + 1.0
        negative = negative_counts.astype(np.float64) + 1.0
        ratio = (
            np.log(positive)
            - np.log(negative)
            + np.log(negative.sum())
            - np.log(positive.sum())
        )
        return np.clip(ratio, -5.0, 5.0).astype(np.float32)

    @staticmethod
    def _scale(matrix, original, ratio):
        chunk_size = 2000000
        for start in range(0, matrix.nnz, chunk_size):
            stop = min(start + chunk_size, matrix.nnz)
            matrix.data[start:stop] = (
                original[start:stop] * ratio[matrix.indices[start:stop]]
            )

    def fit(self, X_train, y_train, seed=0):
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        if n_classes == 0:
            raise ValueError("Training data must contain at least one class.")
        if n_classes == 1:
            self.constant_ = int(self.classes_[0])
            return self

        texts = self._texts(X_train)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w[\w'-]*\b",
            ngram_range=(1, 4),
            min_df=2,
            max_df=0.99,
            max_features=500000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        word = self.word_vectorizer.fit_transform(texts).tocsr()
        word.sort_indices()
        n_features = word.shape[1]

        regular = self._svm(1.0, seed)
        regular.fit(word, encoded_y)
        regular_weights, regular_intercept = self._parameters(
            regular, n_classes
        )
        combined_weights = (0.35 * regular_weights).astype(np.float32)
        combined_intercept = (
            0.35 * regular_intercept
        ).astype(np.float64)
        del regular, regular_weights, regular_intercept

        class_counts = np.empty(
            (n_classes, n_features), dtype=np.float64
        )
        for k in range(n_classes):
            subset = word[encoded_y == k]
            class_counts[k] = np.bincount(
                subset.indices, minlength=n_features
            )
            del subset

        total_counts = class_counts.sum(axis=0)
        original_data = word.data.copy()

        for k in range(n_classes):
            positive = encoded_y == k
            ratio = self._ratio(
                class_counts[k], total_counts - class_counts[k]
            )
            self._scale(word, original_data, ratio)

            model = self._svm(0.65, int(seed) + k + 1)
            model.fit(word, positive.astype(np.int32))

            combined_weights[k] += (
                0.65 * model.coef_[0] * ratio
            ).astype(np.float32)
            combined_intercept[k] += 0.65 * model.intercept_[0]
            del model, ratio, positive

        word.data[:] = original_data
        del original_data, total_counts

        self.word_weights = np.ascontiguousarray(
            combined_weights.T, dtype=np.float64
        )
        self.word_intercept = combined_intercept
        del combined_weights

        self.pairs_ = [
            (a, b)
            for a in range(n_classes)
            for b in range(a + 1, n_classes)
        ]
        self.pair_lookup_ = np.full(
            (n_classes, n_classes), -1, dtype=np.int32
        )

        if n_classes > 2:
            self.pair_weights = np.empty(
                (n_features, len(self.pairs_)), dtype=np.float64
            )
            self.pair_intercepts = np.empty(
                len(self.pairs_), dtype=np.float64
            )

            for p, (a, b) in enumerate(self.pairs_):
                self.pair_lookup_[a, b] = p
                self.pair_lookup_[b, a] = p

                selected = (encoded_y == a) | (encoded_y == b)
                pair_matrix = word[selected].tocsr()
                pair_y = (encoded_y[selected] == b).astype(np.int32)
                ratio = self._ratio(class_counts[b], class_counts[a])

                for start in range(0, pair_matrix.nnz, 2000000):
                    stop = min(start + 2000000, pair_matrix.nnz)
                    pair_matrix.data[start:stop] *= ratio[
                        pair_matrix.indices[start:stop]
                    ]

                model = self._svm(
                    0.75, int(seed) + 101 + p, max_iter=1600
                )
                model.fit(pair_matrix, pair_y)
                self.pair_weights[:, p] = model.coef_[0] * ratio
                self.pair_intercepts[p] = model.intercept_[0]
                del model, pair_matrix, pair_y, selected, ratio

        del word, class_counts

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

        char_model = self._svm(
            1.0, int(seed) + 17, max_iter=1600
        )
        char_model.fit(chars, encoded_y)
        char_weights, char_intercept = self._parameters(
            char_model, n_classes
        )
        self.char_weights = np.ascontiguousarray(
            char_weights.T, dtype=np.float64
        )
        self.char_intercept = np.asarray(
            char_intercept, dtype=np.float64
        ).copy()
        return self

    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        n_classes = len(self.classes_)
        if n_classes == 1:
            return np.full(n, self.constant_, dtype=np.int64)

        predictions = np.empty(n, dtype=np.int64)

        for start in range(0, n, 512):
            stop = min(start + 512, n)
            texts = self._texts(X[start:stop])

            word = self.word_vectorizer.transform(texts).tocsr()
            word.sort_indices()
            scores = np.asarray(word @ self.word_weights)
            scores += self.word_intercept
            scores *= 0.78

            chars = self.char_vectorizer.transform(texts).tocsr()
            chars.sort_indices()
            char_scores = np.asarray(chars @ self.char_weights)
            char_scores += self.char_intercept
            scores += 0.22 * char_scores

            winners = np.argmax(scores, axis=1)

            if n_classes > 2:
                rows = np.arange(stop - start)
                runner_scores = scores.copy()
                runner_scores[rows, winners] = -np.inf
                runners = np.argmax(runner_scores, axis=1)
                gaps = scores[rows, winners] - scores[rows, runners]
                uncertain = gaps < 1.5

                if np.any(uncertain):
                    active_rows = np.flatnonzero(uncertain)
                    first = winners[active_rows]
                    second = runners[active_rows]
                    pair_ids = self.pair_lookup_[first, second]

                    for pair_id in np.unique(pair_ids):
                        local = np.flatnonzero(pair_ids == pair_id)
                        selected_rows = active_rows[local]
                        pair_scores = np.asarray(
                            word[selected_rows]
                            @ self.pair_weights[:, pair_id]
                        ).ravel()
                        pair_scores += self.pair_intercepts[pair_id]

                        a, b = self.pairs_[int(pair_id)]
                        first_is_b = winners[selected_rows] == b
                        oriented_margin = np.where(
                            first_is_b, pair_scores, -pair_scores
                        )
                        refined_margin = (
                            0.68 * gaps[selected_rows]
                            + 0.64 * oriented_margin
                        )
                        switch_rows = selected_rows[refined_margin < 0.0]
                        winners[switch_rows] = runners[switch_rows]

            predictions[start:stop] = self.classes_[winners]

        return predictions
