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
        self.pair_intercept = None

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
                  .replace("\xa0", " ")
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
    def _multiclass_parameters(model, n_classes):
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
    def _scale(matrix, original_data, ratio):
        for start in range(0, matrix.nnz, 1000000):
            stop = min(start + 1000000, matrix.nnz)
            matrix.data[start:stop] = (
                original_data[start:stop]
                * ratio[matrix.indices[start:stop]]
            )

    def fit(self, X_train, y_train, seed=0):
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)

        if n_classes == 0:
            raise ValueError("Training data must not be empty.")
        if n_classes == 1:
            self.constant_ = int(self.classes_[0])
            return self

        texts = self._texts(X_train)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w[\w'-]*\b",
            ngram_range=(1, 3),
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
        regular.fit(word, encoded)
        weights, intercept = self._multiclass_parameters(
            regular, n_classes
        )
        combined_weights = (0.35 * weights).astype(np.float32)
        combined_intercept = (
            0.35 * np.asarray(intercept, dtype=np.float64)
        )
        del regular, weights, intercept

        class_counts = np.empty(
            (n_classes, n_features), dtype=np.float64
        )
        for k in range(n_classes):
            subset = word[encoded == k]
            class_counts[k] = np.bincount(
                subset.indices, minlength=n_features
            )
            del subset
        total_counts = class_counts.sum(axis=0)
        original_data = word.data.copy()

        for k in range(n_classes):
            positive = encoded == k
            ratio = self._ratio(
                class_counts[k], total_counts - class_counts[k]
            )
            self._scale(word, original_data, ratio)

            binary = self._svm(0.65, int(seed) + k + 1)
            binary.fit(word, positive.astype(np.int32))
            combined_weights[k] += (
                0.65 * binary.coef_[0] * ratio
            ).astype(np.float32)
            combined_intercept[k] += (
                0.65 * float(binary.intercept_[0])
            )
            del binary, ratio, positive

        word.data[:] = original_data
        del original_data, total_counts

        self.word_weights = np.ascontiguousarray(
            combined_weights.T, dtype=np.float32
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
        self.pair_weights = np.empty(
            (n_features, len(self.pairs_)), dtype=np.float32
        )
        self.pair_intercept = np.empty(
            len(self.pairs_), dtype=np.float64
        )

        for p, (a, b) in enumerate(self.pairs_):
            self.pair_lookup_[a, b] = p
            self.pair_lookup_[b, a] = p

            mask = (encoded == a) | (encoded == b)
            pair_word = word[mask].tocsr()
            pair_y = (encoded[mask] == a).astype(np.int32)
            ratio = self._ratio(class_counts[a], class_counts[b])

            for start in range(0, pair_word.nnz, 1000000):
                stop = min(start + 1000000, pair_word.nnz)
                pair_word.data[start:stop] *= ratio[
                    pair_word.indices[start:stop]
                ]

            pair_model = self._svm(
                0.55, int(seed) + 101 + p, max_iter=1600
            )
            pair_model.fit(pair_word, pair_y)
            self.pair_weights[:, p] = (
                pair_model.coef_[0] * ratio
            ).astype(np.float32)
            self.pair_intercept[p] = pair_model.intercept_[0]
            del pair_word, pair_y, ratio, pair_model, mask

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
        char_model.fit(chars, encoded)
        weights, intercept = self._multiclass_parameters(
            char_model, n_classes
        )
        self.char_weights = np.ascontiguousarray(
            weights.T, dtype=np.float32
        )
        self.char_intercept = np.asarray(
            intercept, dtype=np.float64
        ).copy()
        return self

    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(n, self.constant_, dtype=np.int64)

        predictions = np.empty(n, dtype=np.int64)

        for start in range(0, n, 512):
            stop = min(start + 512, n)
            texts = self._texts(X[start:stop])

            word = self.word_vectorizer.transform(texts).tocsr()
            word.sort_indices()
            scores = np.asarray(
                word @ self.word_weights, dtype=np.float64
            )
            scores += self.word_intercept
            scores *= 0.78

            chars = self.char_vectorizer.transform(texts).tocsr()
            chars.sort_indices()
            char_scores = np.asarray(
                chars @ self.char_weights, dtype=np.float64
            )
            char_scores += self.char_intercept
            scores += 0.22 * char_scores

            ordering = np.argsort(scores, axis=1, kind="stable")
            best = ordering[:, -1].copy()
            second = ordering[:, -2]
            rows = np.arange(stop - start)
            gap = scores[rows, best] - scores[rows, second]

            # Pairwise models refine the two leading candidates.
            # All operations depend only on the current sample.
            for p, (a, b) in enumerate(self.pairs_):
                selected = (
                    (((best == a) & (second == b))
                     | ((best == b) & (second == a)))
                    & (gap < 1.0)
                )
                selected_rows = np.flatnonzero(selected)
                if selected_rows.size == 0:
                    continue

                margins = np.asarray(
                    word[selected_rows] @ self.pair_weights[:, p],
                    dtype=np.float64,
                ).reshape(-1)
                margins += self.pair_intercept[p]
                margins = np.clip(margins, -2.0, 2.0)
                orientation = np.where(
                    best[selected_rows] == a, 1.0, -1.0
                )
                refined_gap = (
                    0.80 * gap[selected_rows]
                    + 0.40 * orientation * margins
                )
                switch_rows = selected_rows[refined_gap < 0.0]
                best[switch_rows] = second[switch_rows]

            predictions[start:stop] = self.classes_[best]

        return predictions
