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
    def _parameters(model):
        if len(model.classes_) == 2:
            weights = np.column_stack((-model.coef_[0], model.coef_[0]))
            bias = np.array([-model.intercept_[0], model.intercept_[0]])
        else:
            weights = model.coef_.T.copy()
            bias = model.intercept_.copy()
        return weights, bias

    @staticmethod
    def _ratio(positive, negative, smoothing):
        p = positive.astype(np.float64) + smoothing
        q = negative.astype(np.float64) + smoothing
        return np.asarray(
            np.log(p) - np.log(q) + np.log(q.sum()) - np.log(p.sum()),
            dtype=np.float32,
        )

    def fit(self, X_train, y_train, seed=0):
        texts = np.asarray(X_train, dtype=object).reshape(-1)
        labels = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if len(texts) != len(labels):
            raise ValueError("X_train and y_train must have equal lengths.")
        if not len(labels):
            raise ValueError("Training data must not be empty.")

        self.classes_, encoded = np.unique(labels, return_inverse=True)
        class_count = len(self.classes_)
        if class_count == 1:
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
        feature_count = word_matrix.shape[1]

        plain = self._model(1.25, seed)
        plain.fit(word_matrix, encoded)
        weights, bias = self._parameters(plain)
        self.word_weights = 0.25 * weights
        self.word_bias = 0.25 * bias
        del plain, weights, bias

        document_counts = np.empty(
            (class_count, feature_count), dtype=np.float64
        )
        for column in range(class_count):
            subset = word_matrix[encoded == column]
            document_counts[column] = np.bincount(
                subset.indices, minlength=feature_count
            )
            del subset
        total_documents = document_counts.sum(axis=0)

        for column in range(class_count):
            positive = encoded == column
            ratio = self._ratio(
                document_counts[column],
                total_documents - document_counts[column],
                1.0,
            )
            weighted = word_matrix.copy()
            inplace_csr_column_scale(weighted, ratio)

            model = self._model(0.8, seed + column)
            model.fit(weighted, positive.astype(np.int32))
            self.word_weights[:, column] += 0.75 * model.coef_[0] * ratio
            self.word_bias[column] += 0.75 * model.intercept_[0]
            del weighted, model, ratio

        self.pairs_ = [
            (a, b)
            for a in range(class_count)
            for b in range(a + 1, class_count)
        ]
        self.pair_weights = np.empty(
            (feature_count, len(self.pairs_)), dtype=np.float64
        )
        self.pair_bias = np.empty(len(self.pairs_), dtype=np.float64)

        for index, (a, b) in enumerate(self.pairs_):
            selected = (encoded == a) | (encoded == b)
            pair_labels = (encoded[selected] == b).astype(np.int32)
            ratio = self._ratio(
                document_counts[b], document_counts[a], 2.0
            )
            weighted = word_matrix[selected]
            inplace_csr_column_scale(weighted, ratio)

            model = self._model(0.65, seed + 31 + index)
            model.fit(weighted, pair_labels)
            self.pair_weights[:, index] = model.coef_[0] * ratio
            self.pair_bias[index] = model.intercept_[0]
            del weighted, model, ratio

        del word_matrix, document_counts, total_documents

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
        character_model = self._model(2.0, seed)
        character_model.fit(char_matrix, encoded)
        self.char_weights, self.char_bias = self._parameters(character_model)
        del char_matrix, character_model

        self.word_weights = np.ascontiguousarray(
            np.column_stack((0.78 * self.word_weights, self.pair_weights))
        )
        self.word_bias = np.concatenate(
            (0.78 * self.word_bias, self.pair_bias)
        )
        self.char_weights = np.ascontiguousarray(0.22 * self.char_weights)
        self.char_bias = 0.22 * self.char_bias
        del self.pair_weights, self.pair_bias
        return self

    def predict(self, X):
        if self.classes_ is None:
            raise ValueError("Call fit before predict.")

        texts = np.asarray(X, dtype=object).reshape(-1)
        predictions = np.empty(len(texts), dtype=np.int64)
        if not len(texts):
            return predictions

        class_count = len(self.classes_)
        if class_count == 1:
            predictions.fill(self.classes_[0])
            return predictions

        for start in range(0, len(texts), 512):
            stop = min(start + 512, len(texts))
            batch = texts[start:stop]

            words = self.word_vectorizer.transform(batch).tocsr()
            words.sort_indices()
            word_scores = np.asarray(words @ self.word_weights)
            word_scores += self.word_bias
            scores = word_scores[:, :class_count].copy()

            characters = self.char_vectorizer.transform(batch).tocsr()
            characters.sort_indices()
            scores += characters @ self.char_weights
            scores += self.char_bias

            order = np.argsort(scores, axis=1, kind="stable")
            winner = order[:, -1].copy()
            runner_up = order[:, -2]

            for index, (a, b) in enumerate(self.pairs_):
                selected = (
                    ((winner == a) & (runner_up == b))
                    | ((winner == b) & (runner_up == a))
                )
                rows = np.flatnonzero(selected)
                if not len(rows):
                    continue

                base_margin = scores[rows, b] - scores[rows, a]
                pair_margin = word_scores[rows, class_count + index]
                combined_margin = 0.70 * base_margin + 0.60 * pair_margin
                winner[rows] = np.where(combined_margin > 0.0, b, a)

            predictions[start:stop] = self.classes_[winner]

        return predictions
