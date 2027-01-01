import time
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.char_fraction = 0.22
        self.pair_fraction = 0.30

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
                  .replace("\\", " ")
            for s in X
        ]

    @staticmethod
    def _svm(C, seed):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.002,
            max_iter=1400,
            fit_intercept=True,
            intercept_scaling=1.0,
            random_state=int(seed),
        )

    @staticmethod
    def _expanded_parameters(model, n_classes):
        if n_classes == 2:
            weights = np.vstack((-model.coef_[0], model.coef_[0]))
            intercept = np.array(
                [-model.intercept_[0], model.intercept_[0]],
                dtype=np.float64,
            )
        else:
            weights = model.coef_
            intercept = model.intercept_
        return (
            np.asarray(weights, dtype=np.float64).copy(),
            np.asarray(intercept, dtype=np.float64).copy(),
        )

    @staticmethod
    def _ratio(positive, negative):
        p = positive.astype(np.float64, copy=True) + 1.0
        q = negative.astype(np.float64, copy=True) + 1.0
        ratio = np.log(p) - np.log(q)
        ratio += np.log(q.sum()) - np.log(p.sum())
        return np.clip(ratio, -5.0, 5.0).astype(np.float32)

    @staticmethod
    def _scale(matrix, original, ratio):
        for start in range(0, matrix.nnz, 1000000):
            stop = min(start + 1000000, matrix.nnz)
            matrix.data[start:stop] = (
                original[start:stop] * ratio[matrix.indices[start:stop]]
            )

    def _fit_models(self, texts, y, seed):
        n_classes = len(self.classes_)
        word_vectorizer = TfidfVectorizer(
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
        word = word_vectorizer.fit_transform(texts).tocsr()
        word.sort_indices()
        n_features = word.shape[1]

        regular = self._svm(1.0, seed)
        regular.fit(word, y)
        weights, intercept = self._expanded_parameters(regular, n_classes)
        weights *= 0.35
        intercept *= 0.35
        del regular

        counts = np.empty((n_classes, n_features), dtype=np.float64)
        for k, label in enumerate(self.classes_):
            rows = word[y == label]
            counts[k] = np.bincount(rows.indices, minlength=n_features)
            del rows
        total_counts = counts.sum(axis=0)
        original = word.data.copy()

        for k, label in enumerate(self.classes_):
            ratio = self._ratio(counts[k], total_counts - counts[k])
            self._scale(word, original, ratio)
            model = self._svm(0.65, seed + k + 1)
            model.fit(word, (y == label).astype(np.int32))
            weights[k] += 0.65 * model.coef_[0] * ratio
            intercept[k] += 0.65 * model.intercept_[0]
            del model, ratio

        word.data[:] = original
        del original, total_counts

        pairs = [
            (a, b)
            for a in range(n_classes)
            for b in range(a + 1, n_classes)
        ]
        pair_weights = np.empty(
            (n_features, len(pairs)), dtype=np.float64
        )
        pair_intercept = np.empty(len(pairs), dtype=np.float64)

        for j, (a, b) in enumerate(pairs):
            mask = (y == self.classes_[a]) | (y == self.classes_[b])
            pair_matrix = word[mask].tocsr()
            pair_y = (y[mask] == self.classes_[b]).astype(np.int32)
            ratio = self._ratio(counts[b], counts[a])
            for start in range(0, pair_matrix.nnz, 1000000):
                stop = min(start + 1000000, pair_matrix.nnz)
                pair_matrix.data[start:stop] *= ratio[
                    pair_matrix.indices[start:stop]
                ]
            model = self._svm(0.65, seed + 31 + j)
            model.fit(pair_matrix, pair_y)
            pair_weights[:, j] = model.coef_[0] * ratio
            pair_intercept[j] = model.intercept_[0]
            del pair_matrix, pair_y, model, ratio, mask

        del word, counts

        char_vectorizer = TfidfVectorizer(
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
        chars = char_vectorizer.fit_transform(texts).tocsr()
        chars.sort_indices()
        char_model = self._svm(1.0, seed + 17)
        char_model.fit(chars, y)
        char_weights, char_intercept = self._expanded_parameters(
            char_model, n_classes
        )
        del chars, char_model

        self.word_vectorizer = word_vectorizer
        self.char_vectorizer = char_vectorizer
        self.word_weights = np.ascontiguousarray(weights.T)
        self.word_intercept = intercept
        self.pair_weights = np.ascontiguousarray(pair_weights)
        self.pair_intercept = pair_intercept
        self.char_weights = np.ascontiguousarray(char_weights.T)
        self.char_intercept = char_intercept
        self.pairs = pairs
        self.pair_lookup = np.full(
            (n_classes, n_classes), -1, dtype=np.int64
        )
        for j, (a, b) in enumerate(pairs):
            self.pair_lookup[a, b] = j
            self.pair_lookup[b, a] = j

    def _scores(self, texts):
        word = self.word_vectorizer.transform(texts).tocsr()
        word.sort_indices()
        word_scores = np.asarray(word @ self.word_weights)
        word_scores += self.word_intercept
        pair_scores = np.asarray(word @ self.pair_weights)
        pair_scores += self.pair_intercept
        del word

        chars = self.char_vectorizer.transform(texts).tocsr()
        chars.sort_indices()
        char_scores = np.asarray(chars @ self.char_weights)
        char_scores += self.char_intercept
        return word_scores, char_scores, pair_scores

    def _choose(self, word_scores, char_scores, pair_scores, cf, pf):
        scores = (1.0 - cf) * word_scores + cf * char_scores
        first = np.argmax(scores, axis=1)
        if pf == 0.0:
            return first

        rows = np.arange(scores.shape[0])
        remaining = scores.copy()
        remaining[rows, first] = -np.inf
        second = np.argmax(remaining, axis=1)

        a = np.minimum(first, second)
        b = np.maximum(first, second)
        pair_columns = self.pair_lookup[a, b]

        base_difference = scores[rows, b] - scores[rows, a]
        pair_difference = 2.0 * pair_scores[rows, pair_columns]
        difference = (
            (1.0 - pf) * base_difference + pf * pair_difference
        )
        return np.where(difference > 0.0, b, a)

    def _clear_models(self):
        for name in (
            "word_vectorizer",
            "char_vectorizer",
            "word_weights",
            "word_intercept",
            "pair_weights",
            "pair_intercept",
            "char_weights",
            "char_intercept",
            "pairs",
            "pair_lookup",
        ):
            if hasattr(self, name):
                delattr(self, name)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        started = time.monotonic()
        self._clear_models()
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)
        if len(self.classes_) == 0:
            raise ValueError("Training data must not be empty.")
        if len(self.classes_) == 1:
            self.constant_ = int(self.classes_[0])
            return self

        texts = self._texts(X_train)
        self.char_fraction = 0.22
        self.pair_fraction = 0.30
        counts = np.array([(y == c).sum() for c in self.classes_])

        if len(y) >= 12000 and counts.min() >= 20:
            # A small internal split selects only inference mixture weights.
            # Every training example is subsequently used in the final fit.
            indices = np.arange(len(y))
            train_indices, valid_indices = train_test_split(
                indices,
                test_size=min(6000, max(2000, len(y) // 12)),
                random_state=int(seed) + 103,
                stratify=y,
            )
            training_texts = [texts[i] for i in train_indices]
            self._fit_models(training_texts, y[train_indices], int(seed))
            del training_texts

            word_parts = []
            char_parts = []
            pair_parts = []
            for start in range(0, len(valid_indices), 512):
                batch = valid_indices[start:start + 512]
                ws, cs, ps = self._scores([texts[i] for i in batch])
                word_parts.append(ws)
                char_parts.append(cs)
                pair_parts.append(ps)
            ws = np.concatenate(word_parts)
            cs = np.concatenate(char_parts)
            ps = np.concatenate(pair_parts)
            del word_parts, char_parts, pair_parts

            candidates = []
            truth = y[valid_indices]
            for cf in (0.12, 0.22, 0.32):
                for pf in (0.0, 0.15, 0.30, 0.45, 0.60):
                    predicted = self.classes_[
                        self._choose(ws, cs, ps, cf, pf)
                    ]
                    correct = int(np.count_nonzero(predicted == truth))
                    candidates.append((correct, cf, pf))

            best_count = max(item[0] for item in candidates)
            # Prefer a moderate mixture when validation differences are tiny.
            near_best = [
                item for item in candidates if item[0] >= best_count - 2
            ]
            selected = min(
                near_best,
                key=lambda item: (
                    abs(item[1] - 0.22) + 0.5 * abs(item[2] - 0.30),
                    -item[0],
                    item[2],
                ),
            )
            self.char_fraction = selected[1]
            self.pair_fraction = selected[2]
            del ws, cs, ps, train_indices, valid_indices
            self._clear_models()

        self._fit_models(texts, y, int(seed))
        self.fit_seconds_ = time.monotonic() - started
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
            ws, cs, ps = self._scores(texts)
            chosen = self._choose(
                ws,
                cs,
                ps,
                self.char_fraction,
                self.pair_fraction,
            )
            predictions[start:stop] = self.classes_[chosen]
        return predictions
