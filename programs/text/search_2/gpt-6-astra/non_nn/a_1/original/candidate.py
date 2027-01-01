import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.word_weights = None
        self.char_weights = None
        self.intercept = None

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
    def _svm(C, seed):
        return LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            dual=True,
            tol=0.002,
            max_iter=1800,
            fit_intercept=True,
            intercept_scaling=1.0,
            random_state=int(seed),
        )

    def _coefficients(self, model):
        if len(self.classes_) == 2:
            weights = np.vstack((-model.coef_[0], model.coef_[0]))
            intercept = np.array(
                [-model.intercept_[0], model.intercept_[0]],
                dtype=np.float64,
            )
        else:
            weights = model.coef_
            intercept = model.intercept_

        return (
            np.ascontiguousarray(weights.T, dtype=np.float32),
            np.asarray(intercept, dtype=np.float64).copy(),
        )

    def _fit_models(self, word, chars, y, seed):
        models = {}

        model = self._svm(1.0, seed)
        model.fit(word, y)
        models["word"] = self._coefficients(model)
        del model

        n_features = word.shape[1]
        n_classes = len(self.classes_)
        total_counts = np.bincount(
            word.indices, minlength=n_features
        ).astype(np.float64)

        nb_weights = np.empty(
            (n_features, n_classes), dtype=np.float32
        )
        nb_intercept = np.empty(n_classes, dtype=np.float64)
        original_data = word.data.copy()

        for k, label in enumerate(self.classes_):
            positive = y == label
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

            for start in range(0, word.nnz, 2000000):
                stop = min(start + 2000000, word.nnz)
                word.data[start:stop] = (
                    original_data[start:stop]
                    * ratio[word.indices[start:stop]]
                )

            model = self._svm(0.65, seed + k + 1)
            model.fit(word, positive.astype(np.int32))
            nb_weights[:, k] = model.coef_[0] * ratio
            nb_intercept[k] = model.intercept_[0]
            del model, ratio

        word.data[:] = original_data
        del original_data, total_counts
        models["nb"] = (nb_weights, nb_intercept)

        model = self._svm(1.0, seed + 17)
        model.fit(chars, y)
        models["char"] = self._coefficients(model)
        del model

        word_scale = np.float32(np.sqrt(0.75))
        char_scale = np.float32(np.sqrt(0.25))
        joint = sparse.hstack(
            (word * word_scale, chars * char_scale),
            format="csr",
            dtype=np.float32,
        )
        joint.sort_indices()

        model = self._svm(1.4, seed + 31)
        model.fit(joint, y)
        joint_weights, joint_intercept = self._coefficients(model)
        models["joint"] = (
            np.ascontiguousarray(
                joint_weights[:n_features] * word_scale
            ),
            np.ascontiguousarray(
                joint_weights[n_features:] * char_scale
            ),
            joint_intercept,
        )
        del joint, model, joint_weights
        return models

    @staticmethod
    def _scores(models, word, chars):
        scores = {}
        for name in ("word", "nb"):
            weights, intercept = models[name]
            scores[name] = (
                np.asarray(word @ weights, dtype=np.float64)
                + intercept
            )

        weights, intercept = models["char"]
        scores["char"] = (
            np.asarray(chars @ weights, dtype=np.float64)
            + intercept
        )

        word_weights, char_weights, intercept = models["joint"]
        scores["joint"] = (
            np.asarray(word @ word_weights, dtype=np.float64)
            + np.asarray(chars @ char_weights, dtype=np.float64)
            + intercept
        )
        return scores

    def _choose_mix(self, models, word, chars, y):
        scores = self._scores(models, word, chars)
        baseline = np.array([0.273, 0.507, 0.22, 0.0])
        candidates = [baseline]

        for nb_weight in (0.30, 0.40, 0.50, 0.60, 0.70):
            for char_weight in (0.0, 0.10, 0.20, 0.30):
                for joint_weight in (0.0, 0.15, 0.30, 0.45, 0.60):
                    word_weight = (
                        1.0 - nb_weight - char_weight - joint_weight
                    )
                    if word_weight >= -1e-8:
                        candidates.append(
                            np.array([
                                max(0.0, word_weight),
                                nb_weight,
                                char_weight,
                                joint_weight,
                            ])
                        )

        ordered_scores = [
            scores["word"], scores["nb"],
            scores["char"], scores["joint"],
        ]
        best_mix = baseline
        best_key = None

        for mix in candidates:
            combined = np.zeros_like(ordered_scores[0])
            for weight, component in zip(mix, ordered_scores):
                if weight:
                    combined += weight * component

            prediction = self.classes_[combined.argmax(axis=1)]
            correct = int(np.count_nonzero(prediction == y))
            distance = float(np.square(mix - baseline).sum())
            key = (correct, -distance)
            if best_key is None or key > best_key:
                best_key = key
                best_mix = mix.copy()

        return best_mix

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)

        if len(self.classes_) == 1:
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
            max_features=450000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        word = self.word_vectorizer.fit_transform(texts).tocsr()
        word.sort_indices()

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.99,
            max_features=250000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        chars = self.char_vectorizer.fit_transform(texts).tocsr()
        chars.sort_indices()
        del texts

        self.mixture_ = np.array([0.273, 0.507, 0.22, 0.0])
        class_counts = np.array([
            np.count_nonzero(y == label) for label in self.classes_
        ])

        if len(y) >= 2000 and class_counts.min() >= 10:
            train_indices, validation_indices = train_test_split(
                np.arange(len(y)),
                test_size=min(6000, max(500, len(y) // 10)),
                random_state=int(seed) + 104729,
                stratify=y,
            )

            train_word = word[train_indices].tocsr()
            train_chars = chars[train_indices].tocsr()
            models = self._fit_models(
                train_word, train_chars, y[train_indices], int(seed)
            )
            del train_word, train_chars

            validation_word = word[validation_indices]
            validation_chars = chars[validation_indices]
            self.mixture_ = self._choose_mix(
                models,
                validation_word,
                validation_chars,
                y[validation_indices],
            )
            del models, validation_word, validation_chars
            del train_indices, validation_indices

        models = self._fit_models(word, chars, y, int(seed))
        del word, chars

        word_mix, nb_mix, char_mix, joint_mix = self.mixture_
        self.word_weights = np.ascontiguousarray(
            word_mix * models["word"][0]
            + nb_mix * models["nb"][0]
            + joint_mix * models["joint"][0],
            dtype=np.float32,
        )
        self.char_weights = np.ascontiguousarray(
            char_mix * models["char"][0]
            + joint_mix * models["joint"][1],
            dtype=np.float32,
        )
        self.intercept = (
            word_mix * models["word"][1]
            + nb_mix * models["nb"][1]
            + char_mix * models["char"][1]
            + joint_mix * models["joint"][2]
        )
        self.use_chars_ = bool(char_mix or joint_mix)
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
            scores += self.intercept

            if self.use_chars_:
                chars = self.char_vectorizer.transform(texts).tocsr()
                chars.sort_indices()
                scores += np.asarray(
                    chars @ self.char_weights, dtype=np.float64
                )

            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
