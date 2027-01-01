import math
import time
import numpy as np
import torch
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None
        self.classes_ = None
        self._thread_limit = None

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        aspect = X[:, 1] * np.float32(math.pi / 180.0)
        slope = X[:, 2] * np.float32(math.pi / 180.0)
        horizontal = X[:, 3]
        vertical = X[:, 4]

        soil_present = np.any(X[:, 14:54] > 0, axis=1)
        wilderness_present = np.any(X[:, 10:14] > 0, axis=1)
        soil = np.where(
            soil_present, np.argmax(X[:, 14:54], axis=1) + 1, 0
        ).astype(np.float32)
        wilderness = np.where(
            wilderness_present, np.argmax(X[:, 10:14], axis=1) + 1, 0
        ).astype(np.float32)

        extra = np.column_stack(
            (
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                np.hypot(horizontal, vertical),
                X[:, 0] - vertical,
                np.arctan2(vertical, horizontal + np.float32(1.0)),
                np.minimum(X[:, 5], X[:, 9]),
                np.maximum(X[:, 5], X[:, 9]),
                X[:, 5] - X[:, 9],
                X[:, 6] - X[:, 8],
                X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
                soil,
                wilderness,
            )
        ).astype(np.float32, copy=False)

        return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

    @staticmethod
    def _make_model(index, seed, categorical, iterations=None):
        if index < 2:
            settings = (
                dict(
                    learning_rate=0.065,
                    max_leaf_nodes=31,
                    min_samples_leaf=12,
                    l2_regularization=1.5,
                    max_features=1.0,
                ),
                dict(
                    learning_rate=0.045,
                    max_leaf_nodes=63,
                    min_samples_leaf=8,
                    l2_regularization=3.0,
                    max_features=0.85,
                ),
            )
            return HistGradientBoostingClassifier(
                loss="log_loss",
                max_iter=1400 if iterations is None else iterations,
                max_bins=255,
                categorical_features=categorical,
                early_stopping=iterations is None,
                validation_fraction=None,
                scoring="loss",
                n_iter_no_change=100,
                tol=0.00002,
                random_state=seed + 103 * index,
                **settings[index],
            )

        if index == 2:
            return ExtraTreesClassifier(
                n_estimators=700,
                criterion="gini",
                max_features=0.95,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 206,
            )

        return RandomForestClassifier(
            n_estimators=500,
            criterion="gini",
            max_features=0.8,
            min_samples_leaf=1,
            bootstrap=True,
            max_samples=0.95,
            n_jobs=1,
            random_state=seed + 309,
        )

    @staticmethod
    def _choose_weights(probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = probabilities.shape[0]
        rows = np.arange(len(y))
        candidates = []

        if count == 1:
            return np.ones(1, dtype=np.float64)

        def enumerate_weights(remaining, slots, prefix):
            if slots == 1:
                yield prefix + [remaining]
                return
            for value in range(remaining + 1):
                yield from enumerate_weights(
                    remaining - value, slots - 1, prefix + [value]
                )

        for integer_weights in enumerate_weights(12, count, []):
            weights = np.asarray(integer_weights, dtype=np.float64) / 12.0
            blended = np.zeros_like(probabilities[0])
            for weight, probability in zip(weights, probabilities):
                if weight:
                    blended += weight * probability
            accuracy = np.mean(np.argmax(blended, axis=1) == y)
            loss = -np.mean(
                np.log(np.maximum(blended[rows, y], 1e-12))
            )
            score = accuracy - 0.012 * loss
            candidates.append((score, weights))

        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score = candidates[0][0]
        selected = [
            weights
            for score, weights in candidates[:8]
            if score >= best_score - 0.0008
        ]
        weights = np.mean(selected, axis=0)
        weights[weights < 0.02] = 0.0
        return weights / weights.sum()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)

        X = self._features(X_train)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        y = y.astype(np.int64, copy=False)
        self.models = []

        if len(self.classes_) == 1:
            self.weights = np.empty(0, dtype=np.float64)
            return self

        categorical = np.zeros(X.shape[1], dtype=bool)
        categorical[-2:] = True

        indices = np.arange(len(y))
        train_indices, valid_indices = train_test_split(
            indices,
            test_size=0.18,
            random_state=seed,
            stratify=y,
        )
        X_fit = X[train_indices]
        y_fit = y[train_indices]
        X_valid = X[valid_indices]
        y_valid = y[valid_indices]

        validation_probabilities = []
        specifications = []

        for index in range(4):
            model_started = time.monotonic()
            model = self._make_model(index, seed, categorical)

            if index < 2:
                model.fit(
                    X_fit,
                    y_fit,
                    X_val=X_valid,
                    y_val=y_valid,
                )
                scores = np.asarray(model.validation_score_)
                if len(scores) > 1:
                    best_iteration = max(1, int(np.argmax(scores[1:])) + 1)
                else:
                    best_iteration = model.n_iter_
                full_iterations = min(
                    1600, max(100, int(best_iteration * 1.12))
                )
            else:
                model.fit(X_fit, y_fit)
                full_iterations = None

            validation_probabilities.append(model.predict_proba(X_valid))
            elapsed = time.monotonic() - model_started
            specifications.append((index, full_iterations, elapsed))
            del model

            elapsed_total = time.monotonic() - started
            estimated_refit = sum(
                entry[2] * 1.65 for entry in specifications
            )
            if (
                len(specifications) >= 2
                and elapsed_total + estimated_refit > 3300.0
            ):
                break

        self.weights = self._choose_weights(
            validation_probabilities, y_valid
        )
        del validation_probabilities, X_fit, X_valid

        retained_weights = []
        for weight, specification in zip(self.weights, specifications):
            if weight == 0:
                continue
            index, iterations, _ = specification
            model = self._make_model(
                index, seed, categorical, iterations=iterations
            )
            model.fit(X, y)
            self.models.append(model)
            retained_weights.append(weight)

        self.weights = np.asarray(retained_weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(n, self.classes_[0], dtype=np.int64)

        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 8192):
            stop = min(n, start + 8192)
            features = self._features(X[start:stop])
            probability = np.zeros(
                (stop - start, len(self.classes_)), dtype=np.float64
            )
            for weight, model in zip(self.weights, self.models):
                probability += weight * model.predict_proba(features)
            result[start:stop] = self.classes_[
                np.argmax(probability, axis=1)
            ]
        return result
