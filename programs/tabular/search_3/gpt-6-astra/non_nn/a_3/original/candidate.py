import math
import time
import numpy as np
import torch
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.svm import SVC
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

        soil = np.where(
            np.any(X[:, 14:54] > 0, axis=1),
            np.argmax(X[:, 14:54], axis=1) + 1,
            0,
        ).astype(np.float32)
        wilderness = np.where(
            np.any(X[:, 10:14] > 0, axis=1),
            np.argmax(X[:, 10:14], axis=1) + 1,
            0,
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
    def _kernel_features(X):
        X = np.asarray(X, dtype=np.float64)
        aspect = X[:, 1] * (math.pi / 180.0)
        slope = X[:, 2] * (math.pi / 180.0)

        continuous = np.column_stack(
            (
                (X[:, 0] - 2500.0) / 250.0,
                X[:, 2] / 20.0,
                X[:, 3] / 300.0,
                X[:, 4] / 100.0,
                X[:, 5] / 1400.0,
                (X[:, 6] - 180.0) / 55.0,
                (X[:, 7] - 180.0) / 55.0,
                (X[:, 8] - 130.0) / 55.0,
                X[:, 9] / 1400.0,
                0.45 * np.sin(aspect),
                0.45 * np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
            )
        )
        return np.ascontiguousarray(
            np.concatenate(
                (continuous, X[:, 10:14], 0.8 * X[:, 14:54]), axis=1
            ),
            dtype=np.float64,
        )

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
                n_estimators=600,
                criterion="gini",
                max_features=0.95,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 206,
            )

        if index == 3:
            return RandomForestClassifier(
                n_estimators=400,
                criterion="gini",
                max_features=0.8,
                min_samples_leaf=1,
                bootstrap=True,
                max_samples=0.95,
                n_jobs=1,
                random_state=seed + 309,
            )

        gamma, regularization = (
            (0.15, 32.0),
            (0.45, 32.0),
            (0.075, 64.0),
        )[index - 4]
        return SVC(
            C=regularization,
            kernel="rbf",
            gamma=gamma,
            probability=True,
            cache_size=768,
            tol=0.002,
            shrinking=True,
            random_state=seed + 103 * index,
        )

    @staticmethod
    def _score(probability, y):
        rows = np.arange(len(y))
        accuracy = np.mean(np.argmax(probability, axis=1) == y)
        loss = -np.mean(np.log(np.maximum(probability[rows, y], 1e-12)))
        return float(accuracy - 0.012 * loss)

    @classmethod
    def _choose_weights(cls, probabilities, y):
        P = np.asarray(probabilities, dtype=np.float64)
        count = len(P)
        if count == 1:
            return np.ones(1, dtype=np.float64)

        individual = np.array([cls._score(p, y) for p in P])
        starts = list(np.argsort(individual)[-min(3, count):])
        candidates = []

        for initial in starts:
            weights = np.zeros(count, dtype=np.float64)
            weights[initial] = 1.0
            current = P[initial].copy()
            candidates.append((cls._score(current, y), weights.copy()))

            for total in range(2, 49):
                best_score = -np.inf
                best_index = 0
                best_probability = None
                for index in range(count):
                    trial = current + (P[index] - current) / total
                    score = cls._score(trial, y)
                    if score > best_score:
                        best_score = score
                        best_index = index
                        best_probability = trial

                weights *= (total - 1.0) / total
                weights[best_index] += 1.0 / total
                current = best_probability
                candidates.append((best_score, weights.copy()))

        candidates.sort(key=lambda item: item[0], reverse=True)
        threshold = candidates[0][0] - 0.0007
        selected = [
            weights for score, weights in candidates[:12]
            if score >= threshold
        ]
        weights = np.mean(selected, axis=0)
        weights[weights < 0.025] = 0.0
        return weights / weights.sum()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)

        raw = np.asarray(X_train, dtype=np.float32)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        y = y.astype(np.int64, copy=False)
        self.models = []

        if len(self.classes_) == 1:
            self.weights = np.empty(0, dtype=np.float64)
            return self

        X = self._features(raw)
        K = self._kernel_features(raw)
        categorical = np.zeros(X.shape[1], dtype=bool)
        categorical[-2:] = True

        train_indices, valid_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            random_state=seed,
            stratify=y,
        )
        X_fit = X[train_indices]
        X_valid = X[valid_indices]
        K_fit = K[train_indices]
        K_valid = K[valid_indices]
        y_fit = y[train_indices]
        y_valid = y[valid_indices]

        specifications = []
        validation_probabilities = []
        validation_models = []

        # Interleave model families so a limited budget still tests diversity.
        order = (0, 2, 4, 1, 3, 5, 6)
        for index in order:
            elapsed_total = time.monotonic() - started
            reserved_refit = sum(s[2] * 1.8 for s in specifications)
            if len(specifications) >= 3:
                if elapsed_total + reserved_refit > 2850.0:
                    break

            model_started = time.monotonic()
            model = self._make_model(index, seed, categorical)

            if index < 2:
                model.fit(
                    X_fit, y_fit, X_val=X_valid, y_val=y_valid
                )
                scores = np.asarray(model.validation_score_)
                if len(scores) > 1:
                    best_iteration = int(np.argmax(scores[1:])) + 1
                else:
                    best_iteration = model.n_iter_
                iterations = min(
                    1600, max(100, int(best_iteration * 1.12))
                )
                probability = model.predict_proba(X_valid)
            elif index < 4:
                model.fit(X_fit, y_fit)
                iterations = None
                probability = model.predict_proba(X_valid)
            else:
                model.fit(K_fit, y_fit)
                iterations = None
                probability = model.predict_proba(K_valid)

            elapsed = time.monotonic() - model_started
            specifications.append((index, iterations, elapsed))
            validation_probabilities.append(probability)
            validation_models.append(model)

        weights = self._choose_weights(validation_probabilities, y_valid)

        # Refit the most influential members first. Retain a fitted validation
        # model if its estimated refit would exceed the remaining time budget.
        retained = np.flatnonzero(weights > 0)
        retained = sorted(retained, key=lambda j: -weights[j])
        retained_weights = []

        del X_fit, X_valid, K_fit, K_valid, validation_probabilities

        for position in retained:
            index, iterations, elapsed = specifications[position]
            remaining = 4050.0 - (time.monotonic() - started)
            estimate = elapsed * (2.1 if index >= 4 else 1.7)

            if remaining > estimate + 30.0:
                model = self._make_model(
                    index, seed, categorical, iterations=iterations
                )
                model.fit(K if index >= 4 else X, y)
                validation_models[position] = None
            else:
                model = validation_models[position]
                validation_models[position] = None

            self.models.append((index >= 4, model))
            retained_weights.append(weights[position])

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

        needs_tree = any(not kernel for kernel, _ in self.models)
        needs_kernel = any(kernel for kernel, _ in self.models)
        result = np.empty(n, dtype=np.int64)

        for start in range(0, n, 2048):
            stop = min(n, start + 2048)
            raw = X[start:stop]
            tree_features = self._features(raw) if needs_tree else None
            kernel_features = (
                self._kernel_features(raw) if needs_kernel else None
            )
            probability = np.zeros(
                (stop - start, len(self.classes_)), dtype=np.float64
            )
            for weight, (kernel, model) in zip(self.weights, self.models):
                features = kernel_features if kernel else tree_features
                probability += weight * model.predict_proba(features)

            result[start:stop] = self.classes_[
                np.argmax(probability, axis=1)
            ]

        return result
