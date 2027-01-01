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
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("Expected X with shape (N, 54).")

        n = len(X)
        Z = np.empty((n, 70), dtype=np.float32)
        Z[:, :54] = X

        wilderness = X[:, 10:14]
        soils = X[:, 14:54]
        Z[:, 54] = np.where(
            wilderness.max(axis=1) > 0,
            wilderness.argmax(axis=1),
            4,
        )
        Z[:, 55] = np.where(
            soils.max(axis=1) > 0,
            soils.argmax(axis=1),
            40,
        )

        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        sin_aspect = np.sin(aspect)
        cos_aspect = np.cos(aspect)
        sin_slope = np.sin(slope)

        Z[:, 56] = sin_aspect
        Z[:, 57] = cos_aspect
        Z[:, 58] = sin_slope * sin_aspect
        Z[:, 59] = sin_slope * cos_aspect

        horizontal_water = X[:, 3]
        vertical_water = X[:, 4]
        Z[:, 60] = np.hypot(horizontal_water, vertical_water)
        Z[:, 61] = X[:, 0] - vertical_water
        Z[:, 62] = vertical_water / (horizontal_water + 1.0)
        Z[:, 63] = np.abs(vertical_water)

        road = X[:, 5]
        fire = X[:, 9]
        Z[:, 64] = np.minimum(road, fire)
        Z[:, 65] = road - fire
        Z[:, 66] = horizontal_water - road
        Z[:, 67] = horizontal_water - fire
        Z[:, 68] = X[:, 6] - X[:, 8]
        Z[:, 69] = X[:, 7] - (X[:, 6] + X[:, 8]) * 0.5
        return Z

    @staticmethod
    def _make_model(index, seed, iterations=None, validation=False):
        if index < 2:
            categorical = np.zeros(70, dtype=bool)
            categorical[54:56] = True
            settings = (
                dict(
                    learning_rate=0.065,
                    max_leaf_nodes=31,
                    min_samples_leaf=15,
                    l2_regularization=2.0,
                ),
                dict(
                    learning_rate=0.045,
                    max_leaf_nodes=63,
                    min_samples_leaf=20,
                    l2_regularization=5.0,
                ),
            )
            return HistGradientBoostingClassifier(
                **settings[index],
                max_iter=1500 if iterations is None else int(iterations),
                max_bins=255,
                categorical_features=categorical,
                early_stopping=validation,
                scoring="loss",
                validation_fraction=None,
                n_iter_no_change=65,
                tol=0.00002,
                random_state=seed + 97 * index,
            )

        if index == 2:
            return ExtraTreesClassifier(
                n_estimators=512,
                max_features=0.9,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 194,
            )

        return RandomForestClassifier(
            n_estimators=384,
            max_features=0.75,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=True,
            n_jobs=1,
            random_state=seed + 291,
        )

    @staticmethod
    def _select_weights(probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        rows = np.arange(len(y))
        best_score = -np.inf
        best_weights = None

        for a in range(9):
            for b in range(9 - a):
                for c in range(9 - a - b):
                    d = 8 - a - b - c
                    weights = np.array([a, b, c, d], dtype=np.float64) / 8.0
                    p = np.zeros_like(probabilities[0])
                    for j in range(4):
                        if weights[j]:
                            p += weights[j] * probabilities[j]

                    accuracy = np.mean(p.argmax(axis=1) == y)
                    loss = -np.log(
                        np.maximum(p[rows, y], 1e-12)
                    ).mean()
                    score = accuracy - 0.015 * loss

                    if score > best_score:
                        best_score = score
                        best_weights = weights

        return best_weights

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)

        X = self._features(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Expected one integer label per training row.")

        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) == 1:
            self.models = []
            self.weights = np.empty(0, dtype=np.float64)
            return self

        train_idx, valid_idx = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=encoded,
            random_state=seed,
        )
        Xt = X[train_idx]
        Xv = X[valid_idx]
        yt = encoded[train_idx]
        yv = encoded[valid_idx]

        validation_models = []
        probabilities = []
        durations = []
        iteration_counts = []

        for index in range(4):
            model = self._make_model(index, seed, validation=index < 2)
            tick = time.monotonic()

            if index < 2:
                model.fit(Xt, yt, X_val=Xv, y_val=yv)
                scores = np.asarray(model.validation_score_)
                best_iteration = int(np.argmax(scores))
                best_iteration = max(1, best_iteration)

                if best_iteration < model.n_iter_:
                    model._predictors = model._predictors[:best_iteration]

                iteration_counts.append(best_iteration)
            else:
                model.fit(Xt, yt)
                iteration_counts.append(None)

            probabilities.append(model.predict_proba(Xv))
            durations.append(time.monotonic() - tick)
            validation_models.append(model)

        selected_weights = self._select_weights(probabilities, yv)
        active = np.flatnonzero(selected_weights > 0)

        del probabilities, Xt, Xv, yt, yv

        self.models = []
        final_weights = []
        full_scale = len(X) / len(train_idx)

        for index in active:
            elapsed = time.monotonic() - started
            remaining = 4050.0 - elapsed
            estimate = durations[index] * full_scale * 1.3

            if remaining <= estimate:
                model = validation_models[index]
            else:
                iterations = None
                if index < 2:
                    iterations = min(
                        1700,
                        max(
                            80,
                            int(np.ceil(iteration_counts[index] * 1.08)),
                        ),
                    )

                model = self._make_model(
                    index,
                    seed,
                    iterations=iterations,
                    validation=False,
                )
                model.fit(X, encoded)

            self.models.append(model)
            final_weights.append(selected_weights[index])
            validation_models[index] = None

        self.weights = np.asarray(final_weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        return self

    def predict(self, X):
        if self.classes_ is None:
            raise RuntimeError("Call fit before predict.")

        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("Expected X with shape (N, 54).")

        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        if len(self.classes_) == 1:
            return np.full(len(X), self.classes_[0], dtype=np.int64)

        result = np.empty(len(X), dtype=np.int64)
        chunk_size = 8192

        for start in range(0, len(X), chunk_size):
            stop = min(start + chunk_size, len(X))
            features = self._features(X[start:stop])
            combined = np.zeros(
                (stop - start, len(self.classes_)),
                dtype=np.float64,
            )
            for weight, model in zip(self.weights, self.models):
                combined += weight * model.predict_proba(features)

            result[start:stop] = self.classes_[combined.argmax(axis=1)]

        return result
