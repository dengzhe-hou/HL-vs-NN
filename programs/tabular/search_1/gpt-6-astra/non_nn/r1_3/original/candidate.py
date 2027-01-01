import math
import time
import numpy as np
import torch
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None
        self.classes_ = None
        self._thread_limit = None

    def _features(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        elevation = X[:, 0]
        aspect = X[:, 1] * np.float32(math.pi / 180.0)
        slope = X[:, 2] * np.float32(math.pi / 180.0)
        water_h = X[:, 3]
        water_v = X[:, 4]
        road = X[:, 5]
        fire = X[:, 9]

        sin_aspect = np.sin(aspect)
        cos_aspect = np.cos(aspect)
        sin_slope = np.sin(slope)

        engineered = np.column_stack((
            sin_aspect,
            cos_aspect,
            sin_slope * sin_aspect,
            sin_slope * cos_aspect,
            elevation - water_v,
            np.hypot(water_h, water_v),
            water_v / (water_h + np.float32(1.0)),
            np.minimum(road, fire),
            np.maximum(road, fire),
            road - fire,
            road - water_h,
            fire - water_h,
            X[:, 6] - X[:, 8],
            X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
            (X[:, 6] + X[:, 7] + X[:, 8]) / np.float32(3.0),
        )).astype(np.float32, copy=False)

        wilderness = (
            np.argmax(X[:, 10:14], axis=1).astype(np.float32) + 1
        )
        soil = (
            np.argmax(X[:, 14:54], axis=1).astype(np.float32) + 1
        )
        wilderness[np.max(X[:, 10:14], axis=1) == 0] = 0
        soil[np.max(X[:, 14:54], axis=1) == 0] = 0

        hist = np.column_stack((
            X[:, :10], wilderness, soil, engineered
        )).astype(np.float32, copy=False)
        forest = np.concatenate((X, engineered), axis=1)
        return np.ascontiguousarray(hist), np.ascontiguousarray(forest)

    def _hist_model(self, index, iterations, seed, early_stopping):
        settings = (
            dict(
                learning_rate=0.055,
                max_leaf_nodes=31,
                min_samples_leaf=12,
                l2_regularization=1.5,
            ),
            dict(
                learning_rate=0.065,
                max_leaf_nodes=63,
                min_samples_leaf=16,
                l2_regularization=3.0,
            ),
        )
        return HistGradientBoostingClassifier(
            **settings[index],
            max_iter=iterations,
            max_bins=255,
            categorical_features=[10, 11],
            early_stopping=early_stopping,
            scoring="loss",
            n_iter_no_change=100,
            tol=0.00002,
            random_state=seed,
        )

    def _forest_model(self, index, seed):
        if index == 2:
            return ExtraTreesClassifier(
                n_estimators=512,
                max_features=0.9,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=False,
                n_jobs=1,
                random_state=seed,
            )
        return RandomForestClassifier(
            n_estimators=384,
            max_features=0.8,
            min_samples_leaf=1,
            criterion="entropy",
            bootstrap=True,
            max_samples=0.95,
            n_jobs=1,
            random_state=seed,
        )

    def _choose_weights(self, probabilities, y):
        rows = np.arange(len(y))
        best_score = float("inf")
        best_weights = None

        for a in range(11):
            for b in range(11 - a):
                for c in range(11 - a - b):
                    d = 10 - a - b - c
                    weights = np.array([a, b, c, d], dtype=np.float64) / 10
                    blended = np.einsum(
                        "m,mnk->nk", weights, probabilities, optimize=False
                    )
                    error = np.mean(np.argmax(blended, axis=1) != y)
                    loss = -np.mean(
                        np.log(np.maximum(blended[rows, y], 1e-12))
                    )
                    score = error + 0.035 * loss
                    if score < best_score:
                        best_score = score
                        best_weights = weights

        prior = np.array([0.30, 0.30, 0.25, 0.15])
        return 0.9 * best_weights + 0.1 * prior

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        started = time.monotonic()

        self.models = []
        y_train = np.asarray(y_train)
        self.classes_, y = np.unique(y_train, return_inverse=True)
        hist, forest = self._features(X_train)

        indices = np.arange(len(y))
        train_idx, valid_idx = train_test_split(
            indices,
            test_size=0.18,
            random_state=seed,
            stratify=y,
        )
        hist_train = hist[train_idx]
        hist_valid = hist[valid_idx]
        forest_train = forest[train_idx]
        forest_valid = forest[valid_idx]
        y_fit = y[train_idx]
        y_valid = y[valid_idx]

        validation_probabilities = []
        fitted_iterations = []
        validation_models = []

        for index in range(2):
            model = self._hist_model(
                index, iterations=1600, seed=seed + 31 * index,
                early_stopping=True,
            )
            model.fit(
                hist_train,
                y_fit,
                X_val=hist_valid,
                y_val=y_valid,
            )
            validation_probabilities.append(model.predict_proba(hist_valid))
            fitted_iterations.append(int(model.n_iter_))
            validation_models.append(model)

        for index in range(2, 4):
            model = self._forest_model(index, seed + 31 * index)
            model.fit(forest_train, y_fit)
            validation_probabilities.append(model.predict_proba(forest_valid))
            validation_models.append(model)

        self.weights = self._choose_weights(
            np.asarray(validation_probabilities), y_valid
        )

        for index in range(4):
            if time.monotonic() - started > 3450:
                self.models.append(validation_models[index])
                continue

            if index < 2:
                iterations = min(
                    1800, max(100, int(fitted_iterations[index] * 1.12))
                )
                model = self._hist_model(
                    index,
                    iterations=iterations,
                    seed=seed + 31 * index,
                    early_stopping=False,
                )
                model.fit(hist, y)
            else:
                model = self._forest_model(index, seed + 31 * index)
                model.fit(forest, y)
            self.models.append(model)
            validation_models[index] = None

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[0] == 0:
            return np.empty(0, dtype=self.classes_.dtype)

        result = np.empty(X.shape[0], dtype=self.classes_.dtype)
        for start in range(0, X.shape[0], 4096):
            stop = min(start + 4096, X.shape[0])
            hist, forest = self._features(X[start:stop])
            probabilities = np.zeros(
                (stop - start, len(self.classes_)), dtype=np.float64
            )
            for index, model in enumerate(self.models):
                features = hist if index < 2 else forest
                probabilities += self.weights[index] * model.predict_proba(features)
            result[start:stop] = self.classes_[np.argmax(probabilities, axis=1)]
        return result
