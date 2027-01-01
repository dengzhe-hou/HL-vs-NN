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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None
        self.classes_ = None
        self.scaler = None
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
        road = X[:, 5]
        fire = X[:, 9]

        soil = np.where(
            np.any(X[:, 14:54] > 0, axis=1),
            np.argmax(X[:, 14:54], axis=1) + 1,
            0,
        )
        wilderness = np.where(
            np.any(X[:, 10:14] > 0, axis=1),
            np.argmax(X[:, 10:14], axis=1) + 1,
            0,
        )

        extra = np.column_stack(
            (
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                np.hypot(horizontal, vertical),
                X[:, 0] - vertical,
                np.arctan2(vertical, horizontal + np.float32(1.0)),
                np.minimum(road, fire),
                np.maximum(road, fire),
                road - fire,
                road + fire,
                horizontal + road,
                horizontal + fire,
                horizontal - road,
                horizontal - fire,
                X[:, 6] - X[:, 8],
                X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
                X[:, 6] + X[:, 7] + X[:, 8],
                np.abs(vertical),
                soil,
                wilderness,
            )
        ).astype(np.float32, copy=False)
        return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

    @staticmethod
    def _kernel_features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        aspect = X[:, 1] * np.float32(math.pi / 180.0)
        numeric = np.column_stack(
            (
                X[:, 0],
                X[:, 2:10],
                X[:, 0] - X[:, 4],
                np.hypot(X[:, 3], X[:, 4]),
            )
        )
        return np.ascontiguousarray(
            np.column_stack(
                (
                    numeric,
                    np.sin(aspect),
                    np.cos(aspect),
                    X[:, 10:54],
                )
            ),
            dtype=np.float64,
        )

    def _scaled_kernel_features(self, X):
        features = self._kernel_features(X)
        features[:, :11] = self.scaler.transform(features[:, :11])
        features[:, 0] *= 1.6
        features[:, 9] *= 0.7
        features[:, 10] *= 0.7
        features[:, 11:13] *= 0.65
        features[:, 13:17] *= 1.2
        features[:, 17:] *= 0.85
        return features

    @staticmethod
    def _make_model(index, seed, categorical, iterations=None, parameters=None):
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
        if index == 3:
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
        C, gamma = parameters
        return SVC(
            C=C,
            gamma=gamma,
            kernel="rbf",
            probability=True,
            cache_size=768,
            tol=0.001,
            shrinking=True,
            random_state=seed + 412,
        )

    @staticmethod
    def _choose_weights(probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = len(probabilities)
        if count == 1:
            return np.ones(1, dtype=np.float64)

        rows = np.arange(len(y))
        best = []

        def compositions(total, slots, prefix=()):
            if slots == 1:
                yield prefix + (total,)
            else:
                for value in range(total + 1):
                    yield from compositions(
                        total - value, slots - 1, prefix + (value,)
                    )

        for values in compositions(12, count):
            weights = np.asarray(values, dtype=np.float64) / 12.0
            blended = np.zeros_like(probabilities[0])
            for weight, probability in zip(weights, probabilities):
                if weight:
                    blended += weight * probability
            accuracy = np.mean(blended.argmax(axis=1) == y)
            loss = -np.mean(np.log(np.maximum(blended[rows, y], 1e-12)))
            score = float(accuracy - 0.012 * loss)
            best.append((score, weights))

        best.sort(key=lambda item: item[0], reverse=True)
        threshold = best[0][0] - 0.0008
        selected = [weight for score, weight in best[:8] if score >= threshold]
        weights = np.mean(selected, axis=0)
        weights[weights < 0.02] = 0.0
        return weights / weights.sum()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)

        raw = np.asarray(X_train, dtype=np.float32)
        X = self._features(raw)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        y = y.astype(np.int64, copy=False)
        self.models = []
        self.scaler = None

        if len(self.classes_) == 1:
            self.weights = np.empty(0, dtype=np.float64)
            return self

        categorical = np.zeros(X.shape[1], dtype=bool)
        categorical[-2:] = True
        train_indices, valid_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            random_state=seed,
            stratify=y,
        )
        X_fit, X_valid = X[train_indices], X[valid_indices]
        y_fit, y_valid = y[train_indices], y[valid_indices]

        probabilities = []
        specifications = []
        validation_models = []

        for index in range(4):
            model_started = time.monotonic()
            model = self._make_model(index, seed, categorical)
            if index < 2:
                model.fit(X_fit, y_fit, X_val=X_valid, y_val=y_valid)
                scores = np.asarray(model.validation_score_)
                best_iteration = (
                    max(1, int(np.argmax(scores[1:])) + 1)
                    if len(scores) > 1
                    else model.n_iter_
                )
                iterations = min(1600, max(100, int(best_iteration * 1.12)))
            else:
                model.fit(X_fit, y_fit)
                iterations = None

            probabilities.append(model.predict_proba(X_valid))
            elapsed = time.monotonic() - model_started
            specifications.append((index, iterations, None, elapsed))
            validation_models.append(model)

            reserve = sum(spec[3] * 1.8 for spec in specifications)
            if len(specifications) >= 2 and (
                time.monotonic() - started + reserve > 3200.0
            ):
                break

        reserve = sum(spec[3] * 1.8 for spec in specifications)
        if time.monotonic() - started + reserve < 2800.0:
            kernel_raw = self._kernel_features(raw)
            self.scaler = StandardScaler().fit(kernel_raw[train_indices, :11])
            kernel_X = self._scaled_kernel_features(raw)
            kernel_fit = kernel_X[train_indices]
            kernel_valid = kernel_X[valid_indices]
            best_score = -np.inf
            best_kernel = None
            best_probability = None
            best_parameters = None
            best_elapsed = 0.0
            rows = np.arange(len(y_valid))

            for parameters in ((16.0, 0.08), (64.0, 0.08), (64.0, 0.20)):
                model_started = time.monotonic()
                model = self._make_model(
                    4, seed, categorical, parameters=parameters
                )
                model.fit(kernel_fit, y_fit)
                probability = model.predict_proba(kernel_valid)
                elapsed = time.monotonic() - model_started
                score = np.mean(probability.argmax(axis=1) == y_valid)
                score -= 0.012 * (
                    -np.mean(
                        np.log(np.maximum(probability[rows, y_valid], 1e-12))
                    )
                )
                if score > best_score:
                    best_score = score
                    best_kernel = model
                    best_probability = probability
                    best_parameters = parameters
                    best_elapsed = elapsed

                if (
                    time.monotonic() - started
                    + reserve
                    + 3.0 * elapsed
                    > 3500.0
                ):
                    break

            probabilities.append(best_probability)
            specifications.append((4, None, best_parameters, best_elapsed))
            validation_models.append(best_kernel)
            del kernel_raw, kernel_fit, kernel_valid

        weights = self._choose_weights(probabilities, y_valid)
        del probabilities, X_fit, X_valid

        retained_weights = []
        for weight, specification, fallback in zip(
            weights, specifications, validation_models
        ):
            if weight == 0:
                continue

            index, iterations, parameters, elapsed = specification
            estimated = max(5.0, elapsed * 1.8)
            if time.monotonic() - started + estimated < 4050.0:
                model = self._make_model(
                    index,
                    seed,
                    categorical,
                    iterations=iterations,
                    parameters=parameters,
                )
                if index == 4:
                    model.fit(kernel_X, y)
                else:
                    model.fit(X, y)
            else:
                model = fallback

            self.models.append((index, model))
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

        has_kernel = any(index == 4 for index, _ in self.models)
        has_trees = any(index != 4 for index, _ in self.models)
        result = np.empty(n, dtype=np.int64)

        for start in range(0, n, 2048):
            stop = min(n, start + 2048)
            batch = X[start:stop]
            features = self._features(batch) if has_trees else None
            kernel_features = (
                self._scaled_kernel_features(batch) if has_kernel else None
            )
            probability = np.zeros(
                (stop - start, len(self.classes_)), dtype=np.float64
            )
            for weight, (index, model) in zip(self.weights, self.models):
                model_input = kernel_features if index == 4 else features
                probability += weight * model.predict_proba(model_input)
            result[start:stop] = self.classes_[probability.argmax(axis=1)]

        return result
