import math
import time
import itertools
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.parallel import _get_threadpool_controller


class _LocalNeighbors:
    def __init__(self, scale, elevation_weight, distance_weight, soil_weight,
                 k=15, power=2.0):
        self.scale = scale
        self.elevation_weight = elevation_weight
        self.distance_weight = distance_weight
        self.soil_weight = soil_weight
        self.k = k
        self.power = power

    def features(self, X):
        X = np.asarray(X, dtype=np.float32)
        z = X[:, :10].astype(np.float64) / self.scale
        aspect = X[:, 1].astype(np.float64) * (math.pi / 180.0)
        z[:, 0] *= self.elevation_weight
        z[:, 1] = 0.35 * np.sin(aspect)
        z[:, 2] *= 0.65
        z[:, 3:6] *= self.distance_weight
        z[:, 6:9] *= 0.45
        z[:, 9] *= self.distance_weight
        return np.ascontiguousarray(
            np.column_stack(
                (
                    z,
                    0.35 * np.cos(aspect),
                    (X[:, 0] - X[:, 4]) / self.scale[0],
                    X[:, 10:14] * 1.5,
                    X[:, 14:54] * self.soil_weight,
                )
            ),
            dtype=np.float64,
        )

    def fit(self, X, y, n_classes):
        self.reference = self.features(X)
        self.y = np.asarray(y, dtype=np.int64)
        self.n_classes = n_classes
        return self

    def neighbors(self, X, k):
        distances = cdist(self.features(X), self.reference, metric="sqeuclidean")
        k = min(k, len(self.reference))
        indices = np.argpartition(distances, k - 1, axis=1)[:, :k]
        selected = np.take_along_axis(distances, indices, axis=1)
        order = np.argsort(selected, axis=1, kind="stable")
        indices = np.take_along_axis(indices, order, axis=1)
        selected = np.take_along_axis(selected, order, axis=1)
        return selected, self.y[indices]

    def probabilities(self, distances, labels, k=None, power=None):
        k = self.k if k is None else k
        power = self.power if power is None else power
        distances = distances[:, :k]
        labels = labels[:, :k]
        weights = np.maximum(distances, 1e-12) ** (-0.5 * power)
        exact = distances <= 1e-12
        has_exact = np.any(exact, axis=1)
        weights[has_exact] = exact[has_exact]
        result = np.zeros((len(distances), self.n_classes), dtype=np.float64)
        rows = np.repeat(np.arange(len(distances)), distances.shape[1])
        np.add.at(result, (rows, labels.ravel()), weights.ravel())
        result /= result.sum(axis=1, keepdims=True)
        return result

    def predict_proba(self, X):
        result = np.empty((len(X), self.n_classes), dtype=np.float64)
        for start in range(0, len(X), 128):
            stop = min(start + 128, len(X))
            distances, labels = self.neighbors(X[start:stop], self.k)
            result[start:stop] = self.probabilities(distances, labels)
        return result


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
                n_iter_no_change=90,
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

    @staticmethod
    def _score(probability, y):
        accuracy = np.mean(np.argmax(probability, axis=1) == y)
        loss = -np.mean(
            np.log(np.maximum(probability[np.arange(len(y)), y], 1e-9))
        )
        return accuracy - 0.012 * loss

    @classmethod
    def _choose_weights(cls, probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = len(probabilities)
        if count == 1:
            return np.ones(1, dtype=np.float64)

        candidates = []

        def compositions(total, slots, prefix=()):
            if slots == 1:
                yield prefix + (total,)
            else:
                for value in range(total + 1):
                    yield from compositions(
                        total - value, slots - 1, prefix + (value,)
                    )

        for integer_weights in compositions(12, count):
            weights = np.asarray(integer_weights, dtype=np.float64) / 12.0
            blended = np.zeros_like(probabilities[0])
            for weight, probability in zip(weights, probabilities):
                if weight:
                    blended += weight * probability
            candidates.append((cls._score(blended, y), weights))

        candidates.sort(key=lambda item: item[0], reverse=True)
        best = candidates[0][0]
        selected = [
            weights for score, weights in candidates[:12]
            if score >= best - 0.001
        ]
        weights = np.mean(selected, axis=0)
        weights[weights < 0.025] = 0.0
        return weights / weights.sum()

    @classmethod
    def _select_neighbors(cls, X_fit, y_fit, X_valid, y_valid, n_classes):
        scale = np.std(X_fit[:, :10].astype(np.float64), axis=0)
        scale = np.maximum(scale, 1.0)
        configurations = (
            (2.0, 1.0, 0.7),
            (3.0, 1.0, 0.7),
            (4.0, 1.0, 0.7),
            (2.0, 1.5, 0.7),
            (3.0, 1.5, 0.7),
            (3.0, 1.0, 1.4),
            (4.0, 1.5, 1.4),
            (2.0, 1.0, 1.4),
        )
        best_score = -np.inf
        best_model = None
        best_probability = None

        for elevation, distance, soil in configurations:
            model = _LocalNeighbors(scale, elevation, distance, soil)
            model.fit(X_fit, y_fit, n_classes)
            distance_parts = []
            label_parts = []
            for start in range(0, len(X_valid), 128):
                distances, labels = model.neighbors(X_valid[start:start + 128], 31)
                distance_parts.append(distances)
                label_parts.append(labels)
            distances = np.concatenate(distance_parts)
            labels = np.concatenate(label_parts)

            for k, power in itertools.product((3, 7, 15, 31), (1.0, 2.0, 3.0)):
                probability = model.probabilities(distances, labels, k, power)
                smoothed = 0.995 * probability + 0.005 / n_classes
                score = cls._score(smoothed, y_valid)
                if score > best_score:
                    best_score = score
                    best_probability = probability.copy()
                    best_model = _LocalNeighbors(
                        scale.copy(), elevation, distance, soil, k, power
                    )

        return best_model, best_probability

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

        for index in (2, 0, 1, 3):
            model_started = time.monotonic()
            model = self._make_model(index, seed, categorical)
            if index < 2:
                model.fit(X_fit, y_fit, X_val=X_valid, y_val=y_valid)
                scores = np.asarray(model.validation_score_)
                best_iteration = (
                    max(1, int(np.argmax(scores[1:])) + 1)
                    if len(scores) > 1 else model.n_iter_
                )
                full_iterations = min(
                    1600, max(100, int(best_iteration * 1.12))
                )
            else:
                model.fit(X_fit, y_fit)
                full_iterations = None

            probabilities.append(model.predict_proba(X_valid))
            elapsed = time.monotonic() - model_started
            specifications.append((index, full_iterations, elapsed))
            validation_models.append(model)

            estimated_refit = sum(item[2] * 1.7 for item in specifications)
            if (
                len(specifications) >= 2
                and time.monotonic() - started + estimated_refit > 3250
            ):
                break

        neighbor_model = None
        if time.monotonic() - started < 2800:
            neighbor_model, neighbor_probability = self._select_neighbors(
                raw[train_indices],
                y_fit,
                raw[valid_indices],
                y_valid,
                len(self.classes_),
            )
            probabilities.append(neighbor_probability)
            specifications.append((4, None, 0.0))
            validation_models.append(None)

        selected_weights = self._choose_weights(probabilities, y_valid)
        del probabilities, X_fit, X_valid

        retained_weights = []
        for position, (weight, specification) in enumerate(
            zip(selected_weights, specifications)
        ):
            if weight == 0:
                validation_models[position] = None
                continue

            index, iterations, estimated_time = specification
            if index == 4:
                model = neighbor_model.fit(raw, y, len(self.classes_))
                self.models.append((True, model))
            else:
                remaining = 4050 - (time.monotonic() - started)
                if remaining < max(30.0, 1.5 * estimated_time):
                    model = validation_models[position]
                else:
                    model = self._make_model(
                        index, seed, categorical, iterations=iterations
                    )
                    model.fit(X, y)
                self.models.append((False, model))

            retained_weights.append(weight)
            validation_models[position] = None

        self.weights = np.asarray(retained_weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(len(X), self.classes_[0], dtype=np.int64)

        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 2048):
            stop = min(start + 2048, len(X))
            raw = X[start:stop]
            features = self._features(raw)
            probability = np.zeros(
                (len(raw), len(self.classes_)), dtype=np.float64
            )
            for weight, (uses_raw, model) in zip(self.weights, self.models):
                probability += weight * model.predict_proba(
                    raw if uses_raw else features
                )
            result[start:stop] = self.classes_[np.argmax(probability, axis=1)]
        return result
