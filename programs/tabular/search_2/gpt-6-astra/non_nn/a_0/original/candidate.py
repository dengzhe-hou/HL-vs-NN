import time
import numpy as np
import torch

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def _features(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    elevation = X[:, 0]
    aspect = X[:, 1] * np.float32(np.pi / 180.0)
    slope = X[:, 2] * np.float32(np.pi / 180.0)
    water = X[:, 3]
    vertical = X[:, 4]
    road = X[:, 5]
    fire = X[:, 9]

    extra = np.column_stack((
        np.sin(aspect),
        np.cos(aspect),
        np.sin(slope) * np.sin(aspect),
        np.sin(slope) * np.cos(aspect),
        np.hypot(water, vertical),
        elevation - vertical,
        np.abs(vertical),
        road + fire,
        np.abs(road - fire),
        np.minimum(road, fire),
        X[:, 6] - X[:, 8],
        X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
        np.arctan2(vertical, water + np.float32(1.0)),
        np.log1p(np.maximum(water, 0)),
        np.log1p(np.maximum(road, 0)),
        np.log1p(np.maximum(fire, 0)),
    ))
    return np.ascontiguousarray(
        np.concatenate((X, extra), axis=1), dtype=np.float32
    )


def _kernel_features(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    numeric = X[:, [0, 2, 3, 4, 5, 6, 7, 8, 9]].copy()
    numeric /= np.array(
        [450.0, 18.0, 250.0, 120.0, 1100.0,
         55.0, 45.0, 65.0, 1100.0]
    )
    aspect = X[:, 1] * (np.pi / 180.0)
    slope = X[:, 2] * (np.pi / 180.0)

    geometry = np.column_stack((
        0.55 * np.sin(aspect),
        0.55 * np.cos(aspect),
        1.5 * np.sin(slope) * np.sin(aspect),
        1.5 * np.sin(slope) * np.cos(aspect),
        (X[:, 0] - X[:, 4]) / 450.0,
    ))
    return np.ascontiguousarray(np.column_stack((
        numeric,
        geometry,
        X[:, 10:14] * 0.9,
        X[:, 14:54] * 0.65,
    )))


class _PackedTrees:
    def __init__(self, model, histogram):
        self.histogram = histogram
        self.n_classes = len(model.classes_)

        if histogram:
            trees = [
                tree for iteration in model._predictors
                for tree in iteration
            ]
            counts = np.array(
                [len(tree.nodes) for tree in trees], dtype=np.int64
            )
            self.n_iterations = len(model._predictors)
            self.outputs = len(model._predictors[0])
            self.baseline = np.asarray(
                model._baseline_prediction, dtype=np.float64
            ).reshape(-1).copy()
        else:
            trees = [estimator.tree_ for estimator in model.estimators_]
            counts = np.array(
                [tree.node_count for tree in trees], dtype=np.int64
            )

        offsets = np.concatenate(([0], np.cumsum(counts)))
        self.roots = offsets[:-1].astype(np.int32)
        self.n_trees = len(trees)
        total = int(offsets[-1])

        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.leaf = np.empty(total, dtype=np.bool_)
        self.missing_left = np.zeros(total, dtype=np.bool_)

        if histogram:
            self.values = np.empty(total, dtype=np.float64)
        else:
            self.values = np.empty(
                (total, self.n_classes), dtype=np.float32
            )

        for index, tree in enumerate(trees):
            start = int(offsets[index])
            end = int(offsets[index + 1])
            sl = slice(start, end)
            own = np.arange(start, end, dtype=np.int32)

            if histogram:
                nodes = tree.nodes
                leaf = nodes["is_leaf"].astype(bool)
                self.feature[sl] = np.where(
                    leaf, 0, nodes["feature_idx"]
                )
                self.threshold[sl] = nodes["num_threshold"]
                self.left[sl] = np.where(
                    leaf, own, nodes["left"].astype(np.int64) + start
                )
                self.right[sl] = np.where(
                    leaf, own, nodes["right"].astype(np.int64) + start
                )
                self.missing_left[sl] = nodes["missing_go_to_left"]
                self.values[sl] = nodes["value"]
            else:
                leaf = tree.children_left < 0
                self.feature[sl] = np.where(leaf, 0, tree.feature)
                self.threshold[sl] = tree.threshold
                self.left[sl] = np.where(
                    leaf, own, tree.children_left + start
                )
                self.right[sl] = np.where(
                    leaf, own, tree.children_right + start
                )
                if hasattr(tree, "missing_go_to_left"):
                    self.missing_left[sl] = tree.missing_go_to_left
                value = tree.value[:, 0, :]
                self.values[sl] = (
                    value / value.sum(axis=1, keepdims=True)
                ).astype(np.float32)

            self.leaf[sl] = leaf

    def predict_proba(self, X):
        result = np.empty(
            (len(X), self.n_classes), dtype=np.float64
        )
        chunk_size = max(1, min(96, 180000 // self.n_trees))

        for start in range(0, len(X), chunk_size):
            block = X[start:start + chunk_size]
            rows = np.arange(len(block))[:, None]
            node = np.broadcast_to(
                self.roots, (len(block), self.n_trees)
            ).copy()

            while not np.all(self.leaf[node]):
                value = block[rows, self.feature[node]]
                go_left = value <= self.threshold[node]
                go_left |= np.isnan(value) & self.missing_left[node]
                node = np.where(
                    go_left, self.left[node], self.right[node]
                )

            if self.histogram:
                scores = self.values[node].reshape(
                    len(block), self.n_iterations, self.outputs
                ).sum(axis=1)
                scores += self.baseline

                if self.outputs == 1:
                    positive = 1.0 / (
                        1.0 + np.exp(-np.clip(scores[:, 0], -700, 700))
                    )
                    probability = np.column_stack((
                        1.0 - positive, positive
                    ))
                else:
                    scores -= scores.max(axis=1, keepdims=True)
                    probability = np.exp(scores)
                    probability /= probability.sum(
                        axis=1, keepdims=True
                    )
            else:
                probability = self.values[node].sum(
                    axis=1, dtype=np.float64
                ) / self.n_trees

            result[start:start + len(block)] = probability

        return result


def _quality(y, probability):
    correct = np.mean(np.argmax(probability, axis=1) == y)
    loss = -np.log(
        np.maximum(probability[np.arange(len(y)), y], 1e-15)
    ).mean()
    return correct - 0.008 * loss


def _select_weights(y, probabilities):
    count = len(probabilities)
    scores = [_quality(y, p) for p in probabilities]
    best = int(np.argmax(scores))
    weights = np.zeros(count, dtype=np.float64)
    weights[best] = 1.0
    best_score = scores[best]

    for first in range(count):
        for second in range(first + 1, count):
            for weight in np.arange(0.1, 0.91, 0.05):
                probability = (
                    weight * probabilities[first]
                    + (1.0 - weight) * probabilities[second]
                )
                score = _quality(y, probability)
                if score > best_score + 1e-12:
                    best_score = score
                    weights[:] = 0
                    weights[first] = weight
                    weights[second] = 1.0 - weight

    combined = sum(
        w * p for w, p in zip(weights, probabilities) if w > 0
    )
    base_weights = weights.copy()

    for third in range(count):
        if base_weights[third] > 0:
            continue
        for weight in (0.1, 0.15, 0.2, 0.25, 0.3):
            probability = (
                (1.0 - weight) * combined
                + weight * probabilities[third]
            )
            score = _quality(y, probability)
            if score > best_score + 1e-12:
                best_score = score
                weights = base_weights * (1.0 - weight)
                weights[third] = weight

    return weights


class Classifier:
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        started = time.monotonic()
        self.models_ = []
        self.weights_ = []
        self.kinds_ = []

        raw = np.asarray(X_train, dtype=np.float32)
        original_y = np.asarray(y_train, dtype=np.int64)
        self.classes_, y = np.unique(original_y, return_inverse=True)
        if len(self.classes_) == 1:
            return self

        X = _features(raw)
        K = _kernel_features(raw)

        train_index, validation_index = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=y,
            random_state=seed,
        )
        Xt, Xv = X[train_index], X[validation_index]
        Kt, Kv = K[train_index], K[validation_index]
        yt, yv = y[train_index], y[validation_index]

        candidates = []
        probabilities = []
        specifications = []

        histogram_configurations = [
            dict(
                learning_rate=0.065,
                max_iter=1500,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=1.0,
            ),
            dict(
                learning_rate=0.055,
                max_iter=1350,
                max_leaf_nodes=63,
                min_samples_leaf=8,
                l2_regularization=2.0,
            ),
            dict(
                learning_rate=0.055,
                max_iter=1600,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=0.5,
            ),
        ]

        for index, parameters in enumerate(histogram_configurations):
            if index > 0 and time.monotonic() - started > 1350:
                break

            model_seed = seed + index
            model = HistGradientBoostingClassifier(
                **parameters,
                max_bins=255,
                early_stopping=True,
                scoring="loss",
                n_iter_no_change=75,
                tol=1e-5,
                random_state=model_seed,
            )
            before = time.monotonic()
            model.fit(Xt, yt, X_val=Xv, y_val=yv)
            duration = time.monotonic() - before
            iterations = int(model.n_iter_)
            packed = _PackedTrees(model, True)
            probabilities.append(packed.predict_proba(Xv))
            candidates.append(packed)
            specifications.append((
                "histogram", parameters, iterations,
                duration, model_seed,
            ))
            del model

        forest_configurations = [
            (
                "extra",
                dict(
                    n_estimators=500,
                    criterion="gini",
                    max_features=0.9,
                    min_samples_leaf=1,
                    bootstrap=False,
                    n_jobs=1,
                    random_state=seed + 101,
                ),
            ),
            (
                "random",
                dict(
                    n_estimators=400,
                    criterion="gini",
                    max_features=0.75,
                    min_samples_leaf=1,
                    bootstrap=True,
                    max_samples=0.95,
                    n_jobs=1,
                    random_state=seed + 211,
                ),
            ),
        ]

        for kind, parameters in forest_configurations:
            if time.monotonic() - started > 1900:
                break
            constructor = (
                ExtraTreesClassifier if kind == "extra"
                else RandomForestClassifier
            )
            before = time.monotonic()
            model = constructor(**parameters)
            model.fit(Xt, yt)
            duration = time.monotonic() - before
            packed = _PackedTrees(model, False)
            probabilities.append(packed.predict_proba(Xv))
            candidates.append(packed)
            specifications.append((
                kind, parameters, 0, duration, seed,
            ))
            del model

        kernel_configurations = [
            dict(C=32.0, gamma=0.18),
            dict(C=64.0, gamma=0.06),
            dict(C=32.0, gamma=0.50),
        ]

        for index, configuration in enumerate(kernel_configurations):
            if time.monotonic() - started > 2200:
                break

            parameters = dict(
                **configuration,
                kernel="rbf",
                probability=True,
                cache_size=768,
                tol=1e-3,
                shrinking=True,
                random_state=seed + 301 + index,
            )
            before = time.monotonic()
            model = SVC(**parameters)
            model.fit(Kt, yt)
            duration = time.monotonic() - before
            probabilities.append(model.predict_proba(Kv))
            candidates.append(model)
            specifications.append((
                "kernel", parameters, 0, duration, seed,
            ))

        weights = _select_weights(yv, probabilities)
        selected = np.flatnonzero(weights > 0)
        selected = sorted(
            selected, key=lambda index: -weights[index]
        )

        for index in selected:
            kind, parameters, iterations, duration, model_seed = (
                specifications[index]
            )
            elapsed = time.monotonic() - started
            estimate = duration * (
                1.9 if kind == "kernel" else 1.65
            )

            if elapsed + estimate > 4020:
                final_model = candidates[index]
            elif kind == "histogram":
                final_parameters = dict(parameters)
                final_parameters["max_iter"] = min(
                    parameters["max_iter"],
                    max(150, int(np.ceil(iterations * 1.12))),
                )
                model = HistGradientBoostingClassifier(
                    **final_parameters,
                    max_bins=255,
                    early_stopping=False,
                    random_state=model_seed,
                )
                model.fit(X, y)
                final_model = _PackedTrees(model, True)
                del model
            elif kind == "kernel":
                final_model = SVC(**parameters)
                final_model.fit(K, y)
            else:
                constructor = (
                    ExtraTreesClassifier if kind == "extra"
                    else RandomForestClassifier
                )
                model = constructor(**parameters)
                model.fit(X, y)
                final_model = _PackedTrees(model, False)
                del model

            self.models_.append(final_model)
            self.weights_.append(float(weights[index]))
            self.kinds_.append(kind)
            candidates[index] = None

        return self

    def predict(self, X):
        raw = np.asarray(X, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)

        if len(raw) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(
                len(raw), self.classes_[0], dtype=np.int64
            )

        tree_features = None
        kernel_features = None
        probability = np.zeros(
            (len(raw), len(self.classes_)), dtype=np.float64
        )

        for kind, weight, model in zip(
            self.kinds_, self.weights_, self.models_
        ):
            if kind == "kernel":
                if kernel_features is None:
                    kernel_features = _kernel_features(raw)
                values = model.predict_proba(kernel_features)
            else:
                if tree_features is None:
                    tree_features = _features(raw)
                values = model.predict_proba(tree_features)

            probability += weight * values

        return self.classes_[
            np.argmax(probability, axis=1)
        ].astype(np.int64, copy=False)
