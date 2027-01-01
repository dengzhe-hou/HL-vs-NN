import time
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
        np.maximum(road, fire),
        water + vertical,
        water - vertical,
    )).astype(np.float32)

    return np.ascontiguousarray(np.concatenate((X, extra), axis=1))


def _quality(y, p):
    accuracy = np.mean(np.argmax(p, axis=1) == y)
    loss = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean()
    return float(accuracy - 0.008 * loss)


class _PackedHistogram:
    def __init__(self, model):
        trees = [t for iteration in model._predictors for t in iteration]
        counts = np.array([len(t.nodes) for t in trees], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        total = int(offsets[-1])

        self.roots = offsets[:-1].astype(np.int32)
        self.n_trees = len(trees)
        self.n_iterations = len(model._predictors)
        self.n_classes = len(model.classes_)
        self.outputs = len(model._predictors[0])
        self.baseline = np.asarray(
            model._baseline_prediction, dtype=np.float64
        ).reshape(-1).copy()

        self.feature = np.zeros(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.leaf = np.empty(total, dtype=np.bool_)
        self.missing_left = np.empty(total, dtype=np.bool_)
        self.values = np.empty(total, dtype=np.float64)

        for i, tree in enumerate(trees):
            start, end = int(offsets[i]), int(offsets[i + 1])
            sl = slice(start, end)
            nodes = tree.nodes
            leaf = nodes["is_leaf"].astype(bool)
            own = np.arange(start, end, dtype=np.int32)

            self.feature[sl] = np.where(leaf, 0, nodes["feature_idx"])
            self.threshold[sl] = nodes["num_threshold"]
            self.left[sl] = np.where(
                leaf, own, nodes["left"].astype(np.int64) + start
            )
            self.right[sl] = np.where(
                leaf, own, nodes["right"].astype(np.int64) + start
            )
            self.leaf[sl] = leaf
            self.missing_left[sl] = nodes["missing_go_to_left"]
            self.values[sl] = nodes["value"]

    def predict_proba(self, X):
        result = np.empty((len(X), self.n_classes), dtype=np.float64)
        chunk = max(1, min(64, 180000 // self.n_trees))

        for start in range(0, len(X), chunk):
            block = X[start:start + chunk]
            rows = np.arange(len(block))[:, None]
            node = np.broadcast_to(
                self.roots, (len(block), self.n_trees)
            ).copy()

            while not np.all(self.leaf[node]):
                value = block[rows, self.feature[node]]
                left = value <= self.threshold[node]
                left |= np.isnan(value) & self.missing_left[node]
                node = np.where(left, self.left[node], self.right[node])

            scores = self.values[node].reshape(
                len(block), self.n_iterations, self.outputs
            ).sum(axis=1)
            scores += self.baseline

            if self.n_classes == 2:
                positive = 1.0 / (
                    1.0 + np.exp(-np.clip(scores[:, 0], -700, 700))
                )
                result[start:start + len(block), 0] = 1.0 - positive
                result[start:start + len(block), 1] = positive
            else:
                scores -= scores.max(axis=1, keepdims=True)
                probability = np.exp(scores)
                probability /= probability.sum(axis=1, keepdims=True)
                result[start:start + len(block)] = probability

        return result


def _metric_features(X, metric):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    elevation_scale, distance_scale, category_scale = metric
    result = np.empty((len(X), 55), dtype=np.float64)

    scales = np.array([
        elevation_scale, 180.0, 28.0, distance_scale,
        100.0, distance_scale * 3.5,
        100.0, 100.0, 100.0, distance_scale * 3.5,
    ])
    result[:, :10] = X[:, :10] / scales
    radians = X[:, 1].astype(np.float64) * (np.pi / 180.0)
    result[:, 1] = np.sin(radians) * 0.3
    result[:, 54] = np.cos(radians) * 0.3
    result[:, 10:14] = X[:, 10:14] * 0.65
    result[:, 14:54] = X[:, 14:54] * category_scale
    return np.ascontiguousarray(result)


def _neighbor_probabilities(distances, labels, n_classes, k, power):
    # Stable sorting makes equal-distance neighbors independent of query batches.
    order = np.argsort(distances, axis=1, kind="stable")[:, :k]
    d = np.take_along_axis(distances, order, axis=1)
    neighbor_labels = labels[order]

    weights = np.maximum(d, 1e-12) ** (-0.5 * power)
    weights /= weights.sum(axis=1, keepdims=True)

    probability = np.zeros((len(distances), n_classes), dtype=np.float64)
    for c in range(n_classes):
        probability[:, c] = np.sum(
            weights * (neighbor_labels == c), axis=1
        )
    return probability


class _Neighbors:
    def __init__(self, X, y, n_classes, metric, k, power):
        self.X = _metric_features(X, metric)
        self.y = np.asarray(y, dtype=np.int64).copy()
        self.n_classes = n_classes
        self.metric = metric
        self.k = min(int(k), len(y))
        self.power = power

    def predict_proba(self, X):
        features = _metric_features(X, self.metric)
        result = np.empty((len(features), self.n_classes), dtype=np.float64)
        for start in range(0, len(features), 96):
            block = features[start:start + 96]
            distances = cdist(block, self.X, metric="sqeuclidean")
            result[start:start + len(block)] = _neighbor_probabilities(
                distances, self.y, self.n_classes, self.k, self.power
            )
        return result


def _choose_weights(y, probabilities):
    count = len(probabilities)
    qualities = [_quality(y, p) for p in probabilities]
    first = int(np.argmax(qualities))
    weights = np.zeros(count, dtype=np.float64)
    weights[first] = 1.0
    combined = probabilities[first].copy()
    best = qualities[first]

    # Limit inference cost and validation overfitting to three components.
    for _ in range(2):
        candidate_score = best
        candidate = None
        for index in range(count):
            if weights[index] != 0:
                continue
            for fraction in (0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80):
                p = (1.0 - fraction) * combined + fraction * probabilities[index]
                score = _quality(y, p)
                if score > candidate_score + 1e-6:
                    candidate_score = score
                    candidate = (index, fraction, p)
        if candidate is None:
            break
        index, fraction, combined = candidate
        weights *= 1.0 - fraction
        weights[index] += fraction
        best = candidate_score

    active = np.flatnonzero(weights)
    if len(active) > 1:
        for _ in range(2):
            improved = False
            for a in active:
                for b in active:
                    if a == b:
                        continue
                    for delta in (0.025, 0.05):
                        if weights[a] < delta:
                            continue
                        p = combined + delta * (
                            probabilities[b] - probabilities[a]
                        )
                        score = _quality(y, p)
                        if score > best + 1e-6:
                            weights[a] -= delta
                            weights[b] += delta
                            combined = p
                            best = score
                            improved = True
            if not improved:
                break

    weights[weights < 1e-10] = 0
    weights /= weights.sum()
    return weights


class Classifier:
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        started = time.monotonic()

        raw = np.asarray(X_train, dtype=np.float32)
        X = _features(raw)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        self.models_ = []
        self.weights_ = []
        self.raw_models_ = []

        if len(self.classes_) == 1:
            return self

        train, validation = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=y,
            random_state=seed,
        )
        Xt, Xv = X[train], X[validation]
        yt, yv = y[train], y[validation]

        probabilities = []
        specifications = []
        retained_models = []
        estimated_refit = 0.0

        configurations = [
            dict(
                learning_rate=0.065,
                max_iter=1500,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=1.0,
            ),
            dict(
                learning_rate=0.055,
                max_iter=1500,
                max_leaf_nodes=63,
                min_samples_leaf=8,
                l2_regularization=2.0,
            ),
            dict(
                learning_rate=0.055,
                max_iter=1700,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=0.5,
            ),
        ]

        for index, parameters in enumerate(configurations):
            elapsed = time.monotonic() - started
            if index and elapsed + estimated_refit > 2300:
                break

            model = HistGradientBoostingClassifier(
                **parameters,
                max_bins=255,
                early_stopping=True,
                scoring="loss",
                n_iter_no_change=100,
                tol=1e-5,
                random_state=seed + index,
            )
            before = time.monotonic()
            model.fit(Xt, yt, X_val=Xv, y_val=yv)
            duration = time.monotonic() - before

            probabilities.append(model.predict_proba(Xv))
            specifications.append((
                "histogram", parameters, int(model.n_iter_),
                duration, seed + index,
            ))
            retained_models.append(model)
            estimated_refit += duration * 1.55

        forest_specs = [
            (
                "extra",
                dict(
                    n_estimators=650,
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
                    n_estimators=500,
                    criterion="gini",
                    max_features=0.7,
                    min_samples_leaf=1,
                    bootstrap=True,
                    n_jobs=1,
                    random_state=seed + 202,
                ),
            ),
        ]

        for kind, parameters in forest_specs:
            if time.monotonic() - started + estimated_refit > 2850:
                break
            constructor = (
                ExtraTreesClassifier if kind == "extra"
                else RandomForestClassifier
            )
            model = constructor(**parameters)
            before = time.monotonic()
            model.fit(Xt, yt)
            duration = time.monotonic() - before

            probabilities.append(model.predict_proba(Xv))
            specifications.append((kind, parameters, 0, duration, seed))
            retained_models.append(model)
            estimated_refit += duration * 1.4

        if time.monotonic() - started + estimated_refit < 3200:
            best_neighbor_score = -np.inf
            best_neighbor = None
            best_neighbor_probability = None

            metrics = [
                (180.0, 300.0, 0.65),
                (120.0, 220.0, 0.50),
                (250.0, 450.0, 0.90),
            ]
            for metric in metrics:
                reference = _metric_features(raw[train], metric)
                query = _metric_features(raw[validation], metric)
                maximum_k = min(21, len(train))
                neighbor_distances = []
                neighbor_labels = []

                for start in range(0, len(query), 96):
                    distances = cdist(
                        query[start:start + 96], reference,
                        metric="sqeuclidean",
                    )
                    order = np.argsort(
                        distances, axis=1, kind="stable"
                    )[:, :maximum_k]
                    neighbor_distances.append(
                        np.take_along_axis(distances, order, axis=1)
                    )
                    neighbor_labels.append(yt[order])

                d = np.concatenate(neighbor_distances, axis=0)
                labels = np.concatenate(neighbor_labels, axis=0)

                for k in (3, 5, 9, 15, 21):
                    k = min(k, maximum_k)
                    for power in (1.5, 3.0):
                        weights = np.maximum(d[:, :k], 1e-12) ** (
                            -0.5 * power
                        )
                        weights /= weights.sum(axis=1, keepdims=True)
                        p = np.zeros(
                            (len(validation), len(self.classes_)),
                            dtype=np.float64,
                        )
                        for c in range(len(self.classes_)):
                            p[:, c] = np.sum(
                                weights * (labels[:, :k] == c), axis=1
                            )
                        score = _quality(yv, p)
                        if score > best_neighbor_score:
                            best_neighbor_score = score
                            best_neighbor = (metric, k, power)
                            best_neighbor_probability = p

            probabilities.append(best_neighbor_probability)
            specifications.append(("neighbors", best_neighbor, 0, 0.0, seed))
            retained_models.append(None)

        weights = _choose_weights(yv, probabilities)
        selected = np.flatnonzero(weights)

        for index in selected:
            kind, parameters, iterations, duration, model_seed = (
                specifications[index]
            )

            if kind == "neighbors":
                metric, k, power = parameters
                model = _Neighbors(
                    raw, y, len(self.classes_), metric, k, power
                )
                uses_raw = True
            elif kind == "histogram":
                final_parameters = dict(parameters)
                final_parameters["max_iter"] = min(
                    parameters["max_iter"],
                    max(250, int(np.ceil(iterations * 1.15))),
                )
                remaining = 4100 - (time.monotonic() - started)
                estimated = duration * (
                    final_parameters["max_iter"] / max(iterations, 1)
                ) * 1.3

                if estimated > remaining:
                    model = _PackedHistogram(retained_models[index])
                else:
                    fitted = HistGradientBoostingClassifier(
                        **final_parameters,
                        max_bins=255,
                        early_stopping=False,
                        random_state=model_seed,
                    )
                    fitted.fit(X, y)
                    model = _PackedHistogram(fitted)
                    del fitted
                uses_raw = False
            else:
                constructor = (
                    ExtraTreesClassifier if kind == "extra"
                    else RandomForestClassifier
                )
                remaining = 4100 - (time.monotonic() - started)
                if duration * 1.4 > remaining:
                    model = retained_models[index]
                else:
                    model = constructor(**parameters)
                    model.fit(X, y)
                uses_raw = False

            self.models_.append(model)
            self.raw_models_.append(uses_raw)
            self.weights_.append(float(weights[index]))
            retained_models[index] = None

        return self

    def predict(self, X):
        raw = np.asarray(X, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if len(raw) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(len(raw), self.classes_[0], dtype=np.int64)

        features = None
        probability = np.zeros(
            (len(raw), len(self.classes_)), dtype=np.float64
        )
        for weight, model, uses_raw in zip(
            self.weights_, self.models_, self.raw_models_
        ):
            if uses_raw:
                p = model.predict_proba(raw)
            else:
                if features is None:
                    features = _features(raw)
                p = model.predict_proba(features)
            probability += weight * p

        return self.classes_[np.argmax(probability, axis=1)].astype(
            np.int64, copy=False
        )
