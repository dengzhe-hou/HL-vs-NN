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


def _features(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    e, a, s, h, v, r = (X[:, i] for i in range(6))
    f = X[:, 9]
    a = a * np.float32(np.pi / 180.0)
    s = s * np.float32(np.pi / 180.0)
    sa, ca = np.sin(a), np.cos(a)
    ss = np.sin(s)
    distance = np.hypot(h, v)
    shade = X[:, 6:9]

    extra = np.column_stack((
        sa,
        ca,
        ss * sa,
        ss * ca,
        distance,
        e - v,
        e + v,
        np.abs(v),
        v / (h + np.float32(1.0)),
        h / (np.abs(v) + np.float32(1.0)),
        r + f,
        r - f,
        np.abs(r - f),
        np.minimum(r, f),
        np.maximum(r, f),
        r + h,
        r - h,
        np.abs(r - h),
        f + h,
        f - h,
        np.abs(f - h),
        (r + f + h) / np.float32(3.0),
        np.minimum(np.minimum(r, f), h),
        np.maximum(np.maximum(r, f), h),
        X[:, 6] - X[:, 8],
        X[:, 6] - X[:, 7],
        X[:, 7] - X[:, 8],
        X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
        shade.mean(axis=1),
        shade.max(axis=1) - shade.min(axis=1),
        e - h * np.tan(s),
        e + h * np.tan(s),
    )).astype(np.float32)

    return np.ascontiguousarray(np.concatenate((X, extra), axis=1))


def _quality(y, probability):
    correct = np.mean(probability.argmax(axis=1) == y)
    loss = -np.log(
        np.maximum(probability[np.arange(len(y)), y], 1e-15)
    ).mean()
    return float(correct - 0.008 * loss)


class _PackedTrees:
    def __init__(self, model, histogram):
        self.histogram = histogram
        self.n_classes = len(model.classes_)

        if histogram:
            trees = [
                tree for iteration in model._predictors
                for tree in iteration
            ]
            counts = np.asarray(
                [len(tree.nodes) for tree in trees], dtype=np.int64
            )
            self.outputs_per_iteration = len(model._predictors[0])
            self.n_iterations = len(model._predictors)
            self.baseline = np.asarray(
                model._baseline_prediction, dtype=np.float64
            ).reshape(-1).copy()
        else:
            trees = [estimator.tree_ for estimator in model.estimators_]
            counts = np.asarray(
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
            start, end = int(offsets[index]), int(offsets[index + 1])
            sl = slice(start, end)
            own = np.arange(start, end, dtype=np.int32)

            if histogram:
                nodes = tree.nodes
                leaf = nodes["is_leaf"].astype(bool)
                self.feature[sl] = np.where(leaf, 0, nodes["feature_idx"])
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
        result = np.empty((len(X), self.n_classes), dtype=np.float64)
        chunk_size = max(1, min(96, 180000 // self.n_trees))

        for start in range(0, len(X), chunk_size):
            block = X[start:start + chunk_size]
            rows = np.arange(len(block))[:, None]
            node = np.broadcast_to(
                self.roots, (len(block), self.n_trees)
            ).copy()

            while not self.leaf[node].all():
                value = block[rows, self.feature[node]]
                go_left = value <= self.threshold[node]
                go_left |= np.isnan(value) & self.missing_left[node]
                node = np.where(go_left, self.left[node], self.right[node])

            if self.histogram:
                scores = self.values[node].reshape(
                    len(block),
                    self.n_iterations,
                    self.outputs_per_iteration,
                ).sum(axis=1)
                scores += self.baseline
                if self.n_classes == 2:
                    score = np.clip(scores[:, 0], -700.0, 700.0)
                    positive = 1.0 / (1.0 + np.exp(-score))
                    probability = np.column_stack(
                        (1.0 - positive, positive)
                    )
                else:
                    scores -= scores.max(axis=1, keepdims=True)
                    probability = np.exp(scores)
                    probability /= probability.sum(axis=1, keepdims=True)
            else:
                probability = self.values[node].sum(
                    axis=1, dtype=np.float64
                )
                probability /= self.n_trees

            result[start:start + len(block)] = probability

        return result


def _choose_weights(y, probabilities):
    count = len(probabilities)
    best_weights = np.zeros(count, dtype=np.float64)
    best_score = -np.inf

    for i in range(count):
        score = _quality(y, probabilities[i])
        if score > best_score:
            best_score = score
            best_weights[:] = 0.0
            best_weights[i] = 1.0

    for i in range(count):
        for j in range(i + 1, count):
            for weight in np.arange(0.1, 0.901, 0.05):
                p = weight * probabilities[i] + (1.0 - weight) * probabilities[j]
                score = _quality(y, p)
                if score > best_score:
                    best_score = score
                    best_weights[:] = 0.0
                    best_weights[i] = weight
                    best_weights[j] = 1.0 - weight

    base_weights = best_weights.copy()
    base = sum(
        weight * p for weight, p in zip(base_weights, probabilities)
        if weight > 0.0
    )
    for i in range(count):
        if base_weights[i] > 0.0:
            continue
        for weight in (0.1, 0.15, 0.2, 0.25, 0.3):
            p = (1.0 - weight) * base + weight * probabilities[i]
            score = _quality(y, p)
            if score > best_score + 0.0005:
                best_score = score
                best_weights = (1.0 - weight) * base_weights
                best_weights[i] += weight

    return best_weights


class Classifier:
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        started = time.monotonic()

        X = _features(X_train)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        self.models_ = []
        self.weights_ = []

        if len(self.classes_) == 1:
            return self

        train_index, validation_index = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=y,
            random_state=seed,
        )
        Xt, Xv = X[train_index], X[validation_index]
        yt, yv = y[train_index], y[validation_index]

        probabilities = []
        specifications = []

        forest_configs = [
            (
                ExtraTreesClassifier,
                dict(
                    n_estimators=500,
                    criterion="entropy",
                    max_features=0.95,
                    min_samples_leaf=1,
                    bootstrap=False,
                ),
            ),
            (
                ExtraTreesClassifier,
                dict(
                    n_estimators=500,
                    criterion="gini",
                    max_features=0.65,
                    min_samples_leaf=1,
                    bootstrap=False,
                ),
            ),
            (
                RandomForestClassifier,
                dict(
                    n_estimators=450,
                    criterion="entropy",
                    max_features=0.65,
                    min_samples_leaf=1,
                    bootstrap=True,
                    max_samples=0.9,
                ),
            ),
        ]

        for index, (constructor, parameters) in enumerate(forest_configs):
            if index > 0 and time.monotonic() - started > 750.0:
                break
            parameters = dict(
                parameters, n_jobs=1, random_state=seed + 101 + index
            )
            model = constructor(**parameters)
            before = time.monotonic()
            model.fit(Xt, yt)
            probability = model.predict_proba(Xv)
            duration = time.monotonic() - before
            probabilities.append(probability)
            specifications.append(
                (constructor, parameters, False, duration)
            )
            del model

        histogram_configs = [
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

        for index, configuration in enumerate(histogram_configs):
            elapsed = time.monotonic() - started
            if elapsed > 1600.0:
                break
            if index > 0:
                previous_duration = specifications[-1][3]
                if elapsed + 2.6 * previous_duration > 3000.0:
                    break

            parameters = dict(
                configuration,
                max_bins=255,
                early_stopping=True,
                scoring="loss",
                n_iter_no_change=85,
                tol=1e-5,
                random_state=seed + index,
            )
            model = HistGradientBoostingClassifier(**parameters)
            before = time.monotonic()
            model.fit(Xt, yt, X_val=Xv, y_val=yv)

            best_iteration = max(
                1, int(np.argmax(model.validation_score_))
            )
            best_probability = None
            best_score = -np.inf
            chosen_iteration = best_iteration

            lower = max(100, int(best_iteration * 0.75))
            upper = min(model.n_iter_, int(best_iteration * 1.25) + 25)
            checkpoints = set(
                range(lower, upper + 1, 25)
            )
            checkpoints.add(best_iteration)
            checkpoints.add(min(model.n_iter_, upper))

            for iteration, probability in enumerate(
                model.staged_predict_proba(Xv), start=1
            ):
                if iteration in checkpoints:
                    score = _quality(yv, probability)
                    if score > best_score:
                        best_score = score
                        chosen_iteration = iteration
                        best_probability = probability.copy()
                if iteration >= upper and iteration >= best_iteration:
                    break

            duration = time.monotonic() - before
            probabilities.append(best_probability)

            final_parameters = dict(
                configuration,
                max_iter=min(
                    configuration["max_iter"],
                    max(150, int(np.ceil(chosen_iteration * 1.12))),
                ),
                max_bins=255,
                early_stopping=False,
                random_state=seed + index,
            )
            specifications.append(
                (
                    HistGradientBoostingClassifier,
                    final_parameters,
                    True,
                    duration,
                )
            )
            del model

        weights = _choose_weights(yv, probabilities)
        selected = np.flatnonzero(weights > 0.0)
        selected = sorted(selected, key=lambda i: -weights[i])

        for index in selected:
            constructor, parameters, histogram, duration = specifications[index]
            model = constructor(**parameters)
            model.fit(X, y)
            self.models_.append(_PackedTrees(model, histogram))
            self.weights_.append(float(weights[index]))
            del model

        return self

    def predict(self, X):
        X = _features(X)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(len(X), self.classes_[0], dtype=np.int64)

        probability = np.zeros(
            (len(X), len(self.classes_)), dtype=np.float64
        )
        for weight, model in zip(self.weights_, self.models_):
            probability += weight * model.predict_proba(X)

        return self.classes_[probability.argmax(axis=1)].astype(
            np.int64, copy=False
        )
