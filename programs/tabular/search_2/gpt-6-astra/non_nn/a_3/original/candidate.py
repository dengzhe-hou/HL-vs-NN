import time
import numpy as np
import torch

from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


def _features(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    aspect = X[:, 1] * np.float32(np.pi / 180.0)
    slope = X[:, 2] * np.float32(np.pi / 180.0)
    water_h = X[:, 3]
    water_v = X[:, 4]
    road = X[:, 5]
    fire = X[:, 9]

    extra = np.column_stack((
        np.sin(aspect),
        np.cos(aspect),
        np.sin(slope) * np.sin(aspect),
        np.sin(slope) * np.cos(aspect),
        np.cos(slope),
        np.hypot(water_h, water_v),
        X[:, 0] - water_v,
        np.abs(water_v),
        road + fire,
        np.abs(road - fire),
        np.minimum(road, fire),
        X[:, 6] - X[:, 8],
        X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
        water_v / np.maximum(water_h, np.float32(1.0)),
    )).astype(np.float32)

    return np.ascontiguousarray(np.concatenate((X, extra), axis=1))


class _PackedTrees:
    def __init__(self, model, histogram):
        self.histogram = histogram
        self.n_classes = len(model.classes_)

        if histogram:
            trees = [tree for iteration in model._predictors
                     for tree in iteration]
            counts = np.array([len(tree.nodes) for tree in trees],
                              dtype=np.int64)
            self.n_iterations = len(model._predictors)
            self.outputs = len(model._predictors[0])
            self.baseline = np.asarray(
                model._baseline_prediction, dtype=np.float64
            ).reshape(-1).copy()
        else:
            trees = [estimator.tree_ for estimator in model.estimators_]
            counts = np.array([tree.node_count for tree in trees],
                              dtype=np.int64)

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
            self.values = np.empty((total, self.n_classes),
                                   dtype=np.float32)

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

            while not np.all(self.leaf[node]):
                feature_value = block[rows, self.feature[node]]
                go_left = feature_value <= self.threshold[node]
                go_left |= (
                    np.isnan(feature_value) & self.missing_left[node]
                )
                node = np.where(
                    go_left, self.left[node], self.right[node]
                )

            if self.histogram:
                scores = self.values[node].reshape(
                    len(block), self.n_iterations, self.outputs
                ).sum(axis=1)
                scores += self.baseline

                if self.outputs == 1:
                    z = np.clip(scores[:, 0], -700.0, 700.0)
                    p = 1.0 / (1.0 + np.exp(-z))
                    probability = np.column_stack((1.0 - p, p))
                else:
                    scores -= scores.max(axis=1, keepdims=True)
                    probability = np.exp(scores)
                    probability /= probability.sum(axis=1, keepdims=True)
            else:
                probability = self.values[node].sum(
                    axis=1, dtype=np.float64
                ) / self.n_trees

            result[start:start + len(block)] = probability

        return result


class _TerrainSVM:
    def __init__(self, C, gamma, soil_weight, seed):
        self.C = C
        self.gamma = gamma
        self.soil_weight = soil_weight
        self.seed = seed

    def _transform(self, X):
        continuous = (
            X[:, self.numeric_columns].astype(np.float64) - self.center
        ) / self.scale
        return np.ascontiguousarray(np.concatenate((
            continuous,
            X[:, 54:56].astype(np.float64) * 0.55,
            X[:, 10:14].astype(np.float64) * 0.7,
            X[:, 14:54].astype(np.float64) * self.soil_weight,
        ), axis=1))

    def fit(self, X, y):
        self.numeric_columns = np.array(
            [0, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64
        )
        numeric = X[:, self.numeric_columns].astype(np.float64)
        self.center = numeric.mean(axis=0)
        self.scale = np.maximum(numeric.std(axis=0), 1.0)
        self.model = SVC(
            C=self.C,
            gamma=self.gamma,
            kernel="rbf",
            probability=True,
            cache_size=384,
            tol=0.001,
            shrinking=True,
            random_state=self.seed,
        )
        self.model.fit(self._transform(X), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._transform(X))


def _quality(y, probability):
    accuracy = np.mean(np.argmax(probability, axis=1) == y)
    loss = -np.log(np.maximum(
        probability[np.arange(len(y)), y], 1e-15
    )).mean()
    return float(accuracy - 0.008 * loss)


def _fit_histogram(X, y, configuration, seed, deadline, Xv=None, yv=None):
    parameters = dict(configuration)
    maximum = parameters.pop("max_iter")
    validating = Xv is not None

    model = HistGradientBoostingClassifier(
        **parameters,
        max_iter=min(160, maximum),
        max_bins=255,
        early_stopping=validating,
        scoring="loss",
        n_iter_no_change=80,
        tol=1e-5,
        warm_start=True,
        random_state=seed,
    )

    best_score = -np.inf
    best_iteration = 0
    best_probability = None
    stale = 0
    previous_duration = 0.0

    while True:
        before = time.monotonic()
        if validating:
            model.fit(X, y, X_val=Xv, y_val=yv)
        else:
            model.fit(X, y)
        previous_duration = time.monotonic() - before

        if validating:
            probability = model.predict_proba(Xv)
            score = _quality(yv, probability)
            if score > best_score:
                best_score = score
                best_iteration = int(model.n_iter_)
                best_probability = probability
                stale = 0
            else:
                stale += 1

        if model.n_iter_ < model.max_iter:
            break
        if model.max_iter >= maximum:
            break
        if validating and stale >= 4:
            break
        if time.monotonic() + max(5.0, previous_duration * 1.4) >= deadline:
            break

        model.max_iter = min(maximum, model.max_iter + 160)

    if validating:
        model._predictors = model._predictors[:best_iteration]

    return model, best_probability


def _ensemble_weights(y, probabilities):
    count = len(probabilities)
    weights = np.zeros(count, dtype=np.float64)
    scores = np.array([_quality(y, p) for p in probabilities])
    best_index = int(np.argmax(scores))
    weights[best_index] = 1.0
    best_score = float(scores[best_index])

    for first in range(count):
        for second in range(first + 1, count):
            for weight in np.arange(0.1, 0.91, 0.05):
                p = (
                    weight * probabilities[first]
                    + (1.0 - weight) * probabilities[second]
                )
                score = _quality(y, p)
                if score > best_score + 1e-8:
                    best_score = score
                    weights[:] = 0.0
                    weights[first] = weight
                    weights[second] = 1.0 - weight

    mixture = sum(
        w * p for w, p in zip(weights, probabilities) if w > 0
    )
    improved = weights.copy()
    for index in range(count):
        if weights[index] > 0:
            continue
        for weight in (0.1, 0.2, 0.3, 0.4):
            p = (1.0 - weight) * mixture + weight * probabilities[index]
            score = _quality(y, p)
            if score > best_score + 0.0005:
                best_score = score
                improved = weights * (1.0 - weight)
                improved[index] += weight

    return improved / improved.sum()


class Classifier:
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            return self._fit(X_train, y_train, seed)

    def _fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4080.0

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

        candidates = []
        probabilities = []
        specifications = []
        durations = []

        configurations = [
            dict(
                learning_rate=0.065,
                max_iter=1600,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=1.0,
            ),
            dict(
                learning_rate=0.055,
                max_iter=1440,
                max_leaf_nodes=63,
                min_samples_leaf=7,
                l2_regularization=2.0,
            ),
            dict(
                learning_rate=0.055,
                max_iter=1760,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=0.5,
            ),
        ]

        for index, parameters in enumerate(configurations):
            if index and time.monotonic() - started > 1250:
                break

            before = time.monotonic()
            local_deadline = min(started + 1650, before + 540)
            model, probability = _fit_histogram(
                Xt, yt, parameters, seed + index,
                local_deadline, Xv, yv,
            )
            iterations = int(model.n_iter_)
            packed = _PackedTrees(model, histogram=True)
            candidates.append(packed)
            probabilities.append(probability)
            specifications.append((
                "histogram", parameters, iterations, seed + index
            ))
            durations.append(time.monotonic() - before)
            del model

        for index, max_features in enumerate((0.95, 0.65)):
            if index and time.monotonic() - started > 1800:
                break

            parameters = dict(
                n_estimators=512,
                criterion="gini",
                max_features=max_features,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 101 + index,
            )
            before = time.monotonic()
            model = ExtraTreesClassifier(**parameters)
            model.fit(Xt, yt)
            probability = model.predict_proba(Xv)
            candidates.append(_PackedTrees(model, histogram=False))
            probabilities.append(probability)
            specifications.append(("forest", parameters, 0, seed + 101 + index))
            durations.append(time.monotonic() - before)
            del model

        svm_configurations = [
            dict(C=32.0, gamma=0.12, soil_weight=0.7),
            dict(C=32.0, gamma=0.30, soil_weight=0.7),
            dict(C=32.0, gamma=0.05, soil_weight=0.7),
            dict(C=96.0, gamma=0.12, soil_weight=0.7),
            dict(C=32.0, gamma=0.12, soil_weight=1.4),
            dict(C=96.0, gamma=0.30, soil_weight=0.35),
        ]

        last_svm_duration = 30.0
        for index, parameters in enumerate(svm_configurations):
            if time.monotonic() + 1.5 * last_svm_duration > started + 2250:
                break

            before = time.monotonic()
            model = _TerrainSVM(**parameters, seed=seed + 201 + index)
            model.fit(Xt, yt)
            probability = model.predict_proba(Xv)
            last_svm_duration = time.monotonic() - before

            candidates.append(model)
            probabilities.append(probability)
            specifications.append(("svm", parameters, 0, seed + 201 + index))
            durations.append(last_svm_duration)

        weights = _ensemble_weights(yv, probabilities)
        selected = sorted(
            np.flatnonzero(weights),
            key=lambda index: -weights[index],
        )

        for position, index in enumerate(selected):
            kind, parameters, iterations, model_seed = specifications[index]
            remaining_models = len(selected) - position
            remaining_time = deadline - time.monotonic()
            estimated_time = max(10.0, durations[index] * 1.8)

            if remaining_time < estimated_time + 15.0:
                fitted = candidates[index]
            elif kind == "histogram":
                final_parameters = dict(parameters)
                final_parameters["max_iter"] = min(
                    parameters["max_iter"],
                    max(160, int(np.ceil(iterations * 1.12))),
                )
                local_deadline = deadline - 20.0 * (remaining_models - 1)
                model, _ = _fit_histogram(
                    X, y, final_parameters, model_seed, local_deadline
                )
                fitted = _PackedTrees(model, histogram=True)
                del model
            elif kind == "forest":
                model = ExtraTreesClassifier(**parameters)
                model.fit(X, y)
                fitted = _PackedTrees(model, histogram=False)
                del model
            else:
                fitted = _TerrainSVM(**parameters, seed=model_seed)
                fitted.fit(X, y)

            self.models_.append(fitted)
            self.weights_.append(float(weights[index]))
            candidates[index] = None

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

        return self.classes_[np.argmax(probability, axis=1)].astype(
            np.int64, copy=False
        )
