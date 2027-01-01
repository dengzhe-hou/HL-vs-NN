import time
import numpy as np
import torch

from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split


def _features(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    elevation = X[:, 0]
    aspect = X[:, 1] * np.float32(np.pi / 180.0)
    slope = X[:, 2] * np.float32(np.pi / 180.0)
    horizontal_water = X[:, 3]
    vertical_water = X[:, 4]
    road = X[:, 5]
    fire = X[:, 9]

    extra = np.column_stack((
        np.sin(aspect),
        np.cos(aspect),
        np.sin(slope) * np.sin(aspect),
        np.sin(slope) * np.cos(aspect),
        np.hypot(horizontal_water, vertical_water),
        elevation - vertical_water,
        np.abs(vertical_water),
        road + fire,
        np.abs(road - fire),
        np.minimum(road, fire),
        X[:, 6] - X[:, 8],
        X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
    )).astype(np.float32)

    return np.ascontiguousarray(np.concatenate((X, extra), axis=1))


class _PackedTrees:
    def __init__(self, model, histogram):
        self.histogram = histogram

        if histogram:
            trees = [tree for iteration in model._predictors
                     for tree in iteration]
            counts = np.array([len(tree.nodes) for tree in trees],
                              dtype=np.int64)
            self.n_classes = len(model.classes_)
            self.n_iterations = len(model._predictors)
            self.baseline = np.asarray(
                model._baseline_prediction, dtype=np.float64
            ).reshape(-1).copy()
        else:
            trees = [estimator.tree_ for estimator in model.estimators_]
            counts = np.array([tree.node_count for tree in trees],
                              dtype=np.int64)
            self.n_classes = len(model.classes_)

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
        chunk_size = max(8, min(128, 300000 // self.n_trees))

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
                    len(block), self.n_iterations, self.n_classes
                ).sum(axis=1)
                scores += self.baseline
                scores -= scores.max(axis=1, keepdims=True)
                probability = np.exp(scores)
                probability /= probability.sum(axis=1, keepdims=True)
            else:
                probability = self.values[node].sum(
                    axis=1, dtype=np.float64
                ) / self.n_trees

            result[start:start + len(block)] = probability

        return result


def _quality(y, probability):
    accuracy = np.mean(np.argmax(probability, axis=1) == y)
    loss = -np.log(np.maximum(
        probability[np.arange(len(y)), y], 1e-15
    )).mean()
    return accuracy - 0.008 * loss


class Classifier:
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        started = time.monotonic()

        X = _features(X_train)
        y_original = np.asarray(y_train, dtype=np.int64)
        self.classes_, y = np.unique(y_original, return_inverse=True)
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
                max_iter=1700,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=0.5,
            ),
            dict(
                learning_rate=0.055,
                max_iter=1300,
                max_leaf_nodes=63,
                min_samples_leaf=8,
                l2_regularization=2.0,
            ),
        ]

        probabilities = []
        specifications = []

        for index, configuration in enumerate(configurations):
            if index > 0 and time.monotonic() - started > 1500:
                break

            model = HistGradientBoostingClassifier(
                **configuration,
                max_bins=255,
                early_stopping=True,
                scoring="loss",
                n_iter_no_change=90,
                tol=1e-5,
                random_state=seed + index,
            )
            before = time.monotonic()
            model.fit(Xt, yt, X_val=Xv, y_val=yv)
            duration = time.monotonic() - before

            if len(self.classes_) == 2:
                probability = model.predict_proba(Xv)
            else:
                probability = _PackedTrees(
                    model, histogram=True
                ).predict_proba(Xv)

            probabilities.append(probability)
            specifications.append((
                "histogram",
                configuration,
                int(model.n_iter_),
                duration,
                seed + index,
            ))
            del model

        forest_parameters = dict(
            n_estimators=600,
            criterion="gini",
            max_features=0.9,
            min_samples_leaf=1,
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 101,
        )
        before = time.monotonic()
        forest = ExtraTreesClassifier(**forest_parameters)
        forest.fit(Xt, yt)
        probabilities.append(
            _PackedTrees(forest, histogram=False).predict_proba(Xv)
        )
        specifications.append((
            "forest", forest_parameters, 0,
            time.monotonic() - before, seed + 101,
        ))
        del forest

        count = len(probabilities)
        best_score = -np.inf
        best_weights = np.zeros(count, dtype=np.float64)

        for first in range(count):
            score = _quality(yv, probabilities[first])
            if score > best_score:
                best_score = score
                best_weights[:] = 0
                best_weights[first] = 1

            for second in range(first + 1, count):
                for weight in np.arange(0.1, 1.0, 0.05):
                    combined = (
                        weight * probabilities[first]
                        + (1.0 - weight) * probabilities[second]
                    )
                    score = _quality(yv, combined)
                    if score > best_score:
                        best_score = score
                        best_weights[:] = 0
                        best_weights[first] = weight
                        best_weights[second] = 1.0 - weight

        selected = np.flatnonzero(best_weights)
        for index in selected:
            kind, parameters, iterations, duration, model_seed = (
                specifications[index]
            )

            if kind == "histogram":
                final_parameters = dict(parameters)
                final_parameters["max_iter"] = min(
                    parameters["max_iter"],
                    max(250, int(np.ceil(iterations * 1.15))),
                )
                model = HistGradientBoostingClassifier(
                    **final_parameters,
                    max_bins=255,
                    early_stopping=False,
                    random_state=model_seed,
                )
                model.fit(X, y)
                if len(self.classes_) == 2:
                    self.models_.append(model)
                else:
                    self.models_.append(
                        _PackedTrees(model, histogram=True)
                    )
            else:
                model = ExtraTreesClassifier(**parameters)
                model.fit(X, y)
                self.models_.append(
                    _PackedTrees(model, histogram=False)
                )

            self.weights_.append(float(best_weights[index]))
            del model

        return self

    def predict(self, X):
        X = _features(X)
        if len(self.classes_) == 1:
            return np.full(len(X), self.classes_[0], dtype=np.int64)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        probability = np.zeros(
            (len(X), len(self.classes_)), dtype=np.float64
        )
        for weight, model in zip(self.weights_, self.models_):
            probability += weight * model.predict_proba(X)

        return self.classes_[np.argmax(probability, axis=1)].astype(
            np.int64, copy=False
        )
