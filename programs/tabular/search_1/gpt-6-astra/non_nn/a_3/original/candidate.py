import numpy as np
import torch

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class _PackedBoosting:
    def __init__(self, model):
        trees = [tree for stage in model._predictors for tree in stage]
        sizes = np.asarray([len(tree.nodes) for tree in trees], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(sizes[:-1])))
        nodes = np.concatenate([tree.nodes for tree in trees])
        repeated_offsets = np.repeat(offsets, sizes)

        self.roots = offsets
        self.feature = nodes["feature_idx"].astype(np.int32)
        self.threshold = nodes["num_threshold"].astype(np.float64)
        self.value = nodes["value"].astype(np.float64)
        self.leaf = nodes["is_leaf"].astype(bool)
        self.missing_left = nodes["missing_go_to_left"].astype(bool)
        self.categorical = nodes["is_categorical"].astype(bool)

        indices = np.arange(len(nodes), dtype=np.int64)
        self.left = np.where(
            self.leaf, indices, nodes["left"].astype(np.int64) + repeated_offsets
        )
        self.right = np.where(
            self.leaf, indices, nodes["right"].astype(np.int64) + repeated_offsets
        )

        self.category_ref = np.zeros(len(nodes), dtype=np.int32)
        bitsets = [np.zeros((1, 8), dtype=np.uint32)]
        bitset_offset = 1
        for tree, offset in zip(trees, offsets):
            local = np.flatnonzero(tree.nodes["is_categorical"])
            raw = tree.raw_left_cat_bitsets
            if len(raw):
                bitsets.append(np.asarray(raw, dtype=np.uint32))
                self.category_ref[offset + local] = (
                    tree.nodes["bitset_idx"][local].astype(np.int32)
                    + bitset_offset
                )
                bitset_offset += len(raw)

        self.bitsets = np.concatenate(bitsets, axis=0)
        self.has_categories = bool(np.any(self.categorical))
        self.depth = int(np.max(nodes["depth"]))
        self.baseline = np.asarray(
            model._baseline_prediction, dtype=np.float64
        ).reshape(-1)
        self.outputs = model.n_trees_per_iteration_
        self.iterations = len(model._predictors)

    def predict_proba(self, X):
        n = len(X)
        result = np.empty(
            (n, 2 if self.outputs == 1 else self.outputs), dtype=np.float64
        )
        for start in range(0, n, 16):
            block = X[start:start + 16]
            rows = np.arange(len(block))[:, None]
            position = np.broadcast_to(
                self.roots, (len(block), len(self.roots))
            ).copy()

            for _ in range(self.depth):
                values = block[rows, self.feature[position]]
                go_left = values <= self.threshold[position]

                if self.has_categories:
                    mask = self.categorical[position]
                    if np.any(mask):
                        selected = values[mask]
                        finite = np.isfinite(selected)
                        categories = np.where(finite, selected, 0).astype(np.int64)
                        valid = finite & (categories >= 0) & (categories < 256)
                        categories = np.clip(categories, 0, 255)
                        refs = self.category_ref[position[mask]]
                        words = self.bitsets[refs, categories >> 5]
                        membership = (
                            (words >> (categories & 31).astype(np.uint32)) & 1
                        ).astype(bool)
                        go_left[mask] = valid & membership

                missing = np.isnan(values)
                if np.any(missing):
                    go_left[missing] = self.missing_left[position[missing]]

                position = np.where(
                    go_left, self.left[position], self.right[position]
                )

            contributions = self.value[position].reshape(
                len(block), self.iterations, self.outputs
            )
            raw = contributions.sum(axis=1) + self.baseline
            if self.outputs == 1:
                positive = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 0], -700, 700)))
                result[start:start + len(block), 0] = 1.0 - positive
                result[start:start + len(block), 1] = positive
            else:
                raw -= raw.max(axis=1, keepdims=True)
                np.exp(raw, out=raw)
                raw /= raw.sum(axis=1, keepdims=True)
                result[start:start + len(block)] = raw
        return result


class Classifier:
    def __init__(self):
        self.models_ = []
        self.weights_ = None

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        elevation = X[:, 0]
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        horizontal = X[:, 3]
        vertical = X[:, 4]
        road = X[:, 5]
        fire = X[:, 9]
        sin_aspect = np.sin(aspect)
        cos_aspect = np.cos(aspect)
        sin_slope = np.sin(slope)

        extra = np.column_stack((
            sin_aspect,
            cos_aspect,
            sin_slope * sin_aspect,
            sin_slope * cos_aspect,
            np.cos(slope),
            np.hypot(horizontal, vertical),
            elevation - vertical,
            elevation + vertical,
            np.abs(vertical),
            vertical / (horizontal + np.float32(1.0)),
            road - fire,
            road + fire,
            np.minimum(road, fire),
            np.maximum(road, fire),
            horizontal - road,
            horizontal - fire,
            X[:, 6] - X[:, 8],
            X[:, 6] + X[:, 8] - np.float32(2.0) * X[:, 7],
            np.argmax(X[:, 10:14], axis=1),
            np.argmax(X[:, 14:54], axis=1),
        )).astype(np.float32)
        return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

    @staticmethod
    def _kernel_features(X):
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        continuous = np.column_stack((
            X[:, 0] / 180.0,
            np.sin(aspect) * 0.45,
            np.cos(aspect) * 0.45,
            X[:, 2] / 25.0,
            X[:, 3] / 350.0,
            X[:, 4] / 130.0,
            X[:, 5] / 1400.0,
            X[:, 6] / 100.0,
            X[:, 7] / 100.0,
            X[:, 8] / 100.0,
            X[:, 9] / 1400.0,
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
        ))
        return np.ascontiguousarray(
            np.concatenate(
                (continuous, X[:, 10:14] * 1.2, X[:, 14:54] * 0.8),
                axis=1,
            ),
            dtype=np.float64,
        )

    @staticmethod
    def _make_model(index, seed, iterations=None):
        if index < 3:
            leaves, rate, minimum, regularization = (
                (31, 0.060, 15, 1.5),
                (63, 0.045, 12, 3.0),
                (23, 0.075, 20, 0.5),
            )[index]
            return HistGradientBoostingClassifier(
                learning_rate=rate,
                max_iter=1600 if iterations is None else iterations,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                l2_regularization=regularization,
                max_bins=255,
                categorical_features=[72, 73] if index != 2 else None,
                early_stopping=iterations is None,
                scoring="loss",
                n_iter_no_change=90,
                tol=0.00002,
                random_state=seed + 101 * index,
            )
        if index == 3:
            return ExtraTreesClassifier(
                n_estimators=800,
                max_features=0.85,
                min_samples_leaf=1,
                n_jobs=1,
                random_state=seed + 303,
            )
        if index == 4:
            return RandomForestClassifier(
                n_estimators=600,
                max_features=0.65,
                min_samples_leaf=1,
                n_jobs=1,
                random_state=seed + 404,
            )
        return SVC(
            C=32.0,
            gamma=(0.35, 0.85)[index - 5],
            kernel="rbf",
            probability=True,
            cache_size=768,
            tol=0.001,
            random_state=seed + 101 * index,
        )

    @staticmethod
    def _choose_weights(probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = len(probabilities)
        rows = np.arange(len(y))

        def score(p):
            return float(
                np.mean(p.argmax(axis=1) == y)
                + 0.035 * np.mean(np.log(np.maximum(p[rows, y], 1e-15)))
            )

        starts = [np.full(count, 1.0 / count)]
        starts.extend(np.eye(count))
        best_score = -np.inf
        best_weights = None

        for initial in starts:
            weights = initial.copy()
            prediction = np.einsum("m,mnc->nc", weights, probabilities)
            current_score = score(prediction)

            for step in (0.20, 0.10, 0.05):
                for _ in range(10):
                    candidate_score = current_score
                    move = None
                    for source in range(count):
                        if weights[source] + 1e-10 < step:
                            continue
                        for destination in range(count):
                            if source == destination:
                                continue
                            proposal = prediction + step * (
                                probabilities[destination] - probabilities[source]
                            )
                            value = score(proposal)
                            if value > candidate_score + 1e-12:
                                candidate_score = value
                                move = (source, destination)
                    if move is None:
                        break
                    source, destination = move
                    weights[source] -= step
                    weights[destination] += step
                    prediction += step * (
                        probabilities[destination] - probabilities[source]
                    )
                    current_score = candidate_score

            if current_score > best_score:
                best_score = current_score
                best_weights = weights.copy()

        best_weights[best_weights < 1e-8] = 0
        return best_weights / best_weights.sum()

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            return self._fit(X_train, y_train, seed)

    def _fit(self, X_train, y_train, seed):
        self.models_ = []
        raw = np.asarray(X_train, dtype=np.float32)
        X = self._features(raw)
        kernel = self._kernel_features(raw)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )

        if len(self.classes_) == 1:
            self.weights_ = np.empty(0, dtype=np.float64)
            return self

        training, validation = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=y,
            random_state=seed,
        )

        predictions = []
        iterations = []
        for index in range(7):
            data = kernel if index >= 5 else X
            model = self._make_model(index, seed)
            if index < 3:
                model.fit(
                    data[training],
                    y[training],
                    X_val=data[validation],
                    y_val=y[validation],
                )
                scores = np.asarray(model.validation_score_)
                best_iteration = max(1, int(np.argmax(scores)))
                iterations.append(
                    min(1800, max(100, int(round(best_iteration * 1.12))))
                )
            else:
                model.fit(data[training], y[training])
                iterations.append(None)
            predictions.append(model.predict_proba(data[validation]))
            del model

        weights = self._choose_weights(predictions, y[validation])
        del predictions

        retained = []
        for index, weight in enumerate(weights):
            if weight <= 0:
                continue
            model = self._make_model(index, seed, iterations[index])
            model.fit(kernel if index >= 5 else X, y)
            if index < 3:
                packed = _PackedBoosting(model)
                del model
                model = packed
            self.models_.append((index >= 5, model))
            retained.append(weight)

        self.weights_ = np.asarray(retained, dtype=np.float64)
        self.weights_ /= self.weights_.sum()
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(len(X), self.classes_[0], dtype=np.int64)

        with _get_threadpool_controller().limit(limits=1):
            result = np.empty(len(X), dtype=np.int64)
            need_kernel = any(kind for kind, _ in self.models_)
            need_tree = any(not kind for kind, _ in self.models_)
            for start in range(0, len(X), 512):
                block = X[start:start + 512]
                features = self._features(block) if need_tree else None
                kernel = self._kernel_features(block) if need_kernel else None
                probabilities = np.zeros(
                    (len(block), len(self.classes_)), dtype=np.float64
                )
                for weight, (kind, model) in zip(self.weights_, self.models_):
                    probabilities += weight * model.predict_proba(
                        kernel if kind else features
                    )
                result[start:start + len(block)] = self.classes_[
                    probabilities.argmax(axis=1)
                ]
            return result
