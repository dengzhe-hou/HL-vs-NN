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
from sklearn.utils.parallel import _get_threadpool_controller


class _PackedForest:
    def __init__(self, model):
        sizes = [est.tree_.node_count for est in model.estimators_]
        offsets = np.cumsum([0] + sizes[:-1], dtype=np.int64)
        total = sum(sizes)
        classes = len(model.classes_)

        self.roots = offsets
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.value = np.zeros((total, classes), dtype=np.float64)

        for estimator, offset, size in zip(model.estimators_, offsets, sizes):
            tree = estimator.tree_
            section = slice(offset, offset + size)
            leaf = tree.children_left < 0
            local = np.arange(size, dtype=np.int64)
            self.left[section] = np.where(
                leaf, local + offset, tree.children_left + offset
            )
            self.right[section] = np.where(
                leaf, local + offset, tree.children_right + offset
            )
            self.feature[section] = np.maximum(tree.feature, 0)
            self.threshold[section] = tree.threshold

            values = tree.value[:, 0, :]
            self.value[section] = values / np.maximum(
                values.sum(axis=1, keepdims=True), 1e-300
            )

    def predict_proba(self, X):
        result = np.empty((len(X), self.value.shape[1]), dtype=np.float64)
        for start in range(0, len(X), 128):
            block = X[start:start + 128]
            nodes = np.broadcast_to(
                self.roots, (len(block), len(self.roots))
            ).copy()
            rows = np.arange(len(block))[:, None]

            while True:
                next_nodes = np.where(
                    block[rows, self.feature[nodes]] <= self.threshold[nodes],
                    self.left[nodes],
                    self.right[nodes],
                )
                if np.array_equal(nodes, next_nodes):
                    break
                nodes = next_nodes

            result[start:start + len(block)] = self.value[nodes].mean(axis=1)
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
            np.arctan2(vertical, horizontal + np.float32(1.0)),
            np.log1p(np.maximum(horizontal, 0)),
            np.log1p(np.maximum(road, 0)),
            np.log1p(np.maximum(fire, 0)),
        )).astype(np.float32)
        return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

    @staticmethod
    def _kernel_features(X):
        X = np.asarray(X, dtype=np.float64)
        aspect = X[:, 1] * (np.pi / 180.0)
        slope = X[:, 2] * (np.pi / 180.0)

        continuous = np.column_stack((
            (X[:, 0] - 2700.0) / 180.0,
            np.sin(aspect) * 0.45,
            np.cos(aspect) * 0.45,
            X[:, 2] / 25.0,
            X[:, 3] / 240.0,
            X[:, 4] / 100.0,
            X[:, 5] / 1100.0,
            (X[:, 6] - 200.0) / 65.0,
            (X[:, 7] - 200.0) / 65.0,
            (X[:, 8] - 140.0) / 65.0,
            X[:, 9] / 1100.0,
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
            (X[:, 0] - X[:, 4] - 2700.0) / 240.0,
        ))
        return np.ascontiguousarray(np.column_stack((
            continuous,
            X[:, 10:14] * 1.2,
            X[:, 14:54] * 0.8,
        )))

    @staticmethod
    def _make_model(index, seed, iterations=None):
        if index < 3:
            leaves, rate, minimum, regularization = (
                (31, 0.065, 12, 1.5),
                (63, 0.050, 9, 3.0),
                (23, 0.080, 18, 0.6),
            )[index]
            return HistGradientBoostingClassifier(
                learning_rate=rate,
                max_iter=1400 if iterations is None else iterations,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                l2_regularization=regularization,
                max_bins=255,
                categorical_features=[72, 73] if index != 2 else None,
                early_stopping=iterations is None,
                scoring="loss",
                n_iter_no_change=75,
                tol=0.00002,
                random_state=seed + 101 * index,
            )
        if index == 3:
            return ExtraTreesClassifier(
                n_estimators=500,
                max_features=0.9,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 303,
            )
        if index == 4:
            return RandomForestClassifier(
                n_estimators=400,
                max_features=0.7,
                min_samples_leaf=1,
                n_jobs=1,
                random_state=seed + 404,
            )

        C, gamma = ((20.0, 0.15), (70.0, 0.15), (35.0, 0.40))[index - 5]
        return SVC(
            C=C,
            gamma=gamma,
            kernel="rbf",
            probability=True,
            cache_size=768,
            tol=0.001,
            random_state=seed + 505,
        )

    @staticmethod
    def _choose_weights(probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = len(probabilities)
        rows = np.arange(len(y))

        def score(p):
            accuracy = np.mean(p.argmax(axis=1) == y)
            log_likelihood = np.mean(np.log(np.maximum(p[rows, y], 1e-15)))
            return float(accuracy + 0.035 * log_likelihood)

        best_score = -np.inf
        best_weights = None
        starts = [np.full(count, 1.0 / count)]
        starts.extend(np.eye(count))

        for start in starts:
            weights = start.copy()
            prediction = np.einsum("m,mnk->nk", weights, probabilities)
            current_score = score(prediction)

            for step in (0.20, 0.10, 0.05):
                for _ in range(15):
                    best_move = None
                    candidate_score = current_score
                    for source in range(count):
                        if weights[source] + 1e-12 < step:
                            continue
                        for destination in range(count):
                            if source == destination:
                                continue
                            proposed = prediction + step * (
                                probabilities[destination] - probabilities[source]
                            )
                            value = score(proposed)
                            if value > candidate_score + 1e-12:
                                candidate_score = value
                                best_move = (source, destination)
                    if best_move is None:
                        break

                    source, destination = best_move
                    weights[source] -= step
                    weights[destination] += step
                    prediction += step * (
                        probabilities[destination] - probabilities[source]
                    )
                    current_score = candidate_score

            if current_score > best_score:
                best_score = current_score
                best_weights = weights.copy()

        best_weights[best_weights < 1e-8] = 0.0
        return best_weights / best_weights.sum()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        self.models_ = []

        raw = np.asarray(X_train, dtype=np.float32)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        if len(self.classes_) == 1:
            self.weights_ = np.empty(0, dtype=np.float64)
            return self

        X = self._features(raw)
        K = self._kernel_features(raw)
        training, validation = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=y,
            random_state=seed,
        )

        predictions = []
        specifications = []
        fitted_models = []
        durations = []

        for index in range(8):
            elapsed = time.monotonic() - started
            estimated_refits = 1.65 * sum(durations)
            if index >= 3 and elapsed + estimated_refits > 3050.0:
                break

            model = self._make_model(index, seed)
            features = K if index >= 5 else X
            before = time.monotonic()

            if index < 3:
                model.fit(
                    features[training],
                    y[training],
                    X_val=features[validation],
                    y_val=y[validation],
                )
                scores = np.asarray(model.validation_score_)
                best_iteration = max(1, int(np.argmax(scores)))
                iterations = min(
                    1600, max(100, int(round(best_iteration * 1.10)))
                )

                if best_iteration < model.n_iter_:
                    model._predictors = model._predictors[:best_iteration]
            else:
                model.fit(features[training], y[training])
                iterations = None

            predictions.append(model.predict_proba(features[validation]))
            specifications.append((index, iterations))
            fitted_models.append(model)
            durations.append(time.monotonic() - before)

        weights = self._choose_weights(predictions, y[validation])
        retained = np.flatnonzero(weights > 0)
        retained = sorted(retained, key=lambda i: -weights[i])
        retained_weights = []

        for position in retained:
            index, iterations = specifications[position]
            elapsed = time.monotonic() - started
            estimated = durations[position] * 1.65

            if elapsed + estimated < 4050.0:
                model = self._make_model(index, seed, iterations)
                features = K if index >= 5 else X
                model.fit(features, y)
            else:
                model = fitted_models[position]

            if index in (3, 4):
                model = _PackedForest(model)

            self.models_.append((index >= 5, model))
            retained_weights.append(weights[position])

        self.weights_ = np.asarray(retained_weights, dtype=np.float64)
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

        result = np.empty(len(X), dtype=np.int64)
        need_tree = any(not kernel for kernel, _ in self.models_)
        need_kernel = any(kernel for kernel, _ in self.models_)

        for start in range(0, len(X), 2048):
            block = X[start:start + 2048]
            tree_features = self._features(block) if need_tree else None
            kernel_features = self._kernel_features(block) if need_kernel else None
            probabilities = np.zeros(
                (len(block), len(self.classes_)), dtype=np.float64
            )

            for weight, (kernel, model) in zip(self.weights_, self.models_):
                features = kernel_features if kernel else tree_features
                probabilities += weight * model.predict_proba(features)

            result[start:start + len(block)] = self.classes_[
                probabilities.argmax(axis=1)
            ]

        return result
