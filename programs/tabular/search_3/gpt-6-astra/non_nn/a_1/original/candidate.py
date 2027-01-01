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
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


def _softmax(scores):
    scores = np.asarray(scores, dtype=np.float64)
    scores = scores - np.max(scores, axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


class _PackedHist:
    """Evaluate independent rows while traversing boosting trees together."""

    def __init__(self, model, training_features):
        predictors = [
            predictor
            for iteration in model._predictors
            for predictor in iteration
        ]
        lengths = np.asarray(
            [len(p.nodes) for p in predictors], dtype=np.int64
        )
        offsets = np.zeros(len(predictors), dtype=np.int64)
        offsets[1:] = np.cumsum(lengths[:-1])
        nodes = np.concatenate([p.nodes for p in predictors])
        node_offsets = np.repeat(offsets, lengths)

        self.roots = offsets
        self.feature = nodes["feature_idx"].astype(np.int32)
        self.threshold = nodes["num_threshold"].astype(np.float64)
        self.value = nodes["value"].astype(np.float64)
        self.leaf = nodes["is_leaf"].astype(bool)
        self.categorical = nodes["is_categorical"].astype(bool)
        self.missing_left = nodes["missing_go_to_left"].astype(bool)
        self.left = nodes["left"].astype(np.int64) + node_offsets
        self.right = nodes["right"].astype(np.int64) + node_offsets

        leaf_indices = np.flatnonzero(self.leaf)
        self.left[leaf_indices] = leaf_indices
        self.right[leaf_indices] = leaf_indices
        self.feature[self.leaf] = 0

        self.category_bits = np.zeros(len(nodes), dtype=np.uint64)
        for predictor, offset in zip(predictors, offsets):
            local = np.flatnonzero(predictor.nodes["is_categorical"])
            if len(local):
                bitsets = predictor.raw_left_cat_bitsets[
                    predictor.nodes["bitset_idx"][local]
                ]
                bits = bitsets[:, 0].astype(np.uint64)
                bits |= bitsets[:, 1].astype(np.uint64) << np.uint64(32)
                self.category_bits[offset + local] = bits

        self.known_bits = np.zeros(
            training_features.shape[1], dtype=np.uint64
        )
        for feature in np.unique(self.feature[self.categorical]):
            values = np.unique(training_features[:, feature])
            bits = 0
            for value in values:
                if np.isfinite(value) and 0 <= value < 64:
                    bits |= 1 << int(value)
            self.known_bits[feature] = np.uint64(bits)

        self.baseline = np.asarray(
            model._baseline_prediction, dtype=np.float64
        ).reshape(-1)
        self.outputs = len(self.baseline)
        self.rounds = len(model._predictors)
        self.depth = int(nodes["depth"].max())

    def predict_proba(self, X):
        n = len(X)
        columns = 2 if self.outputs == 1 else self.outputs
        result = np.empty((n, columns), dtype=np.float64)

        for start in range(0, n, 24):
            stop = min(start + 24, n)
            data = X[start:stop]
            rows = np.arange(len(data))[:, None]
            current = np.broadcast_to(
                self.roots, (len(data), len(self.roots))
            ).copy()

            for _ in range(self.depth):
                features = self.feature[current]
                values = data[rows, features]
                go_left = values <= self.threshold[current]
                missing = np.isnan(values)
                categorical = self.categorical[current]

                if np.any(categorical):
                    cat_values = values[categorical]
                    valid = (
                        np.isfinite(cat_values)
                        & (cat_values >= 0)
                        & (cat_values < 64)
                    )
                    integers = np.zeros(len(cat_values), dtype=np.uint64)
                    integers[valid] = cat_values[valid].astype(np.uint64)
                    bits = np.left_shift(np.uint64(1), integers)
                    cat_features = features[categorical]
                    known = valid & (
                        (self.known_bits[cat_features] & bits) != 0
                    )
                    cat_nodes = current[categorical]
                    cat_left = (
                        self.category_bits[cat_nodes] & bits
                    ) != 0
                    go_left[categorical] = np.where(
                        known, cat_left, self.missing_left[cat_nodes]
                    )

                if np.any(missing):
                    go_left[missing] = self.missing_left[current[missing]]

                current = np.where(
                    go_left, self.left[current], self.right[current]
                )

            leaves = self.value[current].reshape(
                len(data), self.rounds, self.outputs
            )
            terms = np.empty(
                (len(data), self.rounds + 1, self.outputs),
                dtype=np.float64,
            )
            terms[:, 0, :] = self.baseline
            terms[:, 1:, :] = leaves
            np.cumsum(terms, axis=1, out=terms)
            scores = terms[:, -1, :]

            if self.outputs == 1:
                positive = 1.0 / (
                    1.0 + np.exp(-np.clip(scores[:, 0], -700, 700))
                )
                result[start:stop, 0] = 1.0 - positive
                result[start:stop, 1] = positive
            else:
                result[start:stop] = _softmax(scores)

        return result


class _KernelModel:
    def __init__(self, C, gamma, seed):
        self.C = C
        self.gamma = gamma
        self.seed = seed
        self.temperature = 0.65

    @staticmethod
    def _numeric(X):
        aspect = X[:, 1] * np.float32(math.pi / 180.0)
        numeric = np.column_stack(
            (
                X[:, 0],
                X[:, 2:10],
                np.sin(aspect),
                np.cos(aspect),
                np.hypot(X[:, 3], X[:, 4]),
                X[:, 0] - X[:, 4],
                np.log1p(np.maximum(X[:, 3], 0)),
                np.log1p(np.maximum(X[:, 5], 0)),
                np.log1p(np.maximum(X[:, 9], 0)),
            )
        )
        return numeric.astype(np.float64, copy=False)

    def _transform(self, X):
        numeric = (self._numeric(X) - self.center) / self.scale
        return np.ascontiguousarray(
            np.column_stack(
                (numeric, X[:, 10:14] * 0.85, X[:, 14:54] * 0.55)
            ),
            dtype=np.float64,
        )

    def fit(self, X, y):
        numeric = self._numeric(X)
        self.center = np.mean(numeric, axis=0)
        self.scale = np.maximum(np.std(numeric, axis=0), 1e-5)
        self.model = SVC(
            C=self.C,
            gamma=self.gamma,
            kernel="rbf",
            cache_size=768,
            tol=0.001,
            shrinking=True,
            probability=False,
            decision_function_shape="ovr",
            break_ties=True,
            random_state=self.seed,
        )
        self.model.fit(self._transform(X), y)
        return self

    def decision_function(self, X):
        return self.model.decision_function(self._transform(X))

    def predict_proba(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        return _softmax(scores / self.temperature)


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
                np.minimum(X[:, 5], X[:, 9]),
                np.maximum(X[:, 5], X[:, 9]),
                X[:, 5] - X[:, 9],
                X[:, 6] - X[:, 8],
                X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
                (X[:, 5] + X[:, 9]) * np.float32(0.5),
                horizontal - np.abs(vertical),
                soil,
                wilderness,
            )
        ).astype(np.float32)
        return np.ascontiguousarray(np.column_stack((X, extra)))

    @staticmethod
    def _make_tree(index, seed, categorical, iterations=None):
        if index < 2:
            settings = (
                dict(
                    learning_rate=0.065,
                    max_leaf_nodes=31,
                    min_samples_leaf=10,
                    l2_regularization=1.5,
                    max_features=1.0,
                ),
                dict(
                    learning_rate=0.045,
                    max_leaf_nodes=63,
                    min_samples_leaf=7,
                    l2_regularization=3.0,
                    max_features=0.85,
                ),
            )
            return HistGradientBoostingClassifier(
                max_iter=1500 if iterations is None else iterations,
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
                n_estimators=650,
                criterion="entropy",
                max_features=0.95,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 206,
            )
        return RandomForestClassifier(
            n_estimators=450,
            criterion="gini",
            max_features=0.8,
            min_samples_leaf=1,
            bootstrap=True,
            max_samples=0.95,
            n_jobs=1,
            random_state=seed + 309,
        )

    @staticmethod
    def _choose_weights(probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = len(probabilities)
        if count == 1:
            return np.ones(1, dtype=np.float64)

        rows = np.arange(len(y))
        candidates = []

        def compositions(remaining, slots, prefix):
            if slots == 1:
                yield prefix + [remaining]
            else:
                for value in range(remaining + 1):
                    yield from compositions(
                        remaining - value, slots - 1, prefix + [value]
                    )

        for values in compositions(12, count, []):
            weights = np.asarray(values, dtype=np.float64) / 12.0
            blended = np.zeros_like(probabilities[0])
            for weight, probability in zip(weights, probabilities):
                if weight:
                    blended += weight * probability
            accuracy = np.mean(blended.argmax(axis=1) == y)
            loss = -np.log(
                np.maximum(blended[rows, y], 1e-12)
            ).mean()
            candidates.append((accuracy - 0.012 * loss, weights))

        candidates.sort(key=lambda item: item[0], reverse=True)
        best = candidates[0][0]
        selected = [
            weights
            for score, weights in candidates[:10]
            if score >= best - 0.0008
        ]
        weights = np.mean(selected, axis=0)
        weights[weights < 0.025] = 0
        return weights / weights.sum()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        raw = np.ascontiguousarray(X_train, dtype=np.float32)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        y = y.astype(np.int64)
        self.models = []

        if len(self.classes_) == 1:
            self.weights = np.empty(0, dtype=np.float64)
            return self

        X = self._features(raw)
        categorical = np.zeros(X.shape[1], dtype=bool)
        categorical[-2:] = True
        training, validation = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            random_state=seed,
            stratify=y,
        )
        X_fit, X_valid = X[training], X[validation]
        y_fit, y_valid = y[training], y[validation]
        probabilities = []
        specifications = []
        provisional = []

        for index in range(4):
            model_started = time.monotonic()
            model = self._make_tree(index, seed, categorical)
            if index < 2:
                model.fit(
                    X_fit, y_fit, X_val=X_valid, y_val=y_valid
                )
                scores = np.asarray(model.validation_score_)
                best_iteration = (
                    int(np.argmax(scores[1:])) + 1
                    if len(scores) > 1
                    else model.n_iter_
                )
                iterations = min(
                    1700, max(100, int(best_iteration * 1.12))
                )
                packed = _PackedHist(model, X_fit)
                probability = packed.predict_proba(X_valid)
                provisional.append(packed)
                del model
            else:
                model.fit(X_fit, y_fit)
                iterations = None
                probability = model.predict_proba(X_valid)
                provisional.append(model)

            duration = time.monotonic() - model_started
            probabilities.append(probability)
            specifications.append(("tree", index, iterations, duration))
            projected = sum(item[3] * 1.65 for item in specifications)
            if (
                len(specifications) >= 2
                and time.monotonic() - started + projected > 3150
            ):
                break

        estimated_refit = sum(item[3] * 1.65 for item in specifications)
        if time.monotonic() - started + estimated_refit < 2900:
            raw_fit, raw_valid = raw[training], raw[validation]
            kernel_best = None
            kernel_score = -np.inf
            for C, gamma in ((32.0, 0.12), (96.0, 0.08), (32.0, 0.28)):
                kernel_started = time.monotonic()
                kernel = _KernelModel(C, gamma, seed).fit(raw_fit, y_fit)
                scores = kernel.decision_function(raw_valid)
                if scores.ndim == 1:
                    scores = np.column_stack((-scores, scores))
                local_best = None
                local_loss = np.inf
                for temperature in (0.4, 0.65, 1.0):
                    probability = _softmax(scores / temperature)
                    loss = -np.log(
                        np.maximum(
                            probability[np.arange(len(y_valid)), y_valid],
                            1e-12,
                        )
                    ).mean()
                    if loss < local_loss:
                        local_loss = loss
                        local_best = (temperature, probability)

                temperature, probability = local_best
                score = (
                    np.mean(probability.argmax(axis=1) == y_valid)
                    - 0.012 * local_loss
                )
                duration = time.monotonic() - kernel_started
                if score > kernel_score:
                    kernel_score = score
                    kernel.temperature = temperature
                    kernel_best = (
                        kernel, probability, C, gamma, temperature, duration
                    )
                if (
                    time.monotonic() - started
                    + estimated_refit
                    + duration * 3.0
                    > 3350
                ):
                    break

            if kernel_best is not None:
                kernel, probability, C, gamma, temperature, duration = (
                    kernel_best
                )
                probabilities.append(probability)
                specifications.append(
                    ("kernel", (C, gamma, temperature), None, duration)
                )
                provisional.append(kernel)

        weights = self._choose_weights(probabilities, y_valid)
        del probabilities, X_fit, X_valid

        retained_weights = []
        for weight, specification, fallback in zip(
            weights, specifications, provisional
        ):
            if weight == 0:
                continue
            kind, parameters, iterations, duration = specification

            if time.monotonic() - started + duration * 1.65 > 4050:
                model = fallback
            elif kind == "tree":
                model = self._make_tree(
                    parameters, seed, categorical, iterations
                )
                model.fit(X, y)
                if parameters < 2:
                    model = _PackedHist(model, X)
            else:
                C, gamma, temperature = parameters
                model = _KernelModel(C, gamma, seed).fit(raw, y)
                model.temperature = temperature

            self.models.append((kind, model))
            retained_weights.append(weight)

        self.weights = np.asarray(retained_weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        return self

    def predict(self, X):
        raw = np.asarray(X, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if not len(raw):
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(len(raw), self.classes_[0], dtype=np.int64)

        result = np.empty(len(raw), dtype=np.int64)
        for start in range(0, len(raw), 384):
            stop = min(start + 384, len(raw))
            batch = raw[start:stop]
            features = self._features(batch)
            probability = np.zeros(
                (len(batch), len(self.classes_)), dtype=np.float64
            )
            for weight, (kind, model) in zip(self.weights, self.models):
                inputs = batch if kind == "kernel" else features
                probability += weight * model.predict_proba(inputs)
            result[start:stop] = self.classes_[probability.argmax(axis=1)]
        return result
