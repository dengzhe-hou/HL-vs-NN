import time
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.parallel import _get_threadpool_controller


class _PackedTrees:
    def __init__(self, trees, kind, n_classes=7):
        self.kind = kind
        self.n_classes = n_classes

        sizes = [
            len(tree.nodes) if kind == "hist" else tree.tree_.node_count
            for tree in trees
        ]
        offsets = np.cumsum([0] + sizes[:-1], dtype=np.int64)
        self.roots = offsets.astype(np.int32)
        total = int(sum(sizes))

        self.feature = np.zeros(total, dtype=np.int16)
        self.threshold = np.zeros(total, dtype=np.float64)
        self.left = np.arange(total, dtype=np.int32)
        self.right = self.left.copy()
        self.leaf = np.zeros(total, dtype=bool)
        self.missing_left = np.zeros(total, dtype=bool)

        if kind == "hist":
            self.value = np.zeros(total, dtype=np.float64)
        else:
            self.value = np.zeros((total, n_classes), dtype=np.float32)

        for tree, offset, size in zip(trees, offsets, sizes):
            offset = int(offset)
            sl = slice(offset, offset + size)

            if kind == "hist":
                nodes = tree.nodes
                leaf = nodes["is_leaf"].astype(bool)
                self.leaf[sl] = leaf
                self.feature[sl] = np.where(leaf, 0, nodes["feature_idx"])
                self.threshold[sl] = nodes["num_threshold"]
                self.missing_left[sl] = nodes["missing_go_to_left"]
                self.value[sl] = nodes["value"]
                internal = np.flatnonzero(~leaf)
                self.left[offset + internal] = offset + nodes["left"][internal]
                self.right[offset + internal] = offset + nodes["right"][internal]
            else:
                nodes = tree.tree_
                leaf = nodes.children_left < 0
                self.leaf[sl] = leaf
                self.feature[sl] = np.where(leaf, 0, nodes.feature)
                self.threshold[sl] = nodes.threshold
                if hasattr(nodes, "missing_go_to_left"):
                    self.missing_left[sl] = nodes.missing_go_to_left

                internal = np.flatnonzero(~leaf)
                self.left[offset + internal] = (
                    offset + nodes.children_left[internal]
                )
                self.right[offset + internal] = (
                    offset + nodes.children_right[internal]
                )
                values = nodes.value[:, 0, :]
                totals = values.sum(axis=1, keepdims=True)
                self.value[sl] = values / np.maximum(totals, 1e-30)

    def evaluate(self, X):
        n = len(X)
        out = np.empty((n, self.n_classes), dtype=np.float64)
        chunk_size = max(1, min(64, 262144 // len(self.roots)))

        for start in range(0, n, chunk_size):
            block = X[start:start + chunk_size]
            ids = np.broadcast_to(
                self.roots, (len(block), len(self.roots))
            ).copy()
            rows = np.arange(len(block))[:, None]

            while True:
                active = ~self.leaf[ids]
                if not active.any():
                    break
                values = block[rows, self.feature[ids]]
                go_left = values <= self.threshold[ids]
                missing = np.isnan(values)
                if missing.any():
                    go_left = np.where(
                        missing, self.missing_left[ids], go_left
                    )
                ids = np.where(go_left, self.left[ids], self.right[ids])

            if self.kind == "hist":
                result = self.value[ids].reshape(
                    len(block), -1, self.n_classes
                ).sum(axis=1)
            else:
                result = self.value[ids].mean(axis=1, dtype=np.float64)
            out[start:start + len(block)] = result

        return out


class Classifier:
    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("Expected an array with shape (N, 54).")

        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        horizontal = X[:, 3]
        vertical = X[:, 4]
        extra = np.column_stack((
            np.sin(aspect),
            np.cos(aspect),
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
            np.hypot(horizontal, vertical),
            X[:, 0] - vertical,
            np.abs(vertical),
            X[:, 6] - X[:, 8],
            X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
            np.minimum(X[:, 5], X[:, 9]),
        ))
        return np.ascontiguousarray(np.column_stack((X, extra)), dtype=np.float32)

    @staticmethod
    def _hist(config, seed, max_iter, early_stopping):
        return HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=config["learning_rate"],
            max_iter=max_iter,
            max_leaf_nodes=config["max_leaf_nodes"],
            min_samples_leaf=config["min_samples_leaf"],
            l2_regularization=config["l2_regularization"],
            max_bins=255,
            early_stopping=early_stopping,
            scoring="loss",
            n_iter_no_change=100,
            tol=0.00001,
            random_state=seed,
        )

    @staticmethod
    def _forest(seed):
        return ExtraTreesClassifier(
            n_estimators=512,
            criterion="entropy",
            max_features=0.95,
            min_samples_leaf=1,
            bootstrap=False,
            n_jobs=1,
            random_state=seed,
        )

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        started = time.monotonic()

        X = self._features(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, np.arange(7)):
            raise ValueError("Training labels must contain all classes 0 through 6.")

        train_idx, val_idx = train_test_split(
            np.arange(len(y)),
            test_size=0.17,
            random_state=seed,
            stratify=y,
        )
        Xt, Xv = X[train_idx], X[val_idx]
        yt, yv = y[train_idx], y[val_idx]

        configs = [
            dict(
                learning_rate=0.065,
                max_leaf_nodes=31,
                min_samples_leaf=12,
                l2_regularization=0.7,
            ),
            dict(
                learning_rate=0.075,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=1.5,
            ),
        ]

        candidates = []
        probabilities = []
        durations = []

        for i, config in enumerate(configs):
            before = time.monotonic()
            model = self._hist(config, seed + i, 1600, True)
            model.fit(Xt, yt, X_val=Xv, y_val=yv)
            durations.append(time.monotonic() - before)
            candidates.append(model)
            probabilities.append(model.predict_proba(Xv))

        forest = self._forest(seed + 101)
        forest.fit(Xt, yt)
        probabilities.append(forest.predict_proba(Xv))

        rows = np.arange(len(yv))
        best_score = -np.inf
        best_weights = None
        prior = np.array([0.45, 0.35, 0.20])

        for a in range(11):
            for b in range(11 - a):
                weights = np.array([a, b, 10 - a - b], dtype=np.float64) / 10.0
                p = sum(w * q for w, q in zip(weights, probabilities))
                accuracy = np.mean(p.argmax(axis=1) == yv)
                log_loss = -np.log(np.maximum(p[rows, yv], 1e-15)).mean()
                score = (
                    accuracy
                    - 0.008 * log_loss
                    - 0.0015 * np.square(weights - prior).sum()
                )
                if score > best_score:
                    best_score = score
                    best_weights = weights

        self.weights = 0.9 * best_weights + 0.1 * prior
        self.models = []

        for i, config in enumerate(configs):
            trial = candidates[i]
            iterations = max(1, int(round(trial.n_iter_ * 1.10)))
            remaining = 4050.0 - (time.monotonic() - started)
            estimated = durations[i] * (
                iterations / max(trial.n_iter_, 1)
            ) * (len(y) / len(yt))
            remaining_models = len(configs) - i

            if estimated > remaining / remaining_models:
                iterations = max(
                    100,
                    min(
                        iterations,
                        int(iterations * max(0.1, remaining) /
                            max(estimated * remaining_models, 1.0)),
                    ),
                )

            model = self._hist(config, seed + i, iterations, False)
            model.fit(X, y)
            trees = [
                tree
                for iteration in model._predictors
                for tree in iteration
            ]
            packed = _PackedTrees(trees, "hist")
            baseline = np.asarray(
                model._baseline_prediction, dtype=np.float64
            ).reshape(1, 7).copy()
            self.models.append((packed, baseline))
            candidates[i] = None
            del model, trees, trial

        del forest
        forest = self._forest(seed + 101)
        forest.fit(X, y)
        self.forest = _PackedTrees(forest.estimators_, "forest")
        return self

    def predict(self, X):
        X = self._features(X)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        probability = np.zeros((len(X), 7), dtype=np.float64)
        for weight, (model, baseline) in zip(self.weights[:2], self.models):
            logits = model.evaluate(X) + baseline
            logits -= logits.max(axis=1, keepdims=True)
            np.exp(logits, out=logits)
            logits /= logits.sum(axis=1, keepdims=True)
            probability += weight * logits

        probability += self.weights[2] * self.forest.evaluate(X)
        return np.argmax(probability, axis=1).astype(np.int64)
