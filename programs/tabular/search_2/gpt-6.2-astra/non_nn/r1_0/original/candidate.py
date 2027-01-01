import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float32)
        elevation, aspect, slope, water, vertical, road, morning, noon, evening, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        grade = np.tan(np.deg2rad(np.clip(slope, 0, 80)))
        east = np.sin(angle)
        north = np.cos(angle)
        soil = x[:, 14:54].argmax(axis=1)
        wild = x[:, 10:14].argmax(axis=1)
        extra = [
            soil, wild, elevation - vertical, np.hypot(water, vertical),
            vertical / (water + 20), east, north, east * grade, north * grade,
            fire + road, fire - road, fire - water, road - water,
            np.minimum(road, fire), morning - evening, noon - morning,
            noon - evening, morning + noon + evening,
        ]
        for distance, factor in ((road, 0.075), (fire, 0.095), (water, 0.45)):
            extra.extend((elevation + factor * distance, elevation - factor * distance))
        return np.ascontiguousarray(np.column_stack([x] + extra), dtype=np.float32)

    @staticmethod
    def _metric(X):
        x = np.asarray(X, dtype=np.float32)
        e, a, s, h, v, r, m, n, p, f = x[:, :10].T
        angle = np.deg2rad(a)
        tilt = np.minimum(s, 60) / 26
        return np.ascontiguousarray(np.column_stack((
            e / 115, (e - v) / 210,
            np.sqrt(np.maximum(h, 0) + 16) / 9, h / 500,
            np.arcsinh(v / 45) * 0.55,
            r / 1150, f / 1100,
            np.sqrt(np.maximum(r, 0) + 36) / 42,
            np.sqrt(np.maximum(f, 0) + 36) / 40,
            tilt * np.sin(angle), tilt * np.cos(angle),
            s / 42, m / 120, n / 110, p / 155,
            x[:, 10:14] * 1.6, x[:, 14:54] * 0.85,
        )), dtype=np.float64)

    def _pack_forest(self, forest):
        trees = [est.tree_ for est in forest.estimators_]
        sizes = np.array([tree.node_count for tree in trees], dtype=np.int32)
        self._roots = np.cumsum(sizes, dtype=np.int32) - sizes
        left, right, feature, threshold, values = [], [], [], [], []
        for offset, tree in zip(self._roots, trees):
            nodes = np.arange(tree.node_count)
            leaf = tree.children_left < 0
            left.append(np.where(leaf, nodes, tree.children_left) + offset)
            right.append(np.where(leaf, nodes, tree.children_right) + offset)
            feature.append(np.maximum(tree.feature, 0))
            threshold.append(tree.threshold)
            votes = tree.value[:, 0, :]
            values.append((votes / votes.sum(axis=1, keepdims=True)).astype(np.float32))
        self._left = np.concatenate(left).astype(np.int32)
        self._right = np.concatenate(right).astype(np.int32)
        self._feature = np.concatenate(feature).astype(np.uint8)
        self._threshold = np.concatenate(threshold)
        self._votes = np.concatenate(values)
        self._depth = max(tree.max_depth for tree in trees)

    def _forest_probs(self, x):
        rows = np.arange(len(x))[:, None]
        nodes = np.broadcast_to(self._roots, (len(x), len(self._roots)))
        for _ in range(self._depth):
            go_left = x[rows, self._feature[nodes]] <= self._threshold[nodes]
            updated = np.where(go_left, self._left[nodes], self._right[nodes])
            if np.array_equal(nodes, updated):
                break
            nodes = updated
        return self._votes[nodes].mean(axis=1, dtype=np.float64)

    def fit(self, X_train, y_train, seed=0):
        y = np.asarray(y_train)
        self.classes_ = np.unique(y)
        x = self._features(X_train)
        forest = ExtraTreesClassifier(
            n_estimators=432, max_features=0.82, min_samples_leaf=1,
            n_jobs=1, random_state=seed,
        ).fit(x, y)
        self._pack_forest(forest)
        del forest
        self.boost = HistGradientBoostingClassifier(
            learning_rate=0.075, max_iter=490, max_leaf_nodes=31,
            min_samples_leaf=12, l2_regularization=1.8,
            early_stopping=False, random_state=seed,
        ).fit(x, y)
        z = self._metric(X_train)
        self.svms = []
        for i, (gamma, penalty) in enumerate(((0.21, 18), (0.62, 8))):
            model = SVC(
                C=penalty, gamma=gamma, probability=True, cache_size=768,
                random_state=seed + i, tol=0.0015,
            )
            self.svms.append(model.fit(z, y))
        return self

    def predict(self, X):
        raw = np.asarray(X, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        out = np.empty(len(raw), dtype=self.classes_.dtype)
        for start in range(0, len(raw), 128):
            chunk = raw[start:start + 128]
            x = self._features(chunk)
            z = self._metric(chunk)
            prob = 0.33 * self.boost.predict_proba(x)
            prob += 0.29 * self._forest_probs(x)
            for model in self.svms:
                prob += 0.19 * model.predict_proba(z)
            out[start:start + len(chunk)] = self.classes_[prob.argmax(axis=1)]
        return out
