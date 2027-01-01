import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        elevation, aspect, slope, water, vertical, road, morning, noon, evening, fire = X[:, :10].T
        angle = np.deg2rad(aspect)
        grade = np.sin(np.deg2rad(slope))
        east = np.sin(angle)
        north = np.cos(angle)
        soil = X[:, 14:54].argmax(axis=1)
        extras = (
            elevation - vertical,
            np.hypot(water, vertical),
            np.arctan2(vertical, water + 1.0),
            abs(vertical),
            east,
            north,
            grade * east,
            grade * north,
            road + fire,
            road - fire,
            road + water,
            fire + water,
            np.minimum(road, fire),
            morning - evening,
            noon - 0.5 * (morning + evening),
            soil,
        )
        trees = np.ascontiguousarray(np.column_stack((X,) + extras), dtype=np.float32)
        metric = np.column_stack((
            (elevation - 2800.0) / 145.0,
            (elevation - vertical - 2800.0) / 250.0,
            grade * east * 2.8,
            grade * north * 2.8,
            slope / 28.0,
            np.sqrt(np.maximum(water, 0.0)) / 13.0,
            np.arcsinh(vertical / 30.0) / 2.0,
            road / 1250.0,
            fire / 1100.0,
            morning / 110.0,
            noon / 100.0,
            evening / 160.0,
            X[:, 10:14] * 1.7,
            X[:, 14:54] * 1.05,
        ))
        return trees, np.ascontiguousarray(metric, dtype=np.float64)

    def _pack_boost(self):
        nodes = [p.nodes for stage in self.boost._predictors for p in stage]
        sizes = np.asarray([len(n) for n in nodes], dtype=np.int32)
        self.roots = np.cumsum(sizes, dtype=np.int32) - sizes
        offsets = np.repeat(self.roots, sizes)
        packed = np.concatenate(nodes)
        leaf = packed["is_leaf"].astype(bool)
        indices = np.arange(len(packed), dtype=np.int32)
        self.left = np.where(leaf, indices, offsets + packed["left"].astype(np.int32))
        self.right = np.where(leaf, indices, offsets + packed["right"].astype(np.int32))
        self.threshold = packed["num_threshold"].copy()
        self.feature = packed["feature_idx"].astype(np.int32)
        self.leaf_value = packed["value"].copy()
        self.depth = int(packed["depth"].max())
        self.bias = self.boost._baseline_prediction.ravel().copy()

    def fit(self, X_train, y_train, seed):
        X, metric = self._features(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        self.pool = _get_threadpool_controller()
        with self.pool.limit(limits=1):
            self.forest = ExtraTreesClassifier(
                n_estimators=512, max_features=0.82, min_samples_leaf=1,
                n_jobs=1, random_state=seed,
            ).fit(X, y)
            self.boost = HistGradientBoostingClassifier(
                max_iter=480, learning_rate=0.065, max_leaf_nodes=31,
                max_depth=10, min_samples_leaf=10, l2_regularization=0.6,
                early_stopping=False, random_state=seed,
            ).fit(X, y)
            self._pack_boost()
            self.svm = SVC(
                C=14.0, gamma=0.32, probability=True,
                cache_size=512, random_state=seed,
            ).fit(metric, y)
        self.classes = self.forest.classes_
        return self

    def _small_boost(self, X):
        nc = len(self.classes)
        result = np.empty((len(X), nc), dtype=np.float64)
        for i, row in enumerate(X):
            pos = self.roots
            for _ in range(self.depth):
                pos = np.where(row[self.feature[pos]] <= self.threshold[pos],
                               self.left[pos], self.right[pos])
            scores = self.bias + self.leaf_value[pos].reshape(-1, nc).sum(axis=0)
            probs = np.exp(scores - scores.max())
            result[i] = probs / probs.sum()
        return result

    def predict(self, X):
        trees, metric = self._features(X)
        if not len(trees):
            return np.empty(0, dtype=self.classes.dtype)
        with self.pool.limit(limits=1):
            if len(trees) <= 16:
                forest = np.zeros((len(trees), len(self.classes)), dtype=np.float64)
                for tree in self.forest.estimators_:
                    forest += tree.tree_.predict(trees)
                forest /= len(self.forest.estimators_)
                boost = self._small_boost(trees)
            else:
                forest = self.forest.predict_proba(trees)
                boost = self.boost.predict_proba(trees)
            svm = self.svm.predict_proba(metric)
        scores = 0.44 * forest + 0.38 * boost + 0.18 * svm
        return self.classes[np.argmax(scores, axis=1)]
