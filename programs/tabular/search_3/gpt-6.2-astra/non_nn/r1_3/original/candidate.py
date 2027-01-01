import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float32)
        elevation, aspect, slope, water, drop, road, am, noon, pm, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        grade = np.tan(np.deg2rad(np.clip(slope, 0, 85)))
        east = grade * np.sin(angle)
        north = grade * np.cos(angle)
        distance = np.hypot(water, drop)
        soil = x[:, 14:54]
        wild = x[:, 10:14]
        extra = np.column_stack((
            elevation - drop, distance, drop / (water + 10),
            east, north, np.sin(angle), np.cos(angle),
            fire + road, fire - road, np.minimum(fire, road),
            fire + water, road + water, fire - water, road - water,
            am - pm, am + pm, noon - (am + pm) * .5,
            np.argmax(soil, axis=1), np.argmax(wild, axis=1)
        ))
        trees = np.ascontiguousarray(np.column_stack((x, extra)), dtype=np.float32)
        terrain = np.column_stack((
            elevation / 160, (elevation - drop) / 280,
            water / 240, drop / 90, road / 950, fire / 900,
            east / .40, north / .40, slope / 30
        ))
        spatial = np.column_stack((
            elevation / 115, water / 330, drop / 140,
            road / 480, fire / 480, east / .85, north / .85
        ))
        return (trees, np.ascontiguousarray(terrain, dtype=np.float64),
                np.ascontiguousarray(spatial, dtype=np.float64),
                np.argmax(soil, axis=1), np.argmax(wild, axis=1))

    def _distances(self, features, start, stop):
        _, terrain, spatial, soil, wild = features
        a = cdist(terrain[start:stop], self.terrain_, metric="sqeuclidean")
        b = cdist(spatial[start:stop], self.spatial_, metric="sqeuclidean")
        soil_diff = soil[start:stop, None] != self.soil_
        wild_diff = wild[start:stop, None] != self.wild_
        a += 1.25 * soil_diff
        a += 4.0 * wild_diff
        b += .65 * soil_diff
        b += 5.0 * wild_diff
        return a, b

    @staticmethod
    def _kernel(a, b):
        return (.42 * np.exp(-.42 * a) + .19 * np.exp(-.085 * a)
                + .39 * np.exp(-.72 * b))

    def _neighbors(self, d):
        k = min(40, d.shape[1] - 1)
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        ds = np.take_along_axis(d, idx, axis=1)
        order = np.argsort(ds, axis=1, kind="stable")
        ds = np.take_along_axis(ds, order, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        labels = self.eye_[self.y_[idx]]
        out = []
        for count in (6, k):
            near = ds[:, :count]
            radius = np.maximum(near[:, -1:], .025)
            weights = np.exp(-near / radius) / np.sqrt(.035 + near)
            out.append((weights[:, :, None] * labels[:, :count]).sum(axis=1)
                       / weights.sum(axis=1, keepdims=True))
        out.append(np.log1p(ds[:, [0, -1]]))
        return np.column_stack(out).astype(np.float32)

    def _local(self, features, start, stop, training):
        a, b = self._distances(features, start, stop)
        kernel = self._kernel(a, b)
        if training:
            rows = np.arange(stop - start)
            a[rows, rows + start] = np.inf
            b[rows, rows + start] = np.inf
        local = np.column_stack((self._neighbors(a), self._neighbors(b)))
        return kernel, local

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X_train)
            trees, self.terrain_, self.spatial_, self.soil_, self.wild_ = features
            self.y_ = np.asarray(y_train, dtype=np.int64)
            self.classes_ = np.unique(self.y_)
            self.eye_ = np.eye(7, dtype=np.float32)
            n = len(trees)
            kernel = np.empty((n, n), dtype=np.float64)
            local = []
            for start in range(0, n, 96):
                stop = min(n, start + 96)
                kernel[start:stop], part = self._local(features, start, stop, True)
                local.append(part)
            self.svm_ = SVC(C=10, kernel="precomputed", probability=True,
                            cache_size=512, random_state=seed)
            self.svm_.fit(kernel, self.y_)
            del kernel
            self.forest_ = ExtraTreesClassifier(
                n_estimators=600, max_features=.74, min_samples_leaf=1,
                n_jobs=1, random_state=seed)
            self.forest_.fit(trees, self.y_)
            self.base_ = HistGradientBoostingClassifier(
                max_iter=440, learning_rate=.065, max_leaf_nodes=27,
                min_samples_leaf=13, l2_regularization=1.6,
                early_stopping=False, random_state=seed)
            self.base_.fit(trees, self.y_)
            self.local_ = HistGradientBoostingClassifier(
                max_iter=225, learning_rate=.047, max_leaf_nodes=17,
                min_samples_leaf=24, l2_regularization=4,
                early_stopping=False, random_state=seed)
            self.local_.fit(np.column_stack((trees, np.concatenate(local))), self.y_)
        return self

    def predict(self, X):
        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X)
            trees = features[0]
            n = len(trees)
            if not n:
                return np.empty(0, dtype=np.int64)
            scores = .27 * self.forest_.predict_proba(trees)
            scores += .21 * self.base_.predict_proba(trees)
            local = []
            for start in range(0, n, 96):
                stop = min(start + 96, n)
                kernel, part = self._local(features, start, stop, False)
                scores[start:stop] += .21 * self.svm_.predict_proba(kernel)
                local.append(part)
            scores += .31 * self.local_.predict_proba(
                np.column_stack((trees, np.concatenate(local))))
            return self.classes_[np.argmax(scores, axis=1)]
