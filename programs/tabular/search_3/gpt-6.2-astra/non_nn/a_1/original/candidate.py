import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    @staticmethod
    def _features(X):
        x = np.ascontiguousarray(X, dtype=np.float32)
        elev, aspect, slope, water, drop, road, am, noon, pm, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        grade = np.tan(np.deg2rad(np.clip(slope, 0, 85)))
        sin_a = np.sin(angle)
        cos_a = np.cos(angle)
        east = grade * sin_a
        north = grade * cos_a
        hydro_elev = elev - drop

        soil_bits = x[:, 14:54]
        wild_bits = x[:, 10:14]
        soil = np.where(soil_bits.max(axis=1) > 0, soil_bits.argmax(axis=1), 40)
        wild = np.where(wild_bits.max(axis=1) > 0, wild_bits.argmax(axis=1), 4)
        extra = np.column_stack((
            hydro_elev, np.hypot(water, drop), drop / (water + 10),
            east, north, sin_a, cos_a, road + fire, road - fire,
            np.minimum(road, fire), road + water, fire + water,
            road - water, fire - water, am - pm, am + pm,
            noon - .5 * (am + pm), soil, wild,
            water * grade, drop - water * grade,
            (road - fire) / (road + fire + 30)
        ))
        trees = np.ascontiguousarray(np.column_stack((x, extra)), dtype=np.float32)
        terrain = np.column_stack((
            elev / 160, hydro_elev / 280, water / 240, drop / 90,
            road / 950, fire / 900, east / .40, north / .40, slope / 30
        ))
        spatial = np.column_stack((
            elev / 115, water / 330, drop / 140, road / 480,
            fire / 480, east / .85, north / .85
        ))
        location = np.column_stack((
            road / 175, fire / 175, water / 195, elev / 54,
            hydro_elev / 75
        ))
        coords = tuple(np.ascontiguousarray(v, dtype=np.float64)
                       for v in (terrain, spatial, location))
        return trees, coords, soil, wild

    def _neighbor_features(self, distances, conditional):
        k = min(48, distances.shape[1] - 1)
        idx = np.argpartition(distances, k - 1, axis=1)[:, :k]
        near = np.take_along_axis(distances, idx, axis=1)
        order = np.argsort(near, axis=1, kind="stable")
        near = np.take_along_axis(near, order, axis=1)
        labels = self.eye_[self.y_[np.take_along_axis(idx, order, axis=1)]]
        parts = []
        for count in (5, 16, k):
            d = near[:, :count]
            radius = np.maximum(d[:, -1:], .015)
            w = np.exp(-d / radius) / np.sqrt(.018 + d)
            parts.append((labels[:, :count] * w[:, :, None]).sum(axis=1)
                         / w.sum(axis=1, keepdims=True))
        parts.append(np.log1p(near[:, [0, k - 1]]))
        if conditional:
            for indices in self.by_class_:
                vals = distances[:, indices]
                count = min(4, vals.shape[1])
                closest = np.partition(vals, count - 1, axis=1)[:, :count]
                closest = np.minimum(closest, 1e5)
                parts.append(np.log1p(closest.min(axis=1, keepdims=True)))
                parts.append(np.log1p(closest.mean(axis=1, keepdims=True)))
        return np.column_stack(parts).astype(np.float32)

    def _local(self, features, start, stop, training):
        _, coords, soil, wild = features
        s = slice(start, stop)
        a, b, c = (cdist(query[s], reference, metric="sqeuclidean")
                   for query, reference in zip(coords, self.coords_))
        soil_diff = soil[s, None] != self.soil_
        wild_diff = wild[s, None] != self.wild_
        a += 1.25 * soil_diff + 4.0 * wild_diff
        b += .65 * soil_diff + 5.0 * wild_diff
        c += .55 * soil_diff + 36.0 * wild_diff

        kernel = (.31 * np.exp(-.42 * a) + .14 * np.exp(-.085 * a)
                  + .28 * np.exp(-.72 * b) + .19 * np.exp(-.33 * c)
                  + .08 * np.exp(-.067 * c))
        if training:
            rows = np.arange(stop - start)
            for matrix in (a, b, c):
                matrix[rows, start + rows] = np.inf
        local = np.column_stack((self._neighbor_features(a, False),
                                 self._neighbor_features(b, True),
                                 self._neighbor_features(c, True)))
        return kernel, local

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X_train)
            trees, self.coords_, self.soil_, self.wild_ = features
            self.y_ = np.asarray(y_train, dtype=np.int64)
            self.classes_ = np.unique(self.y_)
            self.eye_ = np.eye(7, dtype=np.float32)
            self.by_class_ = [np.flatnonzero(self.y_ == c) for c in self.classes_]
            n = len(trees)
            kernel = np.empty((n, n), dtype=np.float64)
            local = []
            for start in range(0, n, 64):
                stop = min(n, start + 64)
                kernel[start:stop], part = self._local(features, start, stop, True)
                local.append(part)
            self.svm_ = SVC(C=12, kernel="precomputed", probability=True,
                            cache_size=512, random_state=seed)
            self.svm_.fit(kernel, self.y_)
            del kernel
            self.forest_ = ExtraTreesClassifier(
                n_estimators=420, max_features=.78, min_samples_leaf=1,
                n_jobs=1, random_state=seed)
            self.forest_.fit(trees, self.y_)
            self.base_ = HistGradientBoostingClassifier(
                max_iter=410, learning_rate=.065, max_leaf_nodes=27,
                min_samples_leaf=13, l2_regularization=1.6,
                early_stopping=False, random_state=seed)
            self.base_.fit(trees, self.y_)
            self.local_ = HistGradientBoostingClassifier(
                max_iter=285, learning_rate=.045, max_leaf_nodes=16,
                max_features=.84, min_samples_leaf=26, l2_regularization=5,
                early_stopping=False, random_state=seed)
            self.local_.fit(np.column_stack((trees, np.concatenate(local))), self.y_)
        return self

    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X)
            trees = features[0]
            scores = .17 * self.forest_.predict_proba(trees)
            scores += .13 * self.base_.predict_proba(trees)
            local = []
            for start in range(0, len(trees), 64):
                stop = min(start + 64, len(trees))
                kernel, part = self._local(features, start, stop, False)
                scores[start:stop] += .24 * self.svm_.predict_proba(kernel)
                local.append(part)
            scores += .46 * self.local_.predict_proba(
                np.column_stack((trees, np.concatenate(local))))
            return self.classes_[scores.argmax(axis=1)]
