import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float32)
        elevation, aspect, slope, water, drop, road, h9, h12, h15, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        incline = np.deg2rad(slope)
        east = np.sin(angle)
        north = np.cos(angle)
        soil = np.argmax(x[:, 14:54], axis=1)
        climate = np.array(
            [1] * 6 + [2] * 2 + [3] + [4] * 8 + [5] + [6] * 16 + [7] + [8] * 5,
            dtype=np.int32,
        )[soil]
        rock = np.array(
            [7, 7, 8, 8, 9, 9, 2, 2, 5, 7, 7, 7, 7, 7, 7, 1, 1, 2,
             1, 1, 1, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 1, 1, 1, 7, 7, 7],
            dtype=np.int32,
        )[soil]
        water3 = np.hypot(water, drop)
        extra = np.column_stack((
            elevation - drop, water3, np.arctan2(drop, water + 1),
            east, north, east * np.sin(incline), north * np.sin(incline),
            road + fire, road - fire, fire - water, road - water,
            fire + water, road + water, np.minimum(road, fire),
            np.minimum(np.minimum(road, fire), water),
            h9 - h15, h12 - h9, h12 - h15, h9 + h12 + h15,
            soil, climate, rock,
        )).astype(np.float32)
        tree = np.ascontiguousarray(np.column_stack((x, extra)))
        location = np.column_stack((
            elevation / 110, (elevation - drop) / 230,
            water / 180, drop / 70, road / 580, fire / 530,
        )).astype(np.float64)
        terrain = np.column_stack((
            east * np.sin(incline) * 2.8, north * np.sin(incline) * 2.8,
            slope / 23, h9 / 110, h12 / 100, h15 / 105,
        )).astype(np.float64)
        return tree, (location, terrain, x[:, 10:14].argmax(axis=1), soil, climate, rock)

    @staticmethod
    def _kernel(query, ref):
        a = cdist(query[0], ref[0], metric="sqeuclidean")
        b = cdist(query[1], ref[1], metric="sqeuclidean")
        a += 1.5 * (query[2][:, None] != ref[2][None, :])
        a += 0.65 * (query[3][:, None] != ref[3][None, :])
        a += 0.30 * (query[4][:, None] != ref[4][None, :])
        a += 0.15 * (query[5][:, None] != ref[5][None, :])
        narrow = np.exp(-0.95 * a - 0.42 * b)
        broad = np.exp(-0.16 * a - 0.22 * b)
        return 0.65 * narrow + 0.35 * broad

    def fit(self, X_train, y_train, seed):
        tree, self.reference = self._features(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)
        self.hist = []
        for leaves, minimum, rate, fraction in (
            (31, 10, 0.072, 0.86),
            (63, 8, 0.060, 0.75),
        ):
            model = HistGradientBoostingClassifier(
                max_iter=650, learning_rate=rate, max_leaf_nodes=leaves,
                min_samples_leaf=minimum, max_features=fraction,
                l2_regularization=1.2, early_stopping=True,
                scoring="loss", validation_fraction=0.12,
                n_iter_no_change=55, tol=0.00012,
                random_state=int(seed) + leaves,
            )
            model.fit(tree, y)
            self.hist.append(model)

        self.forest = ExtraTreesClassifier(
            n_estimators=480, max_features=0.82, min_samples_leaf=1,
            n_jobs=1, random_state=int(seed),
        )
        self.forest.fit(tree, y)

        n = len(y)
        gram = np.empty((n, n), dtype=np.float64)
        for i in range(0, n, 128):
            rows = slice(i, i + 128)
            gram[rows] = self._kernel(tuple(v[rows] for v in self.reference), self.reference)
        self.svm = SVC(
            kernel="precomputed", C=7.5, probability=True,
            cache_size=384, random_state=int(seed),
        )
        self.svm.fit(gram, y)
        return self

    def predict(self, X):
        tree, query = self._features(X)
        if len(tree) == 0:
            return np.empty(0, dtype=np.int64)
        result = []
        for start in range(0, len(tree), 128):
            rows = slice(start, start + 128)
            features = tree[rows]
            kernel = self._kernel(tuple(v[rows] for v in query), self.reference)
            probabilities = 0.32 * self.svm.predict_proba(kernel)
            probabilities += 0.24 * self.forest.predict_proba(features)
            for model in self.hist:
                probabilities += 0.22 * model.predict_proba(features)
            result.append(self.classes_[np.argmax(probabilities, axis=1)])
        return np.concatenate(result)
