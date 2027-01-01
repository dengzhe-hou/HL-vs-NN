import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


class Classifier:
    _soil_codes = np.array([
        2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502, 4201, 4703,
        4704, 4744, 4758, 5101, 5151, 6101, 6102, 6731, 7101, 7102,
        7103, 7201, 7202, 7700, 7701, 7702, 7709, 7710, 7745, 7746,
        7755, 7756, 7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776,
    ], dtype=np.int32)

    def _features(self, X):
        x = np.asarray(X, dtype=np.float32)
        elevation, aspect, slope, water, vertical, road = x[:, :6].T
        fire = x[:, 9]
        angle = np.deg2rad(aspect)
        incline = np.sin(np.deg2rad(slope))
        north = incline * np.cos(angle)
        east = incline * np.sin(angle)
        wild = x[:, 10:14].argmax(axis=1)
        soil = x[:, 14:54].argmax(axis=1)
        code = self._soil_codes[soil]
        climate = code // 1000
        geology = code // 100 % 10
        tree = np.column_stack((
            x, north, east, elevation - vertical, np.hypot(water, vertical),
            vertical / (water + 20), road + fire, road - fire,
            road + water, fire + water, road - water, fire - water,
            np.minimum(road, fire), np.maximum(road, fire),
            wild, code, climate, geology, code // 100,
        )).astype(np.float32, copy=False)
        location = np.column_stack((
            elevation / 90, road / 525, fire / 525,
        )).astype(np.float64)
        terrain = np.column_stack((
            water / 240, vertical / 65, np.sqrt(np.maximum(water, 0)) / 10,
            north / 0.34, east / 0.34, slope / 22,
        )).astype(np.float64)
        return tree, (location, terrain, wild, soil, climate, geology)

    def _kernel(self, query):
        location, terrain, wild, soil, climate, geology = query
        lr, tr, wr, sr, cr, gr = self.reference
        result = np.empty((len(location), len(lr)), dtype=np.float64)
        for start in range(0, len(location), 96):
            sl = slice(start, start + 96)
            d = cdist(location[sl], lr, metric="sqeuclidean")
            t = cdist(terrain[sl], tr, metric="sqeuclidean")
            same = soil[sl, None] == sr
            soil_match = (0.42 + 0.32 * same
                          + 0.16 * (climate[sl, None] == cr)
                          + 0.10 * (geology[sl, None] == gr))
            wilderness = 0.12 + 0.88 * (wild[sl, None] == wr)
            height = location[sl, 0, None] - lr[:, 0]
            terrain_match = np.exp(-0.38 * t)
            result[sl] = wilderness * (
                0.32 * np.exp(-0.5 * d) * (0.67 + 0.33 * terrain_match)
                * (0.70 + 0.30 * same)
                + 0.46 * np.exp(-0.095 * d) * soil_match
                * (0.32 + 0.68 * terrain_match)
                + 0.22 * np.exp(-0.09 * height * height - 0.17 * t)
                * soil_match
            )
        return result

    def _neighbors(self, query, reference, labels):
        loc, land, wild, soil, climate, _ = query
        lr, tr, wr, sr, cr, _ = reference
        num_classes = len(self.classes)
        groups = [np.flatnonzero(labels == j) for j in range(num_classes)]
        result = np.empty((len(loc), num_classes * 12), dtype=np.float32)
        for start in range(0, len(loc), 80):
            sl = slice(start, start + 80)
            spatial = cdist(loc[sl], lr, metric="sqeuclidean")
            terrain = cdist(land[sl], tr, metric="sqeuclidean")
            water = (land[sl, 0, None] - tr[:, 0]) ** 2
            soil_diff = soil[sl, None] != sr
            climate_diff = climate[sl, None] != cr
            spatial += 100.0 * (wild[sl, None] != wr)
            for m, distance in enumerate((
                spatial + 0.13 * water + 0.023 * terrain + 0.10 * soil_diff,
                spatial + 0.40 * water + 0.18 * terrain + 1.1 * soil_diff,
                spatial * 0.55 + terrain * 0.48 + 2.8 * soil_diff
                + 0.5 * climate_diff,
            )):
                for j, indices in enumerate(groups):
                    k = min(16, len(indices))
                    values = distance[:, indices].copy(order="C")
                    values.partition(k - 1, axis=1)
                    closest = np.sort(values[:, :k], axis=1)
                    col = (m * num_classes + j) * 4
                    result[sl, col] = np.sqrt(closest[:, 0])
                    result[sl, col + 1] = np.sqrt(closest[:, :4].mean(axis=1))
                    result[sl, col + 2] = np.sqrt(closest.mean(axis=1))
                    result[sl, col + 3] = np.log(
                        np.sum(1.0 / (0.035 + closest) ** 1.6, axis=1)
                    )
        return result

    def fit(self, X_train, y_train, seed):
        self.classes, self.labels = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )
        tree, self.reference = self._features(X_train)
        kernel = self._kernel(self.reference)
        self.svm = SVC(
            C=14, kernel="precomputed", probability=True,
            random_state=seed, cache_size=640, tol=0.001,
        ).fit(kernel, self.labels)
        del kernel

        self.forest = ExtraTreesClassifier(
            n_estimators=420, max_features=0.78, min_samples_leaf=1,
            random_state=seed, n_jobs=1,
        ).fit(tree, self.labels)

        self.raw_boost = HistGradientBoostingClassifier(
            max_iter=650, learning_rate=0.065, max_leaf_nodes=25,
            min_samples_leaf=12, l2_regularization=1.4, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=55, random_state=seed,
        ).fit(tree, self.labels)

        neighbor_features = np.empty(
            (len(tree), len(self.classes) * 12), dtype=np.float32
        )
        folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        for train, valid in folds.split(tree, self.labels):
            neighbor_features[valid] = self._neighbors(
                tuple(v[valid] for v in self.reference),
                tuple(v[train] for v in self.reference),
                self.labels[train],
            )
        augmented = np.column_stack((tree, neighbor_features))
        self.local_boost = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.046, max_leaf_nodes=15,
            min_samples_leaf=21, l2_regularization=3.2, max_features=0.8,
            early_stopping=False, random_state=seed,
        ).fit(augmented, self.labels)
        return self

    def predict(self, X):
        x = np.asarray(X, dtype=np.float32)
        output = np.empty(len(x), dtype=np.int64)
        for start in range(0, len(x), 160):
            sl = slice(start, start + 160)
            tree, query = self._features(x[sl])
            neighbors = self._neighbors(query, self.reference, self.labels)
            scores = 0.47 * self.local_boost.predict_proba(
                np.column_stack((tree, neighbors))
            )
            scores += 0.26 * self.svm.predict_proba(self._kernel(query))
            scores += 0.15 * self.forest.predict_proba(tree)
            scores += 0.12 * self.raw_boost.predict_proba(tree)
            output[sl] = self.classes[scores.argmax(axis=1)]
        return output
