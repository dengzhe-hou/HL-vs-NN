import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
        wild = np.argmax(x[:, 10:14], axis=1)
        soil = np.argmax(x[:, 14:54], axis=1)
        code = self._soil_codes[soil]
        climate = code // 1000
        geology = (code // 100) % 10
        water_height = elevation - vertical

        tree = np.column_stack((
            x, north, east, water_height, np.hypot(water, vertical),
            vertical / (water + 20.0), road + fire, road - fire,
            road + water, fire + water, road - water, fire - water,
            np.minimum(road, fire), np.maximum(road, fire),
            wild, code, climate, geology, code // 100,
        )).astype(np.float32, copy=False)

        location = np.column_stack((
            elevation / 90.0, road / 525.0, fire / 525.0,
        )).astype(np.float64)
        terrain = np.column_stack((
            water / 240.0, vertical / 65.0,
            np.sqrt(np.maximum(water, 0.0)) / 10.0,
            north / 0.34, east / 0.34, slope / 22.0,
        )).astype(np.float64)
        return tree, (location, terrain, wild, soil, climate, geology)

    def _kernel(self, query):
        location, terrain, wild, soil, climate, geology = query
        loc_ref, land_ref, w_ref, s_ref, c_ref, g_ref = self.reference
        result = np.empty((len(location), len(loc_ref)), dtype=np.float64)
        for start in range(0, len(location), 128):
            sl = slice(start, start + 128)
            d = cdist(location[sl], loc_ref, metric="sqeuclidean")
            t = cdist(terrain[sl], land_ref, metric="sqeuclidean")
            same_soil = soil[sl, None] == s_ref
            soil_factor = (
                0.42 + 0.32 * same_soil
                + 0.16 * (climate[sl, None] == c_ref)
                + 0.10 * (geology[sl, None] == g_ref)
            )
            wilderness = 0.12 + 0.88 * (wild[sl, None] == w_ref)
            terrain_match = np.exp(-0.38 * t)
            height = location[sl, 0, None] - loc_ref[:, 0]
            result[sl] = wilderness * (
                0.28 * np.exp(-0.5 * d) * (0.67 + 0.33 * terrain_match)
                * (0.70 + 0.30 * same_soil)
                + 0.40 * np.exp(-0.095 * d) * soil_factor
                * (0.32 + 0.68 * terrain_match)
                + 0.20 * np.exp(-0.09 * height * height - 0.17 * t)
                * soil_factor
                + 0.12 * np.exp(-np.sqrt(3.0 * d + 0.45 * t))
                * (0.75 + 0.25 * same_soil)
            )
        return result

    def _coordinates(self, features):
        loc, terrain, _, _, _, _ = features
        spatial = np.column_stack((
            loc, terrain[:, 0] * 0.90, terrain[:, 1] * 0.32,
        ))
        habitat = np.column_stack((
            loc[:, 0], loc[:, 1:] * 0.53, terrain[:, :2] * 0.65,
            terrain[:, 3:5] * 0.67,
        ))
        return spatial, habitat

    def _build_indices(self, features, y):
        wild = features[2]
        self.indices = []
        for coords in self._coordinates(features):
            groups = {}
            for area in np.unique(wild):
                for column, label in enumerate(self.classes):
                    ids = np.flatnonzero((wild == area) & (y == label))
                    if len(ids):
                        groups[area, column] = (cKDTree(coords[ids]), ids)
            self.indices.append(groups)

    def _neighbors(self, features, row_ids=None):
        wild = features[2]
        n = len(wild)
        blocks = []
        for coords, groups in zip(self._coordinates(features), self.indices):
            values = np.full((n, len(self.classes), 3), 32.0, dtype=np.float32)
            for area in np.unique(wild):
                rows = np.flatnonzero(wild == area)
                points = coords[rows]
                for column in range(len(self.classes)):
                    group = groups.get((area, column))
                    if group is None:
                        continue
                    index, members = group
                    k = min(len(members), 9 if row_ids is not None else 8)
                    dist, idx = index.query(points, k=list(range(1, k + 1)),
                                            workers=1)
                    if row_ids is not None:
                        dist[members[idx] == row_ids[rows, None]] = np.inf
                        dist.sort(axis=1)
                    usable = np.minimum(dist, 32.0)
                    for j, count in enumerate((1, 3, 8)):
                        take = min(count, k)
                        values[rows, column, j] = (
                            usable[:, :take].sum(axis=1) + (count - take) * 32.0
                        ) / count
            blocks.append(values.reshape(n, -1))
            closest = np.min(values, axis=1, keepdims=True)
            blocks.append(np.log((values + 0.09) / (closest + 0.09)).reshape(n, -1))
        return np.column_stack(blocks)

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes = np.unique(y)
        tree, self.reference = self._features(X_train)
        kernel = self._kernel(self.reference)
        self.svm = SVC(
            C=14.0, kernel="precomputed", probability=True,
            random_state=seed, cache_size=640, tol=0.001,
        ).fit(kernel, y)
        del kernel

        self._build_indices(self.reference, y)
        neighbors = self._neighbors(self.reference, np.arange(len(y)))
        augmented = np.column_stack((tree, neighbors))

        self.forest = ExtraTreesClassifier(
            n_estimators=360, max_features=0.68, min_samples_leaf=1,
            n_jobs=1, random_state=seed,
        ).fit(tree, y)
        self.local_forest = ExtraTreesClassifier(
            n_estimators=280, max_features=0.48, min_samples_leaf=2,
            n_jobs=1, random_state=seed + 1,
        ).fit(augmented, y)
        self.boost = HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.052, max_leaf_nodes=19,
            min_samples_leaf=18, l2_regularization=2.2,
            early_stopping=False, random_state=seed,
        ).fit(augmented, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 128):
            sl = slice(start, start + 128)
            tree, query = self._features(X[sl])
            augmented = np.column_stack((tree, self._neighbors(query)))
            scores = 0.30 * self.svm.predict_proba(self._kernel(query))
            scores += 0.14 * self.forest.predict_proba(tree)
            scores += 0.24 * self.local_forest.predict_proba(augmented)
            scores += 0.32 * self.boost.predict_proba(augmented)
            labels[sl] = self.classes[np.argmax(scores, axis=1)]
        return labels
