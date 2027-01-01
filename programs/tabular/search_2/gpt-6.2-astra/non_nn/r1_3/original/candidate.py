import numpy as np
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
        azimuth = np.deg2rad(aspect)
        incline = np.sin(np.deg2rad(slope))
        north = incline * np.cos(azimuth)
        east = incline * np.sin(azimuth)
        wild = np.argmax(x[:, 10:14], axis=1)
        soil = np.argmax(x[:, 14:54], axis=1)
        code = self._soil_codes[soil]
        climate = code // 1000
        geology = (code // 100) % 10
        family = code // 100
        water_elevation = elevation - vertical

        tree = np.column_stack((
            x, north, east, water_elevation, np.hypot(water, vertical),
            vertical / (water + 20.0), road + fire, road - fire,
            road + water, fire + water, road - water, fire - water,
            np.minimum(road, fire), np.maximum(road, fire),
            wild, code, climate, geology, family,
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
        for start in range(0, len(location), 160):
            sl = slice(start, start + 160)
            d = cdist(location[sl], loc_ref, metric="sqeuclidean")
            t = cdist(terrain[sl], land_ref, metric="sqeuclidean")
            same_soil = soil[sl, None] == s_ref
            soil_factor = (
                0.42 + 0.32 * same_soil
                + 0.16 * (climate[sl, None] == c_ref)
                + 0.10 * (geology[sl, None] == g_ref)
            )
            wilderness = 0.12 + 0.88 * (wild[sl, None] == w_ref)
            local = np.exp(-0.5 * d)
            broad = np.exp(-0.095 * d)
            terrain_match = np.exp(-0.38 * t)
            height = location[sl, 0, None] - loc_ref[:, 0]
            habitat = np.exp(-0.09 * height * height - 0.17 * t)
            result[sl] = wilderness * (
                0.32 * local * (0.67 + 0.33 * terrain_match)
                * (0.70 + 0.30 * same_soil)
                + 0.46 * broad * soil_factor * (0.32 + 0.68 * terrain_match)
                + 0.22 * habitat * soil_factor
            )
        return result

    def fit(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int64)
        self.classes = np.unique(y)
        tree, self.reference = self._features(X_train)
        kernel = self._kernel(self.reference)
        self.svm = SVC(
            C=12.0, kernel="precomputed", probability=True,
            random_state=seed, cache_size=640, tol=0.001,
        ).fit(kernel, y)
        del kernel

        self.forest = ExtraTreesClassifier(
            n_estimators=420, max_features=0.78, min_samples_leaf=1,
            n_jobs=1, random_state=seed,
        ).fit(tree, y)

        self.boost = HistGradientBoostingClassifier(
            max_iter=700, learning_rate=0.065, max_leaf_nodes=25,
            min_samples_leaf=12, l2_regularization=1.4,
            early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=55, random_state=seed,
        ).fit(tree, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            sl = slice(start, start + 256)
            tree, query = self._features(X[sl])
            scores = 0.34 * self.svm.predict_proba(self._kernel(query))
            scores += 0.30 * self.forest.predict_proba(tree)
            scores += 0.36 * self.boost.predict_proba(tree)
            labels[sl] = self.classes[np.argmax(scores, axis=1)]
        return labels
