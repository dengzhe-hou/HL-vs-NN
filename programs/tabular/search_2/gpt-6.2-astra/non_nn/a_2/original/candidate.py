import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


class Classifier:
    _codes = np.array([
        2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502, 4201, 4703,
        4704, 4744, 4758, 5101, 5151, 6101, 6102, 6731, 7101, 7102,
        7103, 7201, 7202, 7700, 7701, 7702, 7709, 7710, 7745, 7746,
        7755, 7756, 7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776,
    ])

    def _features(self, x):
        x = np.asarray(x, dtype=np.float32)
        elev, aspect, slope, water, vertical, road = x[:, :6].T
        fire = x[:, 9]
        azimuth = np.deg2rad(aspect)
        incline = np.sin(np.deg2rad(slope))
        north = incline * np.cos(azimuth)
        east = incline * np.sin(azimuth)
        wild = x[:, 10:14].argmax(axis=1)
        soil = x[:, 14:54].argmax(axis=1)
        code = self._codes[soil]
        climate = code // 1000
        rock = code // 100 % 10

        tree = np.column_stack((
            x, north, east, elev - vertical, np.hypot(water, vertical),
            vertical / (water + 20), road + fire, road - fire,
            road + water, fire + water, road - water, fire - water,
            np.minimum(road, fire), np.maximum(road, fire),
            wild, code, climate, rock, code // 100,
            water * incline, vertical - water * incline,
        )).astype(np.float32)
        location = np.column_stack((elev / 90, road / 525, fire / 525))
        terrain = np.column_stack((
            water / 240, vertical / 65, np.sqrt(np.maximum(water, 0)) / 10,
            north / .34, east / .34, slope / 22,
        ))
        return tree, (location, terrain, wild, soil, climate, rock)

    @staticmethod
    def _subset(data, rows):
        return tuple(a[rows] for a in data)

    @staticmethod
    def _distances(q, r):
        loc = cdist(q[0], r[0], "sqeuclidean")
        terrain = cdist(q[1], r[1], "sqeuclidean")
        wild = q[2][:, None] == r[2]
        soil = q[3][:, None] == r[3]
        climate = q[4][:, None] == r[4]
        rock = q[5][:, None] == r[5]
        height = np.subtract(q[0][:, 0, None], r[0][:, 0], dtype=np.float64)
        return loc, terrain, wild, soil, climate, rock, height * height

    def _kernel(self, data):
        out = np.empty((len(data[0]), len(self.ref[0])), dtype=np.float64)
        for start in range(0, len(out), 96):
            rows = slice(start, start + 96)
            loc, land, wild, soil, climate, rock, height = self._distances(
                self._subset(data, rows), self.ref
            )
            factor = .42 + .32 * soil + .16 * climate + .10 * rock
            terrain_match = np.exp(-.38 * land)
            base = (
                .32 * np.exp(-.5 * loc) * (.67 + .33 * terrain_match)
                * (.70 + .30 * soil)
                + .46 * np.exp(-.095 * loc) * factor * (.32 + .68 * terrain_match)
                + .22 * np.exp(-.09 * height - .17 * land) * factor
            )
            fine = np.exp(-np.sqrt(3.5 * loc + .30 * land))
            out[rows] = (.12 + .88 * wild) * (
                .84 * base + .16 * fine * (.76 + .24 * soil)
            )
        return out

    def _neighbors(self, data, reference, labels):
        class_rows = [np.flatnonzero(labels == c) for c in self.classes]
        width = 9 * len(class_rows)
        out = np.empty((len(data[0]), width), dtype=np.float32)
        for start in range(0, len(out), 80):
            rows = slice(start, start + 80)
            q = self._subset(data, rows)
            loc, land, wild, soil, climate, rock, height = self._distances(q, reference)
            water = np.subtract(q[1][:, 0, None], reference[1][:, 0], dtype=np.float64)
            geographic = loc + 6.0 * (~wild)
            ecological = .35 * (~soil) + .12 * (~climate) + .07 * (~rock)
            metrics = (
                geographic + .035 * land + .12 * water ** 2 + .04 * (~soil),
                geographic + .30 * land + ecological,
                .20 * geographic + .80 * height + .35 * land + 1.8 * ecological,
            )
            features = []
            for dist in metrics:
                for indices in class_rows:
                    k = min(12, len(indices))
                    nearest = np.partition(dist[:, indices], k - 1, axis=1)[:, :k]
                    nearest.sort(axis=1)
                    features.extend((
                        np.log(nearest[:, 0] + .002),
                        np.log(nearest[:, :4].mean(axis=1) + .002),
                        np.log(nearest.mean(axis=1) + .002),
                    ))
            out[rows] = np.column_stack(features)
        return out

    @staticmethod
    def _boost(seed, leaves, iterations, leaf_size):
        return HistGradientBoostingClassifier(
            max_iter=iterations, learning_rate=.060, max_leaf_nodes=leaves,
            min_samples_leaf=leaf_size, l2_regularization=1.8,
            early_stopping=True, validation_fraction=.10,
            n_iter_no_change=65, random_state=seed,
        )

    def fit(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int64)
        self.classes = np.unique(y)
        self.labels = y.copy()
        tree, self.ref = self._features(X_train)
        kernel = self._kernel(self.ref)
        self.svm = SVC(
            C=14, kernel="precomputed", probability=True, random_state=seed,
            cache_size=640, tol=.001,
        ).fit(kernel, y)
        del kernel

        self.forest = ExtraTreesClassifier(
            n_estimators=420, max_features=.78, n_jobs=1, random_state=seed,
        ).fit(tree, y)
        self.boost = self._boost(seed, 25, 700, 12).fit(tree, y)

        neighbor_features = np.empty((len(y), 9 * len(self.classes)), dtype=np.float32)
        folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        for ref_rows, query_rows in folds.split(tree, y):
            neighbor_features[query_rows] = self._neighbors(
                self._subset(self.ref, query_rows),
                self._subset(self.ref, ref_rows),
                y[ref_rows],
            )
        augmented = np.column_stack((tree, neighbor_features))
        self.spatial_boost = self._boost(seed + 1, 18, 600, 18).fit(augmented, y)
        self.spatial_forest = ExtraTreesClassifier(
            n_estimators=320, max_features=.55, min_samples_leaf=2,
            n_jobs=1, random_state=seed + 1,
        ).fit(augmented, y)
        return self

    def predict(self, X):
        x = np.asarray(X, dtype=np.float32)
        labels = np.empty(len(x), dtype=self.classes.dtype)
        for start in range(0, len(x), 160):
            rows = slice(start, start + 160)
            tree, query = self._features(x[rows])
            neighbors = self._neighbors(query, self.ref, self.labels)
            augmented = np.column_stack((tree, neighbors))
            scores = .30 * self.svm.predict_proba(self._kernel(query))
            scores += .12 * self.boost.predict_proba(tree)
            scores += .13 * self.forest.predict_proba(tree)
            scores += .27 * self.spatial_boost.predict_proba(augmented)
            scores += .18 * self.spatial_forest.predict_proba(augmented)
            labels[rows] = self.classes[scores.argmax(axis=1)]
        return labels
