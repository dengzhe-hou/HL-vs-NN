import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float32)
        elevation, aspect, slope, water, drop, road, am, noon, pm, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        incline = np.deg2rad(slope)
        north = np.cos(angle)
        east = np.sin(angle)
        grade = np.sin(incline)
        water_elevation = elevation - drop
        water_distance = np.hypot(water, drop)
        wild = np.argmax(x[:, 10:14], axis=1)
        soil = np.argmax(x[:, 14:54], axis=1)

        terrain = np.column_stack((
            x[:, :10], north, east, grade * north, grade * east,
            water_elevation, elevation + drop, water_distance,
            np.arctan2(drop, water + 1.0),
            road + fire, road - fire, np.minimum(road, fire),
            road + water, road - water, fire + water, fire - water,
            am - pm, noon - (am + pm) * 0.5,
        ))
        tree = np.ascontiguousarray(
            np.column_stack((terrain, x[:, 10:54])), dtype=np.float32
        )
        hist = np.ascontiguousarray(
            np.column_stack((terrain, wild, soil)), dtype=np.float32
        )

        # The length scales describe terrain differences in the original units.
        metric = np.column_stack((
            elevation / 110.0,
            water_elevation / 230.0,
            north * grade / 0.31, east * grade / 0.31,
            north / 3.2, east / 3.2,
            slope / 26.0,
            water / 320.0, np.sqrt(np.maximum(water, 0)) / 19.0,
            drop / 70.0,
            road / 850.0, fire / 850.0,
            am / 110.0, noon / 110.0, pm / 140.0,
        ))
        return tree, hist, np.ascontiguousarray(metric, dtype=np.float64), wild, soil

    def _kernel(self, metric, wild, soil):
        kernel = np.empty((len(metric), len(self.metric_)), dtype=np.float64)
        for begin in range(0, len(metric), 128):
            end = min(begin + 128, len(metric))
            distance = cdist(metric[begin:end], self.metric_, metric="sqeuclidean")
            distance += 3.5 * (wild[begin:end, None] != self.wild_[None, :])
            distance += 1.35 * (soil[begin:end, None] != self.soil_[None, :])
            radius = np.sqrt(distance)
            kernel[begin:end] = (
                0.50 * np.exp(-0.24 * distance)
                + 0.30 * np.exp(-0.88 * distance)
                + 0.20 * np.exp(-0.56 * radius)
            )
        return kernel

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        tree, hist, self.metric_, self.wild_, self.soil_ = self._features(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)
        self.extra_ = ExtraTreesClassifier(
            n_estimators=512, max_features=0.78, min_samples_leaf=1,
            random_state=seed, n_jobs=1,
        ).fit(tree, y)

        categorical = np.zeros(hist.shape[1], dtype=bool)
        categorical[-2:] = True
        self.boost_ = HistGradientBoostingClassifier(
            learning_rate=0.065, max_iter=440, max_leaf_nodes=31,
            min_samples_leaf=13, l2_regularization=1.5,
            categorical_features=categorical, early_stopping=False,
            random_state=seed,
        ).fit(hist, y)

        kernel = self._kernel(self.metric_, self.wild_, self.soil_)
        self.svm_ = SVC(
            C=12.0, kernel="precomputed", probability=True,
            cache_size=384, random_state=seed,
        ).fit(kernel, y)
        return self

    def predict(self, X):
        tree, hist, metric, wild, soil = self._features(X)
        labels = np.empty(len(metric), dtype=np.int64)
        for begin in range(0, len(metric), 256):
            end = min(begin + 256, len(metric))
            rows = slice(begin, end)
            kernel = self._kernel(metric[rows], wild[rows], soil[rows])
            scores = 0.36 * self.svm_.predict_proba(kernel)
            scores += 0.36 * self.boost_.predict_proba(hist[rows])
            scores += 0.28 * self.extra_.predict_proba(tree[rows])
            labels[rows] = self.classes_[np.argmax(scores, axis=1)]
        return labels
