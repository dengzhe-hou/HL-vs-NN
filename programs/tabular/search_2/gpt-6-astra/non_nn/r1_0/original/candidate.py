import math
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None
        self._thread_limit = None

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        elevation = X[:, 0]
        aspect = X[:, 1] * np.float32(math.pi / 180.0)
        slope = X[:, 2] * np.float32(math.pi / 180.0)
        horizontal = X[:, 3]
        vertical = X[:, 4]
        roads = X[:, 5]
        fire = X[:, 9]

        engineered = np.column_stack((
            np.sin(aspect),
            np.cos(aspect),
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
            np.hypot(horizontal, vertical),
            elevation - vertical,
            np.arctan2(vertical, horizontal + np.float32(1.0)),
            np.minimum(roads, fire),
            roads - fire,
            X[:, 6] - X[:, 8],
            X[:, 7] - (X[:, 6] + X[:, 8]) * np.float32(0.5),
        )).astype(np.float32, copy=False)

        wilderness = np.argmax(X[:, 10:14], axis=1).astype(np.float32)
        soil = np.argmax(X[:, 14:54], axis=1).astype(np.float32)
        wilderness[np.sum(X[:, 10:14], axis=1) == 0] = np.nan
        soil[np.sum(X[:, 14:54], axis=1) == 0] = np.nan

        histogram_features = np.column_stack((
            X[:, :10], wilderness, soil, engineered
        )).astype(np.float32, copy=False)
        forest_features = np.concatenate((X, engineered), axis=1)
        return histogram_features, forest_features

    @staticmethod
    def _probabilities(model, X):
        p = model.predict_proba(X)
        result = np.zeros((len(X), 7), dtype=np.float64)
        result[:, model.classes_.astype(np.int64)] = p
        return result

    @staticmethod
    def _histogram(seed, iterations, early_stopping):
        return HistGradientBoostingClassifier(
            learning_rate=0.065,
            max_iter=iterations,
            max_leaf_nodes=31,
            max_depth=None,
            min_samples_leaf=12,
            l2_regularization=1.0,
            max_bins=255,
            categorical_features=[10, 11],
            early_stopping=early_stopping,
            validation_fraction=0.12,
            n_iter_no_change=100,
            tol=1e-5,
            random_state=seed,
        )

    @staticmethod
    def _extra(seed, trees):
        return ExtraTreesClassifier(
            n_estimators=trees,
            max_features=0.9,
            min_samples_leaf=1,
            bootstrap=False,
            criterion="gini",
            n_jobs=1,
            random_state=seed,
        )

    @staticmethod
    def _forest(seed, trees):
        return RandomForestClassifier(
            n_estimators=trees,
            max_features=0.65,
            min_samples_leaf=1,
            bootstrap=True,
            criterion="gini",
            n_jobs=1,
            random_state=seed,
        )

    def fit(self, X_train, y_train, seed=0):
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        self.models = []

        y = np.asarray(y_train, dtype=np.int64)
        H, F = self._features(X_train)
        indices = np.arange(len(y))
        train, valid = train_test_split(
            indices,
            test_size=0.16,
            random_state=seed,
            stratify=y,
        )

        histogram = self._histogram(seed, 1800, True)
        histogram.fit(H[train], y[train])
        iterations = int(histogram.n_iter_)
        if hasattr(histogram, "validation_score_"):
            scores = histogram.validation_score_
            if len(scores) > 1:
                iterations = max(1, int(np.argmax(scores[1:])) + 1)
        p_histogram = self._probabilities(histogram, H[valid])
        del histogram

        extra = self._extra(seed + 17, 512)
        extra.fit(F[train], y[train])
        p_extra = self._probabilities(extra, F[valid])
        del extra

        forest = self._forest(seed + 31, 320)
        forest.fit(F[train], y[train])
        p_forest = self._probabilities(forest, F[valid])
        del forest

        targets = y[valid]
        rows = np.arange(len(targets))
        best_score = -np.inf
        best_weights = None

        for h in range(11):
            for e in range(11 - h):
                weights = np.array((h, e, 10 - h - e), dtype=np.float64) / 10.0
                p = (
                    weights[0] * p_histogram
                    + weights[1] * p_extra
                    + weights[2] * p_forest
                )
                accuracy = np.mean(np.argmax(p, axis=1) == targets)
                log_likelihood = np.mean(
                    np.log(np.maximum(p[rows, targets], 1e-15))
                )
                score = accuracy + 0.003 * log_likelihood
                if score > best_score:
                    best_score = score
                    best_weights = weights

        self.weights = best_weights
        del p_histogram, p_extra, p_forest

        if self.weights[0] > 0:
            full_iterations = min(2200, max(200, int(round(iterations * 1.12))))
            histogram = self._histogram(seed, full_iterations, False)
            histogram.fit(H, y)
            self.models.append((histogram, 0, float(self.weights[0])))

        if self.weights[1] > 0:
            extra = self._extra(seed + 17, 768)
            extra.fit(F, y)
            self.models.append((extra, 1, float(self.weights[1])))

        if self.weights[2] > 0:
            forest = self._forest(seed + 31, 448)
            forest.fit(F, y)
            self.models.append((forest, 1, float(self.weights[2])))

        return self

    def predict(self, X):
        H, F = self._features(X)
        if len(H) == 0:
            return np.empty(0, dtype=np.int64)
        features = (H, F)
        probabilities = np.zeros((len(H), 7), dtype=np.float64)
        for model, feature_index, weight in self.models:
            probabilities += weight * self._probabilities(
                model, features[feature_index]
            )
        return np.argmax(probabilities, axis=1).astype(np.int64)
