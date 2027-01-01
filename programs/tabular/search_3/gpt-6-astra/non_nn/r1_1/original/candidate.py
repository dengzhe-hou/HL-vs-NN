import numpy as np
import torch
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = np.array([0.35, 0.30, 0.25, 0.10], dtype=np.float64)

    @staticmethod
    def _features(X, categorical=False):
        X = np.asarray(X, dtype=np.float32)
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)

        extra = np.empty((X.shape[0], 8), dtype=np.float32)
        extra[:, 0] = np.sin(aspect)
        extra[:, 1] = np.cos(aspect)
        extra[:, 2] = np.sin(slope) * extra[:, 0]
        extra[:, 3] = np.sin(slope) * extra[:, 1]
        extra[:, 4] = X[:, 0] - X[:, 4]
        extra[:, 5] = np.hypot(X[:, 3], X[:, 4])
        extra[:, 6] = X[:, 6] - X[:, 8]
        extra[:, 7] = X[:, 6] + X[:, 7] + X[:, 8]

        if not categorical:
            return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

        categories = np.empty((X.shape[0], 2), dtype=np.float32)
        wilderness = X[:, 10:14]
        soil = X[:, 14:54]
        categories[:, 0] = np.argmax(wilderness, axis=1)
        categories[:, 1] = np.argmax(soil, axis=1)
        categories[np.max(wilderness, axis=1) <= 0, 0] = 4
        categories[np.max(soil, axis=1) <= 0, 1] = 40

        return np.ascontiguousarray(
            np.concatenate((X, extra, categories), axis=1)
        )

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)
        self.models = []

        tree_X = self._features(X_train)
        hist_X = self._features(X_train, categorical=True)
        categorical_mask = np.zeros(hist_X.shape[1], dtype=bool)
        categorical_mask[-2:] = True

        configurations = (
            dict(
                learning_rate=0.065,
                max_leaf_nodes=31,
                min_samples_leaf=15,
                l2_regularization=2.0,
                max_iter=1600,
            ),
            dict(
                learning_rate=0.045,
                max_leaf_nodes=63,
                min_samples_leaf=12,
                l2_regularization=6.0,
                max_iter=1800,
            ),
        )

        for i, configuration in enumerate(configurations):
            parameters = dict(
                loss="log_loss",
                max_bins=255,
                categorical_features=categorical_mask,
                random_state=int(seed) + 101 * i,
                **configuration,
            )
            pilot = HistGradientBoostingClassifier(
                early_stopping=True,
                validation_fraction=0.14,
                scoring="loss",
                n_iter_no_change=90,
                tol=1e-6,
                **parameters,
            )
            pilot.fit(hist_X, y)

            scores = np.asarray(pilot.validation_score_)
            if scores.size > 1:
                best_iteration = max(1, int(np.argmax(scores[1:])) + 1)
            else:
                best_iteration = int(pilot.n_iter_)

            parameters["max_iter"] = min(
                configuration["max_iter"],
                max(150, int(np.ceil(best_iteration * 1.10))),
            )
            del pilot

            model = HistGradientBoostingClassifier(
                early_stopping=False,
                **parameters,
            )
            model.fit(hist_X, y)
            self.models.append((model, True))

        extra_trees = ExtraTreesClassifier(
            n_estimators=384,
            criterion="gini",
            max_features=0.90,
            min_samples_leaf=1,
            bootstrap=False,
            n_jobs=1,
            random_state=int(seed) + 307,
        )
        extra_trees.fit(tree_X, y)
        self.models.append((extra_trees, False))

        forest = RandomForestClassifier(
            n_estimators=256,
            criterion="gini",
            max_features=0.75,
            min_samples_leaf=1,
            bootstrap=True,
            max_samples=0.90,
            n_jobs=1,
            random_state=int(seed) + 509,
        )
        forest.fit(tree_X, y)
        self.models.append((forest, False))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.int64)

        labels = np.empty(X.shape[0], dtype=np.int64)
        for start in range(0, X.shape[0], 8192):
            stop = min(start + 8192, X.shape[0])
            block = X[start:stop]
            tree_X = self._features(block)
            hist_X = self._features(block, categorical=True)
            probabilities = np.zeros(
                (stop - start, self.classes_.size), dtype=np.float64
            )

            for weight, (model, categorical) in zip(self.weights, self.models):
                features = hist_X if categorical else tree_X
                probabilities += weight * model.predict_proba(features)

            labels[start:stop] = self.classes_[
                np.argmax(probabilities, axis=1)
            ]

        return labels
