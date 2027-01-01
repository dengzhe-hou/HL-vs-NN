import math
import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None
        self.classes_ = np.arange(7, dtype=np.int64)

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        angle = X[:, 1] * np.float32(math.pi / 180.0)
        slope = X[:, 2] * np.float32(math.pi / 180.0)
        horizontal_water = X[:, 3]
        vertical_water = X[:, 4]
        shade = X[:, 6:9]

        extra = np.column_stack((
            np.sin(angle),
            np.cos(angle),
            np.sin(slope) * np.sin(angle),
            np.sin(slope) * np.cos(angle),
            np.hypot(horizontal_water, vertical_water),
            np.arctan2(vertical_water, horizontal_water + 1.0),
            X[:, 0] - vertical_water,
            shade.mean(axis=1),
            shade.max(axis=1) - shade.min(axis=1),
            shade[:, 0] - shade[:, 2],
            np.log1p(np.maximum(horizontal_water, 0.0)),
            np.log1p(np.maximum(X[:, 5], 0.0)),
            np.log1p(np.maximum(X[:, 9], 0.0)),
        ))
        return np.ascontiguousarray(
            np.concatenate((X, extra), axis=1), dtype=np.float32
        )

    @staticmethod
    def _local_features(X):
        X = np.asarray(X, dtype=np.float32)
        angle = X[:, 1] * np.float32(math.pi / 180.0)
        continuous = np.column_stack((
            X[:, 0] / 180.0,
            np.sin(angle) * 0.30,
            np.cos(angle) * 0.30,
            X[:, 2] / 35.0,
            X[:, 3] / 450.0,
            X[:, 4] / 180.0,
            X[:, 5] / 1400.0,
            X[:, 6] / 160.0,
            X[:, 7] / 160.0,
            X[:, 8] / 160.0,
            X[:, 9] / 1400.0,
        ))
        return np.ascontiguousarray(
            np.concatenate((
                continuous,
                X[:, 10:14] * 0.65,
                X[:, 14:54] * 0.50,
            ), axis=1),
            dtype=np.float64,
        )

    @staticmethod
    def _local_proba(tree, labels, features):
        result = np.empty((len(features), 7), dtype=np.float64)
        k = min(11, len(labels))
        for start in range(0, len(features), 512):
            stop = min(start + 512, len(features))
            distance, indices = tree.query(
                features[start:stop], k=k, workers=1
            )
            if k == 1:
                distance = distance[:, None]
                indices = indices[:, None]
            weights = 1.0 / np.maximum(distance, 1e-8) ** 2
            probabilities = np.zeros((stop - start, 7), dtype=np.float64)
            neighbor_labels = labels[indices]
            for category in range(7):
                probabilities[:, category] = np.sum(
                    weights * (neighbor_labels == category), axis=1
                )
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            result[start:stop] = probabilities
        return result

    @staticmethod
    def _aligned_proba(model, X):
        probabilities = model.predict_proba(X)
        if np.array_equal(model.classes_, np.arange(7)):
            return probabilities
        result = np.zeros((len(X), 7), dtype=np.float64)
        result[:, model.classes_.astype(np.int64)] = probabilities
        return result

    @staticmethod
    def _choose_weights(predictions, labels):
        best_key = None
        best_weights = None
        for a in range(11):
            for b in range(11 - a):
                for c in range(11 - a - b):
                    d = 10 - a - b - c
                    weights = np.array([a, b, c, d], dtype=np.float64) / 10.0
                    probabilities = sum(
                        w * p for w, p in zip(weights, predictions) if w
                    )
                    correct = np.count_nonzero(
                        probabilities.argmax(axis=1) == labels
                    )
                    loss = -np.log(np.maximum(
                        probabilities[np.arange(len(labels)), labels], 1e-15
                    )).mean()
                    key = (correct, -loss)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_weights = weights
        return best_weights

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        X_train = np.asarray(X_train, dtype=np.float32)
        labels = np.asarray(y_train, dtype=np.int64)
        self.models = []

        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X_train)
            local_features = self._local_features(X_train)
            train_indices, validation_indices = train_test_split(
                np.arange(len(labels)),
                test_size=0.18,
                random_state=seed,
                stratify=labels,
            )
            train_X = features[train_indices]
            validation_X = features[validation_indices]
            train_y = labels[train_indices]
            validation_y = labels[validation_indices]

            configurations = [
                dict(
                    learning_rate=0.065,
                    max_leaf_nodes=31,
                    min_samples_leaf=10,
                    l2_regularization=1.5,
                    max_iter=1100,
                ),
                dict(
                    learning_rate=0.085,
                    max_leaf_nodes=63,
                    min_samples_leaf=7,
                    l2_regularization=3.0,
                    max_iter=850,
                ),
            ]
            validation_predictions = []
            iteration_counts = []

            for index, configuration in enumerate(configurations):
                model = HistGradientBoostingClassifier(
                    **configuration,
                    max_bins=255,
                    early_stopping=True,
                    scoring="loss",
                    n_iter_no_change=65,
                    tol=1e-6,
                    random_state=seed + index,
                )
                model.fit(
                    train_X,
                    train_y,
                    X_val=validation_X,
                    y_val=validation_y,
                )
                iteration_counts.append(model.n_iter_)
                validation_predictions.append(
                    self._aligned_proba(model, validation_X)
                )

            forest_parameters = dict(
                n_estimators=640,
                max_features=0.85,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 17,
            )
            forest = ExtraTreesClassifier(**forest_parameters)
            forest.fit(train_X, train_y)
            validation_predictions.append(
                self._aligned_proba(forest, validation_X)
            )

            local_tree = cKDTree(
                local_features[train_indices],
                leafsize=32,
                compact_nodes=True,
                balanced_tree=True,
            )
            validation_predictions.append(self._local_proba(
                local_tree,
                train_y,
                local_features[validation_indices],
            ))
            self.weights = self._choose_weights(
                validation_predictions, validation_y
            )

            del forest, model, local_tree
            del validation_predictions, train_X, validation_X

            for index, configuration in enumerate(configurations):
                if self.weights[index] == 0:
                    self.models.append(None)
                    continue
                final_configuration = dict(configuration)
                final_configuration["max_iter"] = iteration_counts[index]
                model = HistGradientBoostingClassifier(
                    **final_configuration,
                    max_bins=255,
                    early_stopping=False,
                    random_state=seed + index,
                )
                model.fit(features, labels)
                self.models.append(model)

            if self.weights[2] > 0:
                forest = ExtraTreesClassifier(**forest_parameters)
                forest.fit(features, labels)
                self.models.append(forest)
            else:
                self.models.append(None)

            if self.weights[3] > 0:
                self.local_tree = cKDTree(
                    local_features,
                    leafsize=32,
                    compact_nodes=True,
                    balanced_tree=True,
                    copy_data=True,
                )
                self.local_labels = labels.copy()
            else:
                self.local_tree = None
                self.local_labels = None

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X)
            probabilities = np.zeros((len(X), 7), dtype=np.float64)
            for weight, model in zip(self.weights[:3], self.models):
                if model is not None:
                    probabilities += weight * self._aligned_proba(
                        model, features
                    )

            if self.local_tree is not None:
                probabilities += self.weights[3] * self._local_proba(
                    self.local_tree,
                    self.local_labels,
                    self._local_features(X),
                )

            return probabilities.argmax(axis=1).astype(np.int64)
