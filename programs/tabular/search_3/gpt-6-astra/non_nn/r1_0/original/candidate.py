import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None

    @staticmethod
    def _tree_features(X):
        X = np.asarray(X, dtype=np.float32)
        horizontal = X[:, 3]
        vertical = X[:, 4]
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)

        extra = np.column_stack((
            np.hypot(horizontal, vertical),
            X[:, 0] - vertical,
            np.sin(aspect),
            np.cos(aspect),
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
            X[:, 5] + X[:, 9],
            np.abs(X[:, 5] - X[:, 9]),
            X[:, 6] - X[:, 8],
            X[:, 7] - 0.5 * (X[:, 6] + X[:, 8]),
        ))
        return np.ascontiguousarray(
            np.concatenate((X, extra), axis=1), dtype=np.float32
        )

    def _svm_features(self, X, fit=False):
        X = np.asarray(X, dtype=np.float32)
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        numeric = np.column_stack((
            X[:, 0],
            X[:, 2:10],
            np.hypot(X[:, 3], X[:, 4]),
            X[:, 0] - X[:, 4],
        ))
        if fit:
            self.scaler = StandardScaler()
            numeric = self.scaler.fit_transform(numeric)
        else:
            numeric = self.scaler.transform(numeric)

        return np.ascontiguousarray(np.column_stack((
            numeric,
            0.65 * np.sin(aspect),
            0.65 * np.cos(aspect),
            1.25 * X[:, 10:14],
            1.10 * X[:, 14:54],
        )), dtype=np.float64)

    @staticmethod
    def _aligned_probability(model, X):
        prediction = model.predict_proba(X)
        result = np.zeros((len(X), 7), dtype=np.float64)
        result[:, np.asarray(model.classes_, dtype=np.int64)] = prediction
        return result

    @staticmethod
    def _select_weights(probabilities, labels):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        rows = np.arange(len(labels))
        best_loss = np.inf
        best_weights = None

        # Search a small simplex directly, without differentiable optimization.
        denominator = 12
        for a in range(denominator + 1):
            for b in range(denominator - a + 1):
                for c in range(denominator - a - b + 1):
                    d = denominator - a - b - c
                    weights = np.array([a, b, c, d], dtype=np.float64)
                    weights /= denominator
                    combined = np.einsum(
                        "m,mnk->nk", weights, probabilities, optimize=False
                    )
                    loss = -np.mean(np.log(
                        np.maximum(combined[rows, labels], 1e-12)
                    ))
                    if loss < best_loss:
                        best_loss = loss
                        best_weights = weights

        # Mild shrinkage reduces sensitivity to a single validation split.
        return 0.85 * best_weights + 0.15 * np.array(
            [0.30, 0.25, 0.25, 0.20], dtype=np.float64
        )

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        self.models = []

        train_indices, valid_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.17,
            stratify=y,
            random_state=seed,
        )

        tree_X = self._tree_features(X)
        train_tree = tree_X[train_indices]
        valid_tree = tree_X[valid_indices]
        train_y = y[train_indices]
        valid_y = y[valid_indices]

        specifications = (
            dict(
                learning_rate=0.055,
                max_leaf_nodes=31,
                min_samples_leaf=12,
                l2_regularization=1.5,
                max_bins=255,
            ),
            dict(
                learning_rate=0.045,
                max_leaf_nodes=63,
                min_samples_leaf=9,
                l2_regularization=3.0,
                max_bins=255,
            ),
        )

        validation_probabilities = []
        iteration_counts = []

        for index, specification in enumerate(specifications):
            model = HistGradientBoostingClassifier(
                **specification,
                max_iter=1800,
                early_stopping=True,
                n_iter_no_change=100,
                tol=1e-5,
                random_state=seed + index,
            )
            model.fit(
                train_tree,
                train_y,
                X_val=valid_tree,
                y_val=valid_y,
            )
            validation_probabilities.append(
                self._aligned_probability(model, valid_tree)
            )

            scores = np.asarray(model.validation_score_)
            if len(scores) > 1:
                best_iteration = int(np.argmax(scores[1:]) + 1)
            else:
                best_iteration = int(model.n_iter_)
            iteration_counts.append(max(100, best_iteration))
            del model

        forest_parameters = dict(
            n_estimators=448,
            max_features=0.85,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 17,
        )
        forest = ExtraTreesClassifier(**forest_parameters)
        forest.fit(train_tree, train_y)
        validation_probabilities.append(
            self._aligned_probability(forest, valid_tree)
        )
        del forest

        train_svm = self._svm_features(X[train_indices], fit=True)
        valid_svm = self._svm_features(X[valid_indices])
        svm_parameters = dict(
            C=32.0,
            gamma=0.075,
            kernel="rbf",
            probability=True,
            cache_size=512,
            tol=1e-3,
            random_state=seed,
        )
        svm = SVC(**svm_parameters)
        svm.fit(train_svm, train_y)
        validation_probabilities.append(
            self._aligned_probability(svm, valid_svm)
        )
        del svm, train_svm, valid_svm

        self.weights = self._select_weights(
            validation_probabilities, valid_y
        )

        del validation_probabilities, train_tree, valid_tree

        for index, specification in enumerate(specifications):
            model = HistGradientBoostingClassifier(
                **specification,
                max_iter=min(
                    2100, int(np.ceil(iteration_counts[index] * 1.10))
                ),
                early_stopping=False,
                random_state=seed + index,
            )
            model.fit(tree_X, y)
            self.models.append(model)

        forest = ExtraTreesClassifier(**forest_parameters)
        forest.fit(tree_X, y)
        self.models.append(forest)

        svm_X = self._svm_features(X, fit=True)
        svm = SVC(**svm_parameters)
        svm.fit(svm_X, y)
        self.models.append(svm)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 2048):
            end = min(start + 2048, len(X))
            batch = X[start:end]
            tree_X = self._tree_features(batch)
            probabilities = np.zeros((len(batch), 7), dtype=np.float64)

            for index in range(3):
                probabilities += self.weights[index] * (
                    self._aligned_probability(self.models[index], tree_X)
                )

            svm_X = self._svm_features(batch)
            probabilities += self.weights[3] * (
                self._aligned_probability(self.models[3], svm_X)
            )
            labels[start:end] = np.argmax(probabilities, axis=1)

        return labels
