import numpy as np
import torch
from time import monotonic
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import train_test_split


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        horizontal = X[:, 3]
        vertical = X[:, 4]

        wilderness = np.where(
            X[:, 10:14].max(axis=1) > 0,
            X[:, 10:14].argmax(axis=1),
            4,
        )
        soil = np.where(
            X[:, 14:54].max(axis=1) > 0,
            X[:, 14:54].argmax(axis=1),
            40,
        )

        extra = np.column_stack(
            (
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                np.hypot(horizontal, vertical),
                X[:, 0] - vertical,
                horizontal + np.abs(vertical),
                X[:, 5] - X[:, 9],
                np.minimum(X[:, 5], X[:, 9]),
                wilderness,
                soil,
            )
        ).astype(np.float32, copy=False)
        return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

    @staticmethod
    def _probabilities(model, X, kind):
        Z = X if kind == "hist" else X[:, :-2]
        probabilities = model.predict_proba(Z)
        result = np.zeros((len(X), 7), dtype=np.float64)
        result[:, np.asarray(model.classes_, dtype=np.int64)] = probabilities
        return result

    @staticmethod
    def _choose_weights(probabilities, y):
        count = len(probabilities)
        rows = np.arange(len(y))
        best_key = None
        best_weights = None

        def consider(units):
            nonlocal best_key, best_weights
            weights = np.asarray(units, dtype=np.float64) / 10.0
            active = np.flatnonzero(weights)
            if len(active) > 3:
                return
            mixed = np.zeros_like(probabilities[0])
            for index in active:
                mixed += weights[index] * probabilities[index]
            errors = int(np.count_nonzero(mixed.argmax(axis=1) != y))
            loss = float(
                -np.log(np.maximum(mixed[rows, y], 1e-15)).mean()
            )
            key = (errors, loss, len(active))
            if best_key is None or key < best_key:
                best_key = key
                best_weights = weights

        def enumerate_units(prefix, remaining):
            if len(prefix) == count - 1:
                consider(prefix + [remaining])
                return
            for value in range(remaining + 1):
                enumerate_units(prefix + [value], remaining - value)

        enumerate_units([], 10)
        return best_weights

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        started = monotonic()
        self.models = []
        y = np.asarray(y_train, dtype=np.int64)
        X = self._features(X_train)

        train_indices, valid_indices = train_test_split(
            np.arange(len(y)),
            test_size=0.20,
            random_state=seed,
            stratify=y,
        )
        Xt, Xv = X[train_indices], X[valid_indices]
        yt, yv = y[train_indices], y[valid_indices]

        categorical = np.zeros(X.shape[1], dtype=bool)
        categorical[-2:] = True

        specifications = [
            (
                "hist",
                dict(
                    learning_rate=0.065,
                    max_iter=1600,
                    max_leaf_nodes=31,
                    min_samples_leaf=10,
                    l2_regularization=0.7,
                    max_bins=255,
                    categorical_features=categorical,
                    random_state=seed,
                ),
            ),
            (
                "hist",
                dict(
                    learning_rate=0.045,
                    max_iter=1600,
                    max_leaf_nodes=63,
                    min_samples_leaf=12,
                    l2_regularization=2.0,
                    max_bins=255,
                    categorical_features=categorical,
                    random_state=seed + 1,
                ),
            ),
            (
                "extra",
                dict(
                    n_estimators=512,
                    max_features=0.95,
                    min_samples_leaf=1,
                    bootstrap=False,
                    n_jobs=1,
                    random_state=seed + 2,
                ),
            ),
            (
                "forest",
                dict(
                    n_estimators=384,
                    max_features=0.8,
                    min_samples_leaf=1,
                    bootstrap=True,
                    n_jobs=1,
                    random_state=seed + 3,
                ),
            ),
        ]

        probabilities = []
        fitted_specs = []
        constructors = {
            "extra": ExtraTreesClassifier,
            "forest": RandomForestClassifier,
        }

        for kind, parameters in specifications:
            if fitted_specs and monotonic() - started > 1400:
                break

            parameters = dict(parameters)
            if kind == "hist":
                model = HistGradientBoostingClassifier(
                    **parameters,
                    early_stopping=True,
                    scoring="loss",
                    n_iter_no_change=100,
                    tol=1e-6,
                )
                model.fit(Xt, yt, X_val=Xv, y_val=yv)
                parameters["max_iter"] = min(
                    1800, max(100, int(model.n_iter_ * 1.10))
                )
            else:
                model = constructors[kind](**parameters)
                model.fit(Xt[:, :-2], yt)

            probabilities.append(self._probabilities(model, Xv, kind))
            fitted_specs.append((kind, parameters))
            del model

        weights = self._choose_weights(probabilities, yv)
        del probabilities, Xt, Xv

        active = np.flatnonzero(weights)
        self.weights = weights[active].copy()

        for index in active:
            kind, parameters = fitted_specs[index]
            if kind == "hist":
                model = HistGradientBoostingClassifier(
                    **parameters,
                    early_stopping=False,
                )
                model.fit(X, y)
            else:
                model = constructors[kind](**parameters)
                model.fit(X[:, :-2], y)
            self.models.append((kind, model))

        return self

    def predict(self, X):
        X = self._features(X)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 8192):
            stop = min(start + 8192, len(X))
            batch = X[start:stop]
            probabilities = np.zeros((len(batch), 7), dtype=np.float64)
            for weight, (kind, model) in zip(self.weights, self.models):
                probabilities += weight * self._probabilities(
                    model, batch, kind
                )
            result[start:stop] = probabilities.argmax(axis=1)
        return result
