import time
import numpy as np
import torch
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.models = []
        self.weights = None
        self.classes_ = np.arange(7, dtype=np.int64)

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        horizontal = X[:, 3]
        vertical = X[:, 4]

        extra = np.column_stack((
            np.sin(aspect),
            np.cos(aspect),
            np.sin(slope) * np.sin(aspect),
            np.sin(slope) * np.cos(aspect),
            np.hypot(horizontal, vertical),
            np.arctan2(vertical, horizontal + np.float32(1.0)),
            X[:, 0] - vertical,
            X[:, 6] - X[:, 8],
        )).astype(np.float32)

        wilderness = np.argmax(X[:, 10:14], axis=1).astype(np.float32)
        soil = np.argmax(X[:, 14:54], axis=1).astype(np.float32)
        wilderness[np.sum(X[:, 10:14], axis=1) == 0] = np.nan
        soil[np.sum(X[:, 14:54], axis=1) == 0] = np.nan

        forest = np.ascontiguousarray(np.column_stack((X, extra)))
        hist = np.ascontiguousarray(
            np.column_stack((X[:, :10], extra, wilderness, soil)),
            dtype=np.float64,
        )
        return forest, hist

    @staticmethod
    def _svm_base(X):
        X = np.asarray(X, dtype=np.float32)
        angle = X[:, 1] * np.float32(np.pi / 180.0)
        indices = [0, 2, 3, 4, 5, 6, 7, 8, 9]
        return np.column_stack((
            X[:, indices],
            np.sin(angle),
            np.cos(angle),
        )).astype(np.float64)

    def _svm_features(self, X):
        X = np.asarray(X, dtype=np.float32)
        continuous = (self._svm_base(X) - self.svm_mean) / self.svm_scale
        return np.ascontiguousarray(
            np.column_stack((
                continuous,
                X[:, 10:14] * 1.25,
                X[:, 14:54] * 0.85,
            )),
            dtype=np.float64,
        )

    @staticmethod
    def _probabilities(model, X):
        p = model.predict_proba(X)
        if p.shape[1] == 7 and np.array_equal(model.classes_, np.arange(7)):
            return p
        result = np.zeros((len(X), 7), dtype=np.float64)
        result[:, np.asarray(model.classes_, dtype=np.int64)] = p
        return result

    @staticmethod
    def _blend_weights(predictions, y):
        probabilities = np.asarray(predictions, dtype=np.float64)
        rows = np.arange(len(y))
        true_probabilities = probabilities[:, rows, y]
        count = len(predictions)

        def objective(p):
            return -np.mean(np.log(np.maximum(p, 1e-12)))

        best_index = int(np.argmin([
            objective(p) for p in true_probabilities
        ]))
        weights = np.zeros(count, dtype=np.float64)
        weights[best_index] = 1.0
        current = true_probabilities[best_index].copy()

        for _ in range(60):
            best_loss = objective(current)
            best_update = None
            for j in range(count):
                for step in (0.02, 0.05, 0.10, 0.20):
                    candidate = (
                        (1.0 - step) * current
                        + step * true_probabilities[j]
                    )
                    loss = objective(candidate)
                    if loss < best_loss - 1e-8:
                        best_loss = loss
                        best_update = (j, step, candidate)
            if best_update is None:
                break
            j, step, current = best_update
            weights *= 1.0 - step
            weights[j] += step

        weights[weights < 0.025] = 0.0
        weights /= weights.sum()
        return weights

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)

        X = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64)
        self.models = []
        self.classes_ = np.unique(y)

        if len(self.classes_) == 1:
            self.constant_ = int(self.classes_[0])
            self.weights = np.empty(0, dtype=np.float64)
            return self
        self.constant_ = None

        indices = np.arange(len(y))
        train_indices, valid_indices = train_test_split(
            indices,
            test_size=0.18,
            random_state=seed,
            stratify=y,
        )
        forest, hist = self._features(X)
        yt = y[train_indices]
        yv = y[valid_indices]

        categorical = np.zeros(hist.shape[1], dtype=bool)
        categorical[-2:] = True

        specifications = [
            (
                "hist",
                dict(
                    learning_rate=0.065,
                    max_leaf_nodes=31,
                    min_samples_leaf=12,
                    l2_regularization=1.5,
                    max_features=1.0,
                    random_state=seed + 11,
                ),
            ),
            (
                "hist",
                dict(
                    learning_rate=0.055,
                    max_leaf_nodes=63,
                    min_samples_leaf=9,
                    l2_regularization=3.0,
                    max_features=0.85,
                    random_state=seed + 29,
                ),
            ),
            (
                "extra",
                dict(
                    n_estimators=480,
                    max_features=0.90,
                    min_samples_leaf=1,
                    criterion="entropy",
                    bootstrap=False,
                    n_jobs=1,
                    random_state=seed + 43,
                ),
            ),
            (
                "forest",
                dict(
                    n_estimators=400,
                    max_features=0.80,
                    min_samples_leaf=1,
                    criterion="entropy",
                    bootstrap=True,
                    max_samples=0.95,
                    n_jobs=1,
                    random_state=seed + 61,
                ),
            ),
        ]

        predictions = []
        fitted_specs = []

        for kind, parameters in specifications:
            if kind == "hist":
                model = HistGradientBoostingClassifier(
                    **parameters,
                    max_iter=1300,
                    categorical_features=categorical,
                    early_stopping=True,
                    n_iter_no_change=65,
                    tol=1e-5,
                )
                model.fit(
                    hist[train_indices],
                    yt,
                    X_val=hist[valid_indices],
                    y_val=yv,
                )
                predictions.append(
                    self._probabilities(model, hist[valid_indices])
                )
                full_parameters = dict(parameters)
                full_parameters["max_iter"] = int(model.n_iter_)
                fitted_specs.append((kind, full_parameters))
            else:
                constructor = (
                    ExtraTreesClassifier
                    if kind == "extra"
                    else RandomForestClassifier
                )
                model = constructor(**parameters)
                model.fit(forest[train_indices], yt)
                predictions.append(
                    self._probabilities(model, forest[valid_indices])
                )
                fitted_specs.append((kind, dict(parameters)))
            del model

        if time.monotonic() - started < 1600:
            base = self._svm_base(X[train_indices])
            self.svm_mean = base.mean(axis=0)
            self.svm_scale = base.std(axis=0)
            self.svm_scale[self.svm_scale < 1e-8] = 1.0

            svm_parameters = dict(
                C=32.0,
                gamma=0.075,
                kernel="rbf",
                probability=True,
                cache_size=512,
                tol=0.001,
                random_state=seed + 79,
            )
            model = SVC(**svm_parameters)
            model.fit(self._svm_features(X[train_indices]), yt)
            predictions.append(
                self._probabilities(
                    model, self._svm_features(X[valid_indices])
                )
            )
            fitted_specs.append(("svm", svm_parameters))
            del model

        weights = self._blend_weights(predictions, yv)
        del predictions

        retained_weights = []
        for weight, (kind, parameters) in zip(weights, fitted_specs):
            if weight == 0.0:
                continue

            if kind == "hist":
                model = HistGradientBoostingClassifier(
                    **parameters,
                    categorical_features=categorical,
                    early_stopping=False,
                )
                model.fit(hist, y)
            elif kind == "extra":
                model = ExtraTreesClassifier(**parameters)
                model.fit(forest, y)
            elif kind == "forest":
                model = RandomForestClassifier(**parameters)
                model.fit(forest, y)
            else:
                base = self._svm_base(X)
                self.svm_mean = base.mean(axis=0)
                self.svm_scale = base.std(axis=0)
                self.svm_scale[self.svm_scale < 1e-8] = 1.0
                model = SVC(**parameters)
                model.fit(self._svm_features(X), y)

            self.models.append((kind, model))
            retained_weights.append(weight)

        self.weights = np.asarray(retained_weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        if self.constant_ is not None:
            return np.full(len(X), self.constant_, dtype=np.int64)

        output = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 4096):
            stop = min(start + 4096, len(X))
            block = X[start:stop]
            forest, hist = self._features(block)
            probabilities = np.zeros((len(block), 7), dtype=np.float64)
            svm_features = None

            for weight, (kind, model) in zip(self.weights, self.models):
                if kind == "hist":
                    features = hist
                elif kind == "svm":
                    if svm_features is None:
                        svm_features = self._svm_features(block)
                    features = svm_features
                else:
                    features = forest
                probabilities += weight * self._probabilities(model, features)

            output[start:stop] = np.argmax(probabilities, axis=1)
        return output
