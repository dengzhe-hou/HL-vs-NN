import time
import numpy as np
import torch

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.models_ = []
        self.weights_ = None

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        elevation = X[:, 0]
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        horizontal = X[:, 3]
        vertical = X[:, 4]
        road = X[:, 5]
        fire = X[:, 9]

        sa = np.sin(aspect)
        ca = np.cos(aspect)
        ss = np.sin(slope)

        extra = np.column_stack(
            (
                sa,
                ca,
                ss * sa,
                ss * ca,
                np.cos(slope),
                np.hypot(horizontal, vertical),
                elevation - vertical,
                elevation + vertical,
                np.abs(vertical),
                vertical / (horizontal + np.float32(1.0)),
                road - fire,
                road + fire,
                np.minimum(road, fire),
                np.maximum(road, fire),
                horizontal - road,
                horizontal - fire,
                X[:, 6] - X[:, 8],
                X[:, 6] + X[:, 8] - np.float32(2.0) * X[:, 7],
                np.argmax(X[:, 10:14], axis=1),
                np.argmax(X[:, 14:54], axis=1),
            )
        ).astype(np.float32, copy=False)

        return np.ascontiguousarray(np.column_stack((X, extra)))

    @staticmethod
    def _kernel_features(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        numeric = np.column_stack(
            (
                X[:, 0],
                X[:, 2:10],
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                X[:, 0] - X[:, 4],
            )
        )
        return np.asarray(numeric, dtype=np.float64)

    def _make_model(self, index, seed, iterations=None):
        if index < 3:
            configurations = (
                (31, 0.060, 15, 1.5),
                (63, 0.045, 12, 3.0),
                (23, 0.075, 20, 0.5),
            )
            leaves, rate, minimum, regularization = configurations[index]
            return HistGradientBoostingClassifier(
                learning_rate=rate,
                max_iter=128,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                l2_regularization=regularization,
                max_bins=255,
                categorical_features=[72, 73] if index != 2 else None,
                early_stopping=iterations is None,
                scoring="loss",
                n_iter_no_change=80,
                tol=0.00002,
                warm_start=True,
                random_state=seed + 101 * index,
            )

        if index == 3:
            return ExtraTreesClassifier(
                n_estimators=64,
                max_features=0.85,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=False,
                warm_start=True,
                n_jobs=1,
                random_state=seed + 303,
            )

        if index == 4:
            return RandomForestClassifier(
                n_estimators=64,
                max_features=0.65,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=True,
                warm_start=True,
                n_jobs=1,
                random_state=seed + 404,
            )

        if index == 5:
            return ExtraTreesClassifier(
                n_estimators=64,
                max_features=1.0,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=False,
                warm_start=True,
                n_jobs=1,
                random_state=seed + 505,
            )

        C, gamma = ((32.0, 0.075), (64.0, 0.18))[index - 6]
        return SVC(
            C=C,
            gamma=gamma,
            kernel="rbf",
            probability=True,
            cache_size=512,
            tol=0.001,
            random_state=seed + 101 * index,
        )

    @staticmethod
    def _fit_trees(model, index, X, y, deadline, target, validation=None):
        completed = 0
        last_duration = 0.0
        step = 96 if index < 3 else 64

        while completed < target:
            if completed and time.monotonic() + 1.2 * last_duration >= deadline:
                break

            next_count = min(target, completed + step)
            started = time.monotonic()

            if index < 3:
                model.set_params(max_iter=next_count)
                if validation is None:
                    model.fit(X, y)
                else:
                    model.fit(
                        X,
                        y,
                        X_val=validation[0],
                        y_val=validation[1],
                    )
                actual = int(model.n_iter_)
            else:
                model.set_params(n_estimators=next_count)
                model.fit(X, y)
                actual = len(model.estimators_)

            last_duration = time.monotonic() - started
            completed = actual

            if actual < next_count:
                break

        return completed

    @staticmethod
    def _choose_weights(probabilities, y):
        p = np.asarray(probabilities, dtype=np.float64)
        count = len(p)
        rows = np.arange(len(y))

        def objective(q):
            accuracy = np.mean(np.argmax(q, axis=1) == y)
            log_likelihood = np.mean(np.log(np.maximum(q[rows, y], 1e-12)))
            return float(accuracy + 0.02 * log_likelihood)

        individual = np.array([objective(q) for q in p])
        starts = [np.full(count, 1.0 / count)]
        starts.extend(np.eye(count)[np.argsort(individual)[-min(4, count):]])

        best_score = -np.inf
        best_weights = None

        for start in starts:
            weights = start.copy()
            prediction = np.einsum("m,mnk->nk", weights, p)
            current = objective(prediction)

            for step in (0.20, 0.10, 0.05):
                for _ in range(10):
                    move = None
                    move_score = current

                    for source in range(count):
                        if weights[source] + 1e-12 < step:
                            continue
                        for destination in range(count):
                            if source == destination:
                                continue

                            candidate = prediction + step * (
                                p[destination] - p[source]
                            )
                            value = objective(candidate)
                            if value > move_score + 1e-12:
                                move_score = value
                                move = source, destination

                    if move is None:
                        break

                    source, destination = move
                    weights[source] -= step
                    weights[destination] += step
                    prediction += step * (p[destination] - p[source])
                    current = move_score

            if current > best_score:
                best_score = current
                best_weights = weights.copy()

        best_weights[best_weights < 0.02] = 0.0
        best_weights /= best_weights.sum()

        active = best_weights > 0
        best_weights[active] = (
            0.97 * best_weights[active] + 0.03 / np.count_nonzero(active)
        )
        return best_weights

    def _prepare_kernel(self, X, fit=False):
        numeric = self._kernel_features(X)
        if fit:
            self.scaler_ = StandardScaler()
            numeric = self.scaler_.fit_transform(numeric)
        else:
            numeric = self.scaler_.transform(numeric)

        numeric[:, 0] *= 1.6
        numeric[:, 13] *= 0.7

        indicators = np.asarray(X[:, 10:54], dtype=np.float64).copy()
        indicators[:, :4] *= 1.5
        indicators[:, 4:] *= 1.2

        return np.ascontiguousarray(np.column_stack((numeric, indicators)))

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            return self._fit(X_train, y_train, seed)

    def _fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4070.0
        selection_deadline = started + 1850.0

        self.models_ = []
        raw = np.asarray(X_train, dtype=np.float32)
        self.classes_, y = np.unique(
            np.asarray(y_train, dtype=np.int64), return_inverse=True
        )

        if len(self.classes_) == 1:
            self.weights_ = np.empty(0, dtype=np.float64)
            return self

        features = self._features(raw)
        training, validation = train_test_split(
            np.arange(len(y)),
            test_size=0.18,
            stratify=y,
            random_state=seed,
        )

        train_X = features[training]
        validation_X = features[validation]
        train_y = y[training]
        validation_y = y[validation]

        candidate_indices = []
        probabilities = []
        iteration_counts = []
        targets = (1500, 1500, 1500, 640, 448, 640)

        kernel_training = None
        kernel_validation = None

        # Fit the strongest complementary tree families before additional variants.
        order = (0, 3, 1, 5, 2, 4, 6, 7)

        for position, index in enumerate(order):
            now = time.monotonic()
            if position and now >= selection_deadline - 30.0:
                break

            model = self._make_model(index, seed)

            if index < 6:
                remaining = len(order) - position
                allowance = max(
                    90.0,
                    (selection_deadline - now) / max(1, remaining) * 1.8,
                )
                model_deadline = min(selection_deadline, now + allowance)

                count = self._fit_trees(
                    model,
                    index,
                    train_X,
                    train_y,
                    model_deadline,
                    targets[index],
                    validation=(validation_X, validation_y) if index < 3 else None,
                )
                prediction = model.predict_proba(validation_X)

                if index < 3:
                    scores = np.asarray(model.validation_score_, dtype=np.float64)
                    best = max(1, int(np.argmax(scores)))
                    refit_count = min(1700, max(96, int(round(best * 1.10))))
                else:
                    refit_count = count
            else:
                if kernel_training is None:
                    kernel_training = self._prepare_kernel(raw[training], fit=True)
                    kernel_validation = self._prepare_kernel(raw[validation])

                model.fit(kernel_training, train_y)
                prediction = model.predict_proba(kernel_validation)
                refit_count = None

            candidate_indices.append(index)
            probabilities.append(prediction)
            iteration_counts.append(refit_count)
            del model

        weights = self._choose_weights(probabilities, validation_y)

        del probabilities, train_X, validation_X
        del kernel_training, kernel_validation

        selected = [
            (index, float(weight), iterations)
            for index, weight, iterations in zip(
                candidate_indices, weights, iteration_counts
            )
            if weight > 0.0
        ]
        selected.sort(key=lambda item: -item[1])

        kernel_all = None
        retained_weights = []

        for position, (index, weight, iterations) in enumerate(selected):
            model = self._make_model(index, seed, iterations=iterations)

            if index < 6:
                remaining = len(selected) - position
                now = time.monotonic()
                model_deadline = now + max(1.0, deadline - now) / remaining

                self._fit_trees(
                    model,
                    index,
                    features,
                    y,
                    model_deadline,
                    iterations,
                )
            else:
                if kernel_all is None:
                    kernel_all = self._prepare_kernel(raw, fit=True)
                model.fit(kernel_all, y)

            self.models_.append((index, model))
            retained_weights.append(weight)

        self.weights_ = np.asarray(retained_weights, dtype=np.float64)
        self.weights_ /= self.weights_.sum()
        self.has_kernel_ = any(index >= 6 for index, _ in self.models_)
        self.has_trees_ = any(index < 6 for index, _ in self.models_)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        if len(self.classes_) == 1:
            return np.full(len(X), self.classes_[0], dtype=np.int64)

        with _get_threadpool_controller().limit(limits=1):
            result = np.empty(len(X), dtype=np.int64)

            for start in range(0, len(X), 2048):
                stop = min(start + 2048, len(X))
                raw = X[start:stop]
                features = self._features(raw) if self.has_trees_ else None
                kernel = self._prepare_kernel(raw) if self.has_kernel_ else None

                probabilities = np.zeros(
                    (len(raw), len(self.classes_)), dtype=np.float64
                )

                for weight, (index, model) in zip(self.weights_, self.models_):
                    data = features if index < 6 else kernel
                    probabilities += weight * model.predict_proba(data)

                result[start:stop] = self.classes_[
                    np.argmax(probabilities, axis=1)
                ]

            return result
