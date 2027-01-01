import numpy as np
import torch
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split


class Classifier:
    def __init__(self):
        self.models_ = []
        self.weights_ = None

    def _features(self, X):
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

        sin_aspect = np.sin(aspect)
        cos_aspect = np.cos(aspect)
        sin_slope = np.sin(slope)

        wilderness = np.argmax(X[:, 10:14], axis=1).astype(np.float32)
        soil = np.argmax(X[:, 14:54], axis=1).astype(np.float32)

        extra = np.column_stack(
            (
                sin_aspect,
                cos_aspect,
                sin_slope * sin_aspect,
                sin_slope * cos_aspect,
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
                wilderness,
                soil,
            )
        ).astype(np.float32, copy=False)

        return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

    def _make_model(self, index, seed, iterations=None):
        if index < 3:
            settings = (
                (31, 0.060, 15, 1.5),
                (63, 0.045, 12, 3.0),
                (23, 0.075, 20, 0.5),
            )
            leaves, rate, minimum, regularization = settings[index]
            return HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=rate,
                max_iter=1600 if iterations is None else iterations,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                l2_regularization=regularization,
                max_bins=255,
                categorical_features=[72, 73] if index != 2 else None,
                early_stopping=iterations is None,
                scoring="loss",
                n_iter_no_change=90,
                tol=0.00002,
                random_state=seed + 101 * index,
            )

        if index == 3:
            return ExtraTreesClassifier(
                n_estimators=800,
                max_features=0.85,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 303,
            )

        return RandomForestClassifier(
            n_estimators=600,
            max_features=0.65,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=True,
            n_jobs=1,
            random_state=seed + 404,
        )

    @staticmethod
    def _choose_weights(probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = probabilities.shape[0]
        rows = np.arange(len(y))

        def score(p):
            accuracy = np.mean(np.argmax(p, axis=1) == y)
            likelihood = np.mean(np.log(np.maximum(p[rows, y], 1e-15)))
            return float(accuracy + 0.025 * likelihood)

        starts = [np.full(count, 1.0 / count)]
        starts.extend(np.eye(count))
        best_score = -np.inf
        best_weights = None

        for start in starts:
            weights = start.copy()
            prediction = np.tensordot(weights, probabilities, axes=(0, 0))
            current_score = score(prediction)

            for step in (0.20, 0.10, 0.05):
                for _ in range(12):
                    candidate_score = current_score
                    candidate_move = None

                    for source in range(count):
                        if weights[source] < step - 1e-10:
                            continue
                        for destination in range(count):
                            if source == destination:
                                continue
                            proposed = prediction + step * (
                                probabilities[destination] - probabilities[source]
                            )
                            value = score(proposed)
                            if value > candidate_score + 1e-12:
                                candidate_score = value
                                candidate_move = (source, destination)

                    if candidate_move is None:
                        break

                    source, destination = candidate_move
                    weights[source] -= step
                    weights[destination] += step
                    prediction += step * (
                        probabilities[destination] - probabilities[source]
                    )
                    current_score = candidate_score

            if current_score > best_score:
                best_score = current_score
                best_weights = weights.copy()

        best_weights[best_weights < 1e-8] = 0.0
        return best_weights / best_weights.sum()

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.models_ = []

        X = self._features(X_train)
        y_original = np.asarray(y_train, dtype=np.int64)
        self.classes_, y = np.unique(y_original, return_inverse=True)

        if len(self.classes_) == 1:
            self.weights_ = np.empty(0, dtype=np.float64)
            return self

        indices = np.arange(len(y))
        training, validation = train_test_split(
            indices,
            test_size=0.18,
            stratify=y,
            random_state=seed,
        )
        X_training = X[training]
        X_validation = X[validation]
        y_training = y[training]
        y_validation = y[validation]

        validation_predictions = []
        iteration_counts = []

        for index in range(5):
            model = self._make_model(index, seed)
            if index < 3:
                model.fit(
                    X_training,
                    y_training,
                    X_val=X_validation,
                    y_val=y_validation,
                )
                scores = np.asarray(model.validation_score_, dtype=np.float64)
                best_iteration = max(1, int(np.argmax(scores)))
                iteration_counts.append(
                    min(1800, max(100, int(round(best_iteration * 1.12))))
                )
            else:
                model.fit(X_training, y_training)
                iteration_counts.append(None)

            validation_predictions.append(model.predict_proba(X_validation))
            del model

        weights = self._choose_weights(validation_predictions, y_validation)
        del validation_predictions
        del X_training, X_validation

        retained_weights = []
        for index, weight in enumerate(weights):
            if weight <= 0.0:
                continue
            model = self._make_model(index, seed, iteration_counts[index])
            model.fit(X, y)
            self.models_.append(model)
            retained_weights.append(weight)

        self.weights_ = np.asarray(retained_weights, dtype=np.float64)
        self.weights_ /= self.weights_.sum()
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(len(X), self.classes_[0], dtype=np.int64)

        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 8192):
            stop = min(start + 8192, len(X))
            features = self._features(X[start:stop])
            probabilities = np.zeros(
                (stop - start, len(self.classes_)), dtype=np.float64
            )
            for weight, model in zip(self.weights_, self.models_):
                probabilities += weight * model.predict_proba(features)
            result[start:stop] = self.classes_[
                np.argmax(probabilities, axis=1)
            ]
        return result
