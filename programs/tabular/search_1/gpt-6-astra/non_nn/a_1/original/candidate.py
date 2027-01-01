import time
import numpy as np
import torch

from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class Classifier:
    def __init__(self):
        self.models_ = []
        self.weights_ = None

    @staticmethod
    def _array(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X

    @staticmethod
    def _features(X):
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

        extra = np.column_stack((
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
            horizontal + road,
            horizontal + fire,
            np.hypot(road, horizontal),
            np.hypot(fire, horizontal),
            np.sqrt(np.maximum(horizontal, 0)),
            np.sqrt(np.maximum(road, 0)),
            np.sqrt(np.maximum(fire, 0)),
            np.sign(vertical) * np.sqrt(np.abs(vertical)),
            X[:, 6] + X[:, 7] + X[:, 8],
            X[:, 6] - X[:, 7],
            X[:, 7] - X[:, 8],
            np.minimum(np.minimum(horizontal, road), fire),
        )).astype(np.float32, copy=False)
        return np.ascontiguousarray(np.concatenate((X, extra), axis=1))

    @staticmethod
    def _kernel_numeric(X):
        aspect = X[:, 1] * np.float32(np.pi / 180.0)
        slope = X[:, 2] * np.float32(np.pi / 180.0)
        return np.column_stack((
            X[:, 0],
            X[:, 2],
            X[:, 3],
            X[:, 4],
            X[:, 5],
            X[:, 6],
            X[:, 7],
            X[:, 8],
            X[:, 9],
            X[:, 0] - X[:, 4],
            np.sin(aspect) * np.sin(slope),
            np.cos(aspect) * np.sin(slope),
        )).astype(np.float64)

    def _kernel_features(self, X, scaler):
        numeric = scaler.transform(self._kernel_numeric(X))
        numeric[:, 9] *= 0.5
        numeric[:, 10:12] *= 0.5
        return np.ascontiguousarray(np.concatenate((
            numeric,
            X[:, 10:14].astype(np.float64) * 1.5,
            X[:, 14:54].astype(np.float64) * 0.8,
        ), axis=1))

    @staticmethod
    def _make_model(index, seed, iterations=None):
        if index < 2:
            leaves, rate, minimum, regularization = (
                (31, 0.065, 12, 1.5),
                (63, 0.050, 10, 3.0),
            )[index]
            return HistGradientBoostingClassifier(
                learning_rate=rate,
                max_iter=1250 if iterations is None else iterations,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                l2_regularization=regularization,
                max_bins=255,
                categorical_features=[72, 73],
                early_stopping=iterations is None,
                scoring="loss",
                n_iter_no_change=70,
                tol=0.00002,
                random_state=seed + 101 * index,
            )
        if index in (2, 3):
            return ExtraTreesClassifier(
                n_estimators=550,
                max_features=0.95 if index == 2 else 0.55,
                min_samples_leaf=1,
                criterion="gini" if index == 2 else "entropy",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 101 * index,
            )
        if index == 4:
            return RandomForestClassifier(
                n_estimators=400,
                max_features=0.75,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=True,
                n_jobs=1,
                random_state=seed + 404,
            )
        gamma, c = (
            (0.08, 32.0),
            (0.20, 32.0),
            (0.45, 24.0),
        )[index - 5]
        return SVC(
            C=c,
            gamma=gamma,
            kernel="rbf",
            probability=False,
            decision_function_shape="ovo",
            cache_size=512,
            tol=0.001,
            random_state=seed,
        )

    @staticmethod
    def _svm_probabilities(model, X, temperature, class_count):
        if class_count == 2:
            margin = np.asarray(model.decision_function(X)).reshape(-1)
            logits = np.column_stack((-margin, margin))
        else:
            margins = np.asarray(model.decision_function(X))
            logits = np.zeros((len(X), class_count), dtype=np.float64)
            pair = 0
            for first in range(class_count):
                for second in range(first + 1, class_count):
                    value = np.tanh(margins[:, pair] / temperature)
                    logits[:, first] += value
                    logits[:, second] -= value
                    pair += 1
            logits *= 2.0
        if class_count == 2:
            logits /= temperature
        logits -= np.max(logits, axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        return logits

    @staticmethod
    def _score(probability, y):
        rows = np.arange(len(y))
        accuracy = np.mean(np.argmax(probability, axis=1) == y)
        log_probability = np.mean(
            np.log(np.maximum(probability[rows, y], 1e-12))
        )
        return float(accuracy + 0.035 * log_probability)

    @classmethod
    def _choose_weights(cls, probabilities, y):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        count = len(probabilities)
        individual = np.array([cls._score(p, y) for p in probabilities])
        starts = [np.eye(count)[i] for i in np.argsort(individual)[-3:]]
        starts.append(np.full(count, 1.0 / count))

        best_score = -np.inf
        best_weights = None
        for initial in starts:
            weights = initial.copy()
            prediction = np.einsum("m,mnc->nc", weights, probabilities)
            current = cls._score(prediction, y)
            for step in (0.20, 0.10, 0.05, 0.025):
                for _ in range(16):
                    move = None
                    candidate_score = current
                    for source in range(count):
                        if weights[source] + 1e-10 < step:
                            continue
                        for destination in range(count):
                            if source == destination:
                                continue
                            candidate = prediction + step * (
                                probabilities[destination] - probabilities[source]
                            )
                            value = cls._score(candidate, y)
                            if value > candidate_score + 1e-10:
                                candidate_score = value
                                move = (source, destination)
                    if move is None:
                        break
                    source, destination = move
                    weights[source] -= step
                    weights[destination] += step
                    prediction += step * (
                        probabilities[destination] - probabilities[source]
                    )
                    current = candidate_score

            if current > best_score:
                best_score = current
                best_weights = weights.copy()

        best_weights[best_weights < 0.02] = 0.0
        best_weights /= best_weights.sum()
        return best_weights

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.models_ = []

        raw = self._array(X_train)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes_, y = np.unique(labels, return_inverse=True)
        class_count = len(self.classes_)
        if class_count == 1:
            self.weights_ = np.empty(0, dtype=np.float64)
            return self

        features = self._features(raw)
        training, validation = train_test_split(
            np.arange(len(y)),
            test_size=0.20,
            stratify=y,
            random_state=seed,
        )
        train_features = features[training]
        valid_features = features[validation]
        train_y = y[training]
        valid_y = y[validation]

        validation_scaler = StandardScaler().fit(
            self._kernel_numeric(raw[training])
        )
        train_kernel = self._kernel_features(raw[training], validation_scaler)
        valid_kernel = self._kernel_features(raw[validation], validation_scaler)

        predictions = []
        specifications = []
        durations = []

        for index in range(8):
            if index > 0 and time.monotonic() - started > 1700:
                break

            model = self._make_model(index, seed)
            before = time.monotonic()
            temperature = None
            iterations = None

            if index < 2:
                model.fit(
                    train_features,
                    train_y,
                    X_val=valid_features,
                    y_val=valid_y,
                )
                scores = np.asarray(model.validation_score_)
                best_iteration = max(1, int(np.argmax(scores)))
                iterations = min(
                    1500, max(120, int(round(best_iteration * 1.15)))
                )
                probability = model.predict_proba(valid_features)
            elif index < 5:
                model.fit(train_features, train_y)
                probability = model.predict_proba(valid_features)
            else:
                model.fit(train_kernel, train_y)
                best_score = -np.inf
                probability = None
                for candidate_temperature in (0.5, 1.0, 2.0):
                    candidate = self._svm_probabilities(
                        model, valid_kernel, candidate_temperature, class_count
                    )
                    score = self._score(candidate, valid_y)
                    if score > best_score:
                        best_score = score
                        temperature = candidate_temperature
                        probability = candidate

            durations.append(time.monotonic() - before)
            predictions.append(probability)
            specifications.append((index, iterations, temperature))
            del model

        weights = self._choose_weights(predictions, valid_y)
        active = np.flatnonzero(weights > 0)
        estimated_refit = sum(durations[i] * 1.65 for i in active)
        remaining = 4050.0 - (time.monotonic() - started)

        if estimated_refit > remaining and len(active) > 1:
            ranked = sorted(
                active,
                key=lambda i: weights[i] / max(durations[i], 1.0),
                reverse=True,
            )
            selected = []
            cost = 0.0
            for i in ranked:
                estimate = durations[i] * 1.65
                if not selected or cost + estimate <= remaining:
                    selected.append(i)
                    cost += estimate
            subset_weights = self._choose_weights(
                [predictions[i] for i in selected], valid_y
            )
            weights = np.zeros(len(specifications), dtype=np.float64)
            for i, weight in zip(selected, subset_weights):
                weights[i] = weight

        del predictions, train_features, valid_features
        del train_kernel, valid_kernel

        self.scaler_ = None
        full_kernel = None
        if any(weights[i] > 0 and specifications[i][0] >= 5
               for i in range(len(weights))):
            self.scaler_ = StandardScaler().fit(self._kernel_numeric(raw))
            full_kernel = self._kernel_features(raw, self.scaler_)

        retained_weights = []
        for weight, specification in zip(weights, specifications):
            if weight <= 0:
                continue
            index, iterations, temperature = specification
            model = self._make_model(index, seed, iterations)
            model.fit(full_kernel if index >= 5 else features, y)
            self.models_.append((index >= 5, model, temperature))
            retained_weights.append(weight)

        self.weights_ = np.asarray(retained_weights, dtype=np.float64)
        self.weights_ /= self.weights_.sum()
        return self

    def predict(self, X):
        raw = self._array(X)
        if len(raw) == 0:
            return np.empty(0, dtype=np.int64)
        if len(self.classes_) == 1:
            return np.full(len(raw), self.classes_[0], dtype=np.int64)

        output = np.empty(len(raw), dtype=np.int64)
        class_count = len(self.classes_)
        needs_tree = any(not item[0] for item in self.models_)
        needs_kernel = any(item[0] for item in self.models_)

        for start in range(0, len(raw), 2048):
            stop = min(start + 2048, len(raw))
            batch = raw[start:stop]
            features = self._features(batch) if needs_tree else None
            kernel = (
                self._kernel_features(batch, self.scaler_)
                if needs_kernel else None
            )
            probability = np.zeros((len(batch), class_count), dtype=np.float64)
            for weight, (is_kernel, model, temperature) in zip(
                self.weights_, self.models_
            ):
                if is_kernel:
                    prediction = self._svm_probabilities(
                        model, kernel, temperature, class_count
                    )
                else:
                    prediction = model.predict_proba(features)
                probability += weight * prediction
            output[start:stop] = self.classes_[np.argmax(probability, axis=1)]

        return output
