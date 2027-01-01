import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    def __init__(self):
        self.n_classes = 7
        self.block_size = 192

    @staticmethod
    def _features(X):
        X = np.asarray(X, dtype=np.float64, order="C")
        e, a, s, h, v, r, m, n, p, f = X[:, :10].T

        ar = np.deg2rad(a)
        sr = np.deg2rad(s)
        ca = np.cos(ar)
        sa = np.sin(ar)
        cs = np.cos(sr)
        ss = np.sin(sr)
        north = s * ca
        east = s * sa

        wild = np.argmax(X[:, 10:14], axis=1).astype(np.int32)
        soil = np.argmax(X[:, 14:54], axis=1).astype(np.int32)
        water = np.hypot(h, v)
        water_elevation = e - v
        shade_mean = (m + n + p) / 3.0
        shade_range = np.maximum(np.maximum(m, n), p) - np.minimum(
            np.minimum(m, n), p
        )

        basic = np.column_stack((
            e, a, s, h, v, r, m, n, p, f,
            wild, soil,
            water_elevation,
            e + v,
            water,
            np.abs(v),
            north, east,
            ca, sa,
            m - p,
            n - m,
            n - p,
            shade_mean,
            shade_range,
            r + f,
            r - f,
            np.abs(r - f),
            r + h,
            r - h,
            f + h,
            f - h,
            np.minimum(r, f),
            np.maximum(r, f),
            np.minimum(np.minimum(r, f), h),
            np.maximum(np.maximum(r, f), h),
            r + f + h,
            np.arctan2(v, h + 1.0),
            e - 0.5 * v,
        ))

        extra = np.column_stack((
            np.abs(r - h),
            np.abs(f - h),
            np.hypot(r, f),
            np.hypot(r, h),
            np.hypot(f, h),
            np.hypot(r - f, h),
            r + f - h,
            r - f + h,
            f - r + h,
            r + f - 2.0 * h,
            (r - f) / (r + f + 100.0),
            (r - h) / (r + h + 100.0),
            (f - h) / (f + h + 100.0),
            h / (np.abs(v) + 10.0),
            v / (h + 30.0),
            np.abs(v) / (h + 30.0),
            np.sqrt(h),
            np.log1p(r),
            np.log1p(f),
            e - h * np.tan(sr),
            e + h * np.tan(sr),
            v - h * np.tan(sr),
            v + h * np.tan(sr),
            e - 0.1 * h,
            e + 0.1 * h,
            e - 0.05 * r,
            e + 0.05 * r,
            e - 0.05 * f,
            e + 0.05 * f,
            e - 0.1 * r,
            e + 0.1 * r,
            e - 0.1 * f,
            e + 0.1 * f,
            e - 0.025 * (r + f),
            e + 0.025 * (r + f),
            e - 0.05 * (r - f),
            e + 0.05 * (r - f),
            e - 2.0 * s,
            e + 2.0 * s,
            water_elevation - 0.05 * r,
            water_elevation + 0.05 * r,
            water_elevation - 0.05 * f,
            water_elevation + 0.05 * f,
            ss * ca,
            ss * sa,
            cs,
            np.cos(2.0 * ar),
            np.sin(2.0 * ar),
            north + east,
            north - east,
            m + p - 2.0 * n,
            m + n,
            m + p,
            n + p,
            np.maximum(np.maximum(m, n), p),
            np.minimum(np.minimum(m, n), p),
            (m - p) / (m + p + 10.0),
            (n - m) / (n + m + 10.0),
            (n - p) / (n + p + 10.0),
            (m == 0).astype(np.float64),
            (p == 0).astype(np.float64),
            (h == 0).astype(np.float64),
            (v < 0).astype(np.float64),
            (v == 0).astype(np.float64),
        ))

        compact = np.column_stack((
            X[:, :10],
            X[:, 10:54],
            wild, soil,
            water_elevation, water,
            north, east,
            r + f, r - f,
            r + h, r - h,
            f + h, f - h,
            np.abs(v),
            shade_mean,
            m - p,
        )).astype(np.float32)

        expanded = np.column_stack((
            basic, extra, X[:, 10:54]
        )).astype(np.float32)

        boosted = np.column_stack((
            basic, extra, X[:, 10:54]
        )).astype(np.float32)

        geo0 = np.column_stack((
            e / 23.0,
            h / 85.0,
            v / 25.0,
            r / 115.0,
            f / 115.0,
            north / 23.0,
            east / 23.0,
        ))

        geo1 = np.column_stack((
            e / 48.0,
            h / 125.0,
            v / 38.0,
            r / 330.0,
            f / 330.0,
            north / 13.0,
            east / 13.0,
            m / 65.0,
            n / 50.0,
            p / 65.0,
            water_elevation / 85.0,
        ))

        geo2 = np.column_stack((
            e / 18.0,
            h / 72.0,
            v / 22.0,
            r / 70.0,
            f / 70.0,
        ))

        return (
            compact,
            expanded,
            boosted,
            np.ascontiguousarray(basic, dtype=np.float32),
            np.ascontiguousarray(geo0),
            np.ascontiguousarray(geo1),
            np.ascontiguousarray(geo2),
            wild,
            soil,
        )

    @staticmethod
    def _geometry(features):
        return features[4:9]

    @staticmethod
    def _subset_geometry(geometry, indices):
        return tuple(np.ascontiguousarray(x[indices]) for x in geometry)

    @staticmethod
    def _distances(query, reference):
        d0 = cdist(query[0], reference[0], metric="sqeuclidean")
        d1 = cdist(query[1], reference[1], metric="sqeuclidean")
        d2 = cdist(query[2], reference[2], metric="sqeuclidean")
        dw = query[3][:, None] != reference[3][None, :]
        ds = query[4][:, None] != reference[4][None, :]
        return d0, d1, d2, dw, ds

    @staticmethod
    def _kernels(distances):
        d0, d1, d2, dw, ds = distances

        k0 = 0.43 * np.exp(-0.052 * d0)
        k0 += 0.32 * np.exp(-0.062 * d1)
        k0 += 0.25 / (1.0 + 0.036 * d2)
        k0 *= 1.0 - 0.49 * ds
        k0 *= 1.0 - 0.96 * dw

        k1 = 0.48 * np.exp(-0.255 * np.sqrt(d2))
        k1 += 0.31 * np.exp(-0.235 * np.sqrt(d0))
        k1 += 0.21 / (1.0 + 0.075 * d1)
        k1 *= 1.0 - 0.29 * ds
        k1 *= 1.0 - 0.985 * dw

        return k0, k1

    def _training_kernels(self, geometry):
        size = len(geometry[0])
        k0 = np.empty((size, size), dtype=np.float64)
        k1 = np.empty((size, size), dtype=np.float64)
        block = 384

        for start in range(0, size, block):
            end = min(size, start + block)
            query = tuple(x[start:end] for x in geometry)
            reference = tuple(x[:end] for x in geometry)
            distances = self._distances(query, reference)
            a, b = self._kernels(distances)
            k0[start:end, :end] = a
            k1[start:end, :end] = b

            if start:
                k0[:start, start:end] = a[:, :start].T
                k1[:start, start:end] = b[:, :start].T

            del distances, a, b

        return k0, k1

    @staticmethod
    def _kernel_solve(kernel, targets, regularization, device):
        with torch.inference_mode():
            matrix = torch.as_tensor(
                kernel, dtype=torch.float64, device=device
            )
            if device.type == "cpu":
                matrix = matrix.clone()

            matrix.diagonal().add_(regularization)
            rhs = torch.as_tensor(
                targets, dtype=torch.float64, device=device
            )
            factor = torch.linalg.cholesky(matrix)
            del matrix
            coefficients = torch.cholesky_solve(rhs, factor)
            result = coefficients.cpu().numpy().copy()
            del factor, coefficients, rhs

        return np.ascontiguousarray(result.T)

    @staticmethod
    def _kernel_scores(kernel, coefficients):
        return np.einsum(
            "ij,kj->ik", kernel, coefficients, optimize=False
        )

    @staticmethod
    def _tree_models(seed, final):
        count = 720 if final else 350
        rf_count = 540 if final else 260

        return (
            ExtraTreesClassifier(
                n_estimators=count,
                criterion="gini",
                max_features=0.32,
                min_samples_leaf=1,
                bootstrap=False,
                random_state=seed + 11,
                n_jobs=1,
            ),
            ExtraTreesClassifier(
                n_estimators=count,
                criterion="entropy",
                max_features=0.20,
                min_samples_leaf=1,
                bootstrap=False,
                random_state=seed + 23,
                n_jobs=1,
            ),
            RandomForestClassifier(
                n_estimators=rf_count,
                criterion="gini",
                max_features=0.28,
                min_samples_leaf=1,
                bootstrap=True,
                random_state=seed + 37,
                n_jobs=1,
            ),
            HistGradientBoostingClassifier(
                learning_rate=0.085,
                max_iter=235,
                max_leaf_nodes=31,
                min_samples_leaf=10,
                l2_regularization=0.65,
                max_bins=255,
                early_stopping=False,
                random_state=seed + 43,
            ),
            HistGradientBoostingClassifier(
                learning_rate=0.070,
                max_iter=270,
                max_leaf_nodes=43,
                min_samples_leaf=15,
                l2_regularization=1.5,
                max_features=0.72,
                max_bins=255,
                categorical_features=[10, 11],
                early_stopping=False,
                random_state=seed + 59,
            ),
        )

    @staticmethod
    def _tree_inputs(features):
        return (
            features[0],
            features[1],
            features[1],
            features[2],
            features[3],
        )

    def _fit_trees(self, features, y, indices, seed, final):
        models = self._tree_models(seed, final)
        data = self._tree_inputs(features)

        for model, values in zip(models, data):
            if indices is None:
                model.fit(values, y)
            else:
                model.fit(values[indices], y[indices])

        return models

    def _tree_predictions(self, models, features, indices=None):
        outputs = []
        for model, values in zip(models, self._tree_inputs(features)):
            if indices is not None:
                values = values[indices]
            outputs.append(model.predict_proba(values))
        return outputs

    @staticmethod
    def _normalize(scores, power=1.0):
        scores = np.maximum(scores, 0.0) + 1.0e-6
        if power != 1.0:
            scores = scores ** power
        return scores / scores.sum(axis=1, keepdims=True)

    def _local_features(self, distances, class_indices):
        d0, d1, d2, dw, ds = distances
        outputs = []
        probabilities = []

        for which in range(3):
            if which == 0:
                metric = d0 + 5.0 * ds + 160.0 * dw
            elif which == 1:
                metric = d1 + 7.0 * ds + 80.0 * dw
            else:
                metric = d2 + 2.5 * ds + 240.0 * dw

            rows = metric.shape[0]
            nearest = np.empty((rows, self.n_classes), dtype=np.float64)
            third = np.empty_like(nearest)
            sixth = np.empty_like(nearest)
            density = np.empty_like(nearest)

            for c, idx in enumerate(class_indices):
                values = metric[:, idx]
                k = min(12, values.shape[1])
                small = np.partition(values, k - 1, axis=1)[:, :k]
                small.sort(axis=1)

                nearest[:, c] = small[:, 0]
                third[:, c] = small[:, min(2, k - 1)]
                sixth[:, c] = small[:, min(5, k - 1)]
                density[:, c] = np.sum(
                    (0.55 + small) ** -1.65, axis=1
                )

            closest = np.min(nearest, axis=1, keepdims=True)
            third_min = np.min(third, axis=1, keepdims=True)

            outputs.extend((
                np.log1p(nearest),
                np.log1p(third),
                np.log1p(sixth),
                np.log((nearest + 0.35) / (closest + 0.35)),
                np.log((third + 0.75) / (third_min + 0.75)),
                self._normalize(density),
            ))

            k = min(35, metric.shape[1])
            knn = np.argpartition(metric, k - 1, axis=1)[:, :k]
            knn_dist = np.take_along_axis(metric, knn, axis=1)
            order = np.argsort(knn_dist, axis=1, kind="stable")
            knn = np.take_along_axis(knn, order, axis=1)
            knn_dist = np.take_along_axis(knn_dist, order, axis=1)

            neighbor_labels = self._reference_labels[knn]
            weights = (knn_dist + 0.5) ** -1.35

            for limit in (5, 15, 35):
                limit = min(limit, k)
                counts = np.empty_like(nearest)
                for c in range(self.n_classes):
                    counts[:, c] = np.sum(
                        weights[:, :limit]
                        * (neighbor_labels[:, :limit] == c),
                        axis=1,
                    )
                prob = self._normalize(counts)
                outputs.append(prob)
                if limit == min(15, k):
                    probabilities.append(prob)

            del metric

        return outputs, probabilities

    @staticmethod
    def _other_max(values):
        top = np.max(values, axis=1, keepdims=True)
        second = np.partition(values, -2, axis=1)[:, -2:-1]
        return np.where(values == top, second, top)

    def _meta_features(
        self, tree_probs, svc_probs, ridge0, ridge1, local, local_probs
    ):
        ridge_prob0 = self._normalize(ridge0, 1.35)
        ridge_prob1 = self._normalize(ridge1, 1.35)

        forest = (
            0.37 * tree_probs[0]
            + 0.36 * tree_probs[1]
            + 0.27 * tree_probs[2]
        )
        boost = 0.55 * tree_probs[3] + 0.45 * tree_probs[4]
        kernel = (
            0.46 * svc_probs
            + 0.27 * ridge_prob0
            + 0.27 * ridge_prob1
        )
        neighborhood = (
            0.43 * local_probs[0]
            + 0.22 * local_probs[1]
            + 0.35 * local_probs[2]
        )

        prior = (
            0.38 * forest
            + 0.34 * boost
            + 0.21 * kernel
            + 0.07 * neighborhood
        )

        matrices = []
        groups = list(tree_probs) + [
            svc_probs, ridge_prob0, ridge_prob1,
            forest, boost, kernel, neighborhood, prior,
        ]

        for prob in groups:
            competitor = self._other_max(prob)
            matrices.extend((
                prob,
                prob - competitor,
            ))

        matrices.extend((
            ridge0,
            ridge1,
            ridge0 - self._other_max(ridge0),
            ridge1 - self._other_max(ridge1),
            forest - boost,
            forest - kernel,
            boost - kernel,
            forest - neighborhood,
            kernel - neighborhood,
            np.minimum(forest, boost),
            np.maximum(forest, boost),
            np.sqrt(np.maximum(forest * boost, 0.0)),
            np.log(prior + 1.0e-7),
        ))

        matrices.extend(local)

        votes = np.zeros_like(prior)
        for prob in groups[:8]:
            votes += prob == prob.max(axis=1, keepdims=True)
        matrices.append(votes)

        n = len(prior)
        classes = np.broadcast_to(
            np.arange(self.n_classes, dtype=np.float64),
            (n, self.n_classes),
        )
        matrices.append(classes)

        winner = np.argmax(prior, axis=1)
        runner = np.argsort(prior, axis=1)[:, -2]
        competitor_class = np.where(
            classes == winner[:, None],
            runner[:, None],
            winner[:, None],
        )
        matrices.append(competitor_class)

        for c in range(self.n_classes):
            matrices.append((classes == c).astype(np.float64))

        meta = np.column_stack([
            np.asarray(value).reshape(-1) for value in matrices
        ]).astype(np.float32)

        return meta, prior

    def _fit_kernel_models(
        self, k0, k1, y, indices, seed, device
    ):
        if indices is None:
            a = k0
            labels = y
        else:
            a = np.ascontiguousarray(k0[np.ix_(indices, indices)])
            labels = y[indices]

        targets = np.eye(self.n_classes, dtype=np.float64)[labels]

        svc = SVC(
            C=13.0,
            kernel="precomputed",
            probability=True,
            cache_size=768,
            tol=0.001,
            shrinking=True,
            random_state=seed,
        )
        svc.fit(a, labels)

        coeff0 = self._kernel_solve(a, targets, 0.12, device)
        del a

        if indices is None:
            b = k1
        else:
            b = np.ascontiguousarray(k1[np.ix_(indices, indices)])

        coeff1 = self._kernel_solve(b, targets, 0.075, device)
        del b

        return svc, coeff0, coeff1

    def _assemble_predictions(
        self,
        tree_probs,
        query,
        reference,
        kernel_models,
        class_indices,
        supplied_kernels=None,
    ):
        svc, coeff0, coeff1 = kernel_models
        distances = self._distances(query, reference)

        if supplied_kernels is None:
            k0, k1 = self._kernels(distances)
        else:
            k0, k1 = supplied_kernels

        svc_probs = svc.predict_proba(k0)
        ridge0 = self._kernel_scores(k0, coeff0)
        ridge1 = self._kernel_scores(k1, coeff1)

        local, local_probs = self._local_features(
            distances, class_indices
        )

        return self._meta_features(
            tree_probs, svc_probs, ridge0, ridge1,
            local, local_probs,
        )

    def fit(self, X_train, y_train, seed):
        seed = int(seed)
        torch.set_num_threads(1)
        self._controller = _get_threadpool_controller()

        with self._controller.limit(limits=1):
            self._fit_impl(X_train, y_train, seed)

        return self

    def _fit_impl(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        features = self._features(X_train)
        geometry = self._geometry(features)

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        k0, k1 = self._training_kernels(geometry)

        splitter = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed + 101
        )
        meta_train = None

        for fold, (train, valid) in enumerate(
            splitter.split(features[0], y)
        ):
            fold_seed = seed + 1009 * (fold + 1)

            trees = self._fit_trees(
                features, y, train, fold_seed, False
            )
            tree_probs = self._tree_predictions(
                trees, features, valid
            )
            del trees

            kernel_models = self._fit_kernel_models(
                k0, k1, y, train, fold_seed + 67, device
            )

            reference = self._subset_geometry(geometry, train)
            self._reference_labels = y[train].copy()
            class_indices = tuple(
                np.flatnonzero(self._reference_labels == c)
                for c in range(self.n_classes)
            )

            for start in range(0, len(valid), self.block_size):
                end = min(len(valid), start + self.block_size)
                ids = valid[start:end]
                query = self._subset_geometry(geometry, ids)

                block_probs = [
                    prob[start:end] for prob in tree_probs
                ]

                a = np.ascontiguousarray(k0[np.ix_(ids, train)])
                b = np.ascontiguousarray(k1[np.ix_(ids, train)])

                meta, _ = self._assemble_predictions(
                    block_probs,
                    query,
                    reference,
                    kernel_models,
                    class_indices,
                    (a, b),
                )

                if meta_train is None:
                    meta_train = np.empty(
                        (len(y), self.n_classes, meta.shape[1]),
                        dtype=np.float32,
                    )

                meta_train[ids] = meta.reshape(
                    len(ids), self.n_classes, -1
                )

            del kernel_models, reference, tree_probs

        meta_targets = (
            y[:, None] == np.arange(self.n_classes)[None, :]
        ).astype(np.int32).reshape(-1)

        meta_train = meta_train.reshape(
            len(y) * self.n_classes, -1
        )

        self.meta_models = (
            HistGradientBoostingClassifier(
                learning_rate=0.063,
                max_iter=125,
                max_leaf_nodes=11,
                min_samples_leaf=65,
                l2_regularization=5.0,
                max_features=0.80,
                early_stopping=False,
                random_state=seed + 5003,
            ),
            HistGradientBoostingClassifier(
                learning_rate=0.050,
                max_iter=150,
                max_leaf_nodes=7,
                min_samples_leaf=100,
                l2_regularization=3.0,
                max_features=0.65,
                early_stopping=False,
                random_state=seed + 5021,
            ),
        )

        for model in self.meta_models:
            model.fit(meta_train, meta_targets)

        del meta_train, meta_targets

        self.kernel_models = self._fit_kernel_models(
            k0, k1, y, None, seed + 6011, device
        )
        del k0, k1

        if device.type == "cuda":
            torch.cuda.empty_cache()

        self.trees = self._fit_trees(
            features, y, None, seed + 7013, True
        )

        self.reference = tuple(
            np.ascontiguousarray(x) for x in geometry
        )
        self._reference_labels = y.copy()
        self.class_indices = tuple(
            np.flatnonzero(y == c) for c in range(self.n_classes)
        )

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[0] == 0:
            return np.empty(0, dtype=np.int64)

        with self._controller.limit(limits=1):
            features = self._features(X)
            tree_probs = self._tree_predictions(
                self.trees, features
            )
            geometry = self._geometry(features)
            result = np.empty(len(X), dtype=np.int64)

            for start in range(0, len(X), self.block_size):
                end = min(len(X), start + self.block_size)
                query = tuple(x[start:end] for x in geometry)
                block_probs = [
                    prob[start:end] for prob in tree_probs
                ]

                meta, prior = self._assemble_predictions(
                    block_probs,
                    query,
                    self.reference,
                    self.kernel_models,
                    self.class_indices,
                )

                p0 = self.meta_models[0].predict_proba(meta)[:, 1]
                p1 = self.meta_models[1].predict_proba(meta)[:, 1]

                stacked = (0.55 * p0 + 0.45 * p1).reshape(
                    end - start, self.n_classes
                )
                stacked = self._normalize(stacked)
                scores = 0.82 * stacked + 0.18 * prior
                result[start:end] = np.argmax(scores, axis=1)

        return result
