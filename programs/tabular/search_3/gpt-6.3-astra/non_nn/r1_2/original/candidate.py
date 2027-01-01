import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold


_SOIL_CODES = np.array([
    0, 2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
    4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101, 6102,
    6731, 7101, 7102, 7103, 7201, 7202, 7700, 7701, 7702,
    7709, 7710, 7745, 7746, 7755, 7756, 7757, 7790, 8703,
    8707, 8708, 8771, 8772, 8776
], dtype=np.int32)


def _features(X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    a = X[:, :10].astype(np.float64)
    e, aspect, slope, h, v, road, am, noon, pm, fire = a.T

    wild = np.argmax(X[:, 10:14], axis=1) + 1
    soil = np.argmax(X[:, 14:54], axis=1) + 1
    code = _SOIL_CODES[soil]
    climate = code // 1000
    geology = (code // 100) % 10

    angle = np.deg2rad(aspect)
    incline = np.deg2rad(slope)
    east = np.sin(angle)
    north = np.cos(angle)
    sx = east * np.sin(incline)
    sy = north * np.sin(incline)

    hydro = np.sqrt(h * h + v * v)
    water_elevation = e - v
    shade = (am + noon + pm) / 3.0
    shade_range = np.maximum(np.maximum(am, noon), pm) - np.minimum(
        np.minimum(am, noon), pm
    )

    basic = np.column_stack([
        a, wild, soil, climate, geology,
        hydro, water_elevation, e + v,
        east, north, sx, sy,
        shade, am - pm, noon - am, noon - pm,
        road + fire, road - fire, np.abs(road - fire),
        road + h, road - h, fire + h, fire - h,
        (road + fire + h) / 3.0,
        np.minimum(road, fire), np.maximum(road, fire),
        v / (h + 30.0),
    ]).astype(np.float32)

    extra = np.column_stack([
        np.abs(v), np.arctan2(v, h + 1.0),
        np.sqrt(road * road + fire * fire),
        np.sqrt(road * road + h * h),
        np.sqrt(fire * fire + h * h),
        np.abs(road - h), np.abs(fire - h),
        np.minimum(np.minimum(road, fire), h),
        np.maximum(np.maximum(road, fire), h),
        road / (fire + 100.0), h / (road + 100.0),
        h / (fire + 100.0),
        (road - fire) / (road + fire + 100.0),
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * road, e + 0.05 * road,
        e - 0.05 * fire, e + 0.05 * fire,
        e - 0.5 * v, e - 2.0 * v,
        e - 3.0 * slope, e + 3.0 * slope,
        h * np.sin(incline), h * np.tan(incline) - v,
        np.cos(angle - np.pi / 4.0),
        np.sin(angle - np.pi / 4.0),
        np.abs(aspect - 180.0),
        np.abs(((aspect - 45.0 + 180.0) % 360.0) - 180.0),
        np.abs(((aspect - 135.0 + 180.0) % 360.0) - 180.0),
        shade_range, noon - (am + pm) * 0.5,
        np.minimum(am, pm), np.maximum(am, pm),
        am + noon, pm + noon, am + pm,
        am + pm - 2.0 * noon,
        code, code % 100, wild * 50 + soil,
    ]).astype(np.float32)

    compact = np.column_stack([
        a, wild, soil, climate, hydro, water_elevation,
        east, north, sx, sy, shade,
        road + fire, road - fire,
        road + h, fire + h, road - h, fire - h,
        v / (h + 30.0),
    ]).astype(np.float32)

    return (
        np.ascontiguousarray(compact),
        np.ascontiguousarray(np.column_stack([basic, X[:, 10:]])),
        np.ascontiguousarray(np.column_stack([basic, extra, X[:, 10:]])),
        np.ascontiguousarray(np.column_stack([basic, extra])),
    )


def _metric_features(X):
    X = np.asarray(X, dtype=np.float64)
    e, aspect, slope, h, v, road, am, noon, pm, fire = X[:, :10].T
    wild = X[:, 10:14]
    soil = X[:, 14:54]
    angle = np.deg2rad(aspect)
    incline = np.deg2rad(slope)
    sx = np.sin(angle) * np.sin(incline)
    sy = np.cos(angle) * np.sin(incline)
    code = _SOIL_CODES[np.argmax(soil, axis=1) + 1]
    climate = code // 1000
    geology = (code // 100) % 10
    hydro = np.sqrt(h * h + v * v)

    geographic = np.column_stack([
        (e - 2700.0) / 48.0,
        road / 155.0, fire / 155.0, h / 155.0,
        v / 70.0, sx / 0.55, sy / 0.55,
        wild * 5.0,
    ])

    local = np.column_stack([
        (e - 2700.0) / 42.0,
        road / 245.0, fire / 245.0, h / 175.0,
        v / 62.0, (e - v - 2700.0) / 105.0,
        sx / 0.31, sy / 0.31, slope / 25.0,
        wild * 3.5, soil * 0.74,
    ])

    terrain = np.column_stack([
        (e - 2700.0) / 69.0,
        road / 710.0, fire / 710.0,
        h / 220.0, v / 60.0, hydro / 330.0,
        (e - v - 2700.0) / 115.0,
        sx / 0.235, sy / 0.235, slope / 15.0,
        am / 75.0, noon / 55.0, pm / 85.0,
        climate / 2.0, geology / 4.0,
        wild * 2.5, soil * 1.05,
    ])

    balanced = np.column_stack([
        (e - 2700.0) / 105.0,
        road / 520.0, fire / 520.0,
        h / 255.0, v / 80.0,
        sx / 0.32, sy / 0.32,
        slope / 21.0,
        (e - v - 2700.0) / 150.0,
        wild * 2.5, soil * 0.9,
    ])

    return tuple(
        np.ascontiguousarray(z, dtype=np.float64)
        for z in (geographic, local, terrain, balanced)
    )


def _normalize(p):
    p = np.maximum(p, 1e-8)
    return p / p.sum(axis=1, keepdims=True)


def _kernel_numpy(d2, kind):
    if kind == 0:
        np.sqrt(d2, out=d2)
        d2 *= -0.48
        np.exp(d2, out=d2)
    elif kind == 1:
        np.sqrt(d2, out=d2)
        d2 *= 0.81
        d2[:] = (1.0 + d2) * np.exp(-d2)
    elif kind == 2:
        d2 *= 0.20
        d2 += 1.0
        np.reciprocal(d2, out=d2)
    else:
        np.sqrt(d2, out=d2)
        d2 *= -0.65
        np.exp(d2, out=d2)
    return d2


def _kernel_fit(z, targets, kind, ridge, device):
    n = len(z)
    t = torch.as_tensor(z, dtype=torch.float64, device=device)
    b = torch.as_tensor(targets, dtype=torch.float64, device=device)
    norms = (t * t).sum(dim=1)
    K = torch.mm(t, t.T)
    K.mul_(-2.0)
    K.add_(norms[:, None])
    K.add_(norms[None, :])
    K.clamp_min_(0.0)
    K.diagonal().zero_()

    if kind == 0:
        K.sqrt_().mul_(-0.48).exp_()
    elif kind == 1:
        K.sqrt_().mul_(0.81)
        factor = K.neg().exp_()
        K.add_(1.0).mul_(factor)
        del factor
    elif kind == 2:
        K.mul_(0.20).add_(1.0).reciprocal_()
    else:
        K.sqrt_().mul_(-0.65).exp_()

    K.diagonal().add_(ridge)
    L = torch.linalg.cholesky(K)
    del K
    alpha = torch.cholesky_solve(b, L)
    return np.ascontiguousarray(alpha.cpu().numpy().T)


def _nearest(d2, k):
    ids = np.argpartition(d2, k - 1, axis=1)[:, :k]
    dist = np.take_along_axis(d2, ids, axis=1)
    order = np.argsort(dist, axis=1, kind="stable")
    return (
        np.take_along_axis(ids, order, axis=1),
        np.sqrt(np.take_along_axis(dist, order, axis=1)),
    )


def _pair_features(query, reference, ids, distances):
    q = query[:, None, :10].astype(np.float64)
    r = reference[ids, :10].astype(np.float64)
    delta = q - r
    de = delta[:, :, 0]
    da = np.abs(delta[:, :, 1])
    da = np.minimum(da, 360.0 - da)
    dh = delta[:, :, 3]
    dv = delta[:, :, 4]
    dr = delta[:, :, 5]
    df = delta[:, :, 9]
    horizontal = np.sqrt(dr * dr + df * df + dh * dh)
    qsoil = np.argmax(query[:, 14:54], axis=1)[:, None]
    rsoil = np.argmax(reference[:, 14:54], axis=1)[ids]
    qwild = np.argmax(query[:, 10:14], axis=1)[:, None]
    rwild = np.argmax(reference[:, 10:14], axis=1)[ids]
    shape = distances.shape
    qe = np.broadcast_to(q[:, :, 0], shape)
    qs = np.broadcast_to(q[:, :, 2], shape)
    qh = np.broadcast_to(q[:, :, 3], shape)

    columns = [
        distances, np.abs(de), de,
        np.abs(dr), np.abs(df), np.abs(dh), np.abs(dv),
        np.abs(de - dv),
        np.abs(delta[:, :, 2]), da,
        np.abs(delta[:, :, 6]), np.abs(delta[:, :, 7]),
        np.abs(delta[:, :, 8]),
        horizontal, np.maximum(np.abs(dr), np.abs(df)),
        np.abs(de) / (horizontal + 30.0),
        np.abs(dv) / (np.abs(dh) + 30.0),
        np.abs(de) / (np.abs(dr) + np.abs(df) + 60.0),
        np.sqrt(de * de + dh * dh),
        qsoil == rsoil, qwild == rwild,
        _SOIL_CODES[qsoil + 1] // 1000 == _SOIL_CODES[rsoil + 1] // 1000,
        qe, qs, qh,
        (qe + r[:, :, 0]) * 0.5,
        (qs + r[:, :, 2]) * 0.5,
        np.minimum(qh, r[:, :, 3]),
        np.maximum(qh, r[:, :, 3]),
        np.broadcast_to(qwild, shape),
        distances / (distances[:, :1] + 0.25),
    ]
    return np.ascontiguousarray(
        np.stack(columns, axis=2).reshape(-1, len(columns)),
        dtype=np.float32,
    )


def _hist(seed, iterations, leaves, rate, leaf_size, reg, fraction):
    return HistGradientBoostingClassifier(
        learning_rate=rate,
        max_iter=iterations,
        max_leaf_nodes=leaves,
        min_samples_leaf=leaf_size,
        l2_regularization=reg,
        max_features=fraction,
        max_bins=255,
        early_stopping=False,
        random_state=seed,
    )


class _BaseEnsemble:
    def __init__(self, seed, final):
        self.seed = int(seed)
        self.final = final

    def fit(self, X, y, features, metrics):
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.metrics = metrics
        self.onehot = np.eye(7, dtype=np.float64)[self.y]
        self.prior = self.onehot.mean(axis=0)
        targets = self.onehot - self.prior
        s = self.seed

        multiplier = 2 if self.final else 1

        self.models = [
            (0, ExtraTreesClassifier(
                n_estimators=360 * multiplier,
                criterion="gini",
                max_features=0.49,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=s + 11,
            )),
            (1, ExtraTreesClassifier(
                n_estimators=360 * multiplier,
                criterion="entropy",
                max_features=0.32,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=s + 17,
            )),
            (2, ExtraTreesClassifier(
                n_estimators=320 * multiplier,
                criterion="gini",
                max_features=0.23,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=s + 23,
            )),
            (3, ExtraTreesClassifier(
                n_estimators=260 * multiplier,
                criterion="entropy",
                max_features=0.57,
                min_samples_leaf=1,
                bootstrap=False,
                n_jobs=1,
                random_state=s + 29,
            )),
            (1, RandomForestClassifier(
                n_estimators=300 * multiplier,
                criterion="gini",
                max_features=0.24,
                min_samples_leaf=1,
                bootstrap=True,
                n_jobs=1,
                random_state=s + 31,
            )),
            (3, RandomForestClassifier(
                n_estimators=260 * multiplier,
                criterion="entropy",
                max_features=0.29,
                min_samples_leaf=1,
                bootstrap=True,
                n_jobs=1,
                random_state=s + 37,
            )),
            (1, _hist(s + 41, 245, 31, 0.085, 12, 0.8, 0.74)),
            (3, _hist(s + 43, 185, 53, 0.105, 9, 1.3, 0.64)),
            (0, _hist(s + 47, 315, 19, 0.073, 16, 0.55, 0.88)),
        ]

        for index, model in self.models:
            model.fit(features[index], self.y)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.alphas = []
        for i, ridge in enumerate((0.075, 0.115, 0.075, 0.045)):
            self.alphas.append(
                _kernel_fit(metrics[i], targets, i, ridge, device)
            )

        pair_x = []
        pair_y = []
        k = 18
        for start in range(0, len(X), 256):
            end = min(start + 256, len(X))
            d2 = cdist(metrics[0][start:end], metrics[0], "sqeuclidean")
            d2[np.arange(end - start), np.arange(start, end)] = np.inf
            ids, distances = _nearest(d2, k)
            pair_x.append(
                _pair_features(self.X[start:end], self.X, ids, distances)
            )
            pair_y.append(
                (self.y[start:end, None] == self.y[ids]).reshape(-1)
            )

        self.pair_model = _hist(s + 53, 115, 23, 0.085, 85, 4.0, 0.85)
        self.pair_model.fit(
            np.concatenate(pair_x, axis=0),
            np.concatenate(pair_y).astype(np.int32),
        )
        return self

    def _forest_predict(self, model, X):
        result = np.zeros((len(X), 7), dtype=np.float64)
        for estimator in model.estimators_:
            result += estimator.tree_.predict(X)
        result /= len(model.estimators_)
        return result

    def _local_predict(self, X, metrics):
        kernel_outputs = []
        neighbor_outputs = []
        local_info = []

        for i, z in enumerate(metrics):
            d2 = cdist(z, self.metrics[i], "sqeuclidean")
            if i < 3:
                ids, distances = _nearest(d2, 36)
                classes = self.onehot[ids]
                nearest_distance = distances[:, :1]
                radius = distances[:, 11:12]
                weights = (distances + 0.16) ** -2.6
                weights *= np.exp(
                    -0.85 * distances / (radius + 0.15)
                )
                votes = np.einsum(
                    "ij,ijk->ik", weights, classes, optimize=False
                )
                neighbor_outputs.append(_normalize(votes))

                closest = np.min(
                    np.where(classes > 0, distances[:, :, None],
                             distances[:, -1:, None] + 1.0),
                    axis=1,
                )
                local_info.append(closest)
                local_info.append(
                    closest / (nearest_distance + 0.35)
                )
                local_info.append(classes[:, :5].mean(axis=1))

                if i == 0:
                    pair_ids = ids[:, :18]
                    pair_dist = distances[:, :18]
                    pair_x = _pair_features(
                        X, self.X, pair_ids, pair_dist
                    )
                    same = self.pair_model.predict_proba(pair_x)[:, 1]
                    same = same.reshape(len(X), 18)
                    same = np.clip(same, 0.005, 0.997)
                    pair_classes = classes[:, :18]
                    reliability = (
                        (same / (1.0 - same)) ** 1.18
                        / (0.4 + pair_dist) ** 0.65
                    )
                    pair_votes = np.einsum(
                        "ij,ijk->ik", reliability, pair_classes,
                        optimize=False,
                    )
                    neighbor_outputs.append(_normalize(pair_votes))
                    local_info.append(
                        np.max(same[:, :, None] * pair_classes, axis=1)
                    )
                    local_info.append(
                        np.sum(
                            same[:, :, None] * pair_classes, axis=1
                        ) / 18.0
                    )

            kernel = _kernel_numpy(d2, i)
            scores = np.einsum(
                "ij,kj->ik", kernel, self.alphas[i], optimize=False
            )
            scores += self.prior
            kernel_outputs.append(scores)

        return kernel_outputs, neighbor_outputs, local_info

    def predict_components(self, X, features, metrics):
        tree_outputs = []
        for index, model in self.models:
            if isinstance(model, (ExtraTreesClassifier, RandomForestClassifier)):
                p = self._forest_predict(model, features[index])
            else:
                p = model.predict_proba(features[index])
            tree_outputs.append(p)

        kernel_outputs, neighbor_outputs, local_info = self._local_predict(
            X, metrics
        )

        et = np.mean(tree_outputs[:4], axis=0)
        rf = np.mean(tree_outputs[4:6], axis=0)
        hist = np.mean(tree_outputs[6:9], axis=0)
        kernels = np.mean(kernel_outputs, axis=0)
        local = np.mean(neighbor_outputs, axis=0)

        soft_kernels = _normalize(np.clip(kernels, 0.0, 1.0) + 0.002)
        prior_blend = _normalize(
            0.365 * et + 0.165 * rf + 0.25 * hist
            + 0.145 * soft_kernels + 0.075 * local
        )

        components = (
            tree_outputs + kernel_outputs + neighbor_outputs
            + [et, rf, hist, kernels, local, prior_blend]
        )

        columns = []
        for p in components:
            columns.append(p)
            columns.append(p - np.max(p, axis=1, keepdims=True))

        for p in (et, rf, hist, soft_kernels, local, prior_blend):
            clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
            columns.append(np.log(clipped))
            columns.append(np.log(clipped / (1.0 - clipped)))
            columns.append(
                np.broadcast_to(
                    np.max(p, axis=1, keepdims=True), p.shape
                )
            )

        columns.extend(local_info)
        columns.extend([
            et - rf, et - hist, et - kernels,
            hist - kernels, local - et, local - kernels,
            np.std(np.stack(tree_outputs[:6], axis=0), axis=0),
            np.std(np.stack(kernel_outputs, axis=0), axis=0),
            np.max(np.stack(components[:9], axis=0), axis=0),
            np.min(np.stack(components[:9], axis=0), axis=0),
        ])

        compact = features[0]
        for j in (0, 2, 3, 4, 5, 9, 10, 11, 12, 14):
            columns.append(
                np.broadcast_to(compact[:, j:j + 1], prior_blend.shape)
            )

        classes = np.broadcast_to(
            np.arange(7, dtype=np.float64)[None, :], prior_blend.shape
        )
        columns.append(classes)
        for c in range(7):
            columns.append(classes == c)

        meta = np.stack(columns, axis=2).astype(np.float32)
        return meta, prior_blend


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        X = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.ascontiguousarray(y_train, dtype=np.int64)
        seed = int(seed)
        features = _features(X)
        metrics = _metric_features(X)

        splitter = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        )
        oof = None

        for fold, (train, valid) in enumerate(splitter.split(X, y)):
            model = _BaseEnsemble(seed + 1009 * (fold + 1), False)
            model.fit(
                X[train],
                y[train],
                tuple(f[train] for f in features),
                tuple(z[train] for z in metrics),
            )

            for start in range(0, len(valid), 256):
                idx = valid[start:start + 256]
                meta, blend = model.predict_components(
                    X[idx],
                    tuple(f[idx] for f in features),
                    tuple(z[idx] for z in metrics),
                )
                if oof is None:
                    oof = np.empty(
                        (len(X), 7, meta.shape[2]), dtype=np.float32
                    )
                oof[idx] = meta
            del model

        meta_X = np.ascontiguousarray(oof.reshape(len(X) * 7, -1))
        meta_y = (y[:, None] == np.arange(7)[None, :]).astype(
            np.int32
        ).reshape(-1)

        self.meta_hist = _hist(
            seed + 7001, 145, 15, 0.057, 75, 3.5, 0.72
        )
        self.meta_hist.fit(meta_X, meta_y)

        self.meta_hist_small = _hist(
            seed + 7003, 195, 8, 0.049, 105, 5.0, 0.86
        )
        self.meta_hist_small.fit(meta_X, meta_y)

        self.meta_forest = ExtraTreesClassifier(
            n_estimators=320,
            max_features=0.36,
            criterion="gini",
            min_samples_leaf=22,
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 7007,
        )
        self.meta_forest.fit(meta_X, meta_y)

        del meta_X, meta_y, oof
        self.base = _BaseEnsemble(seed + 9001, True)
        self.base.fit(X, y, features, metrics)
        return self

    def _predict_block(self, X):
        features = _features(X)
        metrics = _metric_features(X)
        meta, blend = self.base.predict_components(X, features, metrics)
        flat = np.ascontiguousarray(meta.reshape(len(X) * 7, -1))

        p1 = self.meta_hist.predict_proba(flat)[:, 1].reshape(-1, 7)
        p2 = self.meta_hist_small.predict_proba(flat)[:, 1].reshape(-1, 7)

        p3 = np.zeros(len(flat), dtype=np.float64)
        for estimator in self.meta_forest.estimators_:
            p3 += estimator.tree_.predict(flat)[:, 1]
        p3 = p3.reshape(-1, 7) / len(self.meta_forest.estimators_)

        scores = (
            0.38 * _normalize(p1)
            + 0.26 * _normalize(p2)
            + 0.19 * _normalize(p3)
            + 0.17 * blend
        )
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            end = min(start + 256, len(X))
            result[start:end] = self._predict_block(X[start:end])
        return result
