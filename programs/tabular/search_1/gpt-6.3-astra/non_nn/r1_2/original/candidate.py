import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold


_SOIL_CODES = np.array([
    2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
    4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
    6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
    7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
    7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
], dtype=np.int32)


def _features(X):
    x = np.asarray(X, dtype=np.float32)
    e, a, s, h, v, r, m, n, p, f = x[:, :10].astype(np.float64).T

    wilderness = np.argmax(x[:, 10:14], axis=1)
    soil = np.argmax(x[:, 14:54], axis=1)
    code = _SOIL_CODES[soil]
    climate = code // 1000
    geology = (code // 100) % 10

    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    sa = np.sin(ar)
    ca = np.cos(ar)
    ss = np.sin(sr)
    cs = np.cos(sr)
    east = sa * ss
    north = ca * ss
    water = e - v
    dh = np.hypot(h, v)
    av = np.abs(v)
    ht = h + 30.0
    light = (m + n + p) / 3.0
    dmax = np.maximum(np.maximum(h, r), f)
    dmin = np.minimum(np.minimum(h, r), f)

    core = np.column_stack((
        x,
        wilderness,
        soil,
        climate,
        geology,
        water,
        dh,
        r + f,
        r - f,
        h + r,
        h + f,
        r - h,
        f - h,
        av,
        m - p,
        light,
        east,
        north,
        v / ht,
        np.minimum(r, f),
        np.maximum(r, f),
    )).astype(np.float32)

    rich = np.column_stack((
        core,
        sa,
        ca,
        ss,
        cs,
        np.sin(2.0 * ar),
        np.cos(2.0 * ar),
        np.mod(a + 180.0, 360.0),
        np.mod(a + 90.0, 360.0),
        s * sa,
        s * ca,
        e + v,
        e - av,
        e + av,
        e - 0.5 * v,
        e + 0.5 * v,
        e - 0.1 * h,
        e + 0.1 * h,
        water - 0.1 * h,
        water + 0.1 * h,
        v - h,
        v + h,
        av + h,
        h - av,
        np.arctan2(v, ht),
        av / ht,
        h * np.tan(sr),
        v - h * np.tan(sr),
        v + h * np.tan(sr),
        dh - h,
        np.hypot(r, f),
        np.hypot(h, r),
        np.hypot(h, f),
        np.abs(r - f),
        np.abs(r - h),
        np.abs(f - h),
        r + f + h,
        r + f - h,
        r - f + h,
        f - r + h,
        dmax,
        dmin,
        dmax - dmin,
        r + f + h - dmax - dmin,
        (r + 30.0) / (f + 30.0),
        (r + 30.0) / ht,
        (f + 30.0) / ht,
        h / (r + f + 60.0),
        (r - f) / (r + f + 60.0),
        (r - h) / (r + h + 60.0),
        (f - h) / (f + h + 60.0),
        r + dh,
        f + dh,
        r - dh,
        f - dh,
        m + p,
        m + n,
        n + p,
        m - n,
        n - p,
        m + p - 2.0 * n,
        np.maximum(np.maximum(m, n), p) -
        np.minimum(np.minimum(m, n), p),
        (m - p) / (m + p + 1.0),
        (m + p) / (n + 1.0),
        m * cs,
        n * cs,
        p * cs,
        s * v,
        s * h,
        e * cs,
        e - 3.0 * s,
        e + 3.0 * s,
        e - 0.05 * r,
        e + 0.05 * r,
        e - 0.05 * f,
        e + 0.05 * f,
        water - 0.05 * r,
        water + 0.05 * r,
        water - 0.05 * f,
        water + 0.05 * f,
        code,
        code // 100,
    )).astype(np.float32)

    compact = np.column_stack((
        x[:, :10],
        wilderness,
        soil,
        climate,
        geology,
        water,
        dh,
        av,
        r + f,
        r - f,
        r + h,
        f + h,
        r - h,
        f - h,
        v / ht,
        east,
        north,
        light,
        m - p,
        np.minimum(r, f),
        np.maximum(r, f),
        np.abs(r - f),
        e - 0.1 * h,
        e + 0.1 * h,
    )).astype(np.float32)

    spatial = np.column_stack((
        (e - 2750.0) / 65.0,
        (r - 1800.0) / 300.0,
        (f - 1800.0) / 300.0,
        (h - 200.0) / 155.0,
        (water - 2700.0) / 105.0,
    ))

    terrain = np.column_stack((
        east / 0.28,
        north / 0.28,
        (s - 15.0) / 23.0,
        (v - 40.0) / 75.0,
        (m - 210.0) / 100.0,
        (n - 220.0) / 110.0,
        (p - 140.0) / 105.0,
    ))

    local = np.column_stack((
        (e - 2750.0) / 42.0,
        (r - 1800.0) / 145.0,
        (f - 1800.0) / 145.0,
        (h - 200.0) / 115.0,
        (water - 2700.0) / 85.0,
    ))

    environmental = np.column_stack((
        (e - 2750.0) / 105.0,
        (water - 2700.0) / 145.0,
        (h - 200.0) / 275.0,
        (v - 40.0) / 90.0,
        (r - 1800.0) / 1050.0,
        (f - 1800.0) / 1050.0,
        east / 0.34,
        north / 0.34,
        (s - 15.0) / 26.0,
    ))

    cats = np.column_stack((
        wilderness, soil, climate, geology
    )).astype(np.int32)

    return (
        np.ascontiguousarray(core),
        np.ascontiguousarray(rich),
        np.ascontiguousarray(compact),
        np.ascontiguousarray(spatial),
        np.ascontiguousarray(terrain),
        np.ascontiguousarray(local),
        np.ascontiguousarray(environmental),
        np.ascontiguousarray(cats),
    )


def _subset(features, idx):
    return tuple(a[idx] for a in features)


def _tree_models(seed, final):
    scale = 1.55 if final else 1.0
    return [
        (
            0,
            ExtraTreesClassifier(
                n_estimators=int(400 * scale),
                max_features=0.45,
                min_samples_leaf=1,
                criterion="gini",
                random_state=seed + 11,
                n_jobs=1,
            ),
        ),
        (
            1,
            ExtraTreesClassifier(
                n_estimators=int(430 * scale),
                max_features=0.23,
                min_samples_leaf=1,
                criterion="entropy",
                random_state=seed + 23,
                n_jobs=1,
            ),
        ),
        (
            0,
            RandomForestClassifier(
                n_estimators=int(320 * scale),
                max_features=0.38,
                min_samples_leaf=1,
                bootstrap=True,
                random_state=seed + 37,
                n_jobs=1,
            ),
        ),
        (
            1,
            RandomForestClassifier(
                n_estimators=int(340 * scale),
                max_features=0.18,
                min_samples_leaf=1,
                bootstrap=True,
                criterion="entropy",
                random_state=seed + 47,
                n_jobs=1,
            ),
        ),
        (
            0,
            HistGradientBoostingClassifier(
                max_iter=310,
                learning_rate=0.075,
                max_leaf_nodes=25,
                min_samples_leaf=14,
                l2_regularization=1.5,
                max_bins=255,
                early_stopping=False,
                random_state=seed + 59,
            ),
        ),
        (
            1,
            HistGradientBoostingClassifier(
                max_iter=255,
                learning_rate=0.083,
                max_leaf_nodes=31,
                min_samples_leaf=12,
                l2_regularization=2.0,
                max_features=0.65,
                max_bins=255,
                early_stopping=False,
                random_state=seed + 71,
            ),
        ),
    ]


class _PackedForest:
    def __init__(self, model):
        estimators = model.estimators_
        sizes = np.array(
            [t.tree_.node_count for t in estimators], dtype=np.int64
        )
        self.roots = np.cumsum(np.r_[0, sizes[:-1]]).astype(np.int32)
        total = int(sizes.sum())
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.leaf_id = np.empty(total, dtype=np.int32)

        nleaves = sum(t.tree_.n_leaves for t in estimators)
        self.values = np.empty((nleaves, 7), dtype=np.float32)
        self.depth = max(t.tree_.max_depth for t in estimators)
        k = 0

        for root, estimator in zip(self.roots, estimators):
            t = estimator.tree_
            root = int(root)
            stop = root + t.node_count
            sl = slice(root, stop)
            leaf = t.children_left < 0
            ids = np.arange(root, stop, dtype=np.int32)
            self.left[sl] = np.where(leaf, ids, t.children_left + root)
            self.right[sl] = np.where(leaf, ids, t.children_right + root)
            self.feature[sl] = np.where(leaf, 0, t.feature)
            self.threshold[sl] = t.threshold
            count = int(leaf.sum())
            self.leaf_id[sl][leaf] = np.arange(k, k + count, dtype=np.int32)
            val = t.value[leaf, 0, :]
            val = val / val.sum(axis=1, keepdims=True)
            self.values[k:k + count] = val
            k += count

    def predict_proba(self, X):
        out = np.empty((len(X), 7), dtype=np.float64)
        for start in range(0, len(X), 128):
            x = X[start:start + 128]
            rows = np.arange(len(x))[:, None]
            nodes = np.broadcast_to(self.roots, (len(x), len(self.roots)))
            for _ in range(self.depth):
                left = self.left[nodes]
                right = self.right[nodes]
                values = x[rows, self.feature[nodes]]
                nodes = np.where(
                    values <= self.threshold[nodes], left, right
                )
                if np.all(left == right):
                    break
            out[start:start + len(x)] = self.values[
                self.leaf_id[nodes]
            ].mean(axis=1, dtype=np.float64)
        return out


class _PackedBoost:
    def __init__(self, model):
        trees = [t for iteration in model._predictors for t in iteration]
        self.n_outputs = len(model._predictors[0])
        self.base = np.asarray(
            model._baseline_prediction, dtype=np.float64
        ).reshape(1, -1)
        sizes = np.array([len(t.nodes) for t in trees], dtype=np.int64)
        self.roots = np.cumsum(np.r_[0, sizes[:-1]]).astype(np.int32)
        total = int(sizes.sum())
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.values = np.empty(total, dtype=np.float64)
        self.depth = 0

        for root, predictor in zip(self.roots, trees):
            t = predictor.nodes
            root = int(root)
            stop = root + len(t)
            sl = slice(root, stop)
            leaf = t["is_leaf"].astype(bool)
            ids = np.arange(root, stop, dtype=np.int32)
            self.left[sl] = np.where(leaf, ids, t["left"] + root)
            self.right[sl] = np.where(leaf, ids, t["right"] + root)
            self.feature[sl] = np.where(leaf, 0, t["feature_idx"])
            self.threshold[sl] = t["num_threshold"]
            self.values[sl] = t["value"]
            self.depth = max(self.depth, int(t["depth"].max()))

    def predict_proba(self, X):
        result = np.empty((len(X), self.n_outputs), dtype=np.float64)
        for start in range(0, len(X), 128):
            x = X[start:start + 128]
            rows = np.arange(len(x))[:, None]
            nodes = np.broadcast_to(self.roots, (len(x), len(self.roots)))
            for _ in range(self.depth):
                values = x[rows, self.feature[nodes]]
                nodes = np.where(
                    values <= self.threshold[nodes],
                    self.left[nodes],
                    self.right[nodes],
                )
            scores = self.values[nodes].reshape(
                len(x), -1, self.n_outputs
            ).sum(axis=1)
            result[start:start + len(x)] = scores + self.base

        if self.n_outputs == 1:
            q = expit(result[:, 0])
            return np.column_stack((1.0 - q, q))
        return softmax(result, axis=1)


def _torch_sqdist(x):
    norms = torch.sum(x * x, dim=1)
    d = torch.mm(x, x.T)
    d.mul_(-2.0)
    d.add_(norms[:, None])
    d.add_(norms[None, :])
    d.clamp_min_(0.0)
    d.fill_diagonal_(0.0)
    return d


def _torch_matern(d, scale):
    z = torch.sqrt(d) * scale
    return (1.0 + z) * torch.exp(-z)


def _np_matern(d, scale):
    z = np.sqrt(d) * scale
    return (1.0 + z) * np.exp(-z)


class _SpatialModels:
    def fit(self, features, y):
        self.spatial = features[3]
        self.terrain = features[4]
        self.local = features[5]
        self.environmental = features[6]
        self.cats = features[7]
        self.y = np.asarray(y, dtype=np.int64)
        self.target = np.eye(7, dtype=np.float64)[self.y]
        self.prior = self.target.mean(axis=0)
        self.by_class = [
            np.flatnonzero(self.y == j) for j in range(7)
        ]
        self.coefs = []

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float64

        def tensor(x):
            return torch.as_tensor(x, dtype=dtype, device=device)

        def solve(kernel, ridge):
            kernel.diagonal().add_(ridge)
            factor = torch.linalg.cholesky(kernel)
            alpha = torch.cholesky_solve(target, factor)
            self.coefs.append(alpha.cpu().numpy().copy())

        with torch.inference_mode():
            target = tensor(self.target - self.prior)
            cat = torch.as_tensor(
                self.cats, dtype=torch.int32, device=device
            )
            ds = _torch_sqdist(tensor(self.spatial))
            dt = _torch_sqdist(tensor(self.terrain))

            wild = (cat[:, 0, None] != cat[None, :, 0]).to(dtype)
            soil = (cat[:, 1, None] != cat[None, :, 1]).to(dtype)
            climate = (cat[:, 2, None] != cat[None, :, 2]).to(dtype)

            d = ds + 0.14 * dt
            d.add_(wild, alpha=14.0)
            d.add_(soil, alpha=0.52)
            d.add_(climate, alpha=0.22)
            k = _torch_matern(d, 0.86)
            del d
            solve(k, 0.165)
            del k

            d = ds * 0.63 + dt * 0.62
            d.add_(wild, alpha=8.0)
            d.add_(soil, alpha=1.65)
            d.add_(climate, alpha=0.35)
            k = torch.exp(-0.53 * torch.sqrt(d))
            del d
            solve(k, 0.105)
            del k, dt

            dl = _torch_sqdist(tensor(self.local))
            dl.add_(wild, alpha=30.0)
            k = _torch_matern(dl, 0.58)
            k.mul_(1.0 - 0.23 * soil)
            del dl
            solve(k, 0.24)
            del k

            de = _torch_sqdist(tensor(self.environmental))
            de.add_(wild, alpha=7.0)
            de.add_(soil, alpha=1.35)
            de.add_(climate, alpha=0.55)
            k = _torch_matern(de, 1.05)
            del de
            solve(k, 0.23)
            del k

            ds.add_(wild, alpha=15.0)
            k = torch.exp(-0.19 * ds)
            k.mul_(1.0 - 0.38 * soil)
            k.add_(_torch_matern(ds, 1.65), alpha=0.45)
            solve(k, 0.38)

            del ds, wild, soil, climate, k, target, cat

        return self

    def _ridge(self, kernel, idx):
        return (
            np.einsum(
                "ij,jk->ik", kernel, self.coefs[idx], optimize=False
            ) + self.prior
        )

    def _neighbors(self, d):
        count = min(48, d.shape[1])
        indices = np.argpartition(d, count - 1, axis=1)[:, :count]
        distances = np.take_along_axis(d, indices, axis=1)
        order = np.argsort(distances, axis=1, kind="stable")
        indices = np.take_along_axis(indices, order, axis=1)
        distances = np.sqrt(np.take_along_axis(distances, order, axis=1))
        labels = self.target[indices]

        outputs = []
        for k, power in ((5, 1.25), (16, 1.8), (48, 2.15)):
            dist = distances[:, :k]
            w = (dist + 0.12) ** (-power)
            w /= w.sum(axis=1, keepdims=True)
            outputs.append(
                np.einsum(
                    "ij,ijk->ik", w, labels[:, :k], optimize=False
                )
            )

        scale = np.maximum(distances[:, 7:8], 0.08)
        weights = np.exp(-1.15 * (distances / scale) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        outputs.append(
            np.einsum("ij,ijk->ik", weights, labels, optimize=False)
        )

        nearest = np.column_stack([
            np.min(d[:, idx], axis=1) for idx in self.by_class
        ])
        nearest = np.sqrt(nearest)
        outputs.append(1.0 / (0.25 + nearest))
        outputs.append(
            np.exp(-nearest / np.maximum(distances[:, 4:5], 0.08))
        )
        return outputs

    def _block(self, features):
        spatial, terrain, local, env, cats = features[3:]
        ds = cdist(spatial, self.spatial, metric="sqeuclidean")
        dt = cdist(terrain, self.terrain, metric="sqeuclidean")
        wild = cats[:, 0, None] != self.cats[None, :, 0]
        soil = cats[:, 1, None] != self.cats[None, :, 1]
        climate = cats[:, 2, None] != self.cats[None, :, 2]

        ridge = []
        neighbors = []

        d = ds + 0.14 * dt
        d += 14.0 * wild
        d += 0.52 * soil
        d += 0.22 * climate
        ridge.append(self._ridge(_np_matern(d, 0.86), 0))
        neighbors.extend(self._neighbors(d))

        d = 0.63 * ds + 0.62 * dt
        d += 8.0 * wild
        d += 1.65 * soil
        d += 0.35 * climate
        ridge.append(self._ridge(np.exp(-0.53 * np.sqrt(d)), 1))
        neighbors.extend(self._neighbors(d))
        del dt, d

        dl = cdist(local, self.local, metric="sqeuclidean")
        dl += 30.0 * wild
        kernel = _np_matern(dl, 0.58)
        kernel *= 1.0 - 0.23 * soil
        ridge.append(self._ridge(kernel, 2))
        neighbors.extend(self._neighbors(dl))
        del dl, kernel

        de = cdist(env, self.environmental, metric="sqeuclidean")
        de += 7.0 * wild
        de += 1.35 * soil
        de += 0.55 * climate
        ridge.append(self._ridge(_np_matern(de, 1.05), 3))
        neighbors.extend(self._neighbors(de))
        del de

        ds += 15.0 * wild
        kernel = np.exp(-0.19 * ds)
        kernel *= 1.0 - 0.38 * soil
        kernel += 0.45 * _np_matern(ds, 1.65)
        ridge.append(self._ridge(kernel, 4))

        return np.stack(ridge + neighbors, axis=2)

    def predict_features(self, features):
        result = np.empty((len(features[0]), 7, 29), dtype=np.float64)
        for start in range(0, len(result), 96):
            stop = min(start + 96, len(result))
            result[start:stop] = self._block(
                _subset(features, slice(start, stop))
            )
        return result


def _other_maximum(x):
    top = np.max(x, axis=1, keepdims=True)
    second = np.partition(x, -2, axis=1)[:, -2:-1]
    return np.where(x == top, second, top)


def _meta_features(pred, compact):
    trees = pred[:, :, :6]
    ridge = pred[:, :, 6:11]
    neighbors = pred[:, :, 11:]

    et = trees[:, :, :2].mean(axis=2)
    rf = trees[:, :, 2:4].mean(axis=2)
    boost = trees[:, :, 4:6].mean(axis=2)
    forest = trees[:, :, :4].mean(axis=2)
    tree_avg = trees.mean(axis=2)
    kernel = ridge.mean(axis=2)
    local_kernel = ridge[:, :, [0, 2, 4]].mean(axis=2)
    near = neighbors[:, :, [
        0, 1, 3, 6, 7, 9, 12, 13, 15, 18, 19, 21
    ]].mean(axis=2)

    kernel_prob = np.maximum(kernel, 0.0)
    kernel_prob /= np.maximum(
        kernel_prob.sum(axis=1, keepdims=True), 1e-12
    )

    blend = (
        0.29 * et + 0.23 * rf + 0.24 * boost +
        0.16 * kernel_prob + 0.08 * near
    )

    columns = [pred]

    for value in (
        et, rf, boost, forest, tree_avg, kernel, local_kernel,
        near, kernel_prob, blend
    ):
        other = _other_maximum(value)
        columns.append(np.stack((
            value,
            other,
            value - other,
        ), axis=2))

    for value in (et, rf, boost, kernel_prob, near, blend):
        columns.append(
            np.log(np.maximum(value, 1e-6))[:, :, None]
        )

    columns.append(np.stack((
        trees.std(axis=2),
        ridge.std(axis=2),
        trees.max(axis=2),
        trees.min(axis=2),
        et - rf,
        forest - boost,
        tree_avg - kernel,
        tree_avg - near,
        kernel - near,
        (trees == trees.max(axis=1, keepdims=True)).mean(axis=2),
        (ridge == ridge.max(axis=1, keepdims=True)).mean(axis=2),
    ), axis=2))

    rank = np.sum(
        blend[:, None, :] > blend[:, :, None], axis=2
    )
    columns.append(rank[:, :, None])

    for value in (tree_avg, kernel_prob, near, blend):
        entropy = -np.sum(
            value * np.log(np.maximum(value, 1e-12)), axis=1
        )
        largest = np.max(value, axis=1)
        second = np.partition(value, -2, axis=1)[:, -2]
        context = np.column_stack((
            entropy, largest, second, largest - second
        ))
        columns.append(np.broadcast_to(
            context[:, None, :], (len(pred), 7, context.shape[1])
        ))

    columns.append(np.broadcast_to(
        np.eye(7, dtype=np.float64)[None, :, :],
        (len(pred), 7, 7),
    ))

    context = compact[:, [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
        14, 15, 17, 18, 23, 24, 25
    ]]
    columns.append(np.broadcast_to(
        context[:, None, :], (len(pred), 7, context.shape[1])
    ))

    meta = np.concatenate(columns, axis=2)
    return np.ascontiguousarray(
        meta.reshape(len(pred) * 7, -1), dtype=np.float32
    ), blend


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        seed = int(seed)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        features = _features(X_train)
        count = len(y)
        oof = np.empty((count, 7, 35), dtype=np.float64)

        splitter = StratifiedKFold(
            n_splits=6, shuffle=True, random_state=seed
        )

        for fold, (train, valid) in enumerate(
            splitter.split(features[0], y)
        ):
            tr = _subset(features, train)
            va = _subset(features, valid)
            yt = y[train]
            models = _tree_models(seed + 1009 * (fold + 1), False)

            for j, (feature_id, model) in enumerate(models):
                model.fit(tr[feature_id], yt)
                oof[valid, :, j] = model.predict_proba(va[feature_id])
                models[j] = None
                del model

            spatial_model = _SpatialModels().fit(tr, yt)
            oof[valid, :, 6:] = spatial_model.predict_features(va)
            del spatial_model, tr, va

        meta_x, _ = _meta_features(oof, features[2])
        meta_y = (y[:, None] == np.arange(7)[None, :]).astype(
            np.int32
        ).reshape(-1)

        self.meta_models = []
        settings = [
            (115, 0.066, 8, 85, 7.0, 1.0),
            (150, 0.048, 12, 100, 10.0, 0.72),
            (105, 0.075, 6, 65, 4.0, 0.82),
        ]
        for j, (iterations, lr, leaves, minimum, reg, fraction) in enumerate(
            settings
        ):
            model = HistGradientBoostingClassifier(
                learning_rate=lr,
                max_iter=iterations,
                max_leaf_nodes=leaves,
                min_samples_leaf=minimum,
                l2_regularization=reg,
                max_features=fraction,
                max_bins=255,
                early_stopping=False,
                random_state=seed + 8101 + j,
            )
            model.fit(meta_x, meta_y)
            self.meta_models.append(_PackedBoost(model))
            del model

        del meta_x, meta_y, oof

        self.models = []
        models = _tree_models(seed + 17011, True)
        for j, (feature_id, model) in enumerate(models):
            model.fit(features[feature_id], y)
            if isinstance(model, HistGradientBoostingClassifier):
                packed = _PackedBoost(model)
            else:
                packed = _PackedForest(model)
            self.models.append((feature_id, packed))
            models[j] = None
            del model

        self.spatial_model = _SpatialModels().fit(features, y)
        return self

    def predict(self, X):
        x = np.asarray(X, dtype=np.float32)
        if len(x) == 0:
            return np.empty(0, dtype=np.int64)

        result = np.empty(len(x), dtype=np.int64)

        for start in range(0, len(x), 256):
            stop = min(start + 256, len(x))
            features = _features(x[start:stop])
            pred = np.empty((stop - start, 7, 35), dtype=np.float64)

            for j, (feature_id, model) in enumerate(self.models):
                pred[:, :, j] = model.predict_proba(features[feature_id])

            pred[:, :, 6:] = self.spatial_model.predict_features(features)
            meta_x, blend = _meta_features(pred, features[2])

            scores = np.zeros((stop - start, 7), dtype=np.float64)
            for model in self.meta_models:
                scores += model.predict_proba(meta_x)[:, 1].reshape(-1, 7)

            scores /= np.maximum(scores.sum(axis=1, keepdims=True), 1e-12)
            scores = 0.82 * scores + 0.18 * blend
            result[start:stop] = np.argmax(scores, axis=1)

        return result
