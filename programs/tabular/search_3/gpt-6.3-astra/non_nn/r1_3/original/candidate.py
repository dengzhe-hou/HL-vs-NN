import math
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


_NCLASS = 7


def _normalize(p):
    p = np.maximum(p, 1e-12)
    return p / p.sum(axis=1, keepdims=True)


def _power(p, a):
    return _normalize(np.maximum(p, 1e-10) ** a)


def _features(X):
    X = np.asarray(X, dtype=np.float32)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    wild = np.argmax(X[:, 10:14], axis=1).astype(np.float32)
    soil = np.argmax(X[:, 14:54], axis=1).astype(np.float32)

    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    sn = np.sin(ar)
    cs = np.cos(ar)
    dx = sn * np.sin(sr)
    dy = cs * np.sin(sr)

    water = e - v
    dh = np.hypot(h, v)
    av = np.abs(v)
    grad = v / (h + 30.0)
    angle = np.arctan2(v, h + 1.0)
    shade = (m + n + t) / 3.0
    contrast = m - t
    span = np.maximum(np.maximum(m, n), t) - np.minimum(np.minimum(m, n), t)

    compact = np.column_stack((
        X[:, :10], water, dh, av, grad,
        r + f, r - f, np.abs(r - f),
        h + r, h + f, sn, cs, dx, dy,
        shade, contrast, wild, soil, X[:, 10:]
    )).astype(np.float32)

    engineered = np.column_stack((
        water, dh, av, grad, angle,
        e + v, e - 0.5 * v,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        water - 0.05 * h, water + 0.05 * h,
        r + f, r - f, np.abs(r - f),
        r + h, r - h, np.abs(r - h),
        f + h, f - h, np.abs(f - h),
        r + f + h, r + f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        r / (f + 100.0), h / (r + 100.0), h / (f + 100.0),
        np.log1p(h), np.log1p(r), np.log1p(f),
        sn, cs, dx, dy, np.cos(sr),
        (a + 180.0) % 360.0,
        (a + 90.0) % 360.0,
        np.abs(a - 180.0),
        s * sn, s * cs,
        shade, contrast, span, m + t, n - m, n - t,
        2.0 * n - m - t,
        m / (n + 1.0), t / (n + 1.0),
        s * h, s * v,
        v - h * np.tan(sr),
        v + h * np.tan(sr)
    )).astype(np.float32)

    extended = np.column_stack((
        X[:, :10], engineered, wild, soil, X[:, 10:]
    )).astype(np.float32)

    terrain = np.column_stack((
        e, h, v, r, f, water, dh, grad,
        s, a, m, n, t, dx, dy, sn, cs,
        r + f, r - f, r + h, f + h,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        contrast, shade, wild, soil
    )).astype(np.float32)

    categorical = np.column_stack((
        X[:, :10], engineered, wild, soil
    )).astype(np.float32)

    context = np.column_stack((
        e, h, v, r, f, s, water, wild, soil, dx, dy
    )).astype(np.float32)

    return compact, extended, terrain, categorical, context


def _metric_features(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, t, f = X[:, :10].T
    w = X[:, 10:14]
    soil = X[:, 14:54]
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    dx = np.sin(ar) * np.sin(sr)
    dy = np.cos(ar) * np.sin(sr)
    water = e - v
    dh = np.hypot(h, v)

    geo = np.column_stack((
        e / 34.0, water / 55.0,
        h / 145.0, r / 210.0, f / 210.0,
        v / 75.0, w * 15.0
    ))

    spatial = np.column_stack((
        e / 45.0, water / 85.0,
        h / 180.0, r / 260.0, f / 260.0,
        dx / 0.30, dy / 0.30,
        s / 22.0, w * 12.0, soil * 1.55
    ))

    local = np.column_stack((
        e / 68.0, water / 100.0,
        h / 240.0, v / 68.0, r / 420.0, f / 420.0,
        dx / 0.17, dy / 0.17,
        m / 75.0, n / 70.0, t / 95.0,
        w * 8.0, soil * 1.25
    ))

    ecological = np.column_stack((
        e / 80.0, water / 130.0,
        np.log1p(h / 60.0) / 1.6,
        v / 55.0, r / 780.0, f / 780.0,
        dx / 0.21, dy / 0.21,
        s / 20.0, w * 5.0, soil * 2.0
    ))

    ridge = np.column_stack((
        e / 155.0, water / 240.0,
        h / 370.0, v / 85.0,
        r / 1050.0, f / 1050.0,
        dx / 0.31, dy / 0.31,
        s / 25.0,
        m / 100.0, n / 100.0, t / 130.0,
        np.log1p(dh / 60.0) / 2.0,
        w * 1.8, soil * 0.95
    ))

    return tuple(np.ascontiguousarray(z) for z in
                 (geo, spatial, local, ecological, ridge))


class _PackedForest:
    def __init__(self, model):
        trees = [est.tree_ for est in model.estimators_]
        sizes = np.asarray([tr.node_count for tr in trees], dtype=np.int64)
        offsets = np.cumsum(sizes) - sizes
        total = int(sizes.sum())
        self.roots = offsets.astype(np.int32)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.feature = np.empty(total, dtype=np.int16)
        self.threshold = np.empty(total, dtype=np.float64)
        self.leaf_id = np.empty(total, dtype=np.int32)
        self.depth = max(tr.max_depth for tr in trees)
        leaf_count = sum(tr.n_leaves for tr in trees)
        self.values = np.empty((leaf_count, _NCLASS), dtype=np.float32)

        next_leaf = 0
        for tr, off in zip(trees, offsets):
            off = int(off)
            end = off + tr.node_count
            sl = slice(off, end)
            mask = tr.children_left < 0
            idx = np.flatnonzero(mask)
            leaf_nodes = idx + off
            self.left[sl] = tr.children_left + off
            self.right[sl] = tr.children_right + off
            self.left[leaf_nodes] = leaf_nodes
            self.right[leaf_nodes] = leaf_nodes
            self.feature[sl] = np.maximum(tr.feature, 0)
            self.threshold[sl] = tr.threshold
            count = len(idx)
            self.leaf_id[leaf_nodes] = np.arange(
                next_leaf, next_leaf + count, dtype=np.int32
            )
            val = tr.value[idx, 0, :]
            val = val / val.sum(axis=1, keepdims=True)
            self.values[next_leaf:next_leaf + count] = val
            next_leaf += count

    def predict_proba(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        out = np.empty((len(X), _NCLASS), dtype=np.float64)
        for start in range(0, len(X), 96):
            z = X[start:start + 96]
            row = np.arange(len(z))[:, None]
            nodes = np.broadcast_to(self.roots, (len(z), len(self.roots)))
            for _ in range(self.depth):
                feature = self.feature[nodes]
                go_left = z[row, feature] <= self.threshold[nodes]
                updated = np.where(go_left, self.left[nodes], self.right[nodes])
                if np.array_equal(updated, nodes):
                    break
                nodes = updated
            leaf = self.leaf_id[nodes]
            out[start:start + len(z)] = self.values[leaf].mean(
                axis=1, dtype=np.float64
            )
        return out


def _kernel_inplace(d2, kind):
    np.maximum(d2, 0.0, out=d2)
    np.sqrt(d2, out=d2)
    if kind == 0:
        return 0.65 * np.exp(-0.82 * d2) + 0.35 * np.exp(-0.16 * d2 * d2)
    return (1.0 + 1.12 * d2) * np.exp(-1.12 * d2)


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        targets = np.eye(_NCLASS, dtype=np.float64)[y]
        self.mean = targets.mean(axis=0)
        targets -= self.mean
        penalty = 0.055 if self.kind == 0 else 0.105

        if torch.cuda.is_available():
            device = torch.device("cuda")
            z = torch.as_tensor(self.X, device=device, dtype=torch.float64)
            norm = (z * z).sum(dim=1)
            K = torch.mm(z, z.T)
            K.mul_(-2.0)
            K.add_(norm[:, None])
            K.add_(norm[None, :])
            K.clamp_min_(0.0)
            K.sqrt_()
            if self.kind == 0:
                other = K.square().mul_(-0.16).exp_().mul_(0.35)
                K.mul_(-0.82).exp_().mul_(0.65).add_(other)
                del other
            else:
                K.mul_(1.12)
                other = K.clone().neg_().exp_()
                K.add_(1.0).mul_(other)
                del other
            K.diagonal().fill_(1.0 + penalty)
            rhs = torch.as_tensor(targets, device=device, dtype=torch.float64)
            L = torch.linalg.cholesky(K)
            del K
            coef = torch.cholesky_solve(rhs, L)
            self.coef = np.ascontiguousarray(coef.cpu().numpy())
            del L, coef, rhs, z, norm
        else:
            from scipy.linalg import cho_factor, cho_solve
            K = cdist(self.X, self.X, metric="sqeuclidean")
            K = _kernel_inplace(K, self.kind)
            K.flat[::len(K) + 1] += penalty
            factor = cho_factor(K, lower=True, overwrite_a=True, check_finite=False)
            self.coef = cho_solve(factor, targets, check_finite=False)
        return self

    def predict(self, X):
        out = np.empty((len(X), _NCLASS), dtype=np.float64)
        for start in range(0, len(X), 192):
            z = X[start:start + 192]
            d = cdist(z, self.X, metric="sqeuclidean")
            k = _kernel_inplace(d, self.kind)
            out[start:start + len(z)] = (
                np.einsum("ij,jk->ik", k, self.coef, optimize=False) + self.mean
            )
        return out


def _neighbor_features(train, y, query):
    count = len(query)
    result = np.empty((count, _NCLASS, 8), dtype=np.float32)
    classes = [np.flatnonzero(y == c) for c in range(_NCLASS)]
    eye = np.eye(_NCLASS, dtype=np.float64)
    k = min(32, len(train))

    for start in range(0, count, 128):
        z = query[start:start + 128]
        d = cdist(z, train, metric="sqeuclidean")
        rows = np.arange(len(z))[:, None]
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        ds = d[rows, idx]
        order = np.argsort(ds, axis=1, kind="stable")
        idx = idx[rows, order]
        ds = np.sqrt(ds[rows, order] + 1e-10)
        lab = eye[y[idx]]
        scale = np.maximum(ds[:, 7:8], 1e-5)

        w1 = 1.0 / (ds + 0.10 * scale + 1e-6) ** 2
        w2 = np.exp(-1.35 * ds / scale)
        w3 = 1.0 / (ds[:, :5] + 0.15 * scale + 1e-6)

        out = result[start:start + len(z)]
        out[:, :, 0] = lab[:, 0]
        out[:, :, 1] = np.einsum(
            "ij,ijk->ik", w3, lab[:, :5], optimize=False
        ) / w3.sum(axis=1, keepdims=True)
        out[:, :, 2] = np.einsum(
            "ij,ijk->ik", w1, lab, optimize=False
        ) / w1.sum(axis=1, keepdims=True)
        out[:, :, 3] = np.einsum(
            "ij,ijk->ik", w2, lab, optimize=False
        ) / w2.sum(axis=1, keepdims=True)
        out[:, :, 4] = lab[:, :16].mean(axis=1)

        for c, ids in enumerate(classes):
            dc = d[:, ids]
            small = np.partition(dc, 2, axis=1)[:, :3]
            near = np.sqrt(small.min(axis=1) + 1e-10)
            third = np.sqrt(small.max(axis=1) + 1e-10)
            out[:, c, 5] = np.log1p(near)
            out[:, c, 6] = np.log(
                (near + 0.1 * scale[:, 0] + 1e-6) /
                (ds[:, 0] + 0.1 * scale[:, 0] + 1e-6)
            )
            out[:, c, 7] = np.log(
                (third + 1e-6) / (scale[:, 0] + 1e-6)
            )
    return result


_FOREST_SPECS = (
    (0, "extra", "gini", 0.24, 1, False),
    (1, "extra", "entropy", 0.22, 1, False),
    (2, "extra", "gini", 0.38, 1, False),
    (1, "random", "gini", 0.20, 1, True),
    (0, "random", "entropy", 0.32, 1, True),
)


def _fit_forest(spec, X, y, seed, final):
    _, family, criterion, mf, leaf, bootstrap = spec
    cls = ExtraTreesClassifier if family == "extra" else RandomForestClassifier
    ntrees = (800 if family == "extra" else 600) if final else (
        350 if family == "extra" else 260
    )
    model = cls(
        n_estimators=ntrees,
        criterion=criterion,
        max_features=mf,
        min_samples_leaf=leaf,
        bootstrap=bootstrap,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(X, y)
    return model


def _fit_booster(X, y, seed, kind):
    if kind == 0:
        model = HistGradientBoostingClassifier(
            learning_rate=0.085,
            max_iter=265,
            max_leaf_nodes=31,
            min_samples_leaf=12,
            l2_regularization=0.45,
            max_features=0.78,
            early_stopping=False,
            categorical_features=None,
            random_state=seed,
        )
    else:
        cat = np.zeros(X.shape[1], dtype=bool)
        cat[-2:] = True
        model = HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=235,
            max_leaf_nodes=51,
            min_samples_leaf=9,
            l2_regularization=0.8,
            max_features=0.72,
            early_stopping=False,
            categorical_features=cat,
            random_state=seed,
        )
    model.fit(X, y)
    return model


def _ridge_prob(raw):
    logits = 5.2 * raw
    logits -= logits.max(axis=1, keepdims=True)
    return _normalize(np.exp(logits))


def _reference(base):
    extra = base[:, :, :3].mean(axis=2)
    random = base[:, :, 3:5].mean(axis=2)
    boost = base[:, :, 5:7].mean(axis=2)
    ridge = base[:, :, 7:9].mean(axis=2)
    return _normalize(
        0.41 * _power(extra, 1.45) +
        0.25 * _power(random, 1.45) +
        0.26 * _power(boost, 0.72) +
        0.08 * ridge
    )


def _blend_inputs(base, neighbors):
    extra = base[:, :, :3].mean(axis=2)
    random = base[:, :, 3:5].mean(axis=2)
    boost = base[:, :, 5:7].mean(axis=2)
    parts = []
    for i in range(5):
        parts.append(_power(base[:, :, i], 1.5))
    for i in range(5, 7):
        parts.append(_power(base[:, :, i], 0.70))
    parts.extend((
        base[:, :, 7], base[:, :, 8],
        _power(extra, 2.0), _power(random, 2.0),
        _power(boost, 0.48), _power(boost, 1.0),
        _reference(base)
    ))
    for j in range(4):
        parts.append(_power(neighbors[:, :, j * 8 + 2], 1.15))
    return np.stack(parts, axis=2)


def _fit_blend(inputs, y):
    A = inputs.reshape(-1, inputs.shape[2]).astype(np.float64)
    b = np.eye(_NCLASS, dtype=np.float64)[y].reshape(-1)
    k = A.shape[1]
    prior = np.zeros(k, dtype=np.float64)
    prior[:3] = 0.12
    prior[3:5] = 0.10
    prior[5:7] = 0.12
    prior[7:9] = 0.035
    prior[13] = 0.13
    gram = A.T @ A
    rhs = A.T @ b
    penalty = 12.0
    gram += np.eye(k) * penalty
    rhs += penalty * prior

    active = list(range(k))
    weights = np.zeros(k, dtype=np.float64)
    while active:
        G = gram[np.ix_(active, active)]
        h = rhs[active]
        ones = np.ones(len(active))
        u = np.linalg.solve(G, h)
        v = np.linalg.solve(G, ones)
        sol = u + v * ((1.0 - u.sum()) / v.sum())
        if sol.min() >= -1e-10:
            weights[active] = np.maximum(sol, 0.0)
            break
        active.pop(int(np.argmin(sol)))
    return weights / weights.sum()


def _apply_blend(inputs, weights):
    return np.einsum("ijk,k->ij", inputs, weights, optimize=False)


def _rival_values(p, rival):
    return np.take_along_axis(p, rival, axis=1)


def _meta_features(base, neighbors, context, raw_ridge):
    count = len(base)
    ref = _reference(base)
    order = np.argsort(-ref, axis=1, kind="stable")
    top = order[:, 0]
    second = order[:, 1]
    cls = np.arange(_NCLASS)[None, :]
    rival = np.where(cls == top[:, None], second[:, None], top[:, None])
    features = []

    def add(z):
        features.append(np.asarray(z, dtype=np.float32))

    def relative(p, ratio=False):
        other = _rival_values(p, rival)
        add(p)
        add(p - other)
        if ratio:
            add(np.log((p + 0.002) / (other + 0.002)))

    relative(ref, True)
    add(_rival_values(ref, rival))
    add(np.argsort(order, axis=1))
    add(np.broadcast_to(cls, (count, _NCLASS)))
    add(rival)

    groups = (
        base[:, :, :3].mean(axis=2),
        base[:, :, 3:5].mean(axis=2),
        base[:, :, 5:7].mean(axis=2),
        base[:, :, 7:9].mean(axis=2)
    )
    for p in groups:
        relative(p, True)
        add(_rival_values(p, rival))

    for i in range(base.shape[2]):
        relative(base[:, :, i])

    for i in range(raw_ridge.shape[2]):
        relative(raw_ridge[:, :, i])

    add(base[:, :, :5].std(axis=2))
    add(base[:, :, 5:7].min(axis=2))
    add(base[:, :, 5:7].max(axis=2))
    add(base[:, :, :5].min(axis=2))
    add(base[:, :, :5].max(axis=2))
    add((np.argmax(base, axis=1)[:, None, :] == cls[:, :, None]).mean(axis=2))

    for j in range(4):
        offset = 8 * j
        for k in range(8):
            p = neighbors[:, :, offset + k]
            add(p)
            if k in (1, 2, 3, 5, 6, 7):
                add(p - _rival_values(p, rival))

    local_votes = neighbors[:, :, 2::8]
    relative(local_votes.mean(axis=2))
    add(local_votes.std(axis=2))
    add(local_votes.max(axis=2))
    add(local_votes.min(axis=2))

    for i in range(context.shape[1]):
        add(np.broadcast_to(context[:, i:i + 1], (count, _NCLASS)))

    add(np.broadcast_to(ref.max(axis=1, keepdims=True), (count, _NCLASS)))
    entropy = -(ref * np.log(ref + 1e-12)).sum(axis=1, keepdims=True)
    add(np.broadcast_to(entropy, (count, _NCLASS)))

    return np.ascontiguousarray(
        np.stack(features, axis=2).reshape(count * _NCLASS, -1),
        dtype=np.float32
    )


def _meta_model(seed, variant):
    if variant == 0:
        return HistGradientBoostingClassifier(
            max_iter=135,
            learning_rate=0.066,
            max_leaf_nodes=9,
            min_samples_leaf=65,
            l2_regularization=3.5,
            max_features=0.67,
            max_bins=192,
            early_stopping=False,
            random_state=seed
        )
    return HistGradientBoostingClassifier(
        max_iter=112,
        learning_rate=0.073,
        max_leaf_nodes=15,
        min_samples_leaf=85,
        l2_regularization=5.0,
        max_features=0.52,
        max_bins=192,
        early_stopping=False,
        random_state=seed
    )


def _meta_prob(model, X):
    p = model.predict_proba(X)[:, 1].reshape(-1, _NCLASS)
    return _normalize(p)


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        X = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        seed = int(seed)
        n = len(X)

        self.forests = []
        self.boosters = []
        self.kernels = []
        self.meta_models = []

        features = _features(X)
        metrics = _metric_features(X)
        self.train_metrics = metrics[:4]
        self.train_y = y.copy()

        oof = np.empty((n, _NCLASS, 9), dtype=np.float64)
        raw_ridge = np.empty((n, _NCLASS, 2), dtype=np.float64)
        neighbors = np.empty((n, _NCLASS, 32), dtype=np.float32)

        folds = list(StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        ).split(X, y))

        for fold, (tr, va) in enumerate(folds):
            fold_seed = seed + 1009 * (fold + 1)
            yt = y[tr]

            for i, spec in enumerate(_FOREST_SPECS):
                z = features[spec[0]]
                model = _fit_forest(
                    spec, z[tr], yt, fold_seed + 37 * i, False
                )
                oof[va, :, i] = model.predict_proba(z[va])
                del model

            for kind, feature_id in enumerate((1, 3)):
                z = features[feature_id]
                model = _fit_booster(z[tr], yt, fold_seed + 303 + kind, kind)
                oof[va, :, 5 + kind] = model.predict_proba(z[va])
                del model

            for kind, metric_id in enumerate((4, 1)):
                z = metrics[metric_id]
                model = _KernelRidge(kind).fit(z[tr], yt)
                raw = model.predict(z[va])
                raw_ridge[va, :, kind] = raw
                oof[va, :, 7 + kind] = _ridge_prob(raw)
                del model

            for j in range(4):
                z = metrics[j]
                neighbors[va, :, 8 * j:8 * (j + 1)] = _neighbor_features(
                    z[tr], yt, z[va]
                )

        blend_x = _blend_inputs(oof, neighbors)
        self.blend_weights = _fit_blend(blend_x, y)

        meta_x = _meta_features(oof, neighbors, features[4], raw_ridge)
        meta_y = (np.arange(_NCLASS)[None, :] == y[:, None]).astype(
            np.int64
        ).reshape(-1)

        meta_oof = np.zeros((n, _NCLASS), dtype=np.float64)
        blend_oof = np.empty((n, _NCLASS), dtype=np.float64)

        meta_folds = StratifiedKFold(
            n_splits=4, shuffle=True, random_state=seed + 4127
        )
        for fold, (tr, va) in enumerate(meta_folds.split(X, y)):
            rows_tr = (tr[:, None] * _NCLASS + np.arange(_NCLASS)).reshape(-1)
            rows_va = (va[:, None] * _NCLASS + np.arange(_NCLASS)).reshape(-1)
            weights = _fit_blend(blend_x[tr], y[tr])
            blend_oof[va] = _apply_blend(blend_x[va], weights)

            for variant in range(2):
                model = _meta_model(seed + 7001 + fold * 31 + variant, variant)
                model.fit(meta_x[rows_tr], meta_y[rows_tr])
                meta_oof[va] += 0.5 * _meta_prob(model, meta_x[rows_va])
                del model

        target = np.eye(_NCLASS, dtype=np.float64)[y]
        delta = meta_oof - blend_oof
        numerator = np.sum(delta * (target - blend_oof))
        denominator = np.sum(delta * delta)
        alpha = (numerator + 8.0 * 0.60) / (denominator + 8.0)
        self.meta_weight = float(np.clip(alpha, 0.25, 0.88))

        for variant in range(2):
            for rep in range(2):
                model = _meta_model(seed + 12001 + 101 * rep + variant, variant)
                model.fit(meta_x, meta_y)
                self.meta_models.append(model)

        del meta_x, meta_y, blend_x, oof, neighbors, raw_ridge
        del meta_oof, blend_oof, target, delta

        for i, spec in enumerate(_FOREST_SPECS):
            z = features[spec[0]]
            model = _fit_forest(spec, z, y, seed + 20011 + 97 * i, True)
            self.forests.append(_PackedForest(model))
            del model

        for kind, feature_id in enumerate((1, 3)):
            model = _fit_booster(
                features[feature_id], y, seed + 30011 + kind, kind
            )
            self.boosters.append(model)

        for kind, metric_id in enumerate((4, 1)):
            model = _KernelRidge(kind).fit(metrics[metric_id], y)
            self.kernels.append(model)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self

    def _predict_block(self, X):
        features = _features(X)
        metrics = _metric_features(X)
        n = len(X)
        base = np.empty((n, _NCLASS, 9), dtype=np.float64)
        raw_ridge = np.empty((n, _NCLASS, 2), dtype=np.float64)

        for i, (model, spec) in enumerate(zip(self.forests, _FOREST_SPECS)):
            base[:, :, i] = model.predict_proba(features[spec[0]])

        for kind, feature_id in enumerate((1, 3)):
            base[:, :, 5 + kind] = self.boosters[kind].predict_proba(
                features[feature_id]
            )

        for kind, metric_id in enumerate((4, 1)):
            raw = self.kernels[kind].predict(metrics[metric_id])
            raw_ridge[:, :, kind] = raw
            base[:, :, 7 + kind] = _ridge_prob(raw)

        neighbors = np.empty((n, _NCLASS, 32), dtype=np.float32)
        for j in range(4):
            neighbors[:, :, 8 * j:8 * (j + 1)] = _neighbor_features(
                self.train_metrics[j], self.train_y, metrics[j]
            )

        blend = _apply_blend(
            _blend_inputs(base, neighbors), self.blend_weights
        )
        meta_x = _meta_features(base, neighbors, features[4], raw_ridge)
        meta = np.zeros((n, _NCLASS), dtype=np.float64)
        for model in self.meta_models:
            meta += _meta_prob(model, meta_x)
        meta /= len(self.meta_models)

        scores = (1.0 - self.meta_weight) * blend + self.meta_weight * meta
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 384):
            result[start:start + 384] = self._predict_block(X[start:start + 384])
        return result
