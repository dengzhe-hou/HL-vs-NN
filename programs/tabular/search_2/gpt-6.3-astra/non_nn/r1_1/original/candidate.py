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


def _features(X):
    X = np.asarray(X, dtype=np.float32)
    z = X[:, :10].astype(np.float64)
    e, a, s, h, v, r, m, n, p, f = z.T
    w = np.argmax(X[:, 10:14], axis=1)
    soil = np.argmax(X[:, 14:54], axis=1) + 1

    rad = np.pi / 180.0
    ar = a * rad
    sr = s * rad
    ca = np.cos(ar)
    sa = np.sin(ar)
    cs = np.cos(sr)
    ss = np.sin(sr)
    sx = sa * s
    sy = ca * s
    av = np.abs(v)
    dist = np.sqrt(h * h + v * v)
    water = e - v
    shade = (m + n + p) / 3.0
    shade_max = np.maximum(np.maximum(m, n), p)
    shade_min = np.minimum(np.minimum(m, n), p)
    rfmin = np.minimum(r, f)
    rfmax = np.maximum(r, f)
    dmin = np.minimum(rfmin, h)
    dmax = np.maximum(rfmax, h)
    dmid = r + f + h - dmin - dmax

    compact = np.column_stack((
        z,
        X[:, 10:14],
        soil,
        w,
        water,
        e + v,
        av,
        dist,
        h + v,
        h - v,
        r + f,
        r - f,
        np.abs(r - f),
        r + h,
        r - h,
        f + h,
        f - h,
        rfmin,
        rfmax,
        h + r + f,
        ca,
        sa,
        (a + 180.0) % 360.0,
        sx,
        sy,
        shade,
        m - p,
        m + p,
        n - p,
        n - m,
        shade_max - shade_min,
    )).astype(np.float32)

    general = np.column_stack((
        X,
        soil,
        w,
        water,
        av,
        dist,
        r + f,
        r - f,
        r + h,
        r - h,
        f + h,
        f - h,
        ca,
        sa,
        sx,
        sy,
        shade,
        m - p,
    )).astype(np.float32)

    expanded = np.column_stack((
        compact,
        X[:, 14:54],
        dmin,
        dmid,
        dmax,
        dmax - dmin,
        dmid - dmin,
        dmax - dmid,
        np.sqrt(r * r + f * f),
        np.sqrt(h * h + r * r),
        np.sqrt(h * h + f * f),
        np.abs(h - r),
        np.abs(h - f),
        r + f - h,
        r + h - f,
        f + h - r,
        rfmin + h,
        rfmin - h,
        rfmax + h,
        rfmax - h,
        r / (f + 100.0),
        h / (r + 100.0),
        h / (f + 100.0),
        v / (h + 20.0),
        av / (h + 20.0),
        np.arctan2(v, h + 1.0) / rad,
        s - np.arctan2(av, h + 1.0) / rad,
        h * ss,
        h * cs,
        h * ss - v,
        h * ss + v,
        e - h * 0.15,
        e + h * 0.15,
        e - r * 0.10,
        e + r * 0.10,
        e - f * 0.10,
        e + f * 0.10,
        e - r * 0.25,
        e + r * 0.25,
        e - f * 0.25,
        e + f * 0.25,
        water - r * 0.10,
        water + r * 0.10,
        water - f * 0.10,
        water + f * 0.10,
        e - s * 5.0,
        e + s * 5.0,
        e - av,
        e + av,
        e - 2.0 * v,
        e + 2.0 * v,
        e - dist * 0.25,
        e + dist * 0.25,
        np.abs(a - 180.0),
        (a + 90.0) % 360.0,
        (a + 270.0) % 360.0,
        ss * ca,
        ss * sa,
        np.cos(ar - np.pi / 4.0),
        np.sin(ar - np.pi / 4.0),
        m + n,
        n + p,
        m + p - 2.0 * n,
        shade_max,
        shade_min,
        shade / (s + 5.0),
        np.sqrt((m - n) ** 2 + (n - p) ** 2 + (m - p) ** 2),
        (v < 0).astype(np.float64),
        (h == 0).astype(np.float64),
    )).astype(np.float32)

    local = np.column_stack((
        z,
        water,
        dist,
        av,
        r + f,
        r - f,
        h + r,
        h - r,
        h + f,
        h - f,
        e + r * 0.12,
        e - r * 0.12,
        e + f * 0.12,
        e - f * 0.12,
        e + h * 0.25,
        e - h * 0.25,
        e + v,
        sy,
        sx,
        m - p,
        shade,
        soil,
        X[:, 14:54],
    )).astype(np.float32)

    spatial = np.column_stack((
        (e - 2800.0) / 7.0,
        h / 32.0,
        v / 10.0,
        r / 32.0,
        f / 32.0,
    ))

    terrain = np.column_stack((
        (e - 2800.0) / 62.0,
        h / 200.0,
        v / 38.0,
        r / 480.0,
        f / 480.0,
        sx / 17.0,
        sy / 17.0,
        s / 25.0,
        (water - 2800.0) / 110.0,
    ))

    geographic = np.column_stack((
        (e - 2800.0) / 9.0,
        h / 42.0,
        v / 14.0,
        r / 34.0,
        f / 34.0,
        sx / 5.0,
        sy / 5.0,
    ))

    return (
        np.ascontiguousarray(general),
        np.ascontiguousarray(compact),
        np.ascontiguousarray(expanded),
        np.ascontiguousarray(local),
        np.ascontiguousarray(spatial),
        np.ascontiguousarray(terrain),
        np.ascontiguousarray(geographic),
        w.astype(np.int64),
        soil.astype(np.int64),
    )


def _slice_features(features, indices):
    return tuple(np.ascontiguousarray(a[indices]) for a in features)


def _kernel_train(features, y, device):
    spatial, terrain, geographic, w, soil = features[4:]
    target = np.eye(7, dtype=np.float64)[y]
    yt = torch.as_tensor(target, dtype=torch.float64, device=device)
    wt = torch.as_tensor(w, dtype=torch.long, device=device)
    st = torch.as_tensor(soil, dtype=torch.long, device=device)

    same_w = wt[:, None] == wt[None, :]
    same_s = st[:, None] == st[None, :]

    def distance(x):
        t = torch.as_tensor(x, dtype=torch.float64, device=device)
        d = torch.cdist(t, t, p=2.0)
        d.diagonal().zero_()
        return d

    def solve(k, regularization):
        k.diagonal().add_(regularization)
        l = torch.linalg.cholesky(k)
        alpha = torch.cholesky_solve(yt, l)
        return np.ascontiguousarray(alpha.cpu().numpy().T)

    d = distance(spatial)
    k = torch.exp(d * (-1.0 / 12.0))
    k.mul_(0.80 + 0.20 * same_s)
    k.mul_(same_w)
    k.add_(same_s, alpha=0.045)
    k.add_(0.01)
    alpha1 = solve(k, 0.075)
    del k, d

    d = distance(terrain)
    k = torch.exp(d * -0.67)
    k.mul_(0.62 + 0.38 * same_s)
    k.mul_(0.16 + 0.84 * same_w)
    k.add_(same_s, alpha=0.055)
    k.add_(0.015)
    alpha2 = solve(k, 0.12)
    del k, d

    d = distance(geographic)
    k = torch.exp(d * (-1.0 / 9.0))
    k.mul_(0.88 + 0.12 * same_s)
    k.mul_(same_w)
    k.add_(same_s, alpha=0.025)
    k.add_(0.01)
    alpha3 = solve(k, 0.055)
    del d, k

    return alpha1, alpha2, alpha3


def _kernel_product(k, alpha):
    result = np.empty((len(k), 7), dtype=np.float64)
    for c in range(7):
        result[:, c] = np.einsum(
            "ij,j->i", k, alpha[c], optimize=False
        )
    return result


def _nearest_features(d, y, class_indices, same_soil):
    count = len(d)
    nearest = np.empty((count, 7), dtype=np.float64)
    mean3 = np.empty_like(nearest)
    mean10 = np.empty_like(nearest)
    for c, idx in enumerate(class_indices):
        a = d[:, idx]
        a.partition(9, axis=1)
        b = a[:, :10]
        b.sort(axis=1)
        nearest[:, c] = b[:, 0]
        mean3[:, c] = b[:, :3].mean(axis=1)
        mean10[:, c] = b.mean(axis=1)

    idx = np.argpartition(d, 39, axis=1)[:, :40]
    a = np.take_along_axis(d, idx, axis=1)
    order = np.argsort(a, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, axis=1)
    a = np.take_along_axis(a, order, axis=1)
    classes = y[idx]
    hot = np.eye(7, dtype=np.float64)[classes]
    soil_match = np.take_along_axis(same_soil, idx, axis=1)
    weight = 1.0 / (a + 0.65) ** 2.3
    weight *= 1.0 + 0.35 * soil_match

    def vote(k):
        wk = weight[:, :k]
        return (
            (hot[:, :k] * wk[:, :, None]).sum(axis=1)
            / wk.sum(axis=1, keepdims=True)
        )

    v5 = vote(5)
    v40 = vote(40)
    v15 = hot[:, :15].mean(axis=1)
    relative = np.log(
        (nearest + 0.5) / (nearest.min(axis=1, keepdims=True) + 0.5)
    )
    relative3 = np.log(
        (mean3 + 0.5) / (mean3.min(axis=1, keepdims=True) + 0.5)
    )
    return (
        v5,
        v40,
        v15,
        np.log1p(nearest),
        np.log1p(mean3),
        np.log1p(mean10),
        relative,
        relative3,
    )


class _Base:
    def __init__(self, seed, full):
        self.seed = int(seed)
        self.full = full

    def fit(self, features, y, device):
        general, compact, expanded, local = features[:4]
        self.y = np.asarray(y, dtype=np.int64)
        self.class_indices = [
            np.flatnonzero(self.y == c) for c in range(7)
        ]
        self.ref = features[4:]
        multiplier = 2 if self.full else 1
        self.models = [
            ExtraTreesClassifier(
                n_estimators=320 * multiplier,
                max_features=0.32,
                min_samples_leaf=1,
                criterion="gini",
                n_jobs=1,
                random_state=self.seed + 11,
            ),
            ExtraTreesClassifier(
                n_estimators=320 * multiplier,
                max_features=0.20,
                min_samples_leaf=1,
                criterion="entropy",
                n_jobs=1,
                random_state=self.seed + 17,
            ),
            ExtraTreesClassifier(
                n_estimators=320 * multiplier,
                max_features=0.42,
                min_samples_leaf=1,
                criterion="gini",
                n_jobs=1,
                random_state=self.seed + 23,
            ),
            RandomForestClassifier(
                n_estimators=260 * multiplier,
                max_features=0.32,
                min_samples_leaf=1,
                bootstrap=True,
                max_samples=0.94,
                n_jobs=1,
                random_state=self.seed + 31,
            ),
        ]
        self.models[0].fit(general, y)
        self.models[1].fit(expanded, y)
        self.models[2].fit(compact, y)
        self.models[3].fit(compact, y)

        self.local_models = []
        for j in range(4):
            mask = features[7] == j
            model = ExtraTreesClassifier(
                n_estimators=260 * multiplier,
                max_features=0.32,
                min_samples_leaf=1,
                criterion="gini",
                n_jobs=1,
                random_state=self.seed + 43 + j,
            )
            model.fit(local[mask], y[mask])
            self.local_models.append(model)

        self.boost1 = HistGradientBoostingClassifier(
            learning_rate=0.085,
            max_iter=270,
            max_leaf_nodes=31,
            min_samples_leaf=12,
            l2_regularization=0.8,
            max_bins=255,
            early_stopping=False,
            random_state=self.seed + 51,
        )
        self.boost1.fit(compact, y)

        self.boost2 = HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=245,
            max_leaf_nodes=23,
            min_samples_leaf=15,
            l2_regularization=1.5,
            max_features=0.70,
            max_bins=255,
            early_stopping=False,
            random_state=self.seed + 59,
        )
        self.boost2.fit(expanded, y)

        self.alpha = _kernel_train(features, y, device)
        return self

    def _distance_predictions(self, features):
        spatial, terrain, geographic, w, soil = features[4:]
        rs, rt, rg, rw, rsoil = self.ref
        chunks = []

        for start in range(0, len(w), 192):
            stop = min(start + 192, len(w))
            sl = slice(start, stop)
            sw = w[sl, None] == rw[None, :]
            ss = soil[sl, None] == rsoil[None, :]

            d = cdist(spatial[sl], rs, metric="euclidean")
            k = np.exp(d * (-1.0 / 12.0))
            k *= 0.80 + 0.20 * ss
            k *= sw
            k += 0.045 * ss
            k += 0.01
            k1 = _kernel_product(k, self.alpha[0])
            del k

            d += (~sw) * 10000.0
            near1 = _nearest_features(
                d, self.y, self.class_indices, ss
            )
            del d

            d = cdist(terrain[sl], rt, metric="euclidean")
            k = np.exp(d * -0.67)
            k *= 0.62 + 0.38 * ss
            k *= 0.16 + 0.84 * sw
            k += 0.055 * ss
            k += 0.015
            k2 = _kernel_product(k, self.alpha[1])
            del k

            d += (~sw) * 1000.0
            d += (~ss) * 0.48
            near2 = _nearest_features(
                d, self.y, self.class_indices, ss
            )
            del d

            d = cdist(geographic[sl], rg, metric="euclidean")
            k = np.exp(d * (-1.0 / 9.0))
            k *= 0.88 + 0.12 * ss
            k *= sw
            k += 0.025 * ss
            k += 0.01
            k3 = _kernel_product(k, self.alpha[2])
            del k

            d += (~sw) * 10000.0
            d += (~ss) * 1.25
            near3 = _nearest_features(
                d, self.y, self.class_indices, ss
            )
            chunks.append(
                np.stack((k1, k2, k3) + near1 + near2 + near3, axis=2)
            )

        return np.concatenate(chunks, axis=0)

    def predict_features(self, features):
        general, compact, expanded, local = features[:4]
        w = features[7]

        p0 = self.models[0].predict_proba(general)
        p1 = self.models[1].predict_proba(expanded)
        p2 = self.models[2].predict_proba(compact)
        p3 = self.models[3].predict_proba(compact)

        p4 = np.zeros((len(w), 7), dtype=np.float64)
        for j, model in enumerate(self.local_models):
            idx = np.flatnonzero(w == j)
            if len(idx):
                p4[np.ix_(idx, model.classes_.astype(np.int64))] = (
                    model.predict_proba(local[idx])
                )

        raw1 = self.boost1.decision_function(compact)
        raw2 = self.boost2.decision_function(expanded)
        p5 = softmax(raw1 / 1.65, axis=1)
        p6 = softmax(raw2 / 1.50, axis=1)
        trees = np.stack((p0, p1, p2, p3, p4, p5, p6), axis=2)
        distance = self._distance_predictions(features)
        return np.concatenate((trees, distance), axis=2)


def _competitor(x):
    best = np.argmax(x, axis=1)
    top = np.max(x, axis=1)
    second = np.partition(x, -2, axis=1)[:, -2]
    result = np.broadcast_to(top[:, None], x.shape).copy()
    result[np.arange(len(x)), best] = second
    return result


def _normalize(x):
    x = np.maximum(x, 0.0001)
    return x / x.sum(axis=1, keepdims=True)


def _meta_features(pred, features):
    et = pred[:, :, :3].mean(axis=2)
    forest = 0.70 * et + 0.16 * pred[:, :, 3] + 0.14 * pred[:, :, 4]
    boosted = pred[:, :, 5:7].mean(axis=2)
    kernel = _normalize(
        0.40 * pred[:, :, 7]
        + 0.28 * pred[:, :, 8]
        + 0.32 * pred[:, :, 9]
    )
    neighbor = (
        0.35 * pred[:, :, 11]
        + 0.25 * pred[:, :, 19]
        + 0.40 * pred[:, :, 27]
    )
    blend = (
        0.53 * forest
        + 0.22 * boosted
        + 0.17 * kernel
        + 0.08 * neighbor
    )

    columns = [pred[:, :, j] for j in range(pred.shape[2])]
    for a in (et, forest, boosted, kernel, neighbor, blend):
        rival = _competitor(a)
        columns.extend((
            a,
            rival,
            a - rival,
            np.log((a + 0.003) / (rival + 0.003)),
        ))

    columns.extend((
        pred[:, :, :5].std(axis=2),
        pred[:, :, 7:10].std(axis=2),
        forest - boosted,
        forest - kernel,
        forest - neighbor,
        kernel - neighbor,
        np.broadcast_to(np.arange(7)[None, :], blend.shape),
    ))

    general = features[0]
    for a in (
        general[:, 0],
        general[:, 2],
        general[:, 3],
        general[:, 4],
        general[:, 5],
        general[:, 9],
        features[7],
        features[8],
        general[:, 0] - general[:, 4],
        np.max(blend, axis=1),
        np.max(forest, axis=1),
        np.argmax(forest, axis=1),
    ):
        columns.append(np.broadcast_to(a[:, None], blend.shape))

    meta = np.stack(columns, axis=2)
    return np.ascontiguousarray(
        meta.reshape(-1, meta.shape[2]), dtype=np.float32
    ), blend


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        seed = int(seed)
        X_train = np.asarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        features = _features(X_train)

        splitter = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        )
        oof = np.empty((len(y), 7, 34), dtype=np.float64)

        for fold, (tr, va) in enumerate(splitter.split(X_train, y)):
            train_features = _slice_features(features, tr)
            valid_features = _slice_features(features, va)
            base = _Base(seed + 1009 * (fold + 1), False)
            base.fit(train_features, y[tr], device)
            oof[va] = base.predict_features(valid_features)
            del base, train_features, valid_features

        meta, _ = _meta_features(oof, features)
        binary_y = (y[:, None] == np.arange(7)[None, :]).reshape(-1)
        self.meta1 = HistGradientBoostingClassifier(
            learning_rate=0.065,
            max_iter=145,
            max_leaf_nodes=10,
            min_samples_leaf=90,
            l2_regularization=4.0,
            max_features=0.80,
            early_stopping=False,
            random_state=seed + 701,
        )
        self.meta2 = HistGradientBoostingClassifier(
            learning_rate=0.050,
            max_iter=175,
            max_leaf_nodes=7,
            min_samples_leaf=130,
            l2_regularization=6.0,
            max_features=0.65,
            early_stopping=False,
            random_state=seed + 709,
        )
        self.meta1.fit(meta, binary_y)
        self.meta2.fit(meta, binary_y)
        del meta, oof

        self.base = _Base(seed + 9001, True)
        self.base.fit(features, y, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        features = _features(X)
        pred = self.base.predict_features(features)
        meta, blend = _meta_features(pred, features)
        raw1 = self.meta1.decision_function(meta).reshape(-1, 7)
        raw2 = self.meta2.decision_function(meta).reshape(-1, 7)
        stacked = _normalize(expit(0.55 * raw1 + 0.45 * raw2))
        score = 0.79 * stacked + 0.21 * blend
        return np.argmax(score, axis=1).astype(np.int64)
