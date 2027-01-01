import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


_SOIL_CODES = np.array([
    0, 2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
    4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
    6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
    7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
    7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
], dtype=np.int32)


def _features(X):
    X = np.asarray(X, dtype=np.float32, order="C")
    e, a, s, h, v, r, m, n, p, f = X[:, :10].astype(np.float64).T
    wild = np.argmax(X[:, 10:14], axis=1) + 1
    soil = np.argmax(X[:, 14:54], axis=1) + 1
    soil = soil * (X[:, 14:54].max(axis=1) > 0)
    wild = wild * (X[:, 10:14].max(axis=1) > 0)
    code = _SOIL_CODES[soil]
    climate = code // 1000
    geology = (code // 100) % 10

    rad = a * (np.pi / 180.0)
    sr = s * (np.pi / 180.0)
    ca = np.cos(rad)
    sa = np.sin(rad)
    east = sa * np.sin(sr)
    north = ca * np.sin(sr)
    d = np.sqrt(h * h + v * v)
    av = np.abs(v)
    water = e - v
    grade = v / (h + 30.0)
    light = (m + n + p) / 3.0

    compact = np.column_stack([
        e, a, s, h, v, r, m, n, p, f, wild, soil,
        climate, geology, water, d, e - 0.2 * h,
        r + f, r - f, h + r, h + f, av,
        ca, sa, grade
    ]).astype(np.float32)

    spatial = np.column_stack([
        e, h, v, r, f, wild, soil, climate,
        water, d, r + f, r - f, e - 0.25 * h,
        s, east, north, m, p
    ]).astype(np.float32)

    engineered = np.column_stack([
        wild, soil, climate, geology, code // 100,
        water, d, av, grade, np.arctan2(v, h + 1.0),
        e - 0.1 * h, e - 0.25 * h, e + 0.15 * h,
        e - 0.5 * v, e + v, e - d,
        r + f, r - f, np.abs(r - f),
        r + h, r - h, f + h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        (r + f + h) / 3.0,
        np.sqrt(r * r + f * f),
        np.sqrt(r * r + h * h),
        np.sqrt(f * f + h * h),
        r / (f + 100.0), h / (r + 100.0),
        h / (f + 100.0),
        ca, sa, east, north, np.cos(sr),
        (a + 180.0) % 360.0,
        light, m - p, n - m, n - p,
        np.maximum(np.maximum(m, n), p) -
        np.minimum(np.minimum(m, n), p),
        (m + p) * 0.5, m + n, n + p,
        np.log1p(h), np.log1p(r), np.log1p(f),
        np.sign(v) * np.log1p(av),
        np.floor(e / 50.0), np.floor(e / 100.0),
        np.floor(r / 250.0), np.floor(f / 250.0)
    ]).astype(np.float32)

    full = np.ascontiguousarray(np.column_stack([X, engineered]))
    medium = np.ascontiguousarray(np.column_stack([
        compact, X[:, 10:54],
        east, north, light, m - p,
        e - 0.1 * h, e - 0.5 * v,
        np.minimum(r, f), np.maximum(r, f),
        np.abs(r - f), f - h, r - h
    ]), dtype=np.float32)

    geo = np.column_stack([
        (e - 2700.0) / 60.0,
        (r - 1700.0) / 240.0,
        (f - 2000.0) / 240.0,
        h / 145.0,
        v / 65.0,
        (water - 2700.0) / 100.0
    ])

    terrain = np.column_stack([
        s / 15.0, east / 0.35, north / 0.35,
        m / 85.0, n / 65.0, p / 100.0,
        np.log1p(h / 35.0) / 1.5,
        grade / 0.55
    ])

    local = np.column_stack([
        (e - 2700.0) / 43.0,
        (r - 1700.0) / 150.0,
        (f - 2000.0) / 150.0,
        h / 190.0,
        v / 85.0
    ])

    broad = np.column_stack([
        (e - 2700.0) / 145.0,
        (r - 1700.0) / 850.0,
        (f - 2000.0) / 850.0,
        h / 250.0, v / 90.0,
        (water - 2700.0) / 220.0,
        s / 18.0, east / 0.4, north / 0.4,
        m / 110.0, n / 90.0, p / 120.0
    ])

    categorical = np.column_stack([wild, soil, climate, geology])
    svm = np.column_stack([
        geo * np.array([0.30, 0.27, 0.27, 0.36, 0.33, 0.20]),
        terrain * 0.43,
        X[:, 10:14] * 1.8,
        X[:, 14:54] * 1.15,
        np.eye(9, dtype=np.float64)[climate] * 0.60,
        np.eye(10, dtype=np.float64)[geology] * 0.35
    ])

    return (
        np.ascontiguousarray(compact),
        np.ascontiguousarray(spatial),
        full,
        medium,
        np.ascontiguousarray(geo),
        np.ascontiguousarray(terrain),
        np.ascontiguousarray(local),
        np.ascontiguousarray(broad),
        np.ascontiguousarray(categorical),
        np.ascontiguousarray(svm)
    )


def _subset(features, indices):
    return tuple(np.ascontiguousarray(z[indices]) for z in features)


class _Forest:
    def __init__(self, kind, count, seed):
        self.kind = kind
        self.count = count
        self.seed = seed

    def fit(self, features, y):
        k = self.kind
        self.column = [0, 2, 1, 3, 0][k]
        x = features[self.column]

        if k == 0:
            model = ExtraTreesClassifier(
                n_estimators=self.count, max_features=12,
                min_samples_leaf=1, criterion="gini",
                bootstrap=False, n_jobs=1, random_state=self.seed
            )
        elif k == 1:
            model = ExtraTreesClassifier(
                n_estimators=self.count, max_features=19,
                min_samples_leaf=1, criterion="gini",
                bootstrap=False, n_jobs=1, random_state=self.seed
            )
        elif k == 2:
            model = ExtraTreesClassifier(
                n_estimators=self.count, max_features=8,
                min_samples_leaf=1, criterion="entropy",
                bootstrap=False, n_jobs=1, random_state=self.seed
            )
        elif k == 3:
            model = RandomForestClassifier(
                n_estimators=self.count, max_features=15,
                min_samples_leaf=1, criterion="gini",
                bootstrap=True, n_jobs=1, random_state=self.seed
            )
        else:
            model = RandomForestClassifier(
                n_estimators=self.count, max_features=10,
                min_samples_leaf=1, criterion="entropy",
                bootstrap=True, n_jobs=1, random_state=self.seed
            )

        model.fit(x, y)
        self.trees = [t.tree_ for t in model.estimators_]
        return self

    def predict(self, features):
        x = features[self.column]
        result = np.zeros((len(x), 7), dtype=np.float64)
        for tree in self.trees:
            result += tree.predict(x)
        result *= 1.0 / len(self.trees)
        return result


class _Boost:
    def __init__(self, kind, seed):
        self.kind = kind
        self.seed = seed

    def fit(self, features, y):
        if self.kind == 0:
            self.column = 3
            self.model = HistGradientBoostingClassifier(
                learning_rate=0.095, max_iter=230,
                max_leaf_nodes=31, min_samples_leaf=12,
                l2_regularization=0.8, max_bins=255,
                early_stopping=False, random_state=self.seed
            )
        else:
            self.column = 0
            self.model = HistGradientBoostingClassifier(
                learning_rate=0.085, max_iter=275,
                max_leaf_nodes=25, min_samples_leaf=10,
                l2_regularization=1.25, max_bins=255,
                early_stopping=False, random_state=self.seed
            )
        self.model.fit(features[self.column], y)
        return self

    def predict(self, features):
        return self.model.predict_proba(features[self.column])


def _kernel_values(dg, dt, dl, db, same_w, same_s, same_c, kind, xp):
    if kind == 0:
        return (
            xp.exp(-0.72 * xp.sqrt(dg + 0.13 * dt))
            * (0.09 + 0.91 * same_w)
            * (0.65 + 0.28 * same_s + 0.07 * same_c)
        )
    if kind == 1:
        return (
            xp.exp(-0.46 * xp.sqrt(dl + 0.045 * dt))
            * (0.04 + 0.96 * same_w)
            * (0.80 + 0.20 * same_s)
        )
    if kind == 2:
        q = xp.sqrt(0.82 * dg + 0.69 * dt)
        return (
            (1.0 + q) * xp.exp(-q)
            * (0.14 + 0.86 * same_w)
            * (0.49 + 0.40 * same_s + 0.11 * same_c)
        )
    return (
        0.58 * xp.exp(-0.88 * xp.sqrt(db))
        * (0.45 + 0.32 * same_s + 0.23 * same_c)
        * (0.28 + 0.72 * same_w)
        + 0.32 * xp.exp(-0.75 * xp.sqrt(dg + 0.18 * dt))
        * (0.10 + 0.90 * same_w)
        + 0.10 * xp.exp(-0.40 * xp.sqrt(dt))
        * (0.18 + 0.82 * same_s)
    )


class _LocalModels:
    def fit(self, features, y):
        self.y = np.asarray(y, dtype=np.int64)
        self.ref = tuple(np.ascontiguousarray(x) for x in features[4:9])
        self.onehot = np.eye(7, dtype=np.float64)[self.y]
        self.prior = self.onehot.mean(axis=0)
        self.groups = [np.flatnonzero(self.y == i) for i in range(7)]
        self.coef = []
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_gpu = device.type == "cuda"

        if not self.use_gpu:
            return self

        with torch.inference_mode():
            gg, tt, ll, bb, cc = [
                torch.as_tensor(z, device=device, dtype=torch.float64)
                for z in self.ref
            ]

            def sqdist(z):
                norms = (z * z).sum(dim=1)
                result = torch.mm(z, z.T)
                result.mul_(-2.0)
                result.add_(norms[:, None])
                result.add_(norms[None, :])
                result.clamp_min_(0.0)
                result.diagonal().zero_()
                return result

            dg = sqdist(gg)
            dt = sqdist(tt)
            dl = sqdist(ll)
            db = sqdist(bb)

            sw = (cc[:, 0, None] == cc[None, :, 0]).to(torch.float64)
            ss = (cc[:, 1, None] == cc[None, :, 1]).to(torch.float64)
            sc = (cc[:, 2, None] == cc[None, :, 2]).to(torch.float64)

            target = torch.as_tensor(
                self.onehot - self.prior,
                dtype=torch.float64, device=device
            )
            for kind, ridge in enumerate((0.085, 0.065, 0.16, 0.075)):
                kernel = _kernel_values(
                    dg, dt, dl, db, sw, ss, sc, kind, torch
                )
                kernel.diagonal().add_(ridge)
                chol = torch.linalg.cholesky(kernel)
                del kernel
                alpha = torch.cholesky_solve(target, chol)
                self.coef.append(
                    np.ascontiguousarray(alpha.cpu().numpy())
                )
                del chol, alpha

            del dg, dt, dl, db, sw, ss, sc
            del gg, tt, ll, bb, cc, target

        return self

    def _predict_block(self, features):
        g, t, l, b, c = features[4:9]
        rg, rt, rl, rb, rc = self.ref

        dg = cdist(g, rg, metric="sqeuclidean")
        dt = cdist(t, rt, metric="sqeuclidean")
        dl = cdist(l, rl, metric="sqeuclidean")
        db = cdist(b, rb, metric="sqeuclidean")

        sw = (c[:, 0, None] == rc[None, :, 0]).astype(np.float64)
        ss = (c[:, 1, None] == rc[None, :, 1]).astype(np.float64)
        sc = (c[:, 2, None] == rc[None, :, 2]).astype(np.float64)

        predictions = []
        for kind, alpha in enumerate(self.coef):
            kernel = _kernel_values(
                dg, dt, dl, db, sw, ss, sc, kind, np
            )
            pred = np.einsum("ij,jk->ik", kernel, alpha, optimize=False)
            predictions.append(pred + self.prior)

        distances = [
            dg + 0.17 * dt + 12.0 * (1.0 - sw)
            + 0.85 * (1.0 - ss) + 0.30 * (1.0 - sc),
            dl + 0.065 * dt + 24.0 * (1.0 - sw)
            + 0.40 * (1.0 - ss),
            0.95 * db + 0.22 * dt + 4.0 * (1.0 - sw)
            + 2.0 * (1.0 - ss) + 0.40 * (1.0 - sc)
        ]

        extras = []
        for j, dist in enumerate(distances):
            near = np.empty((len(g), 7), dtype=np.float64)
            near3 = np.empty_like(near)
            for label, idx in enumerate(self.groups):
                z = dist[:, idx]
                z.partition(2, axis=1)
                near[:, label] = np.sqrt(z[:, :3].min(axis=1))
                near3[:, label] = np.sqrt(z[:, :3].mean(axis=1))

            extras.extend([near, near3])

            idx = np.argpartition(dist, 31, axis=1)[:, :32]
            sd = np.take_along_axis(dist, idx, axis=1)
            order = np.argsort(sd, axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, axis=1)
            sd = np.take_along_axis(sd, order, axis=1)
            labels = self.onehot[idx]
            scale = 0.12 if j != 2 else 0.055

            for count, power in ((5, 1.3), (25, 1.65)):
                weights = (sd[:, :count] + scale) ** (-power)
                weights /= weights.sum(axis=1, keepdims=True)
                pred = np.einsum(
                    "ij,ijk->ik", weights, labels[:, :count],
                    optimize=False
                )
                predictions.append(pred)

            extras.append(
                np.broadcast_to(
                    np.sqrt(sd[:, 4:5]), (len(g), 7)
                ).copy()
            )

        return predictions, extras

    def predict(self, features):
        outputs = None
        extras = None
        for start in range(0, len(features[0]), 128):
            block = tuple(z[start:start + 128] for z in features)
            p, q = self._predict_block(block)
            if outputs is None:
                outputs = [[] for _ in p]
                extras = [[] for _ in q]
            for dest, value in zip(outputs, p):
                dest.append(value)
            for dest, value in zip(extras, q):
                dest.append(value)
        return (
            [np.concatenate(z, axis=0) for z in outputs],
            [np.concatenate(z, axis=0) for z in extras]
        )


class _Base:
    def __init__(self, seed, final):
        self.seed = seed
        self.final = final

    def fit(self, features, y):
        counts = (
            [1000, 1000, 900, 800, 750]
            if self.final else
            [430, 430, 400, 350, 320]
        )

        self.forests = []
        for k, count in enumerate(counts):
            model = _Forest(k, count, self.seed + 101 * k)
            model.fit(features, y)
            self.forests.append(model)

        self.boosts = []
        for k in range(2):
            model = _Boost(k, self.seed + 1301 + 71 * k)
            model.fit(features, y)
            self.boosts.append(model)

        self.svm = SVC(
            C=6.0, gamma=0.205, kernel="rbf",
            probability=True, cache_size=700,
            tol=0.001, random_state=self.seed + 2221
        )
        self.svm.fit(features[9], y)

        self.local = _LocalModels().fit(features, y)
        return self

    def predict(self, features):
        forest = [z.predict(features) for z in self.forests]
        boost = [z.predict(features) for z in self.boosts]
        svm = self.svm.predict_proba(features[9])
        local, extra = self.local.predict(features)
        return forest, boost, svm, local, extra


def _competitor(x):
    best_idx = np.argmax(x, axis=1)
    first = np.max(x, axis=1)
    second = np.partition(x, -2, axis=1)[:, -2]
    other = np.broadcast_to(first[:, None], x.shape).copy()
    other[np.arange(len(x)), best_idx] = second
    return other


def _meta_features(features, predictions):
    forest, boost, svm, local, extra = predictions
    et = (forest[0] + forest[1] + forest[2]) / 3.0
    rf = (forest[3] + forest[4]) * 0.5
    gb = (boost[0] + boost[1]) * 0.5
    tree = 0.60 * et + 0.40 * rf

    if len(local) == 10:
        gp = np.mean(np.stack(local[:4], axis=0), axis=0)
        gp_prob = np.maximum(gp, 0.0) + 0.001
        gp_prob /= gp_prob.sum(axis=1, keepdims=True)
        knn = local[4:]
    else:
        gp = tree
        gp_prob = tree
        knn = local

    neighbor = np.mean(np.stack(knn, axis=0), axis=0)
    blend = (
        0.45 * tree + 0.26 * gb + 0.15 * gp_prob
        + 0.08 * neighbor + 0.06 * svm
    )

    n = len(tree)
    columns = []

    def add(value):
        columns.append(np.asarray(value, dtype=np.float32).reshape(-1))

    def add_global(value):
        add(np.broadcast_to(value[:, None], (n, 7)))

    def add_model(value, detailed):
        other = _competitor(value)
        add(value)
        add(value - other)
        if detailed:
            add(other)
            add_global(value.max(axis=1))
            add_global((value * value).sum(axis=1))

    for value in forest:
        add_model(value, False)
    for value in boost:
        add_model(value, False)
    add_model(svm, False)
    for value in local:
        add_model(value, False)

    for value in (et, rf, gb, tree, gp, neighbor, blend):
        add_model(value, True)

    for i, value in enumerate(extra):
        if i % 3 == 2:
            add(value)
        else:
            add(value)
            add(value - value.min(axis=1, keepdims=True))
            add(value / (value.min(axis=1, keepdims=True) + 0.10))

    add(et - rf)
    add(tree - gb)
    add(tree - gp)
    add(tree - neighbor)
    add(gb - gp)
    add(tree - svm)

    votes = np.zeros_like(tree)
    for value in forest + boost + [svm] + local:
        votes[np.arange(n), np.argmax(value, axis=1)] += 1.0
    add(votes)

    labels = np.arange(7, dtype=np.float32)
    add(np.broadcast_to(labels[None, :], (n, 7)))
    add_global(np.argmax(blend, axis=1))
    add_global(np.argmax(tree, axis=1))
    add_global(np.argmax(gb, axis=1))

    ranked = np.argsort(-blend, axis=1, kind="stable")
    rank = np.empty_like(ranked)
    rank[np.arange(n)[:, None], ranked] = np.arange(7)[None, :]
    add(rank)
    add_global(ranked[:, 1])

    for j in (0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14, 15):
        add_global(features[0][:, j])

    table = np.ascontiguousarray(np.column_stack(columns), dtype=np.float32)
    return table, blend


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        seed = int(seed)
        X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        features = _features(X_train)
        splitter = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        )

        meta_x = None
        meta_y = np.eye(7, dtype=np.int32)[y].reshape(-1)

        for fold, (itr, iva) in enumerate(splitter.split(X_train, y)):
            train = _subset(features, itr)
            valid = _subset(features, iva)
            model = _Base(seed + 10003 * (fold + 1), False)
            model.fit(train, y[itr])
            pred = model.predict(valid)
            stack, _ = _meta_features(valid, pred)

            if meta_x is None:
                meta_x = np.empty(
                    (len(y) * 7, stack.shape[1]), dtype=np.float32
                )

            rows = (iva[:, None] * 7 + np.arange(7)[None, :]).reshape(-1)
            meta_x[rows] = stack
            del model, train, valid, pred, stack

        self.meta = []
        configurations = [
            (15, 115, 0.065, 90, 4.0),
            (11, 145, 0.055, 65, 3.0),
            (23, 105, 0.060, 120, 6.0)
        ]

        for i, (leaves, iterations, rate, minimum, reg) in enumerate(
            configurations
        ):
            model = HistGradientBoostingClassifier(
                learning_rate=rate, max_iter=iterations,
                max_leaf_nodes=leaves, min_samples_leaf=minimum,
                l2_regularization=reg, max_bins=255,
                early_stopping=False, random_state=seed + 60001 + i
            )
            model.fit(meta_x, meta_y)
            self.meta.append(model)

        del meta_x, meta_y
        self.base = _Base(seed + 90001, True).fit(features, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        features = _features(X)
        predictions = self.base.predict(features)
        stack, blend = _meta_features(features, predictions)

        scores = np.zeros((len(X), 7), dtype=np.float64)
        for model in self.meta:
            scores += model.predict_proba(stack)[:, 1].reshape(-1, 7)
        scores /= len(self.meta)
        scores /= np.maximum(scores.sum(axis=1, keepdims=True), 1e-12)
        scores = 0.82 * scores + 0.18 * blend
        return np.argmax(scores, axis=1).astype(np.int64)
