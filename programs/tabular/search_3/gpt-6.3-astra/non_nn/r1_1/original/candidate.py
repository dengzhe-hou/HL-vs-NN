import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import parallel as sklearn_parallel


def _limit_threads():
    torch.set_num_threads(1)
    controller = getattr(sklearn_parallel, "_get_threadpool_controller", None)
    if controller is not None:
        controller().limit(limits=1)


def _features(X):
    X = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, p, f = X[:, :10].T
    w = np.argmax(X[:, 10:14], axis=1)
    t = np.argmax(X[:, 14:54], axis=1)
    ar = np.deg2rad(a)
    sr = np.deg2rad(s)
    ca = np.cos(ar)
    sa = np.sin(ar)
    sx = s * ca
    sy = s * sa
    water = e - v
    hd = np.hypot(h, v)
    grade = np.arctan2(v, h + 1.0)
    shade = (m + n + p) / 3.0
    spread = np.maximum(np.maximum(m, n), p) - np.minimum(
        np.minimum(m, n), p
    )
    low = np.minimum(r, f)
    high = np.maximum(r, f)

    basic = np.column_stack((
        X, water, e + v, hd, r + f, r - f,
        h + r, h + f, np.abs(r - f), t, w,
        sx, sy, m - p, shade
    ))

    engineered = np.column_stack((
        ca, sa, np.cos(sr), np.sin(sr),
        np.sin(sr) * ca, np.sin(sr) * sa,
        np.abs(v), grade, h - v, h + v,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        e - 0.5 * v, e + 0.5 * v,
        e - hd * 0.1, e + hd * 0.1,
        r - h, f - h, np.abs(r - h), np.abs(f - h),
        r + f + h, r + f - h,
        r - f + h, f - r + h,
        low, high, np.minimum(low, h), np.maximum(high, h),
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        (r - f) / (r + f + 50.0),
        (h - r) / (h + r + 50.0),
        (h - f) / (h + f + 50.0),
        (v + 1.0) / (h + 30.0),
        m - n, n - p, m + p, m + n, n + p,
        m + p - 2.0 * n, spread,
        np.minimum(m, p), np.maximum(m, p),
        np.abs(m - p), np.abs(m - n), np.abs(n - p),
        np.abs(a - 180.0), np.abs(a - 90.0),
        np.abs(a - 270.0)
    ))

    full = np.column_stack((basic, engineered))
    boost = np.column_stack((
        X[:, :10], w, t, X[:, 10:54],
        water, e + v, hd, grade, ca, sa, sx, sy,
        r + f, r - f, r + h, f + h, r - h, f - h,
        np.abs(r - f), low, high, r + f + h, r + f - h,
        m - p, n - p, m - n, shade, spread,
        e - 0.1 * h, e + 0.1 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f
    ))

    compact = np.column_stack((
        e, h, v, r, f, sx, sy, m, n, p,
        w, t, water, s, ca, sa, hd, grade
    ))

    geo = np.column_stack((
        e / 42.0, h / 92.0, v / 39.0,
        r / 140.0, f / 140.0,
        sx / 24.0, sy / 24.0,
        X[:, 10:14] * 5.0
    ))
    env = np.column_stack((
        e / 52.0, h / 160.0, v / 42.0,
        r / 420.0, f / 420.0,
        sx / 11.0, sy / 11.0,
        m / 60.0, n / 60.0, p / 60.0,
        X[:, 10:14] * 4.0
    ))
    spatial = np.column_stack((
        e / 65.0, h / 120.0, v / 70.0,
        r / 90.0, f / 90.0,
        X[:, 10:14] * 7.0
    ))

    return (
        np.ascontiguousarray(basic, dtype=np.float32),
        np.ascontiguousarray(full, dtype=np.float32),
        np.ascontiguousarray(boost, dtype=np.float32),
        np.ascontiguousarray(compact),
        np.ascontiguousarray(geo),
        np.ascontiguousarray(env),
        np.ascontiguousarray(spatial),
    )


def _subset(data, indices):
    return tuple(np.ascontiguousarray(z[indices]) for z in data)


def _forest_predict(model, x):
    out = np.zeros((len(x), 7), dtype=np.float64)
    for estimator in model.estimators_:
        out += estimator.tree_.predict(x)
    out /= len(model.estimators_)
    return out


def _kernel_block(q, ref, mode):
    if mode == 0:
        d = cdist(q[5], ref[5], metric="sqeuclidean")
        mismatch = q[3][:, 11, None] != ref[3][None, :, 11]
        d += 1.65 * mismatch
        np.sqrt(d, out=d)
        d *= 0.47
        np.negative(d, out=d)
        np.exp(d, out=d)
        return d

    d = cdist(q[4], ref[4], metric="sqeuclidean")
    mismatch = q[3][:, 11, None] != ref[3][None, :, 11]
    d += 0.68 * mismatch
    np.sqrt(d, out=d)
    d *= 0.62
    d = (1.0 + d) * np.exp(-d)
    broad = cdist(q[5], ref[5], metric="euclidean")
    broad *= -0.32
    np.exp(broad, out=broad)
    return 0.78 * d + 0.22 * broad


class _KernelModels:
    def fit(self, data, y):
        self.ref = data
        self.mean = np.bincount(y, minlength=7).astype(np.float64) / len(y)
        targets = np.eye(7, dtype=np.float64)[y] - self.mean
        self.coefs = []
        size = len(y)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rhs = torch.as_tensor(targets, device=device, dtype=torch.float64)

        for mode, ridge in enumerate((0.055, 0.105)):
            gram = torch.empty(
                (size, size), device=device, dtype=torch.float64
            )
            for start in range(0, size, 384):
                stop = min(size, start + 384)
                q = tuple(z[start:stop] for z in data)
                block = _kernel_block(q, data, mode)
                gram[start:stop].copy_(torch.from_numpy(block))
                del block
            gram.diagonal().add_(ridge)
            factor = torch.linalg.cholesky(gram)
            del gram
            coef = torch.cholesky_solve(rhs, factor)
            self.coefs.append(np.ascontiguousarray(coef.cpu().numpy()))
            del factor, coef
        return self

    def predict(self, data):
        result = []
        for mode, coef in enumerate(self.coefs):
            values = np.empty((len(data[0]), 7), dtype=np.float64)
            for start in range(0, len(values), 192):
                stop = min(len(values), start + 192)
                q = tuple(z[start:stop] for z in data)
                k = _kernel_block(q, self.ref, mode)
                values[start:stop] = np.einsum(
                    "ij,jk->ik", k, coef, optimize=False
                ) + self.mean
            result.append(values)
        return result


def _pair_features(q, z, labels):
    de = q[:, 0] - z[:, 0]
    dh = q[:, 1] - z[:, 1]
    dv = q[:, 2] - z[:, 2]
    dr = q[:, 3] - z[:, 3]
    df = q[:, 4] - z[:, 4]
    dx = q[:, 5] - z[:, 5]
    dy = q[:, 6] - z[:, 6]
    dw = q[:, 12] - z[:, 12]
    ds = q[:, 13] - z[:, 13]
    terrain = np.hypot(dx, dy)
    aspect = q[:, 14] * z[:, 14] + q[:, 15] * z[:, 15]
    planar = np.hypot(dr, df)
    geo = np.sqrt(
        (de / 42.0) ** 2 + (dh / 92.0) ** 2 +
        (dv / 39.0) ** 2 + (planar / 140.0) ** 2 +
        (terrain / 24.0) ** 2
    )
    env = np.sqrt(
        (de / 52.0) ** 2 + (dh / 160.0) ** 2 +
        (dv / 42.0) ** 2 + (planar / 420.0) ** 2 +
        (terrain / 11.0) ** 2
    )
    return np.ascontiguousarray(np.column_stack((
        np.abs(de), np.abs(dh), np.abs(dv),
        np.abs(dr), np.abs(df), np.abs(dw),
        np.abs(ds), terrain, aspect,
        np.abs(q[:, 7] - z[:, 7]),
        np.abs(q[:, 8] - z[:, 8]),
        np.abs(q[:, 9] - z[:, 9]),
        q[:, 10] == z[:, 10], q[:, 11] == z[:, 11],
        np.abs(q[:, 11] - z[:, 11]),
        np.abs(q[:, 16] - z[:, 16]),
        np.abs(q[:, 17] - z[:, 17]),
        planar, np.maximum(np.abs(dr), np.abs(df)),
        np.minimum(np.abs(dr), np.abs(df)),
        np.abs(dr + df), np.abs(dr - df),
        np.hypot(dh, dv),
        geo, env,
        np.sqrt((de / 65.0) ** 2 + (dh / 120.0) ** 2 +
                (dv / 70.0) ** 2 + (planar / 90.0) ** 2),
        de, dv, dw,
        z[:, 0], z[:, 1], z[:, 2], z[:, 13],
        z[:, 10], z[:, 11],
        q[:, 13], q[:, 1],
        labels,
        labels == 0, labels == 1, labels == 2,
        labels == 3, labels == 4, labels == 5, labels == 6
    )), dtype=np.float32)


class _Neighbors:
    def _indices(self, data, training=False):
        idxs = []
        distances = []
        for j, tree in enumerate(self.trees):
            k = self.k + int(training)
            d, ix = tree.query(data[4 + j], k=k, workers=1)
            if training:
                rows = np.arange(len(ix))[:, None]
                keep = ix != rows
                keep &= np.cumsum(keep, axis=1) <= self.k
                ix = ix[keep].reshape(len(ix), self.k)
                d = d[keep].reshape(len(d), self.k)
            idxs.append(ix)
            distances.append(d)
        return idxs, distances

    @staticmethod
    def _unique(idxs):
        joined = np.concatenate(idxs, axis=1)
        joined.sort(axis=1)
        mask = np.ones(joined.shape, dtype=bool)
        mask[:, 1:] = joined[:, 1:] != joined[:, :-1]
        return joined, mask

    def fit(self, data, y, seed):
        self.k = 28
        self.y = y
        self.raw = data[3]
        self.trees = [
            cKDTree(data[j], leafsize=32) for j in (4, 5, 6)
        ]
        idxs, _ = self._indices(data, training=True)
        joined, mask = self._unique(idxs)
        rows, cols = np.nonzero(mask)
        ids = joined[rows, cols]
        pair_x = _pair_features(
            self.raw[rows], self.raw[ids], y[ids]
        )
        pair_y = (y[rows] == y[ids]).astype(np.int32)
        self.model = HistGradientBoostingClassifier(
            max_iter=145,
            learning_rate=0.085,
            max_leaf_nodes=20,
            min_samples_leaf=150,
            l2_regularization=4.0,
            max_bins=127,
            early_stopping=False,
            random_state=seed
        )
        self.model.fit(pair_x, pair_y)
        return self

    def predict(self, data):
        idxs, distances = self._indices(data)
        joined, mask = self._unique(idxs)
        rows, cols = np.nonzero(mask)
        ids = joined[rows, cols]
        pair_x = _pair_features(
            data[3][rows], self.raw[ids], self.y[ids]
        )
        score = np.zeros(joined.shape, dtype=np.float64)
        score[rows, cols] = self.model.predict_proba(pair_x)[:, 1]
        labels = self.y[joined]
        output = []
        n = len(joined)

        best = np.zeros((n, 7))
        second = np.zeros((n, 7))
        third = np.zeros((n, 7))
        fifth = np.zeros((n, 7))
        mass = np.zeros((n, 7))
        odds = np.zeros((n, 7))
        strong = np.zeros((n, 7))
        for c in range(7):
            a = np.where(labels == c, score, 0.0)
            top = np.partition(a, -5, axis=1)[:, -5:]
            top.sort(axis=1)
            best[:, c] = top[:, -1]
            second[:, c] = top[:, -2]
            third[:, c] = top[:, -3]
            fifth[:, c] = top[:, -5]
            mass[:, c] = np.sum(a ** 3, axis=1)
            odds[:, c] = np.sum(
                a ** 2 / np.maximum(1.025 - a, 0.025), axis=1
            )
            strong[:, c] = np.sum(a > 0.7, axis=1)

        output.extend((
            best, second, third, fifth,
            mass / (mass.sum(axis=1, keepdims=True) + 1e-12),
            odds / (odds.sum(axis=1, keepdims=True) + 1e-12),
            strong, np.log1p(mass), np.log1p(odds)
        ))

        for ix, dist in zip(idxs, distances):
            ys = self.y[ix]
            weights = 1.0 / (dist + 0.16) ** 2.5
            weights /= weights.sum(axis=1, keepdims=True)
            vote = np.zeros((n, 7))
            near = np.zeros((n, 7))
            mid = np.zeros((n, 7))
            closest = np.zeros((n, 7))
            first = np.zeros((n, 7))
            for c in range(7):
                hit = ys == c
                vote[:, c] = np.sum(weights * hit, axis=1)
                near[:, c] = np.mean(hit[:, :4], axis=1)
                mid[:, c] = np.mean(hit[:, :15], axis=1)
                closest[:, c] = np.min(
                    np.where(hit, dist, 50.0), axis=1
                )
                first[:, c] = hit[:, 0]
            output.extend((vote, near, mid, closest, first))
        return output


class _BaseModels:
    def fit(self, data, y, seed, final=False):
        counts = (760, 760, 620) if final else (340, 340, 300)
        self.forests = [
            ExtraTreesClassifier(
                n_estimators=counts[0],
                max_features=17,
                min_samples_leaf=1,
                bootstrap=False,
                random_state=seed + 11,
                n_jobs=1
            ),
            ExtraTreesClassifier(
                n_estimators=counts[1],
                max_features=31,
                min_samples_leaf=1,
                bootstrap=False,
                random_state=seed + 23,
                n_jobs=1
            ),
            RandomForestClassifier(
                n_estimators=counts[2],
                max_features=19,
                min_samples_leaf=1,
                bootstrap=True,
                random_state=seed + 37,
                n_jobs=1
            )
        ]
        self.forests[0].fit(data[0], y)
        self.forests[1].fit(data[1], y)
        self.forests[2].fit(data[1], y)

        self.boost = HistGradientBoostingClassifier(
            max_iter=330,
            learning_rate=0.085,
            max_leaf_nodes=31,
            min_samples_leaf=10,
            l2_regularization=0.8,
            max_bins=255,
            early_stopping=False,
            random_state=seed + 43
        )
        self.boost.fit(data[2], y)
        self.kernels = _KernelModels().fit(data, y)
        self.neighbors = _Neighbors().fit(data, y, seed + 59)
        return self

    def predict(self, data):
        preds = [
            _forest_predict(self.forests[0], data[0]),
            _forest_predict(self.forests[1], data[1]),
            _forest_predict(self.forests[2], data[1]),
            self.boost.predict_proba(data[2])
        ]
        preds.extend(self.kernels.predict(data))
        neighbors = self.neighbors.predict(data)
        return preds, neighbors


def _meta_features(preds, neighbors):
    n = len(preds[0])
    columns = []

    forest = (preds[0] + preds[1] + preds[2]) / 3.0
    kernel = (preds[4] + preds[5]) * 0.5
    combined = (
        0.24 * preds[0] + 0.25 * preds[1] +
        0.19 * preds[2] + 0.12 * preds[3] +
        0.10 * preds[4] + 0.10 * preds[5]
    )

    for a in preds + [forest, kernel, combined]:
        largest = np.max(a, axis=1, keepdims=True)
        second = np.partition(a, -2, axis=1)[:, -2, None]
        opponent = np.where(a == largest, second, largest)
        columns.extend((a, a - opponent))

    columns.extend((
        preds[0] - preds[1],
        forest - preds[3],
        forest - kernel,
        preds[4] - preds[5],
        np.std(np.stack(preds[:3], axis=0), axis=0),
        np.sum(np.stack([
            a == a.max(axis=1, keepdims=True) for a in preds
        ], axis=0), axis=0),
    ))

    columns.extend(neighbors)
    for j in (0, 1, 4, 5, 9, 14, 19):
        a = neighbors[j]
        largest = a.max(axis=1, keepdims=True)
        second = np.partition(a, -2, axis=1)[:, -2, None]
        columns.append(a - np.where(a == largest, second, largest))

    columns.extend((
        neighbors[0] - neighbors[1],
        neighbors[0] - neighbors[3],
        neighbors[4] - forest,
        neighbors[5] - forest,
        neighbors[9] - neighbors[14],
        neighbors[19] - neighbors[9],
        (neighbors[9] + neighbors[14] + neighbors[19]) / 3.0,
        np.broadcast_to(np.arange(7), (n, 7))
    ))
    for c in range(7):
        columns.append(np.broadcast_to(np.arange(7) == c, (n, 7)))

    meta = np.stack(columns, axis=2).reshape(n * 7, -1)
    return np.ascontiguousarray(meta, dtype=np.float32), combined


class Classifier:
    def fit(self, X_train, y_train, seed):
        _limit_threads()
        seed = int(seed)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        data = _features(X_train)
        split = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        )
        oof = None

        for fold, (tr, va) in enumerate(split.split(data[0], y)):
            train = _subset(data, tr)
            valid = _subset(data, va)
            model = _BaseModels().fit(
                train, y[tr], seed + 1009 * (fold + 1)
            )
            preds, neighbors = model.predict(valid)
            features, _ = _meta_features(preds, neighbors)
            features = features.reshape(len(va), 7, -1)
            if oof is None:
                oof = np.empty(
                    (len(y), 7, features.shape[2]), dtype=np.float32
                )
            oof[va] = features
            del model, train, valid, preds, neighbors, features

        target = (y[:, None] == np.arange(7)[None, :]).reshape(-1)
        meta_x = oof.reshape(len(y) * 7, -1)
        self.meta = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.055,
            max_leaf_nodes=9,
            min_samples_leaf=65,
            l2_regularization=5.0,
            max_bins=127,
            early_stopping=False,
            random_state=seed + 701
        )
        self.meta.fit(meta_x, target.astype(np.int32))
        del oof, meta_x, target
        self.model = _BaseModels().fit(
            data, y, seed + 10007, final=True
        )
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 512):
            stop = min(start + 512, len(X))
            data = _features(X[start:stop])
            preds, neighbors = self.model.predict(data)
            features, combined = _meta_features(preds, neighbors)
            probability = self.meta.predict_proba(features)[:, 1]
            probability = probability.reshape(stop - start, 7)
            probability /= np.maximum(
                probability.sum(axis=1, keepdims=True), 1e-15
            )
            scores = 0.84 * probability + 0.16 * combined
            result[start:stop] = np.argmax(scores, axis=1)
        return result
