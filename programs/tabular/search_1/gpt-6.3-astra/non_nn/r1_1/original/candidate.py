import math
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


_SOIL_CODES = np.array([
    2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
    4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
    6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
    7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
    7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
], dtype=np.int32)

_CLASSES = np.arange(7, dtype=np.int64)


def _features(X):
    x = np.ascontiguousarray(X, dtype=np.float64)
    e, a, s, h, v, r, m, n, p, f = x[:, :10].T
    w = np.argmax(x[:, 10:14], axis=1)
    soil = np.argmax(x[:, 14:54], axis=1)
    code = _SOIL_CODES[soil]
    climate = code // 1000
    geology = (code // 100) % 10

    angle = np.deg2rad(a)
    slope = np.deg2rad(s)
    sn = np.sin(angle)
    cs = np.cos(angle)
    east = np.tan(slope) * sn
    north = np.tan(slope) * cs
    water = e - v
    distance = np.hypot(h, v)
    grade = np.arctan2(v, h + 1.0)
    shade = (m + n + p) / 3.0

    extra = np.column_stack([
        w, soil, climate, geology, code % 100,
        sn, cs, east, north,
        water, e + v, np.abs(v), distance, grade,
        h + v, h - v, h + np.abs(v),
        r + f, r - f, np.abs(r - f),
        r + h, r - h, f + h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(np.minimum(r, f), h),
        (r + 30.0) / (f + 30.0),
        (h + 30.0) / (r + 30.0),
        (h + 30.0) / (f + 30.0),
        e - 0.1 * f, e + 0.1 * f,
        e - 0.1 * r, e + 0.1 * r,
        e - 0.5 * h, e + 0.5 * h,
        e - 5.0 * s, e + 5.0 * s,
        water - 0.1 * r, water + 0.1 * r,
        water - 0.1 * f, water + 0.1 * f,
        shade, m - p, m - n, n - p,
        m + p, m + n, n + p,
        np.maximum(np.maximum(m, n), p) -
        np.minimum(np.minimum(m, n), p),
        h * np.tan(slope),
        v - h * np.tan(slope),
        np.abs(v) - h * np.tan(slope),
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
    ])

    tree = np.ascontiguousarray(
        np.column_stack([x, extra]), dtype=np.float32
    )
    compact = np.ascontiguousarray(
        np.column_stack([
            x[:, :10], x[:, 10:14], x[:, 14:54],
            extra[:, :15], extra[:, 17:24],
            shade, m - p, n - p,
        ]), dtype=np.float32
    )

    geo = np.ascontiguousarray(np.column_stack([
        e / 48.0, water / 65.0, h / 115.0,
        r / 145.0, f / 145.0, v / 65.0,
        x[:, 10:14] * 12.0,
    ]))

    terrain = np.ascontiguousarray(np.column_stack([
        e / 78.0, water / 105.0,
        h / 185.0, v / 55.0,
        r / 325.0, f / 325.0,
        east / 0.34, north / 0.34,
        s / 21.0, m / 90.0, n / 75.0, p / 100.0,
        x[:, 10:14] * 7.0,
        x[:, 14:54] * 0.85,
    ]))

    kernel = np.ascontiguousarray(np.column_stack([
        e / 105.0, water / 150.0,
        h / 240.0, v / 73.0,
        r / 520.0, f / 520.0,
        east / 0.40, north / 0.40,
        s / 28.0, m / 120.0, n / 105.0, p / 140.0,
        sn * 0.22, cs * 0.22,
        x[:, 10:14] * 3.5,
        x[:, 14:54] * 0.88,
    ]))

    spatial = np.ascontiguousarray(np.column_stack([
        e / 65.0, water / 95.0,
        h / 150.0, v / 90.0,
        r / 220.0, f / 220.0,
        east / 0.67, north / 0.67,
        x[:, 10:14] * 5.0,
        x[:, 14:54] * 0.40,
    ]))

    pair = np.ascontiguousarray(np.column_stack([
        e, h, v, r, f, water, east, north,
        s, sn, cs, m, n, p, w, soil, climate, geology,
        distance, grade, shade,
    ]))

    return {
        "tree": tree,
        "compact": compact,
        "geo": geo,
        "terrain": terrain,
        "kernel": kernel,
        "spatial": spatial,
        "pair": pair,
    }


def _subset(data, indices):
    return {key: np.ascontiguousarray(value[indices])
            for key, value in data.items()}


class _GridDistances:
    def fit(self, pair):
        observed = np.unique(
            np.rint(pair[:, [1, 3, 4]]).astype(np.int32)
        )
        maximum = int(observed[-1]) + 450
        self.maximum = maximum

        offsets = sorted(
            (a * a + b * b, a, b)
            for a in range(1, 16)
            for b in range(a + 1)
        )[:63]

        self.radii = np.array(
            [30.0 * math.sqrt(z[0]) for z in offsets] + [500.0],
            dtype=np.float64
        )
        self.dx = np.array(
            [30.0 * z[1] for z in offsets] + [0.0],
            dtype=np.float64
        )
        self.dy = np.array(
            [30.0 * z[2] for z in offsets] + [0.0],
            dtype=np.float64
        )
        self.width = int(math.ceil(self.radii[-2])) + 2

        limit = int(math.ceil(maximum / 30.0)) + 1
        u, v = np.tril_indices(limit + 1)
        u = u.astype(np.int32)
        v = v.astype(np.int32)
        radius = 30.0 * np.sqrt(
            (u * u + v * v).astype(np.float64)
        )

        rounded = np.rint(radius).astype(np.int32)
        floored = np.floor(radius).astype(np.int32)
        score_round = np.isin(observed, rounded).sum()
        score_floor = np.isin(observed, floored).sum()
        self.use_floor = score_floor > score_round

        d0 = floored if self.use_floor else rounded
        keep = d0 <= maximum
        u = u[keep]
        v = v[keep]
        d0 = d0[keep]

        width = self.width
        stride = 2 * width + 1
        table = np.zeros((maximum + 1, stride), dtype=np.int64)
        flat = table.ravel()
        base = d0.astype(np.int64) * stride + width - d0

        for bit, (_, a, b) in enumerate(offsets):
            flag = np.int64(1 << bit)
            moves = {
                (sx * aa, sy * bb)
                for aa, bb in ((a, b), (b, a))
                for sx in (-1, 1)
                for sy in (-1, 1)
            }
            for du, dv in moves:
                uu = u + du
                vv = v + dv
                distance = 30.0 * np.sqrt(
                    (uu * uu + vv * vv).astype(np.float64)
                )
                if self.use_floor:
                    d1 = np.floor(distance).astype(np.int32)
                else:
                    d1 = np.rint(distance).astype(np.int32)
                idx = base + d1
                flat[idx] |= flag

        self.table = table
        return self

    def _mask(self, a, b):
        a = np.rint(a).astype(np.int32)
        b = np.rint(b).astype(np.int32)
        diff = b - a
        valid = (
            (a >= 0) & (a <= self.maximum) &
            (np.abs(diff) <= self.width)
        )
        result = np.zeros(a.shape, dtype=np.int64)
        result[valid] = self.table[
            a[valid], diff[valid] + self.width
        ]
        return result

    @staticmethod
    def _first(mask):
        low = mask & -mask
        return np.where(
            low > 0,
            np.log2(np.maximum(low, 1)).astype(np.int32),
            63
        )

    def features(self, a, b):
        road = self._mask(a[:, 3], b[:, 3])
        fire = self._mask(a[:, 4], b[:, 4])
        water = self._mask(a[:, 1], b[:, 1])
        rf = road & fire
        all_three = rf & water
        two = rf | (road & water) | (fire & water)

        i_rf = self._first(rf)
        i_all = self._first(all_three)
        i_two = self._first(two)
        i_next = self._first(rf & (rf - 1))
        radius = self.radii[i_rf]
        dx = self.dx[i_rf]
        dy = self.dy[i_rf]

        gx = np.abs((a[:, 6] + b[:, 6]) * 0.5)
        gy = np.abs((a[:, 7] + b[:, 7]) * 0.5)
        dz = np.abs(a[:, 0] - b[:, 0])

        residual = np.minimum.reduce([
            np.abs(dz - (dx * gx + dy * gy)),
            np.abs(dz - np.abs(dx * gx - dy * gy)),
            np.abs(dz - (dy * gx + dx * gy)),
            np.abs(dz - np.abs(dy * gx - dx * gy)),
        ])
        residual = np.where(i_rf == 63, 200.0, residual)

        return [
            radius,
            self.radii[i_all],
            self.radii[i_two],
            self.radii[i_next],
            residual,
            residual / (radius + 15.0),
            dz / (radius + 15.0),
            (rf != 0).astype(np.float64),
            (all_three != 0).astype(np.float64),
        ]


def _pair_features(a, b, grid):
    d = np.abs(a - b)
    de, dh, dv, dr, df, dw = d[:, :6].T
    gradient = np.hypot(d[:, 6], d[:, 7])
    aspect = np.hypot(d[:, 9], d[:, 10])
    shade = np.sqrt(
        d[:, 11] ** 2 + d[:, 12] ** 2 + d[:, 13] ** 2
    )
    horizontal = np.maximum.reduce([dr, df, dh])
    radial = np.hypot(dr, df)
    spatial = np.sqrt(
        (de / 50.0) ** 2 + (dw / 65.0) ** 2 +
        (dh / 115.0) ** 2 + (dr / 145.0) ** 2 +
        (df / 145.0) ** 2
    )
    mean_slope = (a[:, 8] + b[:, 8]) * 0.5
    mean_grade = (
        np.hypot(a[:, 6], a[:, 7]) +
        np.hypot(b[:, 6], b[:, 7])
    ) * 0.5

    values = [
        de, dh, dv, dr, df, dw,
        d[:, 6], d[:, 7], d[:, 8],
        aspect, gradient, shade,
        d[:, 11], d[:, 12], d[:, 13],
        d[:, 18], d[:, 19], d[:, 20],
        (d[:, 14] == 0).astype(np.float64),
        (d[:, 15] == 0).astype(np.float64),
        (d[:, 16] == 0).astype(np.float64),
        (d[:, 17] == 0).astype(np.float64),
        horizontal, radial, spatial,
        np.minimum(dr, df), np.maximum(dr, df),
        np.abs(dr - df),
        np.hypot(radial, dh),
        de / (horizontal + 30.0),
        de / (mean_grade + 0.08),
        de / (mean_grade * horizontal + 12.0),
        dw / (horizontal + 30.0),
        np.abs((a[:, 3] - b[:, 3]) -
               (a[:, 4] - b[:, 4])),
        np.abs((a[:, 3] - b[:, 3]) +
               (a[:, 4] - b[:, 4])),
        np.minimum(a[:, 1], b[:, 1]),
        np.minimum(a[:, 3], b[:, 3]),
        np.minimum(a[:, 4], b[:, 4]),
        np.minimum(np.abs(a[:, 2]), np.abs(b[:, 2])),
        mean_slope,
        np.minimum(a[:, 8], b[:, 8]),
        (a[:, 0] + b[:, 0]) * 0.5,
        (a[:, 1] + b[:, 1]) * 0.5,
        np.abs(a[:, 2] + b[:, 2]),
        gradient * (horizontal + 30.0),
        aspect * mean_slope,
    ]
    values.extend(grid.features(a, b))
    return np.ascontiguousarray(np.column_stack(values), dtype=np.float32)


class _Neighborhood:
    def __init__(self, data, y, grid):
        self.data = data
        self.y = y
        self.grid = grid
        self.geo = cKDTree(data["geo"], leafsize=24)
        self.terrain = cKDTree(data["terrain"], leafsize=32)

    def _neighbors(self, data, exclude=None):
        ng = 36
        nt = 24
        add = int(exclude is not None)
        dg, ig = self.geo.query(data["geo"], k=ng + add, workers=1)
        dt, it = self.terrain.query(
            data["terrain"], k=nt + add, workers=1
        )

        if exclude is not None:
            def remove_self(dist, indices, count):
                marker = indices == exclude[:, None]
                rank = np.cumsum(~marker, axis=1)
                keep = (~marker) & (rank <= count)
                return (
                    dist[keep].reshape(-1, count),
                    indices[keep].reshape(-1, count),
                )
            dg, ig = remove_self(dg, ig, ng)
            dt, it = remove_self(dt, it, nt)

        combined = np.concatenate([ig, it], axis=1)
        order = np.argsort(combined, axis=1, kind="stable")
        sorted_indices = np.take_along_axis(combined, order, axis=1)
        unique = np.ones(sorted_indices.shape, dtype=bool)
        unique[:, 1:] = sorted_indices[:, 1:] != sorted_indices[:, :-1]
        row, col = np.nonzero(unique)
        neighbor = sorted_indices[row, col]
        return row, neighbor, dg, ig, dt, it

    def fit(self, seed):
        rng = np.random.RandomState(seed)
        n = len(self.y)
        choose = rng.permutation(n)[:min(n, 7200)]
        pieces = []
        targets = []
        for start in range(0, len(choose), 512):
            ids = choose[start:start + 512]
            q = _subset(self.data, ids)
            row, neighbor, _, _, _, _ = self._neighbors(q, ids)
            a = q["pair"][row]
            b = self.data["pair"][neighbor]
            pieces.append(_pair_features(a, b, self.grid))
            targets.append(
                (self.y[ids[row]] == self.y[neighbor]).astype(np.int32)
            )

        F = np.concatenate(pieces, axis=0)
        target = np.concatenate(targets)
        del pieces, targets

        self.model = HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=165,
            max_leaf_nodes=23,
            min_samples_leaf=100,
            l2_regularization=2.0,
            max_bins=128,
            early_stopping=False,
            random_state=seed,
        )
        self.model.fit(F, target)
        return self

    @staticmethod
    def _weighted_votes(dist, labels, power, count, offset):
        d = dist[:, :count]
        y = labels[:, :count]
        weight = (d + offset) ** (-power)
        n = len(d)
        result = np.zeros((n, 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.sum(weight * (y == c), axis=1)
        result /= result.sum(axis=1, keepdims=True)
        return result

    @staticmethod
    def _min_by_class(dist, labels):
        result = np.empty((len(dist), 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.min(
                np.where(labels == c, dist, 100.0), axis=1
            )
        return result

    def predict_features(self, data):
        n = len(data["pair"])
        row, neighbor, dg, ig, dt, it = self._neighbors(data)
        a = data["pair"][row]
        b = self.data["pair"][neighbor]
        F = _pair_features(a, b, self.grid)
        prob = self.model.predict_proba(F)[:, 1]
        prob = np.clip(prob, 0.002, 0.998)
        labels = self.y[neighbor]
        index = row * 7 + labels
        size = n * 7

        def aggregate(values):
            return np.bincount(
                index, weights=values, minlength=size
            ).reshape(n, 7)

        def maximum(values):
            out = np.zeros(size, dtype=np.float64)
            np.maximum.at(out, index, values)
            return out.reshape(n, 7)

        def minimum(values, absent):
            out = np.full(size, absent, dtype=np.float64)
            np.minimum.at(out, index, values)
            return out.reshape(n, 7)

        def normalized(values):
            result = aggregate(values)
            return result / np.maximum(
                result.sum(axis=1, keepdims=True), 1e-12
            )

        odds = prob / (1.0 - prob)
        strongest = maximum(prob)
        best = strongest.reshape(-1)[index]
        second = maximum(np.where(prob < best, prob, 0.0))
        second_best = second.reshape(-1)[index]
        third = maximum(np.where(prob < second_best, prob, 0.0))

        count = aggregate(np.ones(len(prob)))
        count80 = aggregate((prob >= 0.80).astype(np.float64))
        count90 = aggregate((prob >= 0.90).astype(np.float64))
        mean = aggregate(prob) / np.maximum(count, 1.0)

        yg = self.y[ig]
        yt = self.y[it]
        vg = self._weighted_votes(dg, yg, 2.4, 24, 0.18)
        vt = self._weighted_votes(dt, yt, 2.7, 20, 0.15)
        vpair = normalized(odds ** 1.6)
        vpair2 = normalized(odds ** 0.85)
        vpair3 = normalized(odds ** 2.6)

        near_geo = self._min_by_class(dg, yg)
        near_terrain = self._min_by_class(dt, yt)
        grid_rf = F[:, -9].astype(np.float64)
        grid_all = F[:, -8].astype(np.float64)
        grid_error = F[:, -5].astype(np.float64)
        same_soil = F[:, 19].astype(np.float64)
        same_wilderness = F[:, 18].astype(np.float64)
        elevation = F[:, 0].astype(np.float64)
        spatial = F[:, 24].astype(np.float64)

        grid_weight = (
            np.exp(-grid_rf / 120.0 - grid_error / 28.0) *
            np.exp(-elevation / 55.0) *
            (0.4 + 0.6 * same_soil) * same_wilderness
        )
        grid_vote = normalized(grid_weight + 1e-9)
        strong_grid = maximum(grid_weight)

        features = [
            vpair, vpair2, vpair3, vg, vt,
            self._weighted_votes(dg, yg, 1.0, 8, 0.15),
            self._weighted_votes(dt, yt, 1.0, 8, 0.15),
            self._weighted_votes(dg, yg, 3.0, 5, 0.15),
            self._weighted_votes(dt, yt, 3.0, 5, 0.15),
            strongest, second, third,
            (strongest + second + third) / 3.0,
            mean, count / 60.0, count80, count90,
            near_geo, near_terrain,
            near_geo / (dg[:, :1] + 0.1),
            near_terrain / (dt[:, :1] + 0.1),
            minimum(grid_rf, 550.0),
            minimum(grid_all, 550.0),
            minimum(spatial, 100.0),
            minimum(elevation, 2000.0),
            minimum(
                np.where(same_soil > 0, spatial, 100.0), 100.0
            ),
            grid_vote, strong_grid,
            normalized(odds * (0.15 + same_soil)),
            normalized(np.exp(-spatial * 1.35)),
            aggregate((grid_rf <= 100.0).astype(np.float64)),
            aggregate((grid_all <= 150.0).astype(np.float64)),
        ]

        global_features = [
            dg[:, 0], dg[:, 2], dg[:, 9],
            dt[:, 0], dt[:, 2], dt[:, 9],
            strongest.max(axis=1),
            strong_grid.max(axis=1),
        ]
        return features, global_features


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n = len(X)
        data = torch.as_tensor(self.X, dtype=torch.float64, device=device)
        target = torch.as_tensor(
            np.eye(7, dtype=np.float64)[y],
            dtype=torch.float64, device=device
        )
        kernel = torch.cdist(data, data, p=2)
        if self.kind == 0:
            kernel.mul_(-0.78).exp_()
            regularization = 0.075
        else:
            kernel.square_().mul_(-0.32).exp_()
            regularization = 0.13

        kernel.diagonal().fill_(1.0 + regularization)
        factor = torch.linalg.cholesky(kernel)
        coef = torch.cholesky_solve(target, factor)
        self.coef = np.ascontiguousarray(coef.cpu().numpy().T)
        del kernel, factor, coef, target, data
        return self

    def predict(self, X):
        distance = cdist(X, self.X, metric="euclidean")
        if self.kind == 0:
            distance *= -0.78
        else:
            np.square(distance, out=distance)
            distance *= -0.32
        np.exp(distance, out=distance)
        result = np.empty((len(X), 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.sum(
                distance * self.coef[c][None, :], axis=1
            )
        return result


class _BaseModels:
    def __init__(self, grid, seed):
        self.grid = grid
        self.seed = seed

    def fit(self, data, y):
        seed = self.seed
        self.et = ExtraTreesClassifier(
            n_estimators=520,
            max_features=0.28,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 1,
        )
        self.et.fit(data["tree"], y)

        self.et2 = ExtraTreesClassifier(
            n_estimators=400,
            max_features=0.45,
            min_samples_leaf=1,
            criterion="entropy",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 2,
        )
        self.et2.fit(data["compact"], y)

        self.rf = RandomForestClassifier(
            n_estimators=420,
            max_features=0.24,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=True,
            n_jobs=1,
            random_state=seed + 3,
        )
        self.rf.fit(data["tree"], y)

        self.hist = HistGradientBoostingClassifier(
            max_iter=320,
            learning_rate=0.075,
            max_leaf_nodes=31,
            min_samples_leaf=12,
            l2_regularization=0.85,
            max_bins=255,
            max_features=0.80,
            early_stopping=False,
            random_state=seed + 4,
        )
        self.hist.fit(data["tree"], y)

        self.svc = SVC(
            C=14.0,
            kernel="rbf",
            gamma=0.27,
            decision_function_shape="ovo",
            cache_size=1024,
            shrinking=True,
            tol=0.001,
            random_state=seed + 5,
        )
        self.svc.fit(data["kernel"], y)

        self.kr1 = _KernelRidge(0).fit(data["kernel"], y)
        self.kr2 = _KernelRidge(1).fit(data["spatial"], y)
        self.neighborhood = _Neighborhood(
            data, y, self.grid
        ).fit(seed + 6)
        return self

    def _svm_features(self, X):
        decision = self.svc.decision_function(X)
        n = len(X)
        wins = np.zeros((n, 7), dtype=np.float64)
        margin = np.full((n, 7), np.inf, dtype=np.float64)
        total = np.zeros((n, 7), dtype=np.float64)
        k = 0
        for i in range(7):
            for j in range(i + 1, 7):
                d = decision[:, k]
                value = expit(2.4 * d)
                wins[:, i] += value
                wins[:, j] += 1.0 - value
                margin[:, i] = np.minimum(margin[:, i], d)
                margin[:, j] = np.minimum(margin[:, j], -d)
                total[:, i] += d
                total[:, j] -= d
                k += 1
        return softmax(wins * 2.3, axis=1), margin, total / 6.0

    def predict_features(self, data):
        et = self.et.predict_proba(data["tree"])
        et2 = self.et2.predict_proba(data["compact"])
        rf = self.rf.predict_proba(data["tree"])
        hist = self.hist.predict_proba(data["tree"])
        svm, svm_margin, svm_total = self._svm_features(data["kernel"])
        kr1 = self.kr1.predict(data["kernel"])
        kr2 = self.kr2.predict(data["spatial"])
        kp1 = softmax(kr1 * 6.0, axis=1)
        kp2 = softmax(kr2 * 5.0, axis=1)
        local, global_local = self.neighborhood.predict_features(data)

        forest = (et + et2 + rf) / 3.0
        trees = 0.65 * forest + 0.35 * hist
        kernel = (kp1 + kp2 + svm) / 3.0
        neighborhood = (
            0.45 * local[0] + 0.20 * local[1] +
            0.20 * local[3] + 0.15 * local[4]
        )
        blend = (
            0.46 * trees + 0.24 * kernel + 0.30 * neighborhood
        )

        primary = [
            et, et2, rf, hist, svm, kp1, kp2,
            forest, trees, kernel, neighborhood, blend,
        ]
        candidates = primary + [
            kr1, kr2, svm_margin, svm_total,
            et - rf, et2 - et, hist - forest,
            neighborhood - trees, kernel - trees,
            (et + et2) * 0.5,
            np.sqrt(np.maximum(forest * neighborhood, 0.0)),
        ]
        candidates.extend(local)

        global_values = list(global_local)
        for prob in [
            et, et2, rf, hist, svm, kp1, kp2,
            forest, trees, kernel, neighborhood, blend,
            local[0], local[3], local[4],
        ]:
            sorted_prob = np.sort(prob, axis=1)
            first = sorted_prob[:, -1]
            second = sorted_prob[:, -2]
            candidates.append(prob - first[:, None])
            candidates.append(
                (prob + 0.003) / (first[:, None] + 0.003)
            )
            candidates.append(
                (prob == first[:, None]).astype(np.float64)
            )
            global_values.append(first)
            global_values.append(first - second)

        votes = np.zeros_like(et)
        for prob in [et, et2, rf, hist, svm, kp1, kp2,
                     local[0], local[3], local[4]]:
            votes += (prob == prob.max(axis=1, keepdims=True))
        candidates.append(votes)

        pair = data["pair"]
        global_values.extend([
            pair[:, 0], pair[:, 1], pair[:, 2],
            pair[:, 3], pair[:, 4], pair[:, 5],
            pair[:, 8], pair[:, 14], pair[:, 15],
            pair[:, 16], pair[:, 17],
        ])

        n = len(et)
        class_ids = np.broadcast_to(_CLASSES[None, :], (n, 7))
        candidates.append(class_ids)
        candidate_features = np.stack(candidates, axis=2)
        shared = np.column_stack(global_values)
        shared = np.broadcast_to(
            shared[:, None, :], (n, 7, shared.shape[1])
        )
        features = np.concatenate(
            [candidate_features, shared], axis=2
        )
        return np.ascontiguousarray(
            features.reshape(n * 7, -1), dtype=np.float32
        ), blend


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        seed = int(seed)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        data = _features(X_train)
        self.grid = _GridDistances().fit(data["pair"])
        folds = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        )
        oof = None

        for fold, (train_idx, valid_idx) in enumerate(
            folds.split(data["tree"], y)
        ):
            train = _subset(data, train_idx)
            model = _BaseModels(
                self.grid, seed + 1009 * (fold + 1)
            ).fit(train, y[train_idx])

            for start in range(0, len(valid_idx), 256):
                ids = valid_idx[start:start + 256]
                validation = _subset(data, ids)
                values, _ = model.predict_features(validation)
                if oof is None:
                    oof = np.empty(
                        (len(y), 7, values.shape[1]), dtype=np.float32
                    )
                oof[ids] = values.reshape(len(ids), 7, -1)
            del model, train

        meta_X = oof.reshape(len(y) * 7, -1)
        meta_y = (y[:, None] == _CLASSES[None, :]).astype(
            np.int32
        ).reshape(-1)

        self.meta1 = HistGradientBoostingClassifier(
            max_iter=145,
            learning_rate=0.055,
            max_leaf_nodes=13,
            min_samples_leaf=48,
            l2_regularization=3.5,
            max_bins=160,
            max_features=0.80,
            early_stopping=False,
            random_state=seed + 21001,
        )
        self.meta2 = HistGradientBoostingClassifier(
            max_iter=185,
            learning_rate=0.045,
            max_leaf_nodes=8,
            min_samples_leaf=65,
            l2_regularization=4.0,
            max_bins=128,
            max_features=0.65,
            early_stopping=False,
            random_state=seed + 21002,
        )
        self.meta1.fit(meta_X, meta_y)
        self.meta2.fit(meta_X, meta_y)
        del meta_X, meta_y, oof

        self.model = _BaseModels(
            self.grid, seed + 31001
        ).fit(data, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            data = _features(X[start:stop])
            features, blend = self.model.predict_features(data)
            score1 = self.meta1.decision_function(features)
            score2 = self.meta2.decision_function(features)
            score = (
                0.58 * score1 + 0.42 * score2
            ).reshape(stop - start, 7)
            score += 0.12 * np.log(np.maximum(blend, 1e-6))
            result[start:stop] = np.argmax(score, axis=1)

        return result
