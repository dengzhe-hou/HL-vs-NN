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
    tangent = np.tan(slope)
    east = tangent * sn
    north = tangent * cs
    water = e - v
    distance = np.hypot(h, v)
    grade = np.arctan2(v, h + 1.0)
    shade = (m + n + p) / 3.0
    low = np.minimum(r, f)
    high = np.maximum(r, f)
    shade_range = np.maximum.reduce([m, n, p]) - np.minimum.reduce([m, n, p])

    extra = np.column_stack([
        w, soil, climate, geology, code % 100,
        sn, cs, east, north,
        water, e + v, np.abs(v), distance, grade,
        h + v, h - v, h + np.abs(v),
        r + f, r - f, np.abs(r - f),
        r + h, r - h, f + h, f - h,
        low, high, np.minimum(low, h),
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
        m + p, m + n, n + p, shade_range,
        h * tangent, v - h * tangent,
        np.abs(v) - h * tangent,
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        e - 0.25 * h, e + 0.25 * h,
        water - 0.25 * h, water + 0.25 * h,
        e + 0.05 * (r + f), e - 0.05 * (r + f),
        e + 0.05 * (r - f), e - 0.05 * (r - f),
        h + low, h - low, h + high, h - high,
        (v + 1.0) / (h + 30.0),
        (np.abs(v) + 1.0) / (h + 30.0),
        np.sin(slope) * cs, np.sin(slope) * sn,
        s * sn, s * cs, east + north, east - north,
        np.cos(2.0 * angle), np.sin(2.0 * angle),
        e + 80.0 * north, e - 80.0 * north,
        e + 80.0 * east, e - 80.0 * east,
        w * 40 + soil,
    ])

    tree = np.ascontiguousarray(
        np.column_stack([x, extra]), dtype=np.float32
    )
    compact = np.ascontiguousarray(
        np.column_stack([
            x, extra[:, :15], extra[:, 17:24],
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

    physical = np.ascontiguousarray(np.column_stack([
        e / 57.0, water / 90.0,
        h / 170.0, r / 185.0, f / 185.0,
        x[:, 10:14] * 10.0,
    ]))

    ecological = np.ascontiguousarray(np.column_stack([
        e / 100.0, water / 155.0,
        h / 240.0, v / 85.0,
        r / 650.0, f / 650.0,
        east / 0.43, north / 0.43,
        s / 34.0, sn * 0.16, cs * 0.16,
        x[:, 10:14] * 4.0,
        x[:, 14:54] * 1.1,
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
        "physical": physical,
        "ecological": ecological,
        "pair": pair,
    }


def _subset(data, indices):
    return {
        key: np.ascontiguousarray(value[indices])
        for key, value in data.items()
    }


class _GridDistances:
    def fit(self, pair):
        observed = np.unique(
            np.rint(pair[:, [1, 3, 4]]).astype(np.int32)
        )
        maximum = int(observed[-1]) + 600
        self.maximum = maximum

        offsets = sorted(
            (a * a + b * b, a, b)
            for a in range(1, 17)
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
        self.use_floor = (
            np.isin(observed, floored).sum() >
            np.isin(observed, rounded).sum()
        )

        d0 = floored if self.use_floor else rounded
        keep = d0 <= maximum
        u = u[keep]
        v = v[keep]
        d0 = d0[keep]
        self.multiplicity = np.bincount(
            d0, minlength=maximum + 1
        ).astype(np.float64)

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
                flat[base + d1] |= flag

        self.table = table
        self.pop = np.array(
            [i.bit_count() for i in range(256)], dtype=np.uint8
        )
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

    def _count(self, mask):
        raw = np.ascontiguousarray(mask).view(np.uint8).reshape(-1, 8)
        return self.pop[raw].sum(axis=1).astype(np.float64)

    def features(self, a, b):
        road = self._mask(a[:, 3], b[:, 3])
        fire = self._mask(a[:, 4], b[:, 4])
        water = self._mask(a[:, 1], b[:, 1])
        rf = road & fire
        rw = road & water
        fw = fire & water
        all_three = rf & water
        two = rf | rw | fw

        i_rf = self._first(rf)
        i_all = self._first(all_three)
        i_two = self._first(two)
        remaining = rf & (rf - 1)
        i_next = self._first(remaining)
        i_third = self._first(remaining & (remaining - 1))

        gx = np.abs((a[:, 6] + b[:, 6]) * 0.5)
        gy = np.abs((a[:, 7] + b[:, 7]) * 0.5)
        dz = np.abs(a[:, 0] - b[:, 0])

        def residual(index):
            dx = self.dx[index]
            dy = self.dy[index]
            result = np.minimum.reduce([
                np.abs(dz - (dx * gx + dy * gy)),
                np.abs(dz - np.abs(dx * gx - dy * gy)),
                np.abs(dz - (dy * gx + dx * gy)),
                np.abs(dz - np.abs(dy * gx - dx * gy)),
            ])
            return np.where(index == 63, 200.0, result)

        radius = self.radii[i_rf]
        error = residual(i_rf)
        error2 = residual(i_next)
        error3 = residual(i_third)
        error_all = residual(i_all)
        error_two = residual(i_two)
        cost = np.minimum.reduce([
            radius / 115.0 + error / 13.0,
            self.radii[i_next] / 115.0 + error2 / 13.0,
            self.radii[i_third] / 115.0 + error3 / 13.0,
        ])

        def multiplicity(x):
            return self.multiplicity[
                np.clip(np.rint(x).astype(np.int32), 0, self.maximum)
            ]

        ambiguity = (
            multiplicity(a[:, 3]) * multiplicity(b[:, 3]) *
            multiplicity(a[:, 4]) * multiplicity(b[:, 4])
        )
        return [
            radius,
            self.radii[i_all],
            self.radii[i_two],
            self.radii[i_next],
            error,
            error / (radius + 15.0),
            dz / (radius + 15.0),
            (rf != 0).astype(np.float64),
            (all_three != 0).astype(np.float64),
            self.radii[self._first(road)],
            self.radii[self._first(fire)],
            self.radii[self._first(water)],
            self.radii[self._first(rw)],
            self.radii[self._first(fw)],
            self.radii[i_third],
            error2, error_all, error_two, cost,
            self._count(rf),
            self._count(all_three),
            self._count(two),
            ambiguity,
            self.radii[i_next] - radius,
            self.radii[i_all] - radius,
            np.minimum(error, error2),
            np.minimum.reduce([error, error2, error3]),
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
    values.extend([
        np.abs(a[:, 0] - b[:, 5]),
        np.abs(b[:, 0] - a[:, 5]),
        (dw == 0.0).astype(np.float64),
        (dh == 0.0).astype(np.float64),
        (dr == 0.0).astype(np.float64),
        (df == 0.0).astype(np.float64),
        np.abs(de - dv),
        np.abs(de - dw),
        np.maximum(de, dw),
        np.minimum(de, dw),
        np.abs(dr - dh), np.abs(df - dh),
        (de + dw) / (horizontal + 30.0),
        gradient / (mean_grade + 0.05),
        de / (radial + 30.0),
        np.hypot(gradient * 140.0, de),
        np.sqrt(
            (de / 70.0) ** 2 + (dw / 100.0) ** 2 +
            (dh / 155.0) ** 2 + (dr / 250.0) ** 2 +
            (df / 250.0) ** 2 + (gradient / 0.5) ** 2
        ),
    ])
    return np.ascontiguousarray(np.column_stack(values), dtype=np.float32)


def _query(tree, x, count, exclude=None):
    extra = int(exclude is not None)
    dist, idx = tree.query(x, k=count + extra, workers=1)
    if exclude is not None:
        valid = idx != exclude[:, None]
        valid &= np.cumsum(valid, axis=1) <= count
        dist = dist[valid].reshape(-1, count)
        idx = idx[valid].reshape(-1, count)
    return dist, idx


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-15)


def _votes(dist, labels, power, count, offset):
    d = dist[:, :count]
    y = labels[:, :count]
    weight = (d + offset) ** (-power)
    index = np.arange(len(d))[:, None] * 7 + y
    result = np.bincount(
        index.ravel(), weights=weight.ravel(), minlength=len(d) * 7
    ).reshape(-1, 7)
    return _normalize(result)


def _minimum_by_class(dist, labels, absent=100.0):
    result = np.full((len(dist), 7), absent, dtype=np.float64)
    index = np.arange(len(dist))[:, None] * 7 + labels
    np.minimum.at(result.ravel(), index.ravel(), dist.ravel())
    return result


class _Neighborhood:
    def __init__(self, data, y, grid):
        self.data = data
        self.y = y
        self.grid = grid
        self.geo = cKDTree(data["geo"], leafsize=24)
        self.terrain = cKDTree(data["terrain"], leafsize=32)
        self.physical = cKDTree(data["physical"], leafsize=24)
        self.class_trees = [
            cKDTree(data["physical"][y == c], leafsize=16)
            for c in range(7)
        ]

    def _neighbors(self, data, exclude=None):
        dg, ig = _query(self.geo, data["geo"], 44, exclude)
        dt, it = _query(self.terrain, data["terrain"], 28, exclude)
        dp, ip = _query(self.physical, data["physical"], 30, exclude)

        combined = np.concatenate([ig, it, ip], axis=1)
        sorted_indices = np.sort(combined, axis=1)
        unique = np.ones(sorted_indices.shape, dtype=bool)
        unique[:, 1:] = sorted_indices[:, 1:] != sorted_indices[:, :-1]
        row, col = np.nonzero(unique)
        neighbor = sorted_indices[row, col]
        return row, neighbor, dg, ig, dt, it, dp, ip

    def _directional(self, F, a, b, labels, row, dg, dt, dp):
        signed = a[:, :6] - b[:, :6]
        return np.ascontiguousarray(np.column_stack([
            F[:, :6], F[:, 8:12], F[:, 18:25],
            F[:, 29:33], F[:, 46:51], F[:, 64],
            signed[:, 0], signed[:, 1], signed[:, 2],
            signed[:, 3], signed[:, 4], signed[:, 5],
            a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4],
            a[:, 5], a[:, 8], a[:, 14], a[:, 15],
            b[:, 0], b[:, 8], b[:, 15],
            labels,
            np.eye(7, dtype=np.float32)[labels],
            dg[row, 0], dg[row, 4], dg[row, 15],
            dt[row, 0], dt[row, 5], dp[row, 4],
            F[:, 24] / (dg[row, 4] + 0.15),
            F[:, 24] / (dg[row, 0] + 0.15),
        ]), dtype=np.float32)

    def fit(self, seed):
        rng = np.random.RandomState(seed)
        n = len(self.y)
        choose = rng.permutation(n)[:min(n, 8500)]
        pieces = []
        directed = []
        targets = []
        directed_targets = []

        for start in range(0, len(choose), 384):
            ids = choose[start:start + 384]
            q = _subset(self.data, ids)
            row, neighbor, dg, ig, dt, it, dp, ip = self._neighbors(q, ids)
            a = q["pair"][row]
            b = self.data["pair"][neighbor]
            F = _pair_features(a, b, self.grid)
            target = (self.y[ids[row]] == self.y[neighbor]).astype(np.int32)
            pieces.append(F)
            targets.append(target)

            keep = (
                (F[:, 24] < dg[row, 10] * 1.12) |
                (rng.random_sample(len(row)) < 0.22)
            )
            directed.append(self._directional(
                F[keep], a[keep], b[keep], self.y[neighbor[keep]],
                row[keep], dg, dt, dp
            ))
            directed_targets.append(target[keep])

        F = np.concatenate(pieces, axis=0)
        target = np.concatenate(targets)
        del pieces, targets

        self.model = HistGradientBoostingClassifier(
            learning_rate=0.070,
            max_iter=200,
            max_leaf_nodes=25,
            min_samples_leaf=110,
            l2_regularization=3.0,
            max_bins=160,
            early_stopping=False,
            random_state=seed,
        )
        self.model.fit(F, target)
        del F, target

        D = np.concatenate(directed, axis=0)
        target = np.concatenate(directed_targets)
        del directed, directed_targets

        self.directed = HistGradientBoostingClassifier(
            learning_rate=0.060,
            max_iter=155,
            max_leaf_nodes=19,
            min_samples_leaf=150,
            l2_regularization=7.0,
            max_bins=128,
            max_features=0.85,
            early_stopping=False,
            random_state=seed + 1,
        )
        self.directed.fit(D, target)
        del D, target

        ids = np.arange(n)
        dg, ig = _query(self.geo, self.data["geo"], 24, ids)
        dt, it = _query(self.terrain, self.data["terrain"], 16, ids)
        self.density = np.column_stack([
            dg[:, 0], dg[:, 4], dg[:, 11], dg[:, 23],
            dt[:, 0], dt[:, 4], dt[:, 15],
        ])
        same_geo = self.y[ig] == self.y[:, None]
        same_terrain = self.y[it] == self.y[:, None]
        self.agreement = np.column_stack([
            same_geo[:, :4].mean(axis=1),
            same_geo[:, :12].mean(axis=1),
            same_geo.mean(axis=1),
            same_terrain[:, :5].mean(axis=1),
            same_terrain.mean(axis=1),
            np.min(np.where(~same_geo, dg, 30.0), axis=1),
            np.min(np.where(same_geo, dg, 30.0), axis=1),
        ])
        self.geo_soft = _votes(dg, self.y[ig], 2.2, 18, 0.20)
        self.terrain_soft = _votes(dt, self.y[it], 2.2, 14, 0.20)
        return self

    def _class_distances(self, data):
        distances = np.stack([
            tree.query(
                data["physical"], k=[1, 2, 3, 5, 9, 16], workers=1
            )[0]
            for tree in self.class_trees
        ], axis=1)
        return np.minimum(distances, 50.0)

    def predict_features(self, data):
        n = len(data["pair"])
        row, neighbor, dg, ig, dt, it, dp, ip = self._neighbors(data)
        a = data["pair"][row]
        b = self.data["pair"][neighbor]
        F = _pair_features(a, b, self.grid)
        prob = np.clip(self.model.predict_proba(F)[:, 1], 0.002, 0.998)
        labels = self.y[neighbor]
        D = self._directional(F, a, b, labels, row, dg, dt, dp)
        conditional = np.clip(
            self.directed.predict_proba(D)[:, 1], 0.002, 0.998
        )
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
            return _normalize(aggregate(values))

        def top_three(values):
            first = maximum(values)
            best = first.ravel()[index]
            second = maximum(np.where(values < best, values, 0.0))
            runner = second.ravel()[index]
            third = maximum(np.where(values < runner, values, 0.0))
            return first, second, third

        odds = prob / (1.0 - prob)
        conditional_odds = conditional / (1.0 - conditional)
        strongest, second, third = top_three(prob)
        cond1, cond2, cond3 = top_three(conditional)
        count = aggregate(np.ones(len(prob)))
        count80 = aggregate((prob >= 0.80).astype(np.float64))
        count90 = aggregate((prob >= 0.90).astype(np.float64))
        mean = aggregate(prob) / np.maximum(count, 1.0)

        yg = self.y[ig]
        yt = self.y[it]
        yp = self.y[ip]
        vg = _votes(dg, yg, 2.4, 24, 0.18)
        vt = _votes(dt, yt, 2.7, 20, 0.15)
        vp = _votes(dp, yp, 2.6, 20, 0.18)
        vpair = normalized(odds ** 1.6)
        vpair2 = normalized(odds ** 0.85)
        vpair3 = normalized(odds ** 2.6)
        vcond = normalized(conditional_odds ** 1.45)
        vmix = normalized(odds ** 1.15 * conditional_odds ** 0.55)

        near_geo = _minimum_by_class(dg, yg)
        near_terrain = _minimum_by_class(dt, yt)
        grid_rf = F[:, 46].astype(np.float64)
        grid_all = F[:, 47].astype(np.float64)
        grid_error = F[:, 50].astype(np.float64)
        grid_cost = F[:, 64].astype(np.float64)
        same_soil = F[:, 19].astype(np.float64)
        same_wilderness = F[:, 18].astype(np.float64)
        elevation = F[:, 0].astype(np.float64)
        spatial = F[:, 24].astype(np.float64)
        gradient = F[:, 10].astype(np.float64)

        grid_weight = (
            np.exp(-grid_rf / 120.0 - grid_error / 28.0) *
            np.exp(-elevation / 55.0) *
            (0.4 + 0.6 * same_soil) * same_wilderness
        )
        grid_vote = normalized(grid_weight + 1e-12)
        strong_grid = maximum(grid_weight)
        physical_weight = np.exp(
            -grid_cost - elevation / 65.0 -
            gradient / 0.6 - F[:, 1] / 220.0
        ) * same_wilderness * (0.55 + 0.45 * same_soil)

        features = [
            vpair, vpair2, vpair3, vg, vt,
            _votes(dg, yg, 1.0, 8, 0.15),
            _votes(dt, yt, 1.0, 8, 0.15),
            _votes(dg, yg, 3.0, 5, 0.15),
            _votes(dt, yt, 3.0, 5, 0.15),
            strongest, second, third,
            (strongest + second + third) / 3.0,
            mean, count / 80.0, count80, count90,
            near_geo, near_terrain,
            near_geo / (dg[:, :1] + 0.1),
            near_terrain / (dt[:, :1] + 0.1),
            minimum(grid_rf, 550.0),
            minimum(grid_all, 550.0),
            minimum(spatial, 100.0),
            minimum(elevation, 2000.0),
            minimum(np.where(same_soil > 0, spatial, 100.0), 100.0),
            grid_vote, strong_grid,
            normalized(odds * (0.15 + same_soil)),
            normalized(np.exp(-spatial * 1.35)),
            aggregate((grid_rf <= 100.0).astype(np.float64)),
            aggregate((grid_all <= 150.0).astype(np.float64)),
            vcond, vmix, vp,
            cond1, cond2, cond3,
            (cond1 + cond2 + cond3) / 3.0,
            normalized(conditional_odds ** 0.8),
            normalized(conditional_odds ** 2.3),
            normalized(physical_weight + 1e-12),
            maximum(physical_weight),
            minimum(grid_cost, 30.0),
            minimum(F[:, 48], 550.0),
            minimum(F[:, 5], 2000.0),
            maximum(prob * conditional),
            aggregate(conditional) / np.maximum(count, 1.0),
            aggregate((conditional > 0.80).astype(np.float64)),
            aggregate((conditional > 0.95).astype(np.float64)),
            normalized(odds * np.exp(-0.75 * spatial)),
            normalized(odds ** 1.3 * (0.05 + physical_weight)),
            normalized(np.exp(-spatial / (dg[row, 4] + 0.05) * 2.0)),
            _votes(dp, yp, 1.8, 7, 0.10),
            _votes(dg, yg, 1.5, 40, 0.12),
            _votes(dt, yt, 1.5, 26, 0.12),
        ]

        density = self.density[neighbor]
        agreement = self.agreement[neighbor]
        neighbor_scale = density[:, 1] + 0.10
        relative = spatial / neighbor_scale
        relative_w = np.exp(-1.9 * relative)
        isolation = 1.0 / (0.25 + density[:, 2])
        support = 0.15 + 0.45 * agreement[:, 1] + 0.40 * agreement[:, 4]
        w = odds ** 1.35
        denom = np.maximum(aggregate(w), 1e-12)

        features.extend([
            minimum(relative, 100.0),
            normalized(relative_w),
            normalized(w * relative_w),
            normalized(w * support),
            normalized(w / support),
            normalized(w * isolation),
            normalized(w / isolation),
            maximum(prob * support),
            maximum(prob * relative_w),
            minimum(spatial / (agreement[:, 5] + 0.15), 100.0),
        ])
        for col in (0, 1, 2, 4, 5):
            features.append(aggregate(w * density[:, col]) / denom)
        for col in (0, 1, 3, 4, 5, 6):
            features.append(aggregate(w * agreement[:, col]) / denom)

        soft_weight = odds ** 1.5
        soft_denom = np.maximum(
            np.bincount(row, weights=soft_weight, minlength=n), 1e-12
        )
        for soft_labels in (self.geo_soft, self.terrain_soft):
            smoothed = np.column_stack([
                np.bincount(
                    row,
                    weights=soft_weight * soft_labels[neighbor, c],
                    minlength=n
                ) / soft_denom
                for c in range(7)
            ])
            features.append(smoothed)
            features.append(vpair - smoothed)

        class_dist = self._class_distances(data)
        for k in range(class_dist.shape[2]):
            dc = class_dist[:, :, k]
            features.append(dc)
            features.append(dc / (dc.min(axis=1, keepdims=True) + 0.10))
        for k in (0, 2, 4):
            dc = class_dist[:, :, k]
            features.append(_normalize((dc + 0.20) ** -3.0))
        features.extend([
            class_dist[:, :, 0] / (class_dist[:, :, 3] + 0.10),
            class_dist[:, :, 2] / (class_dist[:, :, 5] + 0.10),
            class_dist[:, :, 3] - class_dist[:, :, 0],
        ])

        global_features = [
            dg[:, 0], dg[:, 2], dg[:, 5], dg[:, 9], dg[:, 23],
            dt[:, 0], dt[:, 2], dt[:, 9], dt[:, 20],
            dp[:, 0], dp[:, 3], dp[:, 10],
            strongest.max(axis=1),
            strong_grid.max(axis=1),
            cond1.max(axis=1),
            maximum(physical_weight).max(axis=1),
            dg[:, 0] / (dg[:, 5] + 0.1),
            dt[:, 0] / (dt[:, 5] + 0.1),
        ]
        return features, global_features


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = torch.as_tensor(self.X, dtype=torch.float64, device=device)
        target = torch.as_tensor(
            np.eye(7, dtype=np.float64)[y],
            dtype=torch.float64, device=device
        )
        kernel = torch.cdist(data, data, p=2)
        if self.kind == 0:
            kernel.mul_(-0.78).exp_()
            regularization = 0.075
        elif self.kind == 1:
            kernel.square_().mul_(-0.32).exp_()
            regularization = 0.13
        elif self.kind == 2:
            kernel.mul_(1.35)
            kernel = (1.0 + kernel) * torch.exp(-kernel)
            regularization = 0.055
        else:
            kernel.mul_(-0.52).exp_()
            regularization = 0.045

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
            np.exp(distance, out=distance)
        elif self.kind == 1:
            np.square(distance, out=distance)
            distance *= -0.32
            np.exp(distance, out=distance)
        elif self.kind == 2:
            distance *= 1.35
            distance = (1.0 + distance) * np.exp(-distance)
        else:
            distance *= -0.52
            np.exp(distance, out=distance)
        result = np.empty((len(X), 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.sum(
                distance * self.coef[c][None, :], axis=1
            )
        return result


class _FastForest:
    def __init__(self, forest):
        self.trees = [est.tree_ for est in forest.estimators_]

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        result = np.zeros((len(X), 7), dtype=np.float64)
        for tree in self.trees:
            result += tree.predict(X)
        result /= len(self.trees)
        return result


class _BaseModels:
    def __init__(self, grid, seed, final=False):
        self.grid = grid
        self.seed = seed
        self.final = final

    def fit(self, data, y):
        seed = self.seed
        scale = 1.0 if self.final else 0.68

        self.et = _FastForest(ExtraTreesClassifier(
            n_estimators=int(600 * scale),
            max_features=0.27,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 1,
        ).fit(data["tree"], y))

        self.et2 = _FastForest(ExtraTreesClassifier(
            n_estimators=int(500 * scale),
            max_features=0.45,
            min_samples_leaf=1,
            criterion="entropy",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 2,
        ).fit(data["compact"], y))

        self.rf = _FastForest(RandomForestClassifier(
            n_estimators=int(500 * scale),
            max_features=0.23,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=True,
            n_jobs=1,
            random_state=seed + 3,
        ).fit(data["tree"], y))

        self.hist = HistGradientBoostingClassifier(
            max_iter=335,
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
            cache_size=768,
            shrinking=True,
            tol=0.001,
            random_state=seed + 5,
        )
        self.svc.fit(data["kernel"], y)

        self.kr1 = _KernelRidge(0).fit(data["kernel"], y)
        self.kr2 = _KernelRidge(1).fit(data["spatial"], y)
        self.kr3 = _KernelRidge(2).fit(data["physical"], y)
        self.kr4 = _KernelRidge(3).fit(data["ecological"], y)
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
        return softmax(wins * 2.3, axis=1), margin, total / 6.0, decision

    def predict_features(self, data):
        et = self.et.predict(data["tree"])
        et2 = self.et2.predict(data["compact"])
        rf = self.rf.predict(data["tree"])
        hist = self.hist.predict_proba(data["tree"])
        svm, svm_margin, svm_total, decision = self._svm_features(data["kernel"])
        kr1 = self.kr1.predict(data["kernel"])
        kr2 = self.kr2.predict(data["spatial"])
        kr3 = self.kr3.predict(data["physical"])
        kr4 = self.kr4.predict(data["ecological"])
        kp1 = softmax(kr1 * 6.0, axis=1)
        kp2 = softmax(kr2 * 5.0, axis=1)
        kp3 = softmax(kr3 * 5.5, axis=1)
        kp4 = softmax(kr4 * 6.0, axis=1)
        local, global_local = self.neighborhood.predict_features(data)

        forest = (et + et2 + rf) / 3.0
        trees = 0.65 * forest + 0.35 * hist
        kernel = (kp1 + kp2 + kp3 + kp4 + svm) / 5.0
        neighborhood = (
            0.32 * local[0] + 0.13 * local[1] +
            0.12 * local[3] + 0.10 * local[4] +
            0.13 * local[32] + 0.15 * local[33] +
            0.05 * local[34]
        )
        blend = (
            0.42 * trees + 0.23 * kernel + 0.35 * neighborhood
        )

        primary = [
            et, et2, rf, hist, svm, kp1, kp2, kp3, kp4,
            forest, trees, kernel, neighborhood, blend,
            local[0], local[3], local[4], local[32], local[33],
        ]
        candidates = primary + [
            kr1, kr2, kr3, kr4, svm_margin, svm_total,
            et - rf, et2 - et, hist - forest,
            neighborhood - trees, kernel - trees,
            (et + et2) * 0.5,
            np.sqrt(np.maximum(forest * neighborhood, 0.0)),
            np.sqrt(np.maximum(kernel * neighborhood, 0.0)),
            np.sqrt(np.maximum(forest * kernel, 0.0)),
            kr1 - kr4, kr2 - kr3,
            (kr1 + kr2 + kr3 + kr4) * 0.25,
        ]
        candidates.extend(local)

        global_values = list(global_local)
        n = len(et)
        votes = np.zeros_like(et)
        for prob in primary:
            sorted_prob = np.sort(prob, axis=1)
            first = sorted_prob[:, -1]
            second = sorted_prob[:, -2]
            winner = prob == first[:, None]
            candidates.append(prob - first[:, None])
            candidates.append((prob + 0.003) / (first[:, None] + 0.003))
            candidates.append(winner.astype(np.float64))
            candidates.append(
                prob - np.where(winner, second[:, None], first[:, None])
            )
            global_values.append(first)
            global_values.append(first - second)
            votes += winner
        candidates.append(votes)

        pair = data["pair"]
        global_values.extend([
            pair[:, 0], pair[:, 1], pair[:, 2],
            pair[:, 3], pair[:, 4], pair[:, 5],
            pair[:, 6], pair[:, 7], pair[:, 8],
            pair[:, 14], pair[:, 15], pair[:, 16], pair[:, 17],
        ])

        class_ids = np.broadcast_to(_CLASSES[None, :], (n, 7))
        candidates.append(class_ids)
        candidate_features = np.stack(candidates, axis=2)
        shared = np.column_stack(global_values)

        pair_inputs = np.stack([
            et, et2, rf, hist, svm,
            kr1, kr2, kr3, kr4, svm_margin,
            forest, trees, kernel, neighborhood, blend,
            local[0], local[1], local[2], local[3], local[4],
            local[9], local[10], local[11], local[13],
            local[17], local[18], local[21], local[22],
            local[26], local[27], local[32], local[33],
            local[34], local[35], local[36], local[37],
            local[41], local[42], local[44],
            local[56], local[57], local[58],
            local[-18], local[-16], local[-12], local[-8],
            votes,
        ], axis=2)

        shared_full = np.broadcast_to(
            shared[:, None, :], (n, 7, shared.shape[1])
        )
        features = np.concatenate(
            [candidate_features, shared_full], axis=2
        )

        return (
            np.ascontiguousarray(features, dtype=np.float32),
            np.ascontiguousarray(pair_inputs, dtype=np.float32),
            np.ascontiguousarray(shared, dtype=np.float32),
            np.ascontiguousarray(decision, dtype=np.float32),
            blend,
        )


_OVO_INDEX = np.zeros((7, 7), dtype=np.int32)
_OVO_SIGN = np.zeros((7, 7), dtype=np.float32)
_k = 0
for _i in range(7):
    for _j in range(_i + 1, 7):
        _OVO_INDEX[_i, _j] = _k
        _OVO_INDEX[_j, _i] = _k
        _OVO_SIGN[_i, _j] = 1.0
        _OVO_SIGN[_j, _i] = -1.0
        _k += 1


def _comparison_features(values, shared, decision, rows, left, right):
    a = values[rows, left]
    b = values[rows, right]
    difference = a - b
    ratio_columns = [
        0, 1, 2, 3, 4, 10, 11, 12, 13, 14,
        15, 16, 18, 19, 20, 21, 24, 25,
        30, 31, 33, 34, 42, 43, 44, 45,
    ]
    aa = a[:, ratio_columns]
    bb = b[:, ratio_columns]
    ratios = (aa - bb) / (np.abs(aa) + np.abs(bb) + 0.025)
    ovo = decision[rows, _OVO_INDEX[left, right]] * _OVO_SIGN[left, right]
    selected = [
        0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14,
        15, 18, 19, 20, 21, 24, 25, 30, 31, 33, 34,
        42, 43, 45,
    ]
    return np.ascontiguousarray(np.column_stack([
        difference, ratios, a[:, selected], b[:, selected],
        ovo, left, right,
        np.minimum(left, right) * 7 + np.maximum(left, right),
        shared[rows, :18], shared[rows, -13:],
    ]), dtype=np.float32)


def _comparison_training(values, shared, decision, y):
    n = len(y)
    rank = values[:, :, 14].copy()
    rank[np.arange(n), y] = -np.inf
    rivals = np.argsort(-rank, axis=1, kind="stable")[:, :3]
    rows = np.repeat(np.arange(n), 3)
    true = np.repeat(y, 3)
    rival = rivals.reshape(-1)
    weights = np.tile(np.array([1.0, 0.48, 0.22]), n)
    forward = _comparison_features(
        values, shared, decision, rows, true, rival
    )
    reverse = _comparison_features(
        values, shared, decision, rows, rival, true
    )
    X = np.concatenate([forward, reverse], axis=0)
    target = np.concatenate([
        np.ones(len(rows), dtype=np.int32),
        np.zeros(len(rows), dtype=np.int32),
    ])
    return X, target, np.concatenate([weights, weights])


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
        pair_oof = None
        shared_oof = None
        decision_oof = None

        for fold, (train_idx, valid_idx) in enumerate(
            folds.split(data["tree"], y)
        ):
            train = _subset(data, train_idx)
            model = _BaseModels(
                self.grid, seed + 1009 * (fold + 1)
            ).fit(train, y[train_idx])

            for start in range(0, len(valid_idx), 192):
                ids = valid_idx[start:start + 192]
                validation = _subset(data, ids)
                values, pair, shared, decision, _ = model.predict_features(
                    validation
                )
                if oof is None:
                    oof = np.empty(
                        (len(y), 7, values.shape[2]), dtype=np.float32
                    )
                    pair_oof = np.empty(
                        (len(y), 7, pair.shape[2]), dtype=np.float32
                    )
                    shared_oof = np.empty(
                        (len(y), shared.shape[1]), dtype=np.float32
                    )
                    decision_oof = np.empty(
                        (len(y), decision.shape[1]), dtype=np.float32
                    )
                oof[ids] = values
                pair_oof[ids] = pair
                shared_oof[ids] = shared
                decision_oof[ids] = decision
            del model, train

        meta_X = oof.reshape(len(y) * 7, -1)
        meta_y = (y[:, None] == _CLASSES[None, :]).astype(
            np.int32
        ).reshape(-1)

        self.meta1 = HistGradientBoostingClassifier(
            max_iter=155,
            learning_rate=0.052,
            max_leaf_nodes=13,
            min_samples_leaf=50,
            l2_regularization=4.0,
            max_bins=160,
            max_features=0.72,
            early_stopping=False,
            random_state=seed + 21001,
        )
        self.meta2 = HistGradientBoostingClassifier(
            max_iter=190,
            learning_rate=0.043,
            max_leaf_nodes=8,
            min_samples_leaf=70,
            l2_regularization=5.0,
            max_bins=128,
            max_features=0.55,
            early_stopping=False,
            random_state=seed + 21002,
        )
        self.meta3 = HistGradientBoostingClassifier(
            max_iter=135,
            learning_rate=0.055,
            max_leaf_nodes=18,
            min_samples_leaf=65,
            l2_regularization=6.0,
            max_bins=112,
            max_features=0.48,
            early_stopping=False,
            random_state=seed + 21003,
        )
        self.meta1.fit(meta_X, meta_y)
        self.meta2.fit(meta_X, meta_y)
        self.meta3.fit(meta_X, meta_y)
        del meta_X, meta_y, oof

        comparison_X, comparison_y, comparison_weight = _comparison_training(
            pair_oof, shared_oof, decision_oof, y
        )
        del pair_oof, shared_oof, decision_oof

        self.compare1 = HistGradientBoostingClassifier(
            max_iter=165,
            learning_rate=0.048,
            max_leaf_nodes=10,
            min_samples_leaf=70,
            l2_regularization=5.0,
            max_bins=144,
            max_features=0.70,
            early_stopping=False,
            random_state=seed + 22001,
        )
        self.compare2 = HistGradientBoostingClassifier(
            max_iter=145,
            learning_rate=0.055,
            max_leaf_nodes=14,
            min_samples_leaf=85,
            l2_regularization=7.0,
            max_bins=112,
            max_features=0.50,
            early_stopping=False,
            random_state=seed + 22002,
        )
        self.compare1.fit(
            comparison_X, comparison_y, sample_weight=comparison_weight
        )
        self.compare2.fit(
            comparison_X, comparison_y, sample_weight=comparison_weight
        )
        del comparison_X, comparison_y, comparison_weight

        self.model = _BaseModels(
            self.grid, seed + 31001, final=True
        ).fit(data, y)
        return self

    def _predict_block(self, X):
        data = _features(X)
        features, pair, shared, decision, blend = self.model.predict_features(data)
        n = len(X)
        flat = features.reshape(n * 7, -1)
        score = (
            0.43 * self.meta1.decision_function(flat) +
            0.35 * self.meta2.decision_function(flat) +
            0.22 * self.meta3.decision_function(flat)
        ).reshape(n, 7)
        score += 0.12 * np.log(np.maximum(blend, 1e-6))

        candidates = np.argsort(-score, axis=1, kind="stable")[:, :3]
        ia = np.array([0, 0, 1], dtype=np.int64)
        ib = np.array([1, 2, 2], dtype=np.int64)
        rows = np.repeat(np.arange(n), 3)
        left = candidates[:, ia].reshape(-1)
        right = candidates[:, ib].reshape(-1)

        forward = _comparison_features(
            pair, shared, decision, rows, left, right
        )
        reverse = _comparison_features(
            pair, shared, decision, rows, right, left
        )
        comparison = np.concatenate([forward, reverse], axis=0)
        margins = (
            0.58 * self.compare1.decision_function(comparison) +
            0.42 * self.compare2.decision_function(comparison)
        )
        margins = (
            0.5 * (margins[:3 * n] - margins[3 * n:])
        ).reshape(n, 3)
        margins = np.clip(margins, -7.0, 7.0)

        top_scores = np.take_along_axis(score, candidates, axis=1)
        pair_scores = np.column_stack([
            margins[:, 0] + margins[:, 1],
            -margins[:, 0] + margins[:, 2],
            -margins[:, 1] - margins[:, 2],
        ]) / 3.0
        combined = 0.76 * top_scores + 0.48 * pair_scores
        return candidates[np.arange(n), np.argmax(combined, axis=1)]

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 192):
            stop = min(start + 192, len(X))
            result[start:stop] = self._predict_block(X[start:stop])
        return result
