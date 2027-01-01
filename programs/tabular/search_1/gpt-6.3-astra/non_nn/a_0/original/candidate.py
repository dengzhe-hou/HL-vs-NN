import math
import time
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
        m + p, m + n, n + p,
        np.maximum(np.maximum(m, n), p) -
        np.minimum(np.minimum(m, n), p),
        h * tangent, v - h * tangent,
        np.abs(v) - h * tangent,
        np.hypot(r, f), np.hypot(r, h), np.hypot(f, h),
        e - 80.0 * north, e + 80.0 * north,
        e - 80.0 * east, e + 80.0 * east,
        e - 0.06 * low, e + 0.06 * low,
        water - 0.25 * h, water + 0.25 * h,
        np.log1p(r) - np.log1p(f),
        np.log1p(h) - np.log1p(low),
        (v + 1.0) / (h + 30.0),
        np.abs(grade - slope),
        np.sin(angle - np.pi / 4.0),
        np.cos(angle - np.pi / 4.0),
        e - 0.05 * (r + f), e + 0.05 * (r + f),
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
    location = np.ascontiguousarray(
        np.column_stack([
            e, h, v, r, f, water, w, soil, climate, geology,
            x[:, 10:14], x[:, 14:54],
            r + f, r - f, r + h, r - h, f + h, f - h,
            e + 0.12 * r, e - 0.12 * r,
            e + 0.12 * f, e - 0.12 * f,
            e + 0.35 * h, e - 0.35 * h,
            s, east, north, m, n, p,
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
        e / 62.0, water / 90.0,
        h / 205.0, v / 85.0,
        r / 255.0, f / 255.0,
        east / 0.80, north / 0.80,
        x[:, 10:14] * 8.0,
    ]))

    pair = np.ascontiguousarray(np.column_stack([
        e, h, v, r, f, water, east, north,
        s, sn, cs, m, n, p, w, soil, climate, geology,
        distance, grade, shade,
    ]))

    return {
        "tree": tree,
        "compact": compact,
        "location": location,
        "geo": geo,
        "terrain": terrain,
        "kernel": kernel,
        "spatial": spatial,
        "physical": physical,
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
        self.maximum = int(observed[-1]) + 600
        offsets = sorted(
            (a * a + b * b, a, b)
            for a in range(1, 17)
            for b in range(a + 1)
            if a * a + b * b <= 256
        )
        self.radii = np.array(
            [30.0 * math.sqrt(z[0]) for z in offsets],
            dtype=np.float32
        )
        self.dx = np.array(
            [30.0 * z[1] for z in offsets], dtype=np.float32
        )
        self.dy = np.array(
            [30.0 * z[2] for z in offsets], dtype=np.float32
        )
        self.multiplicity = np.array([
            4.0 if b == 0 or a == b else 8.0
            for _, a, b in offsets
        ], dtype=np.float32)

        self.width = int(math.ceil(float(self.radii[-1]))) + 2
        self.stride = 2 * self.width + 1
        limit = int(math.ceil(self.maximum / 30.0)) + 1
        axis = np.arange(-limit, limit + 1, dtype=np.int32)
        u, v = np.meshgrid(axis, axis, indexing="ij")
        u = u.ravel()
        v = v.ravel()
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
        keep = d0 <= self.maximum
        u = u[keep]
        v = v[keep]
        d0 = d0[keep]
        self.count = np.maximum(
            np.bincount(d0, minlength=self.maximum + 1), 1
        ).astype(np.float32)

        stride = self.stride
        count = len(offsets)
        base = d0.astype(np.int64) * stride + self.width - d0
        table = np.zeros(
            ((self.maximum + 1) * stride, count),
            dtype=np.uint8
        )

        for j, (_, a, b) in enumerate(offsets):
            z = (u + a) ** 2 + (v + b) ** 2
            distance = 30.0 * np.sqrt(z.astype(np.float64))
            if self.use_floor:
                d1 = np.floor(distance).astype(np.int32)
            else:
                d1 = np.rint(distance).astype(np.int32)
            index = base + d1
            unique, counts = np.unique(index, return_counts=True)
            table[unique, j] = np.minimum(counts, 255).astype(np.uint8)

        self.table = table
        self.short_prior = (
            self.multiplicity * np.exp(-self.radii / 95.0)
        ).astype(np.float32)
        self.long_prior = (
            self.multiplicity * np.exp(-self.radii / 210.0)
        ).astype(np.float32)
        return self

    def _lookup(self, a, b):
        a = np.rint(a).astype(np.int32)
        b = np.rint(b).astype(np.int32)
        valid = (
            (a >= 0) & (a <= self.maximum) &
            (b >= 0) & (b <= self.maximum) &
            (np.abs(b - a) <= self.width)
        )
        aa = np.clip(a, 0, self.maximum)
        bb = np.clip(b, 0, self.maximum)
        index = aa * self.stride + np.clip(
            b - a + self.width, 0, self.stride - 1
        )
        matches = self.table[index].astype(np.float32)
        matches[~valid] = 0.0
        denom = self.count[aa] * self.count[bb]
        scale = (
            (2.0 * np.pi / 900.0) *
            np.sqrt((aa + 20.0) * (bb + 20.0)) / denom
        ).astype(np.float32)
        return matches, scale

    def features(self, a, b):
        n = len(a)
        out = np.empty((n, 26), dtype=np.float32)
        out[:] = np.array([
            650, 650, 650, 650, 200, 1, 1, 0, 0,
            650, 650, 650, 650, 650, 0, 0, 0, 0,
            650, 650, 0, 0, 0, 0, 0, 0
        ], dtype=np.float32)

        horizontal = np.maximum.reduce([
            np.abs(a[:, 1] - b[:, 1]),
            np.abs(a[:, 3] - b[:, 3]),
            np.abs(a[:, 4] - b[:, 4]),
        ])
        valid = np.flatnonzero(
            (horizontal <= self.width) & (a[:, 14] == b[:, 14])
        )
        for start in range(0, len(valid), 1536):
            ids = valid[start:start + 1536]
            aa = a[ids]
            bb = b[ids]
            nr = len(ids)
            rows = np.arange(nr)
            radius = self.radii[None, :]
            road, sr = self._lookup(aa[:, 3], bb[:, 3])
            fire, sf = self._lookup(aa[:, 4], bb[:, 4])
            water, sw = self._lookup(aa[:, 1], bb[:, 1])
            feasible = radius + 1.05 >= horizontal[ids, None]
            mr = road > 0
            mf = fire > 0
            mw = water > 0
            rf = mr & mf
            triple = rf & mw
            two = rf | (mr & mw) | (mf & mw)

            def first(mask):
                return np.min(
                    np.where(mask, radius, np.float32(650.0)), axis=1
                )

            r_rf = first(rf)
            r_all = first(triple)
            r_two = first(two)
            r_next = first(rf & (radius > r_rf[:, None] + 0.01))

            gx = np.abs(
                (aa[:, 6] + bb[:, 6]) * 0.5
            ).astype(np.float32)[:, None]
            gy = np.abs(
                (aa[:, 7] + bb[:, 7]) * 0.5
            ).astype(np.float32)[:, None]
            dz = np.abs(
                aa[:, 0] - bb[:, 0]
            ).astype(np.float32)[:, None]
            dg = np.hypot(
                aa[:, 6] - bb[:, 6],
                aa[:, 7] - bb[:, 7]
            ).astype(np.float32)[:, None]

            dx = self.dx[None, :]
            dy = self.dy[None, :]
            ex = dx * gx
            ey = dy * gy
            fx = dy * gx
            fy = dx * gy
            error = np.minimum(
                np.minimum(
                    np.abs(dz - ex - ey),
                    np.abs(dz - np.abs(ex - ey))
                ),
                np.minimum(
                    np.abs(dz - fx - fy),
                    np.abs(dz - np.abs(fx - fy))
                )
            )
            sigma = 2.8 + radius * (0.035 + 0.17 * dg)
            terrain = np.exp(
                -0.5 * np.minimum((error / sigma) ** 2, 45.0)
            )
            terrain *= (
                0.15 + 0.85 * np.exp(
                    -dg / (0.12 + radius * 0.0012)
                )
            )
            terrain *= feasible

            irf = np.argmax(rf, axis=1)
            er = np.where(
                r_rf < 650.0, error[rows, irf], 200.0
            )
            ra = radius * 1.7 + 30.0
            lr = road * sr[:, None] * ra
            lf = fire * sf[:, None] * ra
            lw = water * sw[:, None] * ra

            dr = np.abs(
                aa[:, 3] - bb[:, 3]
            ).astype(np.float32)[:, None]
            df = np.abs(
                aa[:, 4] - bb[:, 4]
            ).astype(np.float32)[:, None]
            dh = np.abs(
                aa[:, 1] - bb[:, 1]
            ).astype(np.float32)[:, None]

            def switch(delta):
                return 0.22 + 0.78 * np.sqrt(
                    np.maximum(1.0 - (delta / (radius + 1.0)) ** 2, 0.0)
                )

            road_lik = 0.64 * switch(dr) + 0.36 * lr
            fire_lik = 0.40 * switch(df) + 0.60 * lf
            water_lik = 0.74 * switch(dh) + 0.26 * lw

            joint = road_lik * fire_lik * water_lik
            posterior = joint * terrain * self.short_prior[None, :]
            broad = joint * terrain * self.long_prior[None, :]
            mass = posterior.sum(axis=1)
            broad_mass = broad.sum(axis=1)
            norm = np.maximum(mass, 1e-12)
            broad_norm = np.maximum(broad_mass, 1e-12)
            peak_idx = np.argmax(posterior, axis=1)
            peak = posterior[rows, peak_idx]
            expected = (posterior * radius).sum(axis=1) / norm
            expected_broad = (broad * radius).sum(axis=1) / broad_norm
            expected = np.where(mass > 0, expected, 650.0)
            expected_broad = np.where(
                broad_mass > 0, expected_broad, 650.0
            )
            best_radius = np.where(
                mass > 0, self.radii[peak_idx], 650.0
            )

            close90 = posterior[:, self.radii <= 90.01].sum(axis=1)
            close150 = posterior[:, self.radii <= 150.01].sum(axis=1)
            close240 = posterior[:, self.radii <= 240.01].sum(axis=1)

            out[ids] = np.column_stack([
                r_rf, r_all, r_two, r_next,
                er, er / (r_rf + 15.0), dz[:, 0] / (r_rf + 15.0),
                r_rf < 650.0, r_all < 650.0,
                first(rf & feasible), first(two & feasible),
                first(mr & mw & feasible), first(mf & mw & feasible),
                first(triple & (error < sigma * 1.5)),
                np.log1p(mass), np.log1p(broad_mass),
                np.log1p(peak), peak / norm,
                best_radius, expected,
                close90 / norm, close150 / norm, close240 / norm,
                np.log1p(close150),
                np.log1p((posterior * triple).sum(axis=1)),
                np.where(
                    broad_mass > 0,
                    1.0 / (expected_broad + 30.0),
                    0.0
                ),
            ]).astype(np.float32)
        return out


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
        d[:, 14] == 0, d[:, 15] == 0,
        d[:, 16] == 0, d[:, 17] == 0,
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
        mean_slope, np.minimum(a[:, 8], b[:, 8]),
        (a[:, 0] + b[:, 0]) * 0.5,
        (a[:, 1] + b[:, 1]) * 0.5,
        np.abs(a[:, 2] + b[:, 2]),
        gradient * (horizontal + 30.0),
        aspect * mean_slope,
        np.maximum.reduce([dr, df, dh, de / (mean_grade + 0.08)]),
        np.minimum(dh, np.minimum(dr, df)),
        np.minimum(de, dw),
        np.abs(de - dw),
        np.abs(de - dv),
        (a[:, 2] * b[:, 2]) < 0,
        (a[:, 1] == 0) & (b[:, 1] == 0),
        np.abs(a[:, 19] - b[:, 19]) * (dh + 30.0),
        gradient / (horizontal + 30.0),
        dw / (dh + 30.0),
        np.maximum(dh, radial) / (de + 15.0),
        np.abs(
            (a[:, 0] - b[:, 0]) -
            0.1 * (a[:, 3] - b[:, 3])
        ),
        np.abs(
            (a[:, 0] - b[:, 0]) -
            0.1 * (a[:, 4] - b[:, 4])
        ),
    ]
    basic = np.column_stack(values).astype(np.float32)
    return np.ascontiguousarray(
        np.column_stack([basic, grid.features(a, b)]),
        dtype=np.float32
    )


class _Neighborhood:
    def __init__(self, data, y, grid):
        self.data = data
        self.y = y
        self.grid = grid
        self.geo = cKDTree(data["geo"], leafsize=24)
        self.terrain = cKDTree(data["terrain"], leafsize=32)
        self.physical = cKDTree(data["physical"], leafsize=24)

    @staticmethod
    def _query(tree, X, k, exclude):
        add = int(exclude is not None)
        dist, idx = tree.query(X, k=k + add, workers=1)
        if exclude is not None:
            keep = idx != exclude[:, None]
            keep &= np.cumsum(keep, axis=1) <= k
            dist = dist[keep].reshape(-1, k)
            idx = idx[keep].reshape(-1, k)
        return dist, idx

    def _neighbors(self, data, exclude=None):
        dg, ig = self._query(self.geo, data["geo"], 40, exclude)
        dt, it = self._query(
            self.terrain, data["terrain"], 24, exclude
        )
        dp, ip = self._query(
            self.physical, data["physical"], 24, exclude
        )
        combined = np.concatenate([ig, it, ip], axis=1)
        combined.sort(axis=1)
        unique = np.ones(combined.shape, dtype=bool)
        unique[:, 1:] = combined[:, 1:] != combined[:, :-1]
        row, col = np.nonzero(unique)
        neighbor = combined[row, col]
        return row, neighbor, dg, ig, dt, it, dp, ip

    def fit(self, seed):
        rng = np.random.RandomState(seed)
        n = len(self.y)
        choose = rng.permutation(n)[:min(n, 8000)]
        pieces = []
        targets = []

        for start in range(0, len(choose), 256):
            ids = choose[start:start + 256]
            q = _subset(self.data, ids)
            row, neighbor = self._neighbors(q, ids)[:2]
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
            learning_rate=0.070,
            max_iter=185,
            max_leaf_nodes=23,
            min_samples_leaf=110,
            l2_regularization=3.0,
            max_bins=160,
            max_features=0.90,
            early_stopping=False,
            random_state=seed,
        )
        self.model.fit(F, target)
        del F, target

        ids = np.arange(n)
        dg, ig = self._query(self.geo, self.data["geo"], 24, ids)
        dt, it = self._query(
            self.terrain, self.data["terrain"], 16, ids
        )
        dp, ip = self._query(
            self.physical, self.data["physical"], 16, ids
        )
        self.purity = np.zeros(n, dtype=np.float64)
        self.local_scale = dg[:, 4].copy()
        self.same_scale = np.empty(n, dtype=np.float64)
        self.other_scale = np.empty(n, dtype=np.float64)

        for dist, index, weight in [
            (dg, ig, 0.40), (dt, it, 0.30), (dp, ip, 0.30)
        ]:
            same = self.y[index] == self.y[:, None]
            weights = (dist + 0.20) ** -2.0
            self.purity += weight * (
                np.sum(weights * same, axis=1) /
                np.sum(weights, axis=1)
            )

        same = self.y[ig] == self.y[:, None]
        self.same_scale[:] = np.min(
            np.where(same, dg, dg[:, -1:] + 1.0), axis=1
        )
        self.other_scale[:] = np.min(
            np.where(~same, dg, dg[:, -1:] + 1.0), axis=1
        )

        self.class_geo = []
        self.class_terrain = []
        self.class_scale = np.empty((7, 3), dtype=np.float64)
        for c in range(7):
            idx = np.flatnonzero(self.y == c)
            gtree = cKDTree(self.data["geo"][idx], leafsize=20)
            ttree = cKDTree(self.data["terrain"][idx], leafsize=24)
            self.class_geo.append(gtree)
            self.class_terrain.append(ttree)
            distances = gtree.query(
                self.data["geo"][idx], k=5, workers=1
            )[0]
            self.class_scale[c] = np.maximum(
                np.median(distances[:, [1, 2, 4]], axis=0), 0.05
            )
        return self

    @staticmethod
    def _weighted_votes(dist, labels, power, count, offset):
        d = dist[:, :count]
        y = labels[:, :count]
        weight = (d + offset) ** (-power)
        result = np.empty((len(d), 7), dtype=np.float64)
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
        row, neighbor, dg, ig, dt, it, dp, ip = self._neighbors(data)
        a = data["pair"][row]
        b = self.data["pair"][neighbor]
        F = _pair_features(a, b, self.grid)
        prob = np.clip(self.model.predict_proba(F)[:, 1], 0.002, 0.998)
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
                result.sum(axis=1, keepdims=True), 1e-15
            )

        odds = prob / (1.0 - prob)
        strongest = maximum(prob)
        best = strongest.ravel()[index]
        second = maximum(np.where(prob < best, prob, 0.0))
        second_best = second.ravel()[index]
        third = maximum(np.where(prob < second_best, prob, 0.0))

        count = aggregate(np.ones(len(prob)))
        count80 = aggregate((prob >= 0.80).astype(np.float64))
        count90 = aggregate((prob >= 0.90).astype(np.float64))
        mean = aggregate(prob) / np.maximum(count, 1.0)

        yg = self.y[ig]
        yt = self.y[it]
        yp = self.y[ip]
        vg = self._weighted_votes(dg, yg, 2.4, 28, 0.18)
        vt = self._weighted_votes(dt, yt, 2.7, 20, 0.15)
        vp = self._weighted_votes(dp, yp, 2.6, 20, 0.15)
        vpair = normalized(odds ** 1.6)
        vpair2 = normalized(odds ** 0.85)
        vpair3 = normalized(odds ** 2.6)

        near_geo = self._min_by_class(dg, yg)
        near_terrain = self._min_by_class(dt, yt)
        G = F[:, -26:].astype(np.float64)
        grid_rf = G[:, 0]
        grid_all = G[:, 1]
        grid_error = G[:, 4]
        same_soil = F[:, 19].astype(np.float64)
        same_wilderness = F[:, 18].astype(np.float64)
        elevation = F[:, 0].astype(np.float64)
        spatial = F[:, 24].astype(np.float64)

        grid_weight = (
            np.exp(-grid_rf / 120.0 - grid_error / 28.0) *
            np.exp(-elevation / 55.0) *
            (0.4 + 0.6 * same_soil) * same_wilderness
        )
        grid_vote = normalized(grid_weight + 1e-12)
        strong_grid = maximum(grid_weight)

        evidence = (
            np.expm1(np.minimum(G[:, 14], 18.0)) ** 0.65 *
            np.exp(-G[:, 19] / 150.0 - elevation / 75.0) *
            (0.35 + 0.65 * same_soil) * same_wilderness
        )
        evidence_close = (
            np.expm1(np.minimum(G[:, 23], 18.0)) ** 0.70 *
            (0.35 + 0.65 * same_soil) *
            np.exp(-elevation / 55.0) * same_wilderness
        )
        evidence_triple = (
            np.expm1(np.minimum(G[:, 24], 18.0)) ** 0.65 *
            (0.40 + 0.60 * same_soil) *
            np.exp(-elevation / 65.0) * same_wilderness
        )

        purity = self.purity[neighbor]
        anchor_scale = self.local_scale[neighbor]
        relative = spatial / (anchor_scale + 0.12)
        anchor_same = self.same_scale[neighbor]
        anchor_other = self.other_scale[neighbor]
        odds_weight = odds ** 1.45
        sum_weight = np.maximum(aggregate(odds_weight), 1e-12)

        def weighted_mean(values):
            return aggregate(odds_weight * values) / sum_weight

        strongest_edge = prob == best
        top_purity = maximum(np.where(strongest_edge, purity, 0.0))
        top_scale = maximum(np.where(strongest_edge, anchor_scale, 0.0))
        top_evidence = maximum(
            np.where(strongest_edge, np.log1p(evidence), 0.0)
        )

        features = [
            vpair, vpair2, vpair3, vg, vt, vp,
            self._weighted_votes(dg, yg, 1.0, 8, 0.15),
            self._weighted_votes(dt, yt, 1.0, 8, 0.15),
            self._weighted_votes(dg, yg, 3.0, 5, 0.15),
            self._weighted_votes(dt, yt, 3.0, 5, 0.15),
            self._weighted_votes(dp, yp, 3.0, 5, 0.15),
            strongest, second, third,
            (strongest + second + third) / 3.0,
            mean, count / 88.0, count80, count90,
            near_geo, near_terrain,
            near_geo / (dg[:, :1] + 0.1),
            near_terrain / (dt[:, :1] + 0.1),
            minimum(grid_rf, 700.0),
            minimum(grid_all, 700.0),
            minimum(spatial, 100.0),
            minimum(elevation, 2000.0),
            minimum(np.where(same_soil > 0, spatial, 100.0), 100.0),
            grid_vote, strong_grid,
            normalized(odds * (0.15 + same_soil)),
            normalized(np.exp(-spatial * 1.35)),
            aggregate((grid_rf <= 100.0).astype(np.float64)),
            aggregate((grid_all <= 150.0).astype(np.float64)),
            normalized(evidence + 1e-12),
            normalized(evidence_close + 1e-12),
            normalized(evidence_triple + 1e-12),
            normalized((evidence + 0.01) ** 0.5 * odds),
            maximum(np.log1p(evidence)),
            maximum(np.log1p(evidence_close)),
            maximum(np.log1p(evidence_triple)),
            minimum(G[:, 19], 700.0),
            minimum(G[:, 18], 700.0),
            maximum(G[:, 20]),
            maximum(G[:, 21]),
            maximum(G[:, 22]),
            maximum(G[:, 16]),
            aggregate(G[:, 20]),
            aggregate(G[:, 21]),
            aggregate(G[:, 22]),
            normalized(odds_weight * (0.20 + purity)),
            normalized(odds_weight / (0.30 + purity)),
            normalized(odds_weight / (0.30 + relative)),
            normalized(odds_weight * (0.25 + anchor_scale)),
            normalized(
                odds_weight *
                np.exp(-spatial / (anchor_other + 0.25))
            ),
            maximum(prob * (0.45 + 0.55 * purity)),
            weighted_mean(purity),
            weighted_mean(anchor_scale),
            weighted_mean(relative),
            weighted_mean(anchor_same),
            weighted_mean(anchor_other),
            weighted_mean(same_soil),
            weighted_mean(G[:, 19]),
            weighted_mean(F[:, 10]),
            weighted_mean(F[:, 5]),
            weighted_mean(a[:, 0] - b[:, 0]),
            top_purity, top_scale, top_evidence,
            minimum(relative, 100.0),
            minimum(spatial / (anchor_same + 0.20), 100.0),
            minimum(spatial / (anchor_other + 0.20), 100.0),
            np.log1p(aggregate(odds)),
            np.log1p(aggregate(odds ** 2)),
        ]

        cg = np.empty((n, 7, 5), dtype=np.float64)
        ct = np.empty((n, 7, 3), dtype=np.float64)
        for c in range(7):
            cg[:, c] = self.class_geo[c].query(
                data["geo"], k=5, workers=1
            )[0]
            ct[:, c] = self.class_terrain[c].query(
                data["terrain"], k=3, workers=1
            )[0]

        g1 = cg[:, :, 0]
        g2 = cg[:, :, 1]
        g5 = cg[:, :, 4]
        t1 = ct[:, :, 0]
        t3 = ct[:, :, 2]
        features.extend([
            g1, g2, g5, t1, t3,
            g1 / (g2 + 0.05),
            g1 / (g5 + 0.05),
            t1 / (t3 + 0.05),
            g1 / (self.class_scale[None, :, 0] + 0.10),
            g2 / (self.class_scale[None, :, 1] + 0.10),
            g5 / (self.class_scale[None, :, 2] + 0.10),
            g1 / (dg[:, :1] + 0.10),
            g2 / (dg[:, 1:2] + 0.10),
            g5 / (dg[:, 4:5] + 0.10),
            t1 / (dt[:, :1] + 0.10),
            np.log1p(g1) - np.log1p(t1),
        ])

        for distance, bandwidth in [
            (cg, 0.55), (cg, 1.25), (ct, 0.85)
        ]:
            density = np.sum(
                np.exp(-distance / bandwidth), axis=2
            )
            features.append(
                density / np.maximum(density.sum(axis=1, keepdims=True), 1e-15)
            )

        global_features = [
            dg[:, 0], dg[:, 2], dg[:, 9],
            dt[:, 0], dt[:, 2], dt[:, 9],
            dp[:, 0], dp[:, 2], dp[:, 9],
            strongest.max(axis=1), strong_grid.max(axis=1),
            np.log1p(maximum(evidence).max(axis=1)),
            np.log1p(maximum(evidence_close).max(axis=1)),
            np.log1p(maximum(evidence_triple).max(axis=1)),
            maximum(G[:, 20]).max(axis=1),
            maximum(G[:, 21]).max(axis=1),
            self.purity[ig[:, 0]],
            self.purity[it[:, 0]],
            np.mean(self.purity[ig[:, :5]], axis=1),
        ]

        summary = {
            "pair": vpair,
            "smooth": vpair2,
            "sharp": vpair3,
            "geo": vg,
            "terrain": vt,
            "physical": vp,
            "strongest": strongest,
            "grid": normalized(evidence + 1e-12),
            "anchor": normalized(odds_weight * (0.20 + purity)),
        }
        return features, global_features, summary


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def _torch_kernel(self, data):
        distance = torch.cdist(data, data, p=2)
        if self.kind == 0:
            distance.mul_(-0.78).exp_()
            return distance, 0.075
        if self.kind == 1:
            distance.square_().mul_(-0.32).exp_()
            return distance, 0.13
        if self.kind == 2:
            distance.mul_(1.45)
            value = torch.exp(-distance)
            value.mul_(distance.add_(1.0))
            return value, 0.10
        distance.mul_(-0.65).exp_()
        return distance, 0.085

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = torch.as_tensor(
            self.X, dtype=torch.float64, device=device
        )
        target = torch.as_tensor(
            np.eye(7, dtype=np.float64)[y],
            dtype=torch.float64, device=device
        )
        kernel, regularization = self._torch_kernel(data)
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
            distance *= 1.45
            distance = (1.0 + distance) * np.exp(-distance)
        else:
            distance *= -0.65
            np.exp(distance, out=distance)
        result = np.empty((len(X), 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.sum(
                distance * self.coef[c][None, :], axis=1
            )
        return result


class _PackedForest:
    def __init__(self, forest):
        trees = [estimator.tree_ for estimator in forest.estimators_]
        sizes = np.array([tree.node_count for tree in trees], dtype=np.int32)
        self.roots = np.concatenate([
            np.zeros(1, dtype=np.int32),
            np.cumsum(sizes[:-1], dtype=np.int32)
        ])
        total = int(sizes.sum())
        self.feature = np.empty(total, dtype=np.int32)
        self.threshold = np.empty(total, dtype=np.float64)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.value = np.empty((total, 7), dtype=np.float32)
        self.depth = max(tree.max_depth for tree in trees)

        for root, tree in zip(self.roots, trees):
            start = int(root)
            end = start + tree.node_count
            sl = slice(start, end)
            leaf = tree.children_left < 0
            indices = np.arange(start, end, dtype=np.int32)
            self.feature[sl] = np.maximum(tree.feature, 0)
            self.threshold[sl] = tree.threshold
            self.left[sl] = np.where(
                leaf, indices, tree.children_left + start
            )
            self.right[sl] = np.where(
                leaf, indices, tree.children_right + start
            )
            values = tree.value[:, 0, :]
            self.value[sl] = values / np.maximum(
                values.sum(axis=1, keepdims=True), 1e-15
            )

    def predict_proba(self, X):
        n = len(X)
        result = np.empty((n, 7), dtype=np.float64)
        for start in range(0, n, 64):
            xx = X[start:start + 64]
            ids = np.broadcast_to(
                self.roots[None, :], (len(xx), len(self.roots))
            ).copy()
            rows = np.arange(len(xx))[:, None]
            for _ in range(self.depth):
                left = self.left[ids]
                right = self.right[ids]
                if np.array_equal(left, right):
                    break
                test = xx[rows, self.feature[ids]] <= self.threshold[ids]
                ids = np.where(test, left, right)
            result[start:start + len(xx)] = np.mean(
                self.value[ids], axis=1, dtype=np.float64
            )
        return result


def _fit_forest(model, X, y, pack):
    model.fit(X, y)
    if pack:
        return _PackedForest(model)
    return model


class _BaseModels:
    def __init__(self, grid, seed):
        self.grid = grid
        self.seed = seed

    def fit(self, data, y, final=False):
        seed = self.seed
        self.et = _fit_forest(
            ExtraTreesClassifier(
                n_estimators=600 if final else 360,
                max_features=0.28,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 1,
            ),
            data["tree"], y, final
        )
        self.et2 = _fit_forest(
            ExtraTreesClassifier(
                n_estimators=480 if final else 300,
                max_features=0.45,
                min_samples_leaf=1,
                criterion="entropy",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 2,
            ),
            data["compact"], y, final
        )
        self.rf = _fit_forest(
            RandomForestClassifier(
                n_estimators=480 if final else 300,
                max_features=0.24,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=True,
                n_jobs=1,
                random_state=seed + 3,
            ),
            data["tree"], y, final
        )
        self.loc = _fit_forest(
            ExtraTreesClassifier(
                n_estimators=480 if final else 300,
                max_features=0.55,
                min_samples_leaf=1,
                criterion="gini",
                bootstrap=False,
                n_jobs=1,
                random_state=seed + 11,
            ),
            data["location"], y, final
        )

        self.hist = HistGradientBoostingClassifier(
            max_iter=340,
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
        self.kr3 = _KernelRidge(2).fit(data["spatial"], y)
        self.kr4 = _KernelRidge(3).fit(data["physical"], y)

        self.neighborhood = _Neighborhood(
            data, y, self.grid
        ).fit(seed + 6)

        major = y < 2
        self.major_svc = SVC(
            C=5.0, gamma=0.20, kernel="rbf",
            cache_size=256, tol=0.0005,
            random_state=seed + 12
        )
        self.major_svc.fit(data["kernel"][major], y[major])
        self.major_hist = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.060,
            max_leaf_nodes=15,
            min_samples_leaf=18,
            l2_regularization=2.0,
            max_bins=160,
            max_features=0.75,
            early_stopping=False,
            random_state=seed + 13,
        )
        self.major_hist.fit(data["tree"][major], y[major])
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
        loc = self.loc.predict_proba(data["location"])
        hist = self.hist.predict_proba(data["tree"])
        svm, svm_margin, svm_total = self._svm_features(data["kernel"])

        kr1 = self.kr1.predict(data["kernel"])
        kr2 = self.kr2.predict(data["spatial"])
        kr3 = self.kr3.predict(data["spatial"])
        kr4 = self.kr4.predict(data["physical"])
        kp1 = softmax(kr1 * 6.0, axis=1)
        kp2 = softmax(kr2 * 5.0, axis=1)
        kp3 = softmax(kr3 * 5.5, axis=1)
        kp4 = softmax(kr4 * 5.5, axis=1)

        local, global_local, summary = (
            self.neighborhood.predict_features(data)
        )

        forest = (et + et2 + rf + loc) * 0.25
        trees = 0.68 * forest + 0.32 * hist
        kernel = (
            0.27 * kp1 + 0.21 * kp2 + 0.22 * kp3 +
            0.10 * kp4 + 0.20 * svm
        )
        neighborhood = (
            0.34 * summary["pair"] +
            0.12 * summary["smooth"] +
            0.14 * summary["geo"] +
            0.13 * summary["terrain"] +
            0.12 * summary["physical"] +
            0.15 * summary["anchor"]
        )
        blend = (
            0.43 * trees + 0.25 * kernel + 0.32 * neighborhood
        )

        major_svm = self.major_svc.decision_function(data["kernel"])
        major_hist = self.major_hist.decision_function(data["tree"])
        major1 = np.zeros_like(et)
        major2 = np.zeros_like(et)
        major1[:, 0] = -major_svm
        major1[:, 1] = major_svm
        major2[:, 0] = -major_hist
        major2[:, 1] = major_hist

        primary = [
            et, et2, rf, loc, hist, svm, kp1, kp2, kp3, kp4,
            forest, trees, kernel, neighborhood, blend,
        ]
        candidates = primary + [
            kr1, kr2, kr3, kr4, svm_margin, svm_total,
            major1, major2,
            et - rf, et2 - et, loc - et, hist - forest,
            neighborhood - trees, kernel - trees,
            (et + et2) * 0.5,
            np.sqrt(np.maximum(forest * neighborhood, 0.0)),
            np.sqrt(np.maximum(kernel * neighborhood, 0.0)),
            np.sqrt(np.maximum(kernel * forest, 0.0)),
            np.std(np.stack([et, et2, rf, loc], axis=2), axis=2),
            np.std(np.stack([kp1, kp2, kp3, kp4], axis=2), axis=2),
            np.std(np.stack([trees, kernel, neighborhood], axis=2), axis=2),
        ]
        candidates.extend(local)
        global_values = list(global_local)

        comparisons = primary + [
            summary["pair"], summary["geo"], summary["terrain"],
            summary["physical"], summary["anchor"],
            summary["strongest"],
        ]
        for prob in comparisons:
            sorted_prob = np.sort(prob, axis=1)
            first = sorted_prob[:, -1]
            second = sorted_prob[:, -2]
            best = prob == first[:, None]
            rival = np.where(best, second[:, None], first[:, None])
            candidates.append(prob - rival)
            candidates.append(
                (prob + 0.003) / (first[:, None] + 0.003)
            )
            candidates.append(best.astype(np.float64))
            global_values.append(first)
            global_values.append(first - second)

        votes = np.zeros_like(et)
        for prob in [
            et, et2, rf, loc, hist, svm, kp1, kp2, kp3, kp4,
            summary["pair"], summary["geo"], summary["terrain"],
            summary["physical"]
        ]:
            votes += prob == prob.max(axis=1, keepdims=True)
        candidates.append(votes)

        n = len(et)
        order = np.argsort(-blend, axis=1, kind="stable")
        best_class = order[:, 0]
        runner = order[:, 1]
        class_ids = np.broadcast_to(_CLASSES[None, :], (n, 7))
        rival_id = np.where(
            class_ids == best_class[:, None],
            runner[:, None],
            best_class[:, None]
        )
        rows = np.arange(n)[:, None]
        for value in [
            blend, forest, hist, svm, kernel, neighborhood,
            summary["pair"], summary["strongest"], summary["grid"],
            summary["anchor"], kr1, kr3
        ]:
            rival_value = value[rows, rival_id]
            candidates.append(value - rival_value)
            candidates.append(rival_value)

        for value in [
            forest, hist, kernel, neighborhood, summary["pair"], blend
        ]:
            rival_value = value[rows, rival_id]
            candidates.append(
                np.log(value + 0.008) - np.log(rival_value + 0.008)
            )

        candidates.extend([
            class_ids,
            rival_id,
            np.minimum(class_ids, rival_id) * 7 +
            np.maximum(class_ids, rival_id),
            (class_ids < 2).astype(np.float64),
            ((class_ids < 2) & (rival_id < 2)).astype(np.float64),
            np.argsort(order, axis=1),
        ])

        pair = data["pair"]
        global_values.extend([
            pair[:, 0], pair[:, 1], pair[:, 2],
            pair[:, 3], pair[:, 4], pair[:, 5],
            pair[:, 6], pair[:, 7], pair[:, 8],
            pair[:, 14], pair[:, 15], pair[:, 16], pair[:, 17],
            pair[:, 19], pair[:, 20],
            best_class, runner,
            blend[:, 0] + blend[:, 1],
            np.abs(major_svm), np.abs(major_hist),
            np.sum(blend * np.log(blend + 1e-12), axis=1),
        ])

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
        started = time.monotonic()
        seed = int(seed)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        data = _features(X_train)
        self.grid = _GridDistances().fit(data["pair"])
        all_oof = []
        fold_times = []

        for repeat in range(2):
            if repeat:
                elapsed = time.monotonic() - started
                projected = 5.0 * max(fold_times) + 2.0 * max(fold_times)
                if elapsed + projected + 260.0 > 3950.0:
                    break

            folds = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=seed + repeat * 7919
            )
            oof = None
            for fold, (train_idx, valid_idx) in enumerate(
                folds.split(data["tree"], y)
            ):
                fold_start = time.monotonic()
                train = _subset(data, train_idx)
                model = _BaseModels(
                    self.grid,
                    seed + 1009 * (fold + 1) + repeat * 100003
                ).fit(train, y[train_idx])

                for start in range(0, len(valid_idx), 192):
                    ids = valid_idx[start:start + 192]
                    validation = _subset(data, ids)
                    values, _ = model.predict_features(validation)
                    if oof is None:
                        oof = np.empty(
                            (len(y), 7, values.shape[1]), dtype=np.float32
                        )
                    oof[ids] = values.reshape(len(ids), 7, -1)

                del model, train
                fold_times.append(time.monotonic() - fold_start)

            all_oof.append(oof)

        meta_X = np.concatenate(
            [v.reshape(len(y) * 7, -1) for v in all_oof], axis=0
        )
        meta_y = np.tile(
            (y[:, None] == _CLASSES[None, :]).astype(np.int32).reshape(-1),
            len(all_oof)
        )
        repeats = len(all_oof)
        del all_oof, oof

        self.meta1 = HistGradientBoostingClassifier(
            max_iter=155,
            learning_rate=0.052,
            max_leaf_nodes=13,
            min_samples_leaf=48 * repeats,
            l2_regularization=3.5 * repeats,
            max_bins=160,
            max_features=0.72,
            early_stopping=False,
            random_state=seed + 21001,
        )
        self.meta2 = HistGradientBoostingClassifier(
            max_iter=190,
            learning_rate=0.043,
            max_leaf_nodes=8,
            min_samples_leaf=65 * repeats,
            l2_regularization=4.0 * repeats,
            max_bins=128,
            max_features=0.58,
            early_stopping=False,
            random_state=seed + 21002,
        )
        self.meta3 = HistGradientBoostingClassifier(
            max_iter=135,
            learning_rate=0.052,
            max_leaf_nodes=19,
            min_samples_leaf=60 * repeats,
            l2_regularization=6.0 * repeats,
            max_bins=128,
            max_features=0.45,
            early_stopping=False,
            random_state=seed + 21003,
        )
        self.meta1.fit(meta_X, meta_y)
        self.meta2.fit(meta_X, meta_y)
        self.meta3.fit(meta_X, meta_y)
        del meta_X, meta_y

        self.model = _BaseModels(
            self.grid, seed + 31001
        ).fit(data, y, final=True)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 192):
            stop = min(start + 192, len(X))
            data = _features(X[start:stop])
            features, blend = self.model.predict_features(data)
            score1 = self.meta1.decision_function(features)
            score2 = self.meta2.decision_function(features)
            score3 = self.meta3.decision_function(features)
            score = (
                0.42 * score1 + 0.36 * score2 + 0.22 * score3
            ).reshape(stop - start, 7)
            score += 0.10 * np.log(np.maximum(blend, 1e-6))
            result[start:stop] = np.argmax(score, axis=1)

        return result
