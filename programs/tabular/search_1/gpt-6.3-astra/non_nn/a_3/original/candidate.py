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
    soil_hot = x[:, 14:54]
    wild_hot = x[:, 10:14]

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
        e + 0.35 * v, e - 0.35 * v,
        e + 0.15 * h, e - 0.15 * h,
        e + 0.04 * r, e - 0.04 * r,
        e + 0.04 * f, e - 0.04 * f,
        e + 80.0 * north, e - 80.0 * north,
        e + 80.0 * east, e - 80.0 * east,
        water + 0.25 * h, water - 0.25 * h,
        r + f + h, r + f - h,
        r - f + h, r - f - h,
        (high - low) / (high + 50.0),
        np.log1p(h) - np.log1p(low),
        np.abs(grade - slope),
        np.abs(grade + slope),
        h * east, h * north,
        e - h * tangent,
        e + h * tangent,
        e - 0.05 * low, e + 0.05 * low,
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
    regional = np.ascontiguousarray(
        np.column_stack([
            x[:, :10], wild_hot, soil_hot,
            w, soil, climate, geology, water,
            east, north, distance, grade,
            r + f, r - f, r + h, r - h,
            f + h, f - h, low, high,
            e - 0.08 * r, e + 0.08 * r,
            e - 0.08 * f, e + 0.08 * f,
            e - 0.3 * h, e + 0.3 * h,
            water - 0.08 * r, water + 0.08 * r,
            water - 0.08 * f, water + 0.08 * f,
        ]), dtype=np.float32
    )

    geo = np.ascontiguousarray(np.column_stack([
        e / 48.0, water / 65.0, h / 115.0,
        r / 145.0, f / 145.0, v / 65.0,
        wild_hot * 12.0,
    ]))

    terrain = np.ascontiguousarray(np.column_stack([
        e / 78.0, water / 105.0,
        h / 185.0, v / 55.0,
        r / 325.0, f / 325.0,
        east / 0.34, north / 0.34,
        s / 21.0, m / 90.0, n / 75.0, p / 100.0,
        wild_hot * 7.0, soil_hot * 0.85,
    ]))

    kernel = np.ascontiguousarray(np.column_stack([
        e / 105.0, water / 150.0,
        h / 240.0, v / 73.0,
        r / 520.0, f / 520.0,
        east / 0.40, north / 0.40,
        s / 28.0, m / 120.0, n / 105.0, p / 140.0,
        sn * 0.22, cs * 0.22,
        wild_hot * 3.5, soil_hot * 0.88,
    ]))

    spatial = np.ascontiguousarray(np.column_stack([
        e / 65.0, water / 95.0,
        h / 150.0, v / 90.0,
        r / 220.0, f / 220.0,
        east / 0.67, north / 0.67,
        wild_hot * 5.0, soil_hot * 0.40,
    ]))

    smooth = np.ascontiguousarray(np.column_stack([
        e / 96.0, water / 145.0,
        h / 230.0, v / 85.0,
        r / 370.0, f / 370.0,
        east / 0.54, north / 0.54,
        grade / 0.65,
        wild_hot * 5.0, soil_hot * 0.62,
    ]))

    pair = np.ascontiguousarray(np.column_stack([
        e, h, v, r, f, water, east, north,
        s, sn, cs, m, n, p, w, soil, climate, geology,
        distance, grade, shade,
    ]))

    return {
        "tree": tree,
        "compact": compact,
        "regional": regional,
        "geo": geo,
        "terrain": terrain,
        "kernel": kernel,
        "spatial": spatial,
        "smooth": smooth,
        "pair": pair,
    }


def _subset(data, indices):
    return {
        key: np.ascontiguousarray(value[indices])
        for key, value in data.items()
    }


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-15)


def _hgb(seed, iterations, rate, leaves, minimum, l2,
         bins=160, fraction=0.85):
    return HistGradientBoostingClassifier(
        max_iter=iterations,
        learning_rate=rate,
        max_leaf_nodes=leaves,
        min_samples_leaf=minimum,
        l2_regularization=l2,
        max_bins=bins,
        max_features=fraction,
        early_stopping=False,
        random_state=seed,
    )


class _GridDistances:
    def fit(self, pair):
        observed = np.unique(
            np.rint(pair[:, [1, 3, 4]]).astype(np.int32)
        )
        maximum = int(observed[-1]) + 600
        self.maximum = maximum

        offsets = sorted(
            (a * a + b * b, a, b)
            for a in range(1, 18)
            for b in range(a + 1)
        )[:63]

        self.radii = np.array(
            [30.0 * math.sqrt(z[0]) for z in offsets] + [550.0],
            dtype=np.float64,
        )
        self.dx = np.array(
            [30.0 * z[1] for z in offsets] + [0.0],
            dtype=np.float64,
        )
        self.dy = np.array(
            [30.0 * z[2] for z in offsets] + [0.0],
            dtype=np.float64,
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
        lower = np.arange(width + 2, dtype=np.float64)
        self.allowed = np.zeros(len(lower), dtype=np.int64)
        for i, radius in enumerate(self.radii[:-1]):
            self.allowed[lower <= radius + 1.01] |= np.int64(1 << i)

        self.near_masks = []
        for limit in (75.0, 125.0, 180.0, 250.0):
            mask = 0
            for i, radius in enumerate(self.radii[:-1]):
                if radius <= limit:
                    mask |= 1 << i
            self.near_masks.append(np.int64(mask))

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
            63,
        )

    @staticmethod
    def _count(mask):
        x = mask.astype(np.uint64, copy=False)
        x = x - ((x >> 1) & np.uint64(0x5555555555555555))
        x = ((x & np.uint64(0x3333333333333333)) +
             ((x >> 2) & np.uint64(0x3333333333333333)))
        x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
        x = x + (x >> 8)
        x = x + (x >> 16)
        x = x + (x >> 32)
        return (x & np.uint64(127)).astype(np.float64)

    def features(self, a, b):
        road = self._mask(a[:, 3], b[:, 3])
        fire = self._mask(a[:, 4], b[:, 4])
        water = self._mask(a[:, 1], b[:, 1])

        horizontal = np.maximum.reduce([
            np.abs(a[:, 3] - b[:, 3]),
            np.abs(a[:, 4] - b[:, 4]),
            np.abs(a[:, 1] - b[:, 1]),
        ])
        allowed = self.allowed[
            np.minimum(
                np.rint(horizontal).astype(np.int32),
                self.width + 1,
            )
        ]

        rf = road & fire
        rw = road & water
        fw = fire & water
        all_three = rf & water
        two = rf | rw | fw

        i_rf = self._first(rf)
        i_all = self._first(all_three)
        i_two = self._first(two)
        i_next = self._first(rf & (rf - 1))
        radius = self.radii[i_rf]

        gx = np.abs((a[:, 6] + b[:, 6]) * 0.5)
        gy = np.abs((a[:, 7] + b[:, 7]) * 0.5)
        dz = np.abs(a[:, 0] - b[:, 0])
        gradient_change = np.hypot(
            a[:, 6] - b[:, 6], a[:, 7] - b[:, 7]
        )

        def residual_for(index):
            dx = self.dx[index]
            dy = self.dy[index]
            residual = np.minimum.reduce([
                np.abs(dz - (dx * gx + dy * gy)),
                np.abs(dz - np.abs(dx * gx - dy * gy)),
                np.abs(dz - (dy * gx + dx * gy)),
                np.abs(dz - np.abs(dy * gx - dx * gy)),
            ])
            return np.where(index == 63, 200.0, residual)

        residual = residual_for(i_rf)
        valid_rf = rf & allowed
        valid_two = two & allowed
        valid_fire = fire & allowed
        valid_road = road & allowed
        i_valid = self._first(valid_rf)
        i_fire = self._first(valid_fire)
        i_valid_two = self._first(valid_two)
        valid_radius = self.radii[i_valid]
        fire_radius = self.radii[i_fire]
        error_valid = residual_for(i_valid)
        error_fire = residual_for(i_fire)

        best_cost = np.full(len(a), 30.0, dtype=np.float64)
        best_radius = np.full(len(a), 550.0, dtype=np.float64)
        best_error = np.full(len(a), 200.0, dtype=np.float64)
        current = valid_rf
        for _ in range(4):
            i = self._first(current)
            rr = self.radii[i]
            err = residual_for(i)
            cost = rr / 110.0 + err / (
                4.5 + rr * (0.035 + 0.17 * gradient_change)
            )
            better = (i != 63) & (cost < best_cost)
            best_cost[better] = cost[better]
            best_radius[better] = rr[better]
            best_error[better] = err[better]
            current = current & (current - 1)

        mf1 = self.multiplicity[
            np.clip(a[:, 4].astype(np.int32), 0, self.maximum)
        ]
        mf2 = self.multiplicity[
            np.clip(b[:, 4].astype(np.int32), 0, self.maximum)
        ]
        mr1 = self.multiplicity[
            np.clip(a[:, 3].astype(np.int32), 0, self.maximum)
        ]
        mr2 = self.multiplicity[
            np.clip(b[:, 3].astype(np.int32), 0, self.maximum)
        ]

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
            valid_radius,
            fire_radius,
            self.radii[self._first(valid_road)],
            self.radii[i_valid_two],
            self.radii[self._first(fw & allowed)],
            self.radii[self._first(rw & allowed)],
            error_valid, error_fire,
            error_valid / (valid_radius + 15.0),
            error_fire / (fire_radius + 15.0),
            valid_radius - horizontal,
            fire_radius - horizontal,
            best_cost, best_radius, best_error,
            self._count(valid_rf),
            self._count(valid_two),
            self._count(valid_fire),
            self._count(valid_rf & self.near_masks[2]),
            self._count(valid_fire & self.near_masks[1]),
            self._count(valid_two & self.near_masks[1]),
            self._count(valid_rf & self.near_masks[3]),
            self._count(valid_fire & self.near_masks[0]),
            np.sqrt(mf1 * mf2),
            np.sqrt(mr1 * mr2),
            self._count(valid_rf) /
            np.maximum(np.sqrt(mf1 * mf2 * mr1 * mr2), 1.0),
        ]


def _pair_features(a, b, grid):
    delta = a - b
    d = np.abs(delta)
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
    ga = np.hypot(a[:, 6], a[:, 7])
    gb = np.hypot(b[:, 6], b[:, 7])
    mean_grade = 0.5 * (ga + gb)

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
        np.abs(delta[:, 3] - delta[:, 4]),
        np.abs(delta[:, 3] + delta[:, 4]),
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
        np.abs(delta[:, 3] - delta[:, 1]),
        np.abs(delta[:, 3] + delta[:, 1]),
        np.abs(delta[:, 4] - delta[:, 1]),
        np.abs(delta[:, 4] + delta[:, 1]),
        np.abs(delta[:, 0] + delta[:, 2]),
        np.abs(delta[:, 0] - 0.5 * delta[:, 2]),
        np.abs(delta[:, 0] + 0.5 * delta[:, 2]),
        np.abs(delta[:, 0] - mean_grade * delta[:, 1]),
        np.abs(delta[:, 0] + mean_grade * delta[:, 1]),
        gradient / (0.05 + mean_grade),
        de / (np.maximum(ga, gb) + 0.05),
        de / (np.minimum(ga, gb) + 0.05),
        np.maximum(de - horizontal * mean_grade, 0.0),
        (dw == 0.0).astype(np.float64),
        (df == 0.0).astype(np.float64),
        (dr == 0.0).astype(np.float64),
        dh / (np.minimum(a[:, 1], b[:, 1]) + 30.0),
        np.abs(delta[:, 19]) * (mean_slope + 1.0),
    ]
    values.extend(grid.features(a, b))
    return np.ascontiguousarray(np.column_stack(values), dtype=np.float32)


_GRID_START = 64


class _Neighborhood:
    def __init__(self, data, y, grid):
        self.data = data
        self.y = y
        self.grid = grid
        self.geo = cKDTree(data["geo"], leafsize=24)
        self.terrain = cKDTree(data["terrain"], leafsize=32)
        self.spatial = cKDTree(data["spatial"], leafsize=32)

    @staticmethod
    def _query(tree, x, count, exclude=None):
        dist, indices = tree.query(
            x, k=count + int(exclude is not None), workers=1
        )
        if exclude is not None:
            marker = indices == exclude[:, None]
            rank = np.cumsum(~marker, axis=1)
            keep = (~marker) & (rank <= count)
            dist = dist[keep].reshape(-1, count)
            indices = indices[keep].reshape(-1, count)
        return dist, indices

    def _neighbors(self, data, exclude=None):
        dg, ig = self._query(self.geo, data["geo"], 44, exclude)
        dt, it = self._query(self.terrain, data["terrain"], 28, exclude)
        ds, ix = self._query(self.spatial, data["spatial"], 20, exclude)

        combined = np.concatenate([ig, it, ix], axis=1)
        sorted_indices = np.sort(combined, axis=1)
        unique = np.ones(sorted_indices.shape, dtype=bool)
        unique[:, 1:] = sorted_indices[:, 1:] != sorted_indices[:, :-1]
        row, col = np.nonzero(unique)
        neighbor = sorted_indices[row, col]
        return row, neighbor, dg, ig, dt, it, ds, ix

    def _prepare_context(self):
        ids = np.arange(len(self.y))
        self.cg, self.cig = self._query(
            self.geo, self.data["geo"], 25, ids
        )
        self.ct, self.cit = self._query(
            self.terrain, self.data["terrain"], 17, ids
        )

    def _context(self, neighbor, query_ids, F, dg, dt, row, a, b):
        result = []
        labels = self.y[neighbor]

        for distances, indices, k, query_dist in (
            (self.cg, self.cig, 24, dg),
            (self.ct, self.cit, 16, dt),
        ):
            d = distances[neighbor]
            ix = indices[neighbor]
            if query_ids is not None:
                remove = ix == query_ids[:, None]
                rank = np.cumsum(~remove, axis=1)
                keep = (~remove) & (rank <= k)
                d = d[keep].reshape(-1, k)
                ix = ix[keep].reshape(-1, k)
            else:
                d = d[:, :k]
                ix = ix[:, :k]

            same = self.y[ix] == labels[:, None]
            weight = (d + 0.15) ** -2.0
            purity = np.sum(weight * same, axis=1) / np.sum(weight, axis=1)
            nearest_same = np.min(np.where(same, d, 50.0), axis=1)
            nearest_other = np.min(np.where(~same, d, 50.0), axis=1)
            density = d[:, 4]
            result.extend([
                d[:, 0],
                density,
                d[:, -1],
                same[:, :4].mean(axis=1),
                same.mean(axis=1),
                purity,
                nearest_same,
                nearest_other,
                nearest_same / (nearest_other + 0.12),
                density / (query_dist[row, 4] + 0.12),
                d[:, 0] / (query_dist[row, 0] + 0.12),
            ])

        delta = a - b
        result.extend([
            labels,
            (labels == 0).astype(np.float64),
            (labels == 1).astype(np.float64),
            (labels == 2).astype(np.float64),
            (labels == 5).astype(np.float64),
            delta[:, 0], delta[:, 1], delta[:, 2],
            delta[:, 3], delta[:, 4], delta[:, 5],
            delta[:, 6], delta[:, 7], delta[:, 8],
            a[:, 0], a[:, 1], a[:, 2], a[:, 8],
            a[:, 14], a[:, 15], b[:, 15],
            a[:, 16], b[:, 16],
            F[:, 24] / (dg[row, 0] + 0.12),
            F[:, 24] / (dg[row, 4] + 0.12),
            F[:, 24] / (result[1] + 0.12),
            dg[row, 0], dg[row, 4], dg[row, 15],
            dt[row, 0], dt[row, 4],
        ])
        return np.ascontiguousarray(
            np.column_stack(result), dtype=np.float32
        )

    def fit(self, seed):
        self._prepare_context()
        rng = np.random.RandomState(seed)
        n = len(self.y)
        choose = rng.permutation(n)
        pieces = []
        contexts = []
        targets = []

        for start in range(0, n, 256):
            ids = choose[start:start + 256]
            q = {
                key: self.data[key][ids]
                for key in ("geo", "terrain", "spatial", "pair")
            }
            row, neighbor, dg, ig, dt, it, ds, ix = self._neighbors(q, ids)
            a = q["pair"][row]
            b = self.data["pair"][neighbor]
            F = _pair_features(a, b, self.grid)

            near = (
                (F[:, 24] < 1.65 * (dg[row, 7] + 0.1)) |
                (F[:, 24] < 1.7) |
                (rng.random_sample(len(row)) < 0.32)
            )

            row = row[near]
            neighbor = neighbor[near]
            F = F[near]
            a = a[near]
            b = b[near]

            context = self._context(
                neighbor, ids[row], F, dg, dt, row, a, b
            )
            pieces.append(F)
            contexts.append(context)
            targets.append(
                (self.y[ids[row]] == self.y[neighbor]).astype(np.int32)
            )

        F = np.concatenate(pieces, axis=0)
        C = np.concatenate(contexts, axis=0)
        target = np.concatenate(targets)
        del pieces, contexts, targets

        self.model = _hgb(
            seed, 190, 0.071, 23, 105, 2.5, 128, 0.88
        )
        self.model.fit(F, target)

        conditional = np.ascontiguousarray(
            np.concatenate([F, C], axis=1), dtype=np.float32
        )
        del F, C
        self.conditional = _hgb(
            seed + 1, 205, 0.061, 19, 135, 4.0, 128, 0.78
        )
        self.conditional.fit(conditional, target)
        return self

    @staticmethod
    def _weighted_votes(dist, labels, power, count, offset):
        d = dist[:, :count]
        y = labels[:, :count]
        weight = (d + offset) ** (-power)
        result = np.zeros((len(d), 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.sum(weight * (y == c), axis=1)
        return _normalize(result)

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
        row, neighbor, dg, ig, dt, it, ds, ix = self._neighbors(data)
        a = data["pair"][row]
        b = self.data["pair"][neighbor]
        F = _pair_features(a, b, self.grid)
        C = self._context(neighbor, None, F, dg, dt, row, a, b)

        prob = np.clip(
            self.model.predict_proba(F)[:, 1], 0.002, 0.998
        )
        conditional = np.clip(
            self.conditional.predict_proba(
                np.ascontiguousarray(
                    np.concatenate([F, C], axis=1), dtype=np.float32
                )
            )[:, 1], 0.002, 0.998
        )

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
            return _normalize(aggregate(values))

        def top_three(values):
            strongest = maximum(values)
            best = strongest.reshape(-1)[index]
            second = maximum(np.where(values < best, values, 0.0))
            second_best = second.reshape(-1)[index]
            third = maximum(np.where(values < second_best, values, 0.0))
            return strongest, second, third

        def weighted_average(values, weights):
            return aggregate(values * weights) / np.maximum(
                aggregate(weights), 1e-12
            )

        odds = prob / (1.0 - prob)
        codds = conditional / (1.0 - conditional)
        joint = np.sqrt(odds * codds)
        strongest, second, third = top_three(prob)
        cstrong, csecond, cthird = top_three(conditional)

        count = aggregate(np.ones(len(prob)))
        count80 = aggregate((prob >= 0.80).astype(np.float64))
        count90 = aggregate((prob >= 0.90).astype(np.float64))
        mean = aggregate(prob) / np.maximum(count, 1.0)

        yg = self.y[ig]
        yt = self.y[it]
        ys = self.y[ix]
        vg = self._weighted_votes(dg, yg, 2.4, 24, 0.18)
        vt = self._weighted_votes(dt, yt, 2.7, 20, 0.15)
        vs = self._weighted_votes(ds, ys, 2.5, 18, 0.15)
        vpair = normalized(odds ** 1.6)
        vpair2 = normalized(odds ** 0.85)
        vpair3 = normalized(odds ** 2.6)
        vcond = normalized(codds ** 1.25)
        vjoint = normalized(joint ** 1.5)

        near_geo = self._min_by_class(dg, yg)
        near_terrain = self._min_by_class(dt, yt)
        near_spatial = self._min_by_class(ds, ys)

        grid = F[:, _GRID_START:].astype(np.float64)
        grid_rf = grid[:, 0]
        grid_all = grid[:, 1]
        grid_error = grid[:, 4]
        grid_valid = grid[:, 9]
        grid_fire = grid[:, 10]
        grid_two = grid[:, 12]
        grid_cost = grid[:, 21]

        same_soil = F[:, 19].astype(np.float64)
        same_wilderness = F[:, 18].astype(np.float64)
        elevation = F[:, 0].astype(np.float64)
        spatial = F[:, 24].astype(np.float64)
        gradient = F[:, 10].astype(np.float64)
        horizontal = F[:, 22].astype(np.float64)

        grid_weight = (
            np.exp(-grid_rf / 120.0 - grid_error / 28.0) *
            np.exp(-elevation / 55.0) *
            (0.4 + 0.6 * same_soil) * same_wilderness
        )
        refined_weight = (
            np.exp(-grid_cost - gradient * 1.7 - elevation / 90.0) *
            (0.4 + 0.6 * same_soil) * same_wilderness
        )
        fire_weight = (
            np.exp(-grid_fire / 115.0 - grid[:, 16] / 22.0 -
                   gradient * 2.0 - elevation / 65.0) *
            (0.35 + 0.65 * same_soil) * same_wilderness
        )

        grid_vote = normalized(grid_weight + 1e-10)
        strong_grid = maximum(grid_weight)
        purity_g = C[:, 5].astype(np.float64)
        purity_t = C[:, 16].astype(np.float64)
        density_g = C[:, 1].astype(np.float64)
        density_t = C[:, 12].astype(np.float64)
        support = 0.5 * (purity_g + purity_t)
        support_weight = odds ** 1.4
        geo_weight = np.exp(-spatial * 1.55)

        features = [
            vpair, vpair2, vpair3, vg, vt,
            self._weighted_votes(dg, yg, 1.0, 8, 0.15),
            self._weighted_votes(dt, yt, 1.0, 8, 0.15),
            self._weighted_votes(dg, yg, 3.0, 5, 0.15),
            self._weighted_votes(dt, yt, 3.0, 5, 0.15),
            strongest, second, third,
            (strongest + second + third) / 3.0,
            mean, count / 80.0, count80, count90,
            near_geo, near_terrain,
            near_geo / (dg[:, :1] + 0.1),
            near_terrain / (dt[:, :1] + 0.1),
            minimum(grid_rf, 600.0),
            minimum(grid_all, 600.0),
            minimum(spatial, 100.0),
            minimum(elevation, 2000.0),
            minimum(np.where(same_soil > 0, spatial, 100.0), 100.0),
            grid_vote, strong_grid,
            normalized(odds * (0.15 + same_soil)),
            normalized(np.exp(-spatial * 1.35)),
            aggregate((grid_rf <= 100.0).astype(np.float64)),
            aggregate((grid_all <= 150.0).astype(np.float64)),
            vcond, vjoint, vs,
            normalized(codds ** 0.75),
            normalized(codds ** 2.0),
            normalized(odds * codds ** 0.5),
            cstrong, csecond, cthird,
            (cstrong + csecond + cthird) / 3.0,
            aggregate(conditional) / np.maximum(count, 1.0),
            aggregate((conditional >= 0.80).astype(np.float64)),
            aggregate((conditional >= 0.90).astype(np.float64)),
            weighted_average(conditional, odds),
            weighted_average(prob, codds),
            weighted_average(conditional, geo_weight),
            near_spatial,
            near_spatial / (ds[:, :1] + 0.1),
            self._weighted_votes(ds, ys, 1.0, 8, 0.15),
            self._weighted_votes(ds, ys, 3.0, 5, 0.15),
            normalized(refined_weight + 1e-12),
            normalized(fire_weight + 1e-12),
            maximum(refined_weight),
            maximum(fire_weight),
            minimum(grid_valid, 600.0),
            minimum(grid_fire, 600.0),
            minimum(grid_two, 600.0),
            minimum(grid_cost, 35.0),
            minimum(horizontal, 5000.0),
            minimum(F[:, 5], 2000.0),
            minimum(
                np.where(F[:, 5] == 0.0, spatial, 100.0), 100.0
            ),
            aggregate((grid_valid <= 125.0).astype(np.float64)),
            aggregate((grid_two <= 125.0).astype(np.float64)),
            normalized(odds ** 1.4 * (0.25 + support)),
            normalized(odds ** 1.4 / (0.35 + support)),
            weighted_average(purity_g, support_weight),
            weighted_average(purity_t, support_weight),
            weighted_average(support, geo_weight),
            weighted_average(density_g, support_weight),
            weighted_average(density_t, support_weight),
            minimum(spatial / (density_g + 0.12), 100.0),
            minimum(spatial / (C[:, 7] + 0.12), 100.0),
            maximum(prob * support),
            maximum(prob * (1.0 - support)),
            maximum(conditional * support),
            weighted_average(a[:, 0] - b[:, 0], support_weight),
            weighted_average(a[:, 5] - b[:, 5], support_weight),
            weighted_average(same_soil, support_weight),
            weighted_average(gradient, support_weight),
            normalized(
                np.exp(-spatial * 1.6 - gradient * 2.0) *
                (same_soil + 0.25)
            ),
            normalized(
                np.exp(-spatial * 1.8) /
                np.maximum(density_g + 0.25, 0.25)
            ),
            normalized(odds * (0.15 + conditional)),
        ]

        global_features = [
            dg[:, 0], dg[:, 2], dg[:, 9], dg[:, 23],
            dt[:, 0], dt[:, 2], dt[:, 9],
            ds[:, 0], ds[:, 2], ds[:, 9],
            strongest.max(axis=1),
            cstrong.max(axis=1),
            strong_grid.max(axis=1),
            maximum(refined_weight).max(axis=1),
            minimum(grid_cost, 35.0).min(axis=1),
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
            dtype=torch.float64, device=device,
        )
        kernel = torch.cdist(data, data, p=2)

        if self.kind == 0:
            kernel.mul_(-0.78).exp_()
            regularization = 0.075
        elif self.kind == 1:
            kernel.square_().mul_(-0.32).exp_()
            regularization = 0.13
        else:
            kernel.mul_(1.65)
            multiplier = kernel + 1.0
            kernel.neg_().exp_().mul_(multiplier)
            del multiplier
            regularization = 0.085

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
        else:
            distance *= 1.65
            multiplier = distance + 1.0
            distance *= -1.0
            np.exp(distance, out=distance)
            distance *= multiplier

        result = np.empty((len(X), 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.sum(
                distance * self.coef[c][None, :], axis=1
            )
        return result


class _ClassDensity:
    def fit(self, data, y):
        self.y = y
        self.trees = {}
        for key in ("geo", "terrain", "spatial"):
            self.trees[key] = [
                cKDTree(data[key][y == c], leafsize=24)
                for c in range(7)
            ]
        self.pair = data["pair"]
        self.members = [np.flatnonzero(y == c) for c in range(7)]
        return self

    def predict_features(self, data):
        result = []
        votes = []
        n = len(data["pair"])

        for key in ("geo", "terrain", "spatial"):
            dist = np.empty((n, 7, 12), dtype=np.float64)
            nearest = np.empty((n, 7), dtype=np.int64)
            for c, tree in enumerate(self.trees[key]):
                d, i = tree.query(data[key], k=12, workers=1)
                dist[:, c, :] = d
                nearest[:, c] = self.members[c][i[:, 0]]

            first = dist[:, :, 0]
            third = dist[:, :, 2]
            sixth = dist[:, :, 5]
            last = dist[:, :, 11]
            first_mean = dist[:, :, :3].mean(axis=2)
            scale = np.maximum(
                np.partition(
                    dist.reshape(n, -1), 6, axis=1
                )[:, 6:7], 0.15
            )
            adaptive = np.sum(
                np.exp(-2.2 * dist / scale[:, :, None]), axis=2
            )
            strength = np.sum(
                (dist + 0.17) ** -3.0, axis=2
            )
            vote = _normalize(strength)
            votes.append(vote)

            nearest_pair = self.pair[nearest]
            query_pair = data["pair"][:, None, :]
            delta = query_pair - nearest_pair

            result.extend([
                first,
                third,
                sixth,
                last,
                first_mean,
                first / (third + 0.1),
                first / (last + 0.1),
                third / (last + 0.1),
                first / (scale + 0.1),
                _normalize(adaptive),
                vote,
                _normalize((first + 0.16) ** -2.5),
                _normalize((third + 0.16) ** -3.5),
                _normalize((sixth + 0.16) ** -4.0),
                delta[:, :, 0],
                np.abs(delta[:, :, 0]),
                np.abs(delta[:, :, 5]),
                (delta[:, :, 15] == 0).astype(np.float64),
            ])

        density_vote = (votes[0] + votes[1] + votes[2]) / 3.0
        return result, density_vote


class _BaseModels:
    def __init__(self, grid, seed):
        self.grid = grid
        self.seed = seed

    def fit(self, data, y):
        seed = self.seed

        self.et = ExtraTreesClassifier(
            n_estimators=480,
            max_features=0.26,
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
            n_estimators=380,
            max_features=0.22,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=True,
            n_jobs=1,
            random_state=seed + 3,
        )
        self.rf.fit(data["tree"], y)

        self.hist = _hgb(
            seed + 4, 325, 0.075, 31, 12, 0.85, 255, 0.78
        )
        self.hist.fit(data["tree"], y)

        self.regional = ExtraTreesClassifier(
            n_estimators=320,
            max_features=0.65,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 7,
        )
        self.regional.fit(data["regional"], y)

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
        self.kr3 = _KernelRidge(2).fit(data["smooth"], y)
        self.density = _ClassDensity().fit(data, y)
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
        regional = self.regional.predict_proba(data["regional"])

        svm, svm_margin, svm_total = self._svm_features(data["kernel"])
        kr1 = self.kr1.predict(data["kernel"])
        kr2 = self.kr2.predict(data["spatial"])
        kr3 = self.kr3.predict(data["smooth"])
        kp1 = softmax(kr1 * 6.0, axis=1)
        kp2 = softmax(kr2 * 5.0, axis=1)
        kp3 = softmax(kr3 * 5.5, axis=1)

        local, global_local = self.neighborhood.predict_features(data)
        density_features, density_vote = self.density.predict_features(data)

        forest = (et + et2 + rf + regional) / 4.0
        trees = 0.65 * forest + 0.35 * hist
        kernel = (kp1 + kp2 + kp3 + svm) / 4.0
        neighborhood = (
            0.27 * local[0] + 0.12 * local[1] +
            0.10 * local[3] + 0.09 * local[4] +
            0.15 * local[32] + 0.17 * local[33] +
            0.05 * local[34] + 0.05 * density_vote
        )
        blend = (
            0.42 * trees + 0.23 * kernel + 0.35 * neighborhood
        )

        primary = [
            et, et2, rf, hist, regional, svm, kp1, kp2, kp3,
            forest, trees, kernel, neighborhood, blend,
            local[0], local[1], local[3], local[4],
            local[32], local[33], local[34], density_vote,
        ]
        candidates = primary + [
            kr1, kr2, kr3, svm_margin, svm_total,
            et - rf, et2 - et, regional - et,
            hist - forest, neighborhood - trees,
            kernel - trees, neighborhood - kernel,
            local[32] - local[0],
            local[33] - forest,
            (et + et2) * 0.5,
            np.sqrt(np.maximum(forest * neighborhood, 0.0)),
            np.sqrt(np.maximum(kernel * neighborhood, 0.0)),
            np.sqrt(np.maximum(trees * kernel, 0.0)),
            (kr1 + kr2 + kr3) / 3.0,
        ]
        candidates.extend(local)
        candidates.extend(density_features)

        global_values = list(global_local)
        for prob in primary:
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
        for prob in [
            et, et2, rf, hist, regional, svm, kp1, kp2, kp3,
            local[0], local[3], local[4], local[32], local[33],
            density_vote,
        ]:
            votes += (prob == prob.max(axis=1, keepdims=True))
        candidates.append(votes)

        pair = data["pair"]
        global_values.extend([
            pair[:, 0], pair[:, 1], pair[:, 2],
            pair[:, 3], pair[:, 4], pair[:, 5],
            pair[:, 8], pair[:, 14], pair[:, 15],
            pair[:, 16], pair[:, 17],
            kr1.sum(axis=1), kr2.sum(axis=1), kr3.sum(axis=1),
        ])

        n = len(et)
        class_ids = np.broadcast_to(_CLASSES[None, :], (n, 7))
        candidates.append(class_ids)
        candidate_features = np.ascontiguousarray(
            np.stack(candidates, axis=2), dtype=np.float32
        )
        shared = np.ascontiguousarray(
            np.column_stack(global_values), dtype=np.float32
        )
        return candidate_features, shared, blend


def _candidate_matrix(candidate, shared):
    n = len(candidate)
    common = np.broadcast_to(
        shared[:, None, :], (n, 7, shared.shape[1])
    )
    return np.ascontiguousarray(
        np.concatenate([candidate, common], axis=2).reshape(n * 7, -1),
        dtype=np.float32,
    )


def _comparison_matrix(candidate, shared, rows, left, right):
    a = candidate[rows, left]
    b = candidate[rows, right]
    p = a[:, :22]
    q = b[:, :22]

    diff = a - b
    log_ratio = np.log((p + 0.004) / (q + 0.004))
    relative = (p - q) / (p + q + 0.012)
    combined = p + q

    selected = np.array([
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
        14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        41 + 9, 41 + 10, 41 + 11,
        41 + 17, 41 + 18,
        41 + 38, 41 + 39,
        41 + 45, 41 + 46,
        41 + 67, 41 + 68,
    ], dtype=np.intp)

    return np.ascontiguousarray(
        np.column_stack([
            diff,
            log_ratio,
            relative,
            combined,
            a[:, selected],
            b[:, selected],
            shared[rows],
            left, right,
            np.minimum(left, right),
            np.maximum(left, right),
            (left == 0).astype(np.float32),
            (right == 0).astype(np.float32),
            (left == 1).astype(np.float32),
            (right == 1).astype(np.float32),
        ]),
        dtype=np.float32,
    )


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
        shared_oof = None
        blend_oof = np.empty((len(y), 7), dtype=np.float64)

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
                values, shared, blend = model.predict_features(validation)
                if oof is None:
                    oof = np.empty(
                        (len(y), 7, values.shape[2]), dtype=np.float32
                    )
                    shared_oof = np.empty(
                        (len(y), shared.shape[1]), dtype=np.float32
                    )
                oof[ids] = values
                shared_oof[ids] = shared
                blend_oof[ids] = blend

            del model, train

        meta_X = _candidate_matrix(oof, shared_oof)
        meta_y = (y[:, None] == _CLASSES[None, :]).astype(
            np.int32
        ).reshape(-1)

        self.meta1 = _hgb(
            seed + 21001, 155, 0.052, 13, 48, 3.5, 160, 0.72
        )
        self.meta2 = _hgb(
            seed + 21002, 200, 0.042, 8, 65, 4.0, 128, 0.56
        )
        self.meta3 = _hgb(
            seed + 21003, 125, 0.061, 17, 65, 5.0, 128, 0.40
        )

        self.meta1.fit(meta_X, meta_y)
        self.meta2.fit(meta_X, meta_y)
        self.meta3.fit(meta_X, meta_y)
        del meta_X, meta_y

        ranks = np.argsort(-blend_oof, axis=1, kind="stable")
        mask = ranks != y[:, None]
        rivals = ranks[mask].reshape(len(y), 6)[:, :3]
        rows = np.repeat(np.arange(len(y)), 3)
        winners = np.repeat(y, 3)
        rivals = rivals.reshape(-1)

        forward = _comparison_matrix(
            oof, shared_oof, rows, winners, rivals
        )
        reverse = _comparison_matrix(
            oof, shared_oof, rows, rivals, winners
        )

        pair_X = np.ascontiguousarray(
            np.concatenate([forward, reverse], axis=0),
            dtype=np.float32,
        )
        del forward, reverse

        pair_y = np.concatenate([
            np.ones(len(rows), dtype=np.int32),
            np.zeros(len(rows), dtype=np.int32),
        ])

        weights = np.tile(
            np.array([1.0, 0.58, 0.33], dtype=np.float64), len(y)
        )
        weights = np.concatenate([weights, weights])

        self.comparison1 = _hgb(
            seed + 22001, 150, 0.051, 10, 85, 5.0, 128, 0.55
        )
        self.comparison2 = _hgb(
            seed + 22002, 185, 0.042, 7, 100, 5.5, 128, 0.40
        )

        self.comparison1.fit(pair_X, pair_y, sample_weight=weights)
        self.comparison2.fit(pair_X, pair_y, sample_weight=weights)
        del pair_X, pair_y, oof, shared_oof, blend_oof

        self.model = _BaseModels(
            self.grid, seed + 31001
        ).fit(data, y)
        return self

    def _predict_block(self, data):
        candidate, shared, blend = self.model.predict_features(data)
        features = _candidate_matrix(candidate, shared)
        n = len(candidate)

        score1 = self.meta1.decision_function(features)
        score2 = self.meta2.decision_function(features)
        score3 = self.meta3.decision_function(features)

        score = (
            0.43 * score1 + 0.37 * score2 + 0.20 * score3
        ).reshape(n, 7)
        score += 0.10 * np.log(np.maximum(blend, 1e-6))

        top = np.argsort(-score, axis=1, kind="stable")[:, :3]
        rows = np.repeat(np.arange(n), 3)
        left = top[:, [0, 0, 1]].reshape(-1)
        right = top[:, [1, 2, 2]].reshape(-1)

        both_rows = np.concatenate([rows, rows])
        both_left = np.concatenate([left, right])
        both_right = np.concatenate([right, left])
        pair_features = _comparison_matrix(
            candidate, shared, both_rows, both_left, both_right
        )

        pair_score = (
            0.55 * self.comparison1.decision_function(pair_features) +
            0.45 * self.comparison2.decision_function(pair_features)
        )
        k = len(rows)
        pair_score = (
            0.5 * (pair_score[:k] - pair_score[k:])
        ).reshape(n, 3)

        base_probability = expit(score)
        top_probability = np.take_along_axis(
            base_probability, top, axis=1
        )
        base_log = np.log(np.maximum(top_probability, 1e-8))

        pair_log = np.column_stack([
            pair_score[:, 0] + pair_score[:, 1],
            -pair_score[:, 0] + pair_score[:, 2],
            -pair_score[:, 1] - pair_score[:, 2],
        ]) / 3.0

        final_score = 0.68 * base_log + 0.32 * pair_log
        return top[np.arange(n), np.argmax(final_score, axis=1)]

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            data = _features(X[start:stop])
            result[start:stop] = self._predict_block(data)
        return result
