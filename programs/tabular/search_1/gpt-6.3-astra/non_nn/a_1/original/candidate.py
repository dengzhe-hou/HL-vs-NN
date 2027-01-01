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
from sklearn.utils.parallel import _get_threadpool_controller


_SOIL_CODES = np.array([
    2702, 2703, 2704, 2705, 2706, 2717, 3501, 3502,
    4201, 4703, 4704, 4744, 4758, 5101, 5151, 6101,
    6102, 6731, 7101, 7102, 7103, 7201, 7202, 7700,
    7701, 7702, 7709, 7710, 7745, 7746, 7755, 7756,
    7757, 7790, 8703, 8707, 8708, 8771, 8772, 8776
], dtype=np.int32)

_CLASSES = np.arange(7, dtype=np.int64)
_EYE = np.eye(7, dtype=np.float64)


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
    shade_range = (
        np.maximum.reduce([m, n, p]) -
        np.minimum.reduce([m, n, p])
    )

    extra = np.column_stack([
        w, soil, climate, geology, code % 100,
        sn, cs, east, north,
        water, e + v, np.abs(v), distance, grade,
        h + v, h - v, h + np.abs(v),
        r + f, r - f, np.abs(r - f),
        r + h, r - h, f + h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum.reduce([r, f, h]),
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
        e - 0.25 * v, e - 0.5 * v,
        e + 0.25 * h, e - 0.25 * h,
        e + 0.05 * f, e - 0.05 * f,
        e + 0.05 * r, e - 0.05 * r,
        e + 40.0 * north, e - 40.0 * north,
        e + 40.0 * east, e - 40.0 * east,
        e + 0.05 * (r - f), e - 0.05 * (r - f),
        e + 0.05 * (r + f), e - 0.05 * (r + f),
        (v + 5.0) / (h + 30.0),
        np.abs(v) / (h + 30.0),
        grade - slope, grade + slope,
        h * east, h * north,
        np.cos(slope), np.sin(slope),
        np.sin(2.0 * angle), np.cos(2.0 * angle),
        m - 2.0 * n + p,
        (m + 1.0) / (p + 1.0),
        (m + p) / (n + 1.0),
        np.maximum(h, np.abs(v)),
        np.minimum(r, f) - h,
        np.maximum(r, f) - h,
        r + f + h, r + f - h,
        np.hypot(r - f, h),
    ])

    tree = np.ascontiguousarray(
        np.column_stack([x, extra]), dtype=np.float32
    )
    compact = np.ascontiguousarray(
        np.column_stack([
            x, extra[:, :15], extra[:, 17:24],
            shade, m - p, n - p, h * tangent,
            v - h * tangent, e - 0.5 * v,
            e + 0.05 * r, e - 0.05 * r,
            e + 0.05 * f, e - 0.05 * f,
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

    location = np.ascontiguousarray(np.column_stack([
        e / 65.0, water / 125.0,
        h / 230.0, v / 100.0,
        r / 245.0, f / 185.0,
        east / 0.63, north / 0.63,
        x[:, 10:14] * 9.0,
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
        "location": location,
        "kernel": kernel,
        "spatial": spatial,
        "pair": pair,
    }


def _subset(data, indices):
    return {
        key: np.ascontiguousarray(value[indices])
        for key, value in data.items()
    }


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-15)


def _row_gather(x, indices):
    return x[np.arange(len(x)), indices]


class _GridDistances:
    def fit(self, pair):
        observed = np.unique(
            np.rint(pair[:, [1, 3, 4]]).astype(np.int32)
        )
        maximum = int(observed[-1]) + 650
        self.maximum = maximum

        offsets = sorted(
            (a * a + b * b, a, b)
            for a in range(1, 24)
            for b in range(a + 1)
        )[:126]

        self.radii = np.array(
            [30.0 * math.sqrt(z[0]) for z in offsets] + [800.0],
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
        self.width = int(math.ceil(self.radii[-2])) + 3

        limit = int(math.ceil(maximum / 30.0)) + 2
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
        table = np.zeros(
            (2, maximum + 1, stride), dtype=np.int64
        )
        base = d0.astype(np.int64) * stride + width - d0

        for bit, (_, a, b) in enumerate(offsets):
            block = bit // 63
            flag = np.int64(1 << (bit % 63))
            flat = table[block].ravel()
            moves = {
                (sx * aa, sy * bb)
                for aa, bb in ((a, b), (b, a))
                for sx in (-1, 1)
                for sy in (-1, 1)
            }
            for du, dv in sorted(moves):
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
        self.bits = np.array(
            [int(i).bit_count() for i in range(256)],
            dtype=np.uint8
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
        aa = np.where(valid, a, 0)
        dd = np.where(valid, diff + self.width, self.width)
        x = self.table[0, aa, dd]
        y = self.table[1, aa, dd]
        x[~valid] = 0
        y[~valid] = 0
        return x, y

    @staticmethod
    def _first(mask):
        x, y = mask
        z = np.where(x != 0, x, y)
        low = z & -z
        idx = np.log2(np.maximum(low, 1)).astype(np.int32)
        idx += (x == 0).astype(np.int32) * 63
        return np.where(z != 0, idx, 126)

    @staticmethod
    def _drop(mask):
        x, y = mask
        return x & (x - 1), np.where(x != 0, y, y & (y - 1))

    def _count(self, mask):
        x, y = mask
        cx = self.bits[
            np.ascontiguousarray(x).view(np.uint8).reshape(-1, 8)
        ].sum(axis=1)
        cy = self.bits[
            np.ascontiguousarray(y).view(np.uint8).reshape(-1, 8)
        ].sum(axis=1)
        return (cx + cy).astype(np.float64)

    def _terrain_error(self, idx, a, b):
        dx = self.dx[idx]
        dy = self.dy[idx]
        gx = (a[:, 6] + b[:, 6]) * 0.5
        gy = (a[:, 7] + b[:, 7]) * 0.5
        sx = (a[:, 6] - b[:, 6]) * 0.5
        sy = (a[:, 7] - b[:, 7]) * 0.5
        dz = np.abs(a[:, 0] - b[:, 0])

        residual = np.full(len(idx), 1000.0)
        adjusted = np.full(len(idx), 1000.0)
        for xx, yy in ((dx, dy), (dy, dx)):
            for sign in (-1.0, 1.0):
                projected = np.abs(gx * xx + sign * gy * yy)
                error = np.abs(dz - projected)
                curvature = np.abs(sx * xx + sign * sy * yy)
                residual = np.minimum(residual, error)
                adjusted = np.minimum(
                    adjusted,
                    error / (2.5 + 0.25 * curvature + 0.018 * self.radii[idx])
                )
        residual[idx == 126] = 300.0
        adjusted[idx == 126] = 30.0
        return residual, adjusted

    def features(self, a, b):
        road = self._mask(a[:, 3], b[:, 3])
        fire = self._mask(a[:, 4], b[:, 4])
        water = self._mask(a[:, 1], b[:, 1])

        rf = (road[0] & fire[0], road[1] & fire[1])
        fw = (fire[0] & water[0], fire[1] & water[1])
        rw = (road[0] & water[0], road[1] & water[1])
        all_three = (rf[0] & water[0], rf[1] & water[1])
        two = (
            rf[0] | fw[0] | rw[0],
            rf[1] | fw[1] | rw[1]
        )

        i_rf = self._first(rf)
        i_all = self._first(all_three)
        i_two = self._first(two)
        rf2 = self._drop(rf)
        i_next = self._first(rf2)
        i_third = self._first(self._drop(rf2))
        i_fw = self._first(fw)
        i_rw = self._first(rw)
        i_fire = self._first(fire)
        i_road = self._first(road)

        radius = self.radii[i_rf]
        dz = np.abs(a[:, 0] - b[:, 0])
        dw = np.abs(a[:, 5] - b[:, 5])
        dh = np.abs(a[:, 1] - b[:, 1])
        dr = np.abs(a[:, 3] - b[:, 3])
        df = np.abs(a[:, 4] - b[:, 4])
        horizontal = np.maximum.reduce([dr, df, dh])

        residual, adjusted = self._terrain_error(i_rf, a, b)
        residual2, adjusted2 = self._terrain_error(i_next, a, b)
        residual3, adjusted3 = self._terrain_error(i_third, a, b)
        all_error, all_adjusted = self._terrain_error(i_all, a, b)
        two_error, two_adjusted = self._terrain_error(i_two, a, b)
        fw_error, fw_adjusted = self._terrain_error(i_fw, a, b)

        best_adjusted = np.minimum.reduce([
            adjusted + radius / 170.0,
            adjusted2 + self.radii[i_next] / 170.0,
            adjusted3 + self.radii[i_third] / 170.0,
        ])
        feasible = (dh <= radius + 1.5).astype(np.float64)
        count_rf = self._count(rf)
        count_all = self._count(all_three)
        count_two = self._count(two)

        ia = np.clip(
            np.rint(a[:, 4]).astype(np.int32), 0, self.maximum
        )
        ib = np.clip(
            np.rint(b[:, 4]).astype(np.int32), 0, self.maximum
        )
        fire_ambiguity = self.multiplicity[ia] * self.multiplicity[ib]

        values = [
            radius,
            self.radii[i_all],
            self.radii[i_two],
            self.radii[i_next],
            residual,
            residual / (radius + 15.0),
            dz / (radius + 15.0),
            (i_rf != 126).astype(np.float64),
            (i_all != 126).astype(np.float64),
            self.radii[i_fw],
            self.radii[i_rw],
            self.radii[i_fire],
            self.radii[i_road],
            self.radii[i_third],
            adjusted, adjusted2, adjusted3,
            best_adjusted,
            residual2, residual3,
            all_error, all_adjusted,
            two_error, two_adjusted,
            fw_error, fw_adjusted,
            feasible,
            count_rf, count_all, count_two,
            fire_ambiguity,
            radius - horizontal,
            radius / (horizontal + 30.0),
            self.radii[i_next] - radius,
            np.maximum(0.0, dh - radius),
            np.maximum(0.0, dr - self.radii[i_fw]),
            np.maximum(0.0, df - self.radii[i_rw]),
            dw / (self.radii[i_all] + 15.0),
            np.where(dw < 0.5, self.radii[i_fw], 900.0),
            np.where(feasible > 0, radius, 900.0),
        ]
        return values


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
        np.maximum(a[:, 8], b[:, 8]),
        np.hypot(a[:, 6] + b[:, 6], a[:, 7] + b[:, 7]),
        (dw < 0.5).astype(np.float64),
        (de < 0.5).astype(np.float64),
        np.abs(de - dv),
        np.maximum.reduce([dr, df, dh, de / (mean_grade + 0.12)]),
        np.hypot(spatial, gradient / 0.35),
        np.hypot(spatial, gradient / 0.65),
        np.hypot(radial / 180.0, de / 45.0),
        np.abs(a[:, 19] - b[:, 19]),
        d[:, 16], d[:, 17],
        np.abs(a[:, 1] * np.hypot(a[:, 6], a[:, 7]) -
               b[:, 1] * np.hypot(b[:, 6], b[:, 7])),
    ]
    values.extend(grid.features(a, b))
    return np.ascontiguousarray(
        np.column_stack(values), dtype=np.float32
    )


class _Neighborhood:
    def __init__(self, data, y, grid):
        self.data = data
        self.y = y
        self.grid = grid
        self.geo = cKDTree(data["geo"], leafsize=24)
        self.terrain = cKDTree(data["terrain"], leafsize=32)
        self.location = cKDTree(data["location"], leafsize=24)

    @staticmethod
    def _query(tree, X, count, exclude):
        add = int(exclude is not None)
        dist, idx = tree.query(X, k=count + add, workers=1)
        if exclude is not None:
            marker = idx == exclude[:, None]
            rank = np.cumsum(~marker, axis=1)
            keep = (~marker) & (rank <= count)
            dist = dist[keep].reshape(-1, count)
            idx = idx[keep].reshape(-1, count)
        return dist, idx

    def _neighbors(self, data, exclude=None):
        dg, ig = self._query(self.geo, data["geo"], 44, exclude)
        dt, it = self._query(
            self.terrain, data["terrain"], 24, exclude
        )
        dl, il = self._query(
            self.location, data["location"], 28, exclude
        )
        combined = np.concatenate([ig, it, il], axis=1)
        ordered = np.sort(combined, axis=1)
        unique = np.ones(ordered.shape, dtype=bool)
        unique[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
        row, col = np.nonzero(unique)
        neighbor = ordered[row, col]
        return row, neighbor, dg, ig, dt, it, dl, il

    @staticmethod
    def _density(dg, dt, dl):
        return np.ascontiguousarray(np.column_stack([
            dg[:, 0], dg[:, 2], dg[:, 7], dg[:, 19],
            dt[:, 0], dt[:, 2], dt[:, 7], dt[:, 19],
            dl[:, 0], dl[:, 2], dl[:, 7], dl[:, 19],
            np.sum(np.exp(-2.0 * dg), axis=1),
            np.sum(np.exp(-2.0 * dt), axis=1),
            np.sum(np.exp(-2.0 * dl), axis=1),
            dg[:, 0] / (dg[:, 7] + 0.05),
            dl[:, 0] / (dl[:, 7] + 0.05),
        ]), dtype=np.float32)

    def _prepare_reference(self):
        n = len(self.y)
        self.density = np.empty((n, 17), dtype=np.float32)
        self.support = np.empty((n, 7), dtype=np.float64)
        self.purity = np.empty((n, 4), dtype=np.float64)
        for start in range(0, n, 512):
            ids = np.arange(start, min(start + 512, n))
            q = _subset(self.data, ids)
            dg, ig = self._query(self.geo, q["geo"], 44, ids)
            dt, it = self._query(
                self.terrain, q["terrain"], 24, ids
            )
            dl, il = self._query(
                self.location, q["location"], 28, ids
            )
            self.density[ids] = self._density(dg, dt, dl)
            yg = self.y[ig]
            yt = self.y[it]
            yl = self.y[il]
            vg = self._weighted_votes(dg, yg, 2.0, 20, 0.2)
            vt = self._weighted_votes(dt, yt, 2.2, 16, 0.2)
            vl = self._weighted_votes(dl, yl, 2.0, 20, 0.2)
            self.support[ids] = 0.45 * vg + 0.3 * vt + 0.25 * vl
            self.purity[ids, 0] = _row_gather(vg, self.y[ids])
            self.purity[ids, 1] = _row_gather(vt, self.y[ids])
            self.purity[ids, 2] = _row_gather(vl, self.y[ids])
            self.purity[ids, 3] = np.mean(
                yg[:, :8] == self.y[ids, None], axis=1
            )

    def _conditional_features(self, F, a, b, row, neighbor, density):
        qd = density[row]
        bd = self.density[neighbor]
        label = self.y[neighbor]
        values = [
            label,
            a[:, 0], a[:, 1], a[:, 2], a[:, 5],
            a[:, 8], a[:, 14], a[:, 15], a[:, 16], a[:, 17],
            b[:, 0], b[:, 8], b[:, 15],
            a[:, 0] - b[:, 0],
            a[:, 2] - b[:, 2],
            a[:, 5] - b[:, 5],
            a[:, 8] - b[:, 8],
            a[:, 6] - b[:, 6],
            a[:, 7] - b[:, 7],
            F[:, 24] / (qd[:, 2] + 0.1),
            F[:, 24] / (bd[:, 2] + 0.1),
            qd[:, 2] / (bd[:, 2] + 0.1),
            qd[:, 6] / (bd[:, 6] + 0.1),
            qd[:, 10] / (bd[:, 10] + 0.1),
        ]
        return np.ascontiguousarray(
            np.column_stack([
                F[:, [
                    0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 18, 19, 20, 21,
                    22, 23, 24, 29, 30, 31, 35, 39, 41, 44, 48, 52
                ]],
                F[:, -40:][:, [
                    0, 1, 2, 3, 4, 5, 6, 9, 10, 11,
                    14, 17, 21, 23, 25, 26, 27, 28, 30, 32, 39
                ]],
                qd[:, [0, 1, 2, 3, 4, 6, 8, 10, 12, 14]],
                bd[:, [1, 2, 3, 6, 10, 12, 14]],
                np.column_stack(values),
                _EYE[label],
            ]), dtype=np.float32
        )

    def fit(self, seed):
        self._prepare_reference()
        rng = np.random.RandomState(seed)
        n = len(self.y)
        choose = rng.permutation(n)[:min(n, 8200)]
        pieces = []
        conditional = []
        targets = []

        for start in range(0, len(choose), 256):
            ids = choose[start:start + 256]
            q = _subset(self.data, ids)
            row, neighbor, dg, ig, dt, it, dl, il = self._neighbors(q, ids)
            a = q["pair"][row]
            b = self.data["pair"][neighbor]
            F = _pair_features(a, b, self.grid)
            pieces.append(F)
            conditional.append(self._conditional_features(
                F, a, b, row, neighbor, self.density[ids]
            ))
            targets.append(
                (self.y[ids[row]] == self.y[neighbor]).astype(np.int32)
            )

        target = np.concatenate(targets)
        del targets
        F = np.concatenate(pieces, axis=0)
        del pieces

        self.model = HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=190,
            max_leaf_nodes=23,
            min_samples_leaf=105,
            l2_regularization=2.5,
            max_bins=160,
            max_features=0.85,
            early_stopping=False,
            random_state=seed,
        )
        self.model.fit(F, target)
        del F

        C = np.concatenate(conditional, axis=0)
        del conditional

        self.conditional = HistGradientBoostingClassifier(
            learning_rate=0.065,
            max_iter=175,
            max_leaf_nodes=19,
            min_samples_leaf=160,
            l2_regularization=5.0,
            max_bins=128,
            max_features=0.80,
            early_stopping=False,
            random_state=seed + 1,
        )
        self.conditional.fit(C, target)
        del C, target
        return self

    @staticmethod
    def _weighted_votes(dist, labels, power, count, offset):
        d = dist[:, :count]
        y = labels[:, :count]
        weight = (d + offset) ** (-power)
        result = np.empty((len(d), 7), dtype=np.float64)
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
        row, neighbor, dg, ig, dt, it, dl, il = self._neighbors(data)
        density = self._density(dg, dt, dl)
        a = data["pair"][row]
        b = self.data["pair"][neighbor]
        F = _pair_features(a, b, self.grid)
        C = self._conditional_features(
            F, a, b, row, neighbor, density
        )

        prob = np.clip(
            self.model.predict_proba(F)[:, 1], 0.002, 0.998
        )
        conditional = np.clip(
            self.conditional.predict_proba(C)[:, 1], 0.002, 0.998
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
            first = maximum(values)
            best = first.reshape(-1)[index]
            second = maximum(np.where(values < best, values, 0.0))
            next_best = second.reshape(-1)[index]
            third = maximum(np.where(values < next_best, values, 0.0))
            return first, second, third

        odds = prob / (1.0 - prob)
        codds = conditional / (1.0 - conditional)
        joint = odds ** 0.67 * codds ** 0.33
        strongest, second, third = top_three(prob)
        cfirst, csecond, cthird = top_three(conditional)

        count = aggregate(np.ones(len(prob)))
        count80 = aggregate((prob >= 0.80).astype(np.float64))
        count90 = aggregate((prob >= 0.90).astype(np.float64))
        mean = aggregate(prob) / np.maximum(count, 1.0)
        cmean = aggregate(conditional) / np.maximum(count, 1.0)

        yg = self.y[ig]
        yt = self.y[it]
        yl = self.y[il]
        vg = self._weighted_votes(dg, yg, 2.4, 24, 0.18)
        vt = self._weighted_votes(dt, yt, 2.7, 20, 0.15)
        vl = self._weighted_votes(dl, yl, 2.7, 20, 0.15)
        vpair = normalized(odds ** 1.6)
        vpair2 = normalized(odds ** 0.85)
        vpair3 = normalized(odds ** 2.6)
        vcond = normalized(codds ** 1.3)
        vjoint = normalized(joint ** 1.6)

        near_geo = self._min_by_class(dg, yg)
        near_terrain = self._min_by_class(dt, yt)
        near_location = self._min_by_class(dl, yl)
        grid = F[:, -40:].astype(np.float64)
        grid_rf = grid[:, 0]
        grid_all = grid[:, 1]
        grid_two = grid[:, 2]
        grid_error = grid[:, 4]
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

        physics = (
            np.exp(
                -0.78 * grid[:, 17] -
                elevation / 85.0 -
                gradient / 0.48 -
                grid[:, 34] / 35.0
            ) *
            (0.38 + 0.62 * same_soil) *
            same_wilderness
        )
        exact = (
            np.exp(
                -grid_all / 130.0 -
                grid[:, 21] * 0.65 -
                F[:, 5] / 45.0 -
                gradient / 0.55
            ) *
            (0.45 + 0.55 * same_soil) *
            same_wilderness
        )
        alternate = (
            np.exp(
                -grid[:, 9] / 130.0 -
                grid[:, 25] * 0.65 -
                grid[:, 35] / 35.0 -
                elevation / 70.0 -
                gradient / 0.5
            ) *
            (0.45 + 0.55 * same_soil) *
            same_wilderness
        )
        physical = physics + 1.35 * exact + 0.55 * alternate

        purity = self.purity[neighbor]
        reliability = (
            0.45 * purity[:, 0] +
            0.30 * purity[:, 1] +
            0.25 * purity[:, 2]
        )
        support = self.support[neighbor]
        weight = odds ** 1.35
        smoothed = np.empty((n, 7), dtype=np.float64)
        for c in range(7):
            smoothed[:, c] = np.bincount(
                row, weights=weight * support[:, c], minlength=n
            )
        smoothed = _normalize(smoothed)

        weighted_purity = (
            aggregate(weight * reliability) /
            np.maximum(aggregate(weight), 1e-12)
        )
        typicality = self.density[neighbor, 2].astype(np.float64)
        relative = spatial / (typicality + 0.12)
        same_water = (F[:, 5] == 0).astype(np.float64)
        same_climate = F[:, 20].astype(np.float64)

        features = [
            vpair, vpair2, vpair3, vg, vt,
            self._weighted_votes(dg, yg, 1.0, 8, 0.15),
            self._weighted_votes(dt, yt, 1.0, 8, 0.15),
            self._weighted_votes(dg, yg, 3.0, 5, 0.15),
            self._weighted_votes(dt, yt, 3.0, 5, 0.15),
            strongest, second, third,
            (strongest + second + third) / 3.0,
            mean, count / 96.0, count80, count90,
            near_geo, near_terrain,
            near_geo / (dg[:, :1] + 0.1),
            near_terrain / (dt[:, :1] + 0.1),
            minimum(grid_rf, 850.0),
            minimum(grid_all, 850.0),
            minimum(spatial, 100.0),
            minimum(elevation, 2000.0),
            minimum(np.where(same_soil > 0, spatial, 100.0), 100.0),
            grid_vote, strong_grid,
            normalized(odds * (0.15 + same_soil)),
            normalized(np.exp(-spatial * 1.35)),
            aggregate((grid_rf <= 100.0).astype(np.float64)),
            aggregate((grid_all <= 150.0).astype(np.float64)),
            vl, vcond, vjoint,
            normalized(codds ** 0.7),
            normalized(codds ** 2.3),
            normalized(joint ** 0.85),
            normalized(joint ** 2.8),
            cfirst, csecond, cthird, cmean,
            (cfirst + csecond + cthird) / 3.0,
            aggregate((conditional >= 0.80).astype(np.float64)),
            aggregate((conditional >= 0.90).astype(np.float64)),
            maximum(joint / (1.0 + joint)),
            near_location,
            near_location / (dl[:, :1] + 0.1),
            self._weighted_votes(dl, yl, 1.0, 8, 0.15),
            self._weighted_votes(dl, yl, 3.0, 5, 0.15),
            minimum(grid_two, 850.0),
            minimum(grid[:, 9], 850.0),
            minimum(grid[:, 17], 100.0),
            minimum(grid[:, 39], 950.0),
            normalized(physical + 1e-12),
            normalized(physics + 1e-12),
            normalized(exact + 1e-12),
            maximum(physical), maximum(physics), maximum(exact),
            normalized(odds * (0.1 + physical)),
            normalized(odds * (0.25 + same_water)),
            normalized(odds * (0.25 + same_climate)),
            normalized(odds * (0.3 + reliability)),
            normalized(odds * (1.3 - reliability)),
            weighted_purity,
            smoothed,
            vpair - smoothed,
            minimum(relative, 100.0),
            normalized(np.exp(-relative * 3.0)),
            minimum(np.where(same_water > 0, spatial, 100.0), 100.0),
            minimum(np.where(same_soil > 0, grid_rf, 900.0), 900.0),
            aggregate((grid_rf <= 60.0).astype(np.float64)),
            aggregate((grid_two <= 90.0).astype(np.float64)),
            aggregate((physical > 0.15).astype(np.float64)),
            aggregate((same_soil > 0).astype(np.float64)) /
            np.maximum(count, 1.0),
            normalized(np.exp(-spatial * 2.0 - gradient * 2.0)),
            normalized(np.exp(-spatial * 0.75 - gradient * 3.0)),
            normalized(odds ** 1.5 * (0.1 + same_soil)),
        ]

        global_features = [
            density[:, j] for j in range(density.shape[1])
        ]
        global_features.extend([
            strongest.max(axis=1),
            cfirst.max(axis=1),
            strong_grid.max(axis=1),
            maximum(physical).max(axis=1),
            aggregate((grid_rf <= 60.0).astype(np.float64)).sum(axis=1),
            aggregate((grid_rf <= 120.0).astype(np.float64)).sum(axis=1),
            aggregate((grid_all <= 120.0).astype(np.float64)).sum(axis=1),
            aggregate((physical > 0.15).astype(np.float64)).sum(axis=1),
            np.sum(vg * vt, axis=1),
            np.sum(vg * vl, axis=1),
            np.sum(vpair * vcond, axis=1),
        ])
        return features, global_features


class _KernelRidge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.X = np.ascontiguousarray(X, dtype=np.float64)
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        data = torch.as_tensor(
            self.X, dtype=torch.float64, device=device
        )
        target = torch.as_tensor(
            _EYE[y], dtype=torch.float64, device=device
        )
        kernel = torch.cdist(data, data, p=2)

        if self.kind == 0:
            kernel.mul_(-0.78).exp_()
            regularization = 0.075
        elif self.kind == 1:
            kernel.square_().mul_(-0.32).exp_()
            regularization = 0.13
        elif self.kind == 2:
            kernel.mul_(-0.95).exp_()
            regularization = 0.055
        else:
            kernel.mul_(1.2)
            kernel.copy_((1.0 + kernel) * torch.exp(-kernel))
            regularization = 0.075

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
            distance *= -0.95
            np.exp(distance, out=distance)
        else:
            distance *= 1.2
            distance = (1.0 + distance) * np.exp(-distance)

        result = np.empty((len(X), 7), dtype=np.float64)
        for c in range(7):
            result[:, c] = np.einsum(
                "ij,j->i", distance, self.coef[c], optimize=False
            )
        return result


class _FastForest:
    def __init__(self, model):
        trees = model.estimators_
        sizes = np.array(
            [t.tree_.node_count for t in trees], dtype=np.int64
        )
        offsets = np.cumsum(sizes) - sizes
        total = int(sizes.sum())
        self.roots = offsets.astype(np.int32)
        self.feature = np.empty(total, dtype=np.int32)
        self.threshold = np.empty(total, dtype=np.float64)
        self.left = np.empty(total, dtype=np.int32)
        self.right = np.empty(total, dtype=np.int32)
        self.value = np.empty((total, 7), dtype=np.float32)

        for tree, offset, size in zip(trees, offsets, sizes):
            t = tree.tree_
            sl = slice(int(offset), int(offset + size))
            leaf = t.children_left < 0
            self.feature[sl] = np.maximum(t.feature, 0)
            self.threshold[sl] = t.threshold
            local = np.arange(size, dtype=np.int32)
            self.left[sl] = (
                np.where(leaf, local, t.children_left) + offset
            )
            self.right[sl] = (
                np.where(leaf, local, t.children_right) + offset
            )
            values = t.value[:, 0, :]
            self.value[sl] = values / np.maximum(
                values.sum(axis=1, keepdims=True), 1e-15
            )
        self.depth = max(t.tree_.max_depth for t in trees)

    def predict_proba(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        n = len(X)
        output = np.empty((n, 7), dtype=np.float64)
        for start in range(0, n, 64):
            x = X[start:start + 64]
            ids = np.broadcast_to(
                self.roots[None, :], (len(x), len(self.roots))
            ).copy()
            rows = np.arange(len(x))[:, None]
            for _ in range(self.depth):
                mask = x[rows, self.feature[ids]] <= self.threshold[ids]
                nxt = np.where(mask, self.left[ids], self.right[ids])
                if np.array_equal(nxt, ids):
                    break
                ids = nxt
            output[start:start + len(x)] = np.mean(
                self.value[ids], axis=1, dtype=np.float64
            )
        return output


class _BaseModels:
    def __init__(self, grid, seed, final=False):
        self.grid = grid
        self.seed = seed
        self.final = final

    def fit(self, data, y):
        seed = self.seed
        self.et = ExtraTreesClassifier(
            n_estimators=600 if self.final else 390,
            max_features=0.26,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 1,
        )
        self.et.fit(data["tree"], y)
        if self.final:
            self.et = _FastForest(self.et)

        self.et2 = ExtraTreesClassifier(
            n_estimators=500 if self.final else 340,
            max_features=0.45,
            min_samples_leaf=1,
            criterion="entropy",
            bootstrap=False,
            n_jobs=1,
            random_state=seed + 2,
        )
        self.et2.fit(data["compact"], y)
        if self.final:
            self.et2 = _FastForest(self.et2)

        self.rf = RandomForestClassifier(
            n_estimators=500 if self.final else 320,
            max_features=0.22,
            min_samples_leaf=1,
            criterion="gini",
            bootstrap=True,
            n_jobs=1,
            random_state=seed + 3,
        )
        self.rf.fit(data["tree"], y)
        if self.final:
            self.rf = _FastForest(self.rf)

        self.hist = HistGradientBoostingClassifier(
            max_iter=340,
            learning_rate=0.07,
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
        self.kr3 = _KernelRidge(2).fit(data["location"], y)
        self.kr4 = _KernelRidge(3).fit(data["spatial"], y)

        self.neighborhood = _Neighborhood(
            data, y, self.grid
        ).fit(seed + 6)

        self.specialists = []
        for k, (c1, c2) in enumerate([
            (0, 1), (2, 5), (0, 6), (1, 4),
            (2, 3), (1, 2), (1, 5),
        ]):
            use = (y == c1) | (y == c2)
            target = (y[use] == c1).astype(np.int32)
            model = HistGradientBoostingClassifier(
                max_iter=185,
                learning_rate=0.065,
                max_leaf_nodes=15,
                min_samples_leaf=13,
                l2_regularization=1.6,
                max_bins=192,
                max_features=0.72,
                early_stopping=False,
                random_state=seed + 100 + k,
            )
            model.fit(data["compact"][use], target)
            self.specialists.append((c1, c2, model))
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

    def _specialist_features(self, data, reference):
        n = len(reference)
        weighted = np.zeros((n, 7), dtype=np.float64)
        weight = np.zeros_like(weighted)
        worst = np.ones_like(weighted)
        strongest = np.zeros_like(weighted)
        chosen = np.full_like(weighted, 0.5)
        largest = np.zeros_like(weighted)
        adjustments = np.zeros_like(weighted)

        for c1, c2, model in self.specialists:
            decision = model.decision_function(data["compact"])
            prob = expit(0.75 * decision)
            for c, other, v in (
                (c1, c2, prob), (c2, c1, 1.0 - prob)
            ):
                w = reference[:, other]
                weighted[:, c] += w * v
                weight[:, c] += w
                worst[:, c] = np.minimum(worst[:, c], v)
                strongest[:, c] = np.maximum(strongest[:, c], v)
                use = w > largest[:, c]
                chosen[use, c] = v[use]
                largest[:, c] = np.maximum(largest[:, c], w)
                relative = (
                    reference[:, c] + 0.002
                ) / (reference[:, c] + w + 0.004)
                adjustments[:, c] += w * (v - relative)

        weighted = (weighted + 0.001) / (weight + 0.002)
        corrected = _normalize(
            reference * np.exp(np.clip(2.5 * adjustments, -2.0, 2.0))
        )
        return [weighted, worst, strongest, chosen, largest,
                adjustments, corrected]

    def predict_features(self, data):
        et = self.et.predict_proba(data["tree"])
        et2 = self.et2.predict_proba(data["compact"])
        rf = self.rf.predict_proba(data["tree"])
        hist = self.hist.predict_proba(data["tree"])
        svm, svm_margin, svm_total = self._svm_features(data["kernel"])
        kr1 = self.kr1.predict(data["kernel"])
        kr2 = self.kr2.predict(data["spatial"])
        kr3 = self.kr3.predict(data["location"])
        kr4 = self.kr4.predict(data["spatial"])
        kp1 = softmax(kr1 * 6.0, axis=1)
        kp2 = softmax(kr2 * 5.0, axis=1)
        kp3 = softmax(kr3 * 6.5, axis=1)
        kp4 = softmax(kr4 * 5.5, axis=1)

        local, global_local = self.neighborhood.predict_features(data)
        forest = (et + et2 + rf) / 3.0
        trees = 0.65 * forest + 0.35 * hist
        kernel = (
            0.24 * kp1 + 0.20 * kp2 + 0.17 * kp3 +
            0.17 * kp4 + 0.22 * svm
        )
        neighborhood = (
            0.30 * local[0] + 0.13 * local[1] +
            0.12 * local[3] + 0.10 * local[4] +
            0.09 * local[32] + 0.11 * local[33] +
            0.15 * local[34]
        )
        blend = 0.41 * trees + 0.24 * kernel + 0.35 * neighborhood
        specialist = self._specialist_features(data, blend)

        primary = [
            et, et2, rf, hist, svm, kp1, kp2,
            forest, trees, kernel, neighborhood, blend,
            kp3, kp4, specialist[-1],
        ]
        candidates = primary + [
            kr1, kr2, kr3, kr4, svm_margin, svm_total,
            et - rf, et2 - et, hist - forest,
            neighborhood - trees, kernel - trees,
            neighborhood - kernel,
            (et + et2) * 0.5,
            np.sqrt(np.maximum(forest * neighborhood, 0.0)),
            np.sqrt(np.maximum(kernel * neighborhood, 0.0)),
            np.sqrt(np.maximum(trees * kernel, 0.0)),
            np.maximum.reduce([trees, kernel, neighborhood]),
            np.minimum.reduce([trees, kernel, neighborhood]),
        ]
        candidates.extend(specialist[:-1])
        candidates.extend(local)

        global_values = list(global_local)
        for prob in [
            et, et2, rf, hist, svm, kp1, kp2, kp3, kp4,
            forest, trees, kernel, neighborhood, blend,
            local[0], local[3], local[4], local[32],
            local[33], local[34], specialist[-1],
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
        for prob in [
            et, et2, rf, hist, svm, kp1, kp2, kp3, kp4,
            local[0], local[3], local[4], local[32],
            local[33], local[34],
        ]:
            votes += (prob == prob.max(axis=1, keepdims=True))
        candidates.append(votes)

        for prob in [
            blend, trees, kernel, neighborhood, local[0],
            local[33], local[34],
        ]:
            first = prob.max(axis=1, keepdims=True)
            second = np.partition(prob, -2, axis=1)[:, -2:-1]
            rival = np.where(prob == first, second, first)
            candidates.append(prob - rival)
            candidates.append(
                np.log((prob + 0.005) / (rival + 0.005))
            )

        pair = data["pair"]
        global_values.extend([
            pair[:, 0], pair[:, 1], pair[:, 2],
            pair[:, 3], pair[:, 4], pair[:, 5],
            pair[:, 6], pair[:, 7], pair[:, 8],
            pair[:, 14], pair[:, 15], pair[:, 16],
            pair[:, 17], pair[:, 19], pair[:, 20],
            np.sum(trees * neighborhood, axis=1),
            np.sum(kernel * neighborhood, axis=1),
            np.sum(kernel * trees, axis=1),
            np.sum(blend * blend, axis=1),
        ])

        n = len(et)
        class_ids = np.broadcast_to(_CLASSES[None, :], (n, 7))
        candidates.append(class_ids)
        for c in range(7):
            candidates.append((class_ids == c).astype(np.float64))

        candidate_features = np.stack(candidates, axis=2)
        shared = np.column_stack(global_values)
        shared = np.broadcast_to(
            shared[:, None, :], (n, 7, shared.shape[1])
        )
        features = np.concatenate(
            [candidate_features, shared], axis=2
        )
        return np.ascontiguousarray(
            features, dtype=np.float32
        ), blend, candidate_features.shape[2]


def _pairwise_meta_features(features, left, right, individual_count):
    rows = np.arange(len(features))
    a = features[rows, left]
    b = features[rows, right]
    individual = min(individual_count, 122)
    difference = a[:, :individual] - b[:, :individual]
    base_a = a[:, :38]
    base_b = b[:, :38]
    ratios = np.log(
        (np.maximum(a[:, :15], 0.0) + 0.005) /
        (np.maximum(b[:, :15], 0.0) + 0.005)
    )
    shared = a[:, individual_count:]
    return np.ascontiguousarray(
        np.column_stack([
            difference, base_a, base_b, ratios,
            left, right, _EYE[left], _EYE[right],
            shared[:, :28], shared[:, -19:],
        ]), dtype=np.float32
    )


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.thread_limit = _get_threadpool_controller().limit(limits=1)
        seed = int(seed)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        data = _features(X_train)
        self.grid = _GridDistances().fit(data["pair"])

        folds = StratifiedKFold(
            n_splits=6, shuffle=True, random_state=seed
        )
        oof = None
        oof_blend = np.empty((len(y), 7), dtype=np.float64)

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
                values, blend, individual_count = model.predict_features(
                    validation
                )
                if oof is None:
                    oof = np.empty(
                        (len(y), 7, values.shape[2]), dtype=np.float32
                    )
                    self.individual_count = individual_count
                oof[ids] = values
                oof_blend[ids] = blend
            del model, train

        meta_X = oof.reshape(len(y) * 7, -1)
        meta_y = (y[:, None] == _CLASSES[None, :]).astype(
            np.int32
        ).reshape(-1)

        self.meta1 = HistGradientBoostingClassifier(
            max_iter=155,
            learning_rate=0.052,
            max_leaf_nodes=13,
            min_samples_leaf=48,
            l2_regularization=3.5,
            max_bins=160,
            max_features=0.78,
            early_stopping=False,
            random_state=seed + 21001,
        )
        self.meta2 = HistGradientBoostingClassifier(
            max_iter=205,
            learning_rate=0.042,
            max_leaf_nodes=8,
            min_samples_leaf=65,
            l2_regularization=4.5,
            max_bins=128,
            max_features=0.60,
            early_stopping=False,
            random_state=seed + 21002,
        )
        self.meta3 = HistGradientBoostingClassifier(
            max_iter=130,
            learning_rate=0.055,
            max_leaf_nodes=19,
            min_samples_leaf=50,
            l2_regularization=5.0,
            max_bins=192,
            max_features=0.48,
            early_stopping=False,
            random_state=seed + 21003,
        )
        self.meta1.fit(meta_X, meta_y)
        self.meta2.fit(meta_X, meta_y)
        self.meta3.fit(meta_X, meta_y)

        rivals = oof_blend.copy()
        rivals[np.arange(len(y)), y] = -1.0
        rivals = np.argsort(-rivals, axis=1, kind="stable")[:, :3]

        pair_parts = []
        pair_targets = []
        pair_weights = []
        for rank, weight in enumerate([1.0, 0.42, 0.18]):
            rival = rivals[:, rank]
            for left, right, target in (
                (y, rival, 1), (rival, y, 0)
            ):
                pair_parts.append(_pairwise_meta_features(
                    oof, left, right, self.individual_count
                ))
                pair_targets.append(
                    np.full(len(y), target, dtype=np.int32)
                )
                pair_weights.append(
                    np.full(len(y), weight, dtype=np.float64)
                )

        pair_X = np.concatenate(pair_parts, axis=0)
        pair_y = np.concatenate(pair_targets)
        sample_weight = np.concatenate(pair_weights)
        del pair_parts, pair_targets, pair_weights

        self.ranker = HistGradientBoostingClassifier(
            max_iter=160,
            learning_rate=0.05,
            max_leaf_nodes=9,
            min_samples_leaf=70,
            l2_regularization=6.0,
            max_bins=160,
            max_features=0.65,
            early_stopping=False,
            random_state=seed + 22001,
        )
        self.ranker.fit(pair_X, pair_y, sample_weight=sample_weight)
        del pair_X, pair_y, sample_weight, meta_X, meta_y, oof

        self.model = _BaseModels(
            self.grid, seed + 31001, final=True
        ).fit(data, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        result = np.empty(len(X), dtype=np.int64)

        for start in range(0, len(X), 192):
            stop = min(start + 192, len(X))
            data = _features(X[start:stop])
            features, blend, _ = self.model.predict_features(data)
            flat = features.reshape((stop - start) * 7, -1)
            score1 = self.meta1.decision_function(flat)
            score2 = self.meta2.decision_function(flat)
            score3 = self.meta3.decision_function(flat)
            score = (
                0.43 * score1 + 0.37 * score2 + 0.20 * score3
            ).reshape(stop - start, 7)
            score += 0.11 * np.log(np.maximum(blend, 1e-6))

            order = np.argsort(-score, axis=1, kind="stable")
            first = order[:, 0]
            second = order[:, 1]
            rows = np.arange(len(first))

            forward = _pairwise_meta_features(
                features, first, second, self.individual_count
            )
            reverse = _pairwise_meta_features(
                features, second, first, self.individual_count
            )
            comparison = self.ranker.decision_function(
                np.concatenate([forward, reverse], axis=0)
            )
            pair_margin = 0.5 * (
                comparison[:len(first)] - comparison[len(first):]
            )
            margin = score[rows, first] - score[rows, second]
            final_margin = 0.76 * margin + 0.48 * pair_margin
            result[start:stop] = np.where(
                final_margin >= 0.0, first, second
            )
        return result
