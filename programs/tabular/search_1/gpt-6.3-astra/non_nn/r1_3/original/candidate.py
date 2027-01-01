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
from sklearn.utils.parallel import _get_threadpool_controller


_NCLASS = 7
_EYE = np.eye(_NCLASS, dtype=np.float64)


def _features(X):
    x = np.asarray(X, dtype=np.float64)
    e, a, s, h, v, r, l9, l12, l3, f = x[:, :10].T
    w = np.argmax(x[:, 10:14], axis=1)
    soil = np.argmax(x[:, 14:54], axis=1)

    az = np.deg2rad(a)
    sl = np.deg2rad(s)
    north = np.cos(az)
    east = np.sin(az)
    ns = north * np.sin(sl)
    es = east * np.sin(sl)
    water = e - v
    hyd = np.hypot(h, v)
    sun = (l9 + l12 + l3) / 3.0
    sunrange = np.maximum.reduce([l9, l12, l3]) - np.minimum.reduce(
        [l9, l12, l3]
    )

    terrain = np.column_stack([
        north, east, ns, es, north * s, east * s,
        water, e + v, hyd, np.abs(v),
        np.arctan2(v, h + 1.0),
        l9 - l3, l12 - l9, l12 - l3, sun, sunrange,
        r + f, r - f, np.abs(r - f),
        r + h, r - h, f + h, f - h,
        np.minimum(r, f), np.maximum(r, f),
        np.minimum(h, np.minimum(r, f)),
        (r + f + h) / 3.0,
        r / (f + 100.0), h / (r + 100.0),
        h / (f + 100.0),
        e - 0.2 * h, e + 0.2 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        w, soil,
    ])

    raw = np.column_stack([x, water, ns, es, hyd, soil, w])
    rich = np.column_stack([x, terrain])
    geo = np.column_stack([
        e, h, v, r, f, water, hyd,
        r + f, r - f, r + h, r - h, f + h, f - h,
        np.abs(r - f), e - 0.2 * h, e + 0.2 * h,
        e - 0.05 * r, e + 0.05 * r,
        e - 0.05 * f, e + 0.05 * f,
        ns, es, s, l9, l12, l3,
        w, soil, x[:, 10:54],
    ])

    spatial = np.column_stack([
        e / 0.28, r, f, h, v / 0.42, w * 18000.0,
    ])
    mixed = np.column_stack([
        e / 0.22, r, f, h * 1.25, v * 3.5,
        ns * 460.0, es * 460.0, s * 5.0,
        (l9 - l3) * 0.45, w * 18000.0,
    ])
    kernel_geo = np.column_stack([
        e / 68.0, r / 290.0, f / 290.0,
        h / 205.0, v / 65.0, water / 120.0,
    ])
    kernel_terrain = np.column_stack([
        ns / 0.22, es / 0.22, s / 15.0,
        l9 / 65.0, l12 / 65.0, l3 / 65.0,
    ])
    kernel_broad = np.column_stack([
        e / 155.0, r / 1250.0, f / 1250.0,
        h / 420.0, v / 110.0, ns / 0.4, es / 0.4,
    ])

    return {
        "raw": np.ascontiguousarray(raw, dtype=np.float32),
        "rich": np.ascontiguousarray(rich, dtype=np.float32),
        "geo": np.ascontiguousarray(geo, dtype=np.float32),
        "x": x[:, :10].copy(),
        "w": w,
        "soil": soil,
        "ns": ns,
        "es": es,
        "water": water,
        "spatial": np.ascontiguousarray(spatial),
        "mixed": np.ascontiguousarray(mixed),
        "kg": np.ascontiguousarray(kernel_geo),
        "kt": np.ascontiguousarray(kernel_terrain),
        "kb": np.ascontiguousarray(kernel_broad),
    }


def _subset(d, idx):
    return {k: np.ascontiguousarray(v[idx]) for k, v in d.items()}


def _normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-15)


def _forest_predict(model, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.zeros((len(x), _NCLASS), dtype=np.float64)
    for estimator in model.estimators_:
        out += estimator.tree_.predict(x)
    out /= len(model.estimators_)
    return out


class _Kernel:
    def _matrix(self, q, start, stop):
        t = self.train
        g = cdist(q["kg"][start:stop], t["kg"], metric="sqeuclidean")
        a = cdist(q["kt"][start:stop], t["kt"], metric="sqeuclidean")
        b = cdist(q["kb"][start:stop], t["kb"], metric="sqeuclidean")

        different_soil = (
            q["soil"][start:stop, None] != t["soil"][None, :]
        )
        different_wild = (
            q["w"][start:stop, None] != t["w"][None, :]
        )

        k = np.exp(-0.68 * np.sqrt(g))
        k += 0.85 * np.exp(-0.58 * np.sqrt(
            g + 0.75 * a + 2.1 * different_soil
        ))
        k += 0.45 * np.exp(-0.55 * np.sqrt(
            b + 1.65 * different_soil
        ))
        k += 0.22 * np.exp(
            -0.22 * g - 0.12 * a - 0.8 * different_soil
        )
        k *= np.where(different_wild, 0.025, 1.0)
        return k

    def fit(self, d, y):
        self.train = {k: d[k] for k in ("kg", "kt", "kb", "soil", "w")}
        n = len(y)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gram = torch.empty((n, n), dtype=torch.float64, device=device)

        for lo in range(0, n, 256):
            hi = min(lo + 256, n)
            block = self._matrix(d, lo, hi)
            gram[lo:hi].copy_(torch.from_numpy(block))

        self.mean = _EYE[y].mean(axis=0)
        targets = torch.as_tensor(
            _EYE[y] - self.mean, dtype=torch.float64, device=device
        )
        gram.diagonal().add_(0.17)
        factor = torch.linalg.cholesky(gram)
        coef = torch.cholesky_solve(targets, factor)
        self.coef = np.ascontiguousarray(
            coef.cpu().numpy().T, dtype=np.float64
        )
        del gram, factor, targets, coef
        return self

    def predict(self, d):
        n = len(d["w"])
        result = np.empty((n, _NCLASS), dtype=np.float64)
        for lo in range(0, n, 128):
            hi = min(lo + 128, n)
            k = self._matrix(d, lo, hi)
            for c in range(_NCLASS):
                result[lo:hi, c] = (
                    np.sum(k * self.coef[c][None, :], axis=1)
                    + self.mean[c]
                )
        return result


class _Neighborhood:
    def _neighbors(self, q, training=False):
        k = 49 if training else 48
        ds, js = self.spatial_tree.query(
            q["spatial"], k=k, workers=1
        )
        dm, jm = self.mixed_tree.query(
            q["mixed"], k=k, workers=1
        )

        if training:
            rows = np.arange(len(q["w"]))[:, None]
            os = np.argsort(
                np.where(js == rows, np.inf, ds), axis=1, kind="stable"
            )[:, :48]
            om = np.argsort(
                np.where(jm == rows, np.inf, dm), axis=1, kind="stable"
            )[:, :48]
            js = np.take_along_axis(js, os, axis=1)
            jm = np.take_along_axis(jm, om, axis=1)
            ds = np.take_along_axis(ds, os, axis=1)
            dm = np.take_along_axis(dm, om, axis=1)

        j = np.concatenate([js, jm], axis=1)
        order = np.argsort(j, axis=1, kind="stable")
        sorted_j = np.take_along_axis(j, order, axis=1)
        duplicate = np.zeros_like(sorted_j, dtype=bool)
        duplicate[:, 1:] = sorted_j[:, 1:] == sorted_j[:, :-1]
        keep = np.empty_like(duplicate)
        np.put_along_axis(keep, order, ~duplicate, axis=1)

        ranks = np.broadcast_to(
            np.tile(np.arange(48), 2)[None, :], j.shape
        )
        ordering = np.argsort(
            np.where(keep, ranks, 1000), axis=1, kind="stable"
        )[:, :48]
        j = np.take_along_axis(j, ordering, axis=1)
        return j, ds[:, 0], ds[:, 7], dm[:, 0], dm[:, 7]

    def _pair_features(self, q, j, density):
        t = self.train
        x = q["x"]
        z = t["x"][j]
        delta = np.abs(x[:, None, :] - z)
        de, da, ds, dh, dv, dr, d9, d12, d3, df = [
            delta[:, :, i] for i in range(10)
        ]

        da = np.minimum(da, 360.0 - da)
        dn = np.abs(q["ns"][:, None] - t["ns"][j])
        dt = np.abs(q["es"][:, None] - t["es"][j])
        dw = np.abs(q["water"][:, None] - t["water"][j])
        terrain = np.hypot(dn, dt)
        geographical = np.sqrt(
            (de / 0.28) ** 2 + dr ** 2 + df ** 2
            + dh ** 2 + (dv / 0.42) ** 2
        )
        mixed = np.sqrt(
            (de / 0.22) ** 2 + dr ** 2 + df ** 2
            + (1.25 * dh) ** 2 + (3.5 * dv) ** 2
            + (460.0 * terrain) ** 2 + (5.0 * ds) ** 2
        )
        maxdist = np.maximum.reduce([dr, df, dh])
        same_soil = q["soil"][:, None] == t["soil"][j]
        same_wild = q["w"][:, None] == t["w"][j]
        slope_mean = (x[:, None, 2] + z[:, :, 2]) * 0.5
        water_mean = (x[:, None, 3] + z[:, :, 3]) * 0.5

        fields = [
            de, da, ds, dh, dv, dr, df,
            d9, d12, d3, dw, dn, dt, terrain,
            geographical, mixed, maxdist,
            np.hypot(dr, df),
            np.minimum(dr, df),
            np.abs(dr - df),
            de / (maxdist + 30.0),
            dw / (dh + 30.0),
            (dv + de) / (geographical + 30.0),
            same_soil, same_wild,
            slope_mean, water_mean,
            np.minimum(x[:, None, 3], z[:, :, 3]),
            np.abs(x[:, None, 4] + z[:, :, 4]) * 0.5,
            geographical / (density[1][:, None] + 20.0),
            mixed / (density[3][:, None] + 20.0),
        ]
        features = np.column_stack([a.ravel() for a in fields])
        return np.asarray(features, dtype=np.float32), geographical, mixed

    def fit(self, d, y, seed):
        self.train = {
            k: d[k] for k in (
                "x", "ns", "es", "water", "soil", "w",
                "spatial", "mixed"
            )
        }
        self.y = y
        self.spatial_tree = cKDTree(d["spatial"], leafsize=24)
        self.mixed_tree = cKDTree(d["mixed"], leafsize=24)

        features = []
        targets = []
        select = np.array([
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
            13, 15, 18, 21, 25, 30, 36, 42, 47
        ])

        j, d1, d8, m1, m8 = self._neighbors(d, training=True)
        j = j[:, select]
        for lo in range(0, len(y), 512):
            hi = min(len(y), lo + 512)
            sub = _subset(self.train, slice(lo, hi))
            density = (d1[lo:hi], d8[lo:hi], m1[lo:hi], m8[lo:hi])
            p, _, _ = self._pair_features(sub, j[lo:hi], density)
            features.append(p)
            targets.append(
                (y[lo:hi, None] == y[j[lo:hi]]).ravel().astype(np.int32)
            )

        self.pair_model = HistGradientBoostingClassifier(
            max_iter=145,
            learning_rate=0.085,
            max_leaf_nodes=23,
            min_samples_leaf=90,
            l2_regularization=3.0,
            max_bins=192,
            early_stopping=False,
            random_state=seed,
        )
        self.pair_model.fit(
            np.concatenate(features, axis=0), np.concatenate(targets)
        )
        return self

    def predict(self, d):
        results = []
        for lo in range(0, len(d["w"]), 256):
            hi = min(lo + 256, len(d["w"]))
            q = _subset(d, slice(lo, hi))
            j, d1, d8, m1, m8 = self._neighbors(q)
            pair, geo, mix = self._pair_features(
                q, j, (d1, d8, m1, m8)
            )
            p = self.pair_model.predict_proba(pair)[:, 1].reshape(j.shape)
            p = np.clip(p, 0.025, 0.995)
            odds = p / (1.0 - p)
            labels = self.y[j]
            n = len(j)
            codes = labels + _NCLASS * np.arange(n)[:, None]

            def votes(weight):
                vals = np.bincount(
                    codes.ravel(), weights=weight.ravel(),
                    minlength=n * _NCLASS
                ).reshape(n, _NCLASS)
                return _normalize(vals)

            def closest(distance):
                vals = np.full((n, _NCLASS), np.inf, dtype=np.float64)
                np.minimum.at(vals.ravel(), codes.ravel(), distance.ravel())
                return vals

            soil = q["soil"][:, None] == self.train["soil"][j]
            sg = np.maximum(d8[:, None], 60.0)
            sm = np.maximum(m8[:, None], 60.0)
            geo_close = closest(geo)
            mix_close = closest(mix)
            best = 1.0 - closest(1.0 - p)
            best[~np.isfinite(best)] = 0.0

            weighted_geo = 1.0 / (geo + 28.0)
            weighted_mix = 1.0 / (mix + 28.0)
            vote_list = [
                votes(weighted_geo ** 2.3),
                votes(weighted_mix ** 2.3),
                votes(np.exp(-2.4 * geo / sg)),
                votes(np.exp(-2.4 * mix / sm)),
                votes(weighted_mix ** 1.8 * (1.0 + 3.5 * soil)),
                votes(odds ** 1.6),
                votes(odds ** 3.2),
                votes(odds ** 2.0 * weighted_geo),
                votes(np.exp(12.0 * p)),
                votes(np.ones_like(p)),
                1.0 / (1.0 + geo_close / (d1[:, None] + 25.0)),
                1.0 / (1.0 + mix_close / (m1[:, None] + 25.0)),
                np.exp(-geo_close / 240.0),
                np.exp(-mix_close / 280.0),
                best,
            ]
            results.append(np.stack(vote_list, axis=2))
        return np.concatenate(results, axis=0)


class _Base:
    def fit(self, d, y, seed, final=False):
        self.forests = []
        multiplier = 1.45 if final else 1.0
        settings = [
            ("raw", ExtraTreesClassifier, 400, 0.32, 1, "gini"),
            ("rich", ExtraTreesClassifier, 480, 0.35, 1, "entropy"),
            ("geo", ExtraTreesClassifier, 400, 0.48, 1, "gini"),
            ("rich", RandomForestClassifier, 390, 0.32, 1, "gini"),
            ("raw", RandomForestClassifier, 280, 0.24, 1, "entropy"),
        ]
        for i, (key, cls, count, fraction, leaf, criterion) in enumerate(
            settings
        ):
            model = cls(
                n_estimators=int(count * multiplier),
                max_features=fraction,
                min_samples_leaf=leaf,
                criterion=criterion,
                n_jobs=1,
                random_state=seed + 31 * i,
            )
            model.fit(d[key], y)
            self.forests.append((key, model))

        self.boosters = []
        for i, (key, iterations, leaves, rate, leaf, reg) in enumerate([
            ("rich", 335, 31, 0.095, 12, 0.45),
            ("geo", 280, 47, 0.09, 8, 0.65),
        ]):
            model = HistGradientBoostingClassifier(
                max_iter=iterations,
                learning_rate=rate,
                max_leaf_nodes=leaves,
                min_samples_leaf=leaf,
                l2_regularization=reg,
                max_bins=255,
                early_stopping=False,
                random_state=seed + 211 + i,
            )
            model.fit(d[key], y)
            self.boosters.append((key, model))

        self.neighborhood = _Neighborhood().fit(d, y, seed + 317)
        self.kernel = _Kernel().fit(d, y)
        return self

    def predict(self, d):
        scores = []
        for key, model in self.forests:
            scores.append(_forest_predict(model, d[key]))
        for key, model in self.boosters:
            scores.append(model.predict_proba(d[key]))
        kernel = self.kernel.predict(d)
        scores.append(kernel)
        scores.append(_normalize(np.maximum(kernel, 0.0) + 0.005))
        local = self.neighborhood.predict(d)
        return np.stack(scores, axis=2), local


def _meta_features(base, local, d):
    n = len(base)
    forests = base[:, :, :5]
    boosted = base[:, :, 5:7]
    forest_avg = forests.mean(axis=2)
    boosted_avg = boosted.mean(axis=2)
    local_avg = local[:, :, :9].mean(axis=2)
    kernel = base[:, :, 8]
    blend = (
        0.43 * forest_avg
        + 0.24 * boosted_avg
        + 0.19 * local_avg
        + 0.14 * kernel
    )

    pieces = [base, local]
    aggregates = [
        forest_avg, boosted_avg, local_avg, blend,
        forests.std(axis=2), boosted.std(axis=2),
        local[:, :, :9].std(axis=2),
        forests.min(axis=2), forests.max(axis=2),
        np.abs(forest_avg - boosted_avg),
        np.abs(forest_avg - local_avg),
        np.abs(forest_avg - kernel),
        forest_avg * local_avg,
        forest_avg * boosted_avg,
    ]
    pieces.append(np.stack(aggregates, axis=2))

    comparison = np.concatenate([
        base[:, :, :8],
        local[:, :, [0, 1, 5, 6, 8, 14]],
        np.stack([forest_avg, boosted_avg, local_avg, blend], axis=2),
    ], axis=2)

    top_two = np.partition(comparison, -2, axis=1)[:, -2:, :]
    largest = top_two[:, 1:2, :]
    second = top_two[:, 0:1, :]
    other = np.where(comparison == largest, second, largest)
    pieces.append(comparison - other)
    pieces.append(
        np.log(np.maximum(comparison, 0.0) + 0.012)
        - np.log(np.maximum(other, 0.0) + 0.012)
    )

    global_fields = []
    for prob in (forest_avg, boosted_avg, local_avg, kernel, blend):
        ordered = np.sort(prob, axis=1)
        global_fields.extend([
            ordered[:, -1],
            ordered[:, -1] - ordered[:, -2],
            -np.sum(prob * np.log(prob + 1e-12), axis=1),
        ])

    global_fields.extend([
        d["x"][:, 0],
        d["x"][:, 2],
        d["x"][:, 3],
        d["x"][:, 4],
        d["w"],
        d["soil"],
    ])
    global_data = np.column_stack(global_fields)
    pieces.append(np.broadcast_to(
        global_data[:, None, :], (n, _NCLASS, global_data.shape[1])
    ))
    pieces.append(np.broadcast_to(
        _EYE[None, :, :], (n, _NCLASS, _NCLASS)
    ))

    winner = np.argmax(blend, axis=1)
    second_winner = np.argsort(blend, axis=1)[:, -2]
    competitor = np.where(
        np.arange(_NCLASS)[None, :] == winner[:, None],
        second_winner[:, None], winner[:, None]
    )
    pieces.append(_EYE[competitor])
    features = np.concatenate(pieces, axis=2)
    return np.ascontiguousarray(
        features.reshape(n * _NCLASS, -1), dtype=np.float32
    ), blend


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self._controller = _get_threadpool_controller()
        with self._controller.limit(limits=1):
            y = np.asarray(y_train, dtype=np.int64).reshape(-1)
            d = _features(X_train)
            n = len(y)
            seed = int(seed)
            oof_base = np.empty((n, _NCLASS, 9), dtype=np.float64)
            oof_local = np.empty((n, _NCLASS, 15), dtype=np.float64)

            splitter = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=seed
            )
            for fold, (train_idx, valid_idx) in enumerate(
                splitter.split(np.zeros(n), y)
            ):
                train = _subset(d, train_idx)
                valid = _subset(d, valid_idx)
                model = _Base().fit(
                    train, y[train_idx], seed + 1009 * (fold + 1)
                )
                b, l = model.predict(valid)
                oof_base[valid_idx] = b
                oof_local[valid_idx] = l
                del model, train, valid, b, l

            meta_x, _ = _meta_features(oof_base, oof_local, d)
            meta_y = _EYE[y].reshape(-1).astype(np.int32)
            self.meta_models = []
            rng = np.random.default_rng(seed + 5317)

            for i, (leaves, iterations, rate, leaf, reg, fraction) in enumerate([
                (9, 155, 0.055, 85, 8.0, 1.0),
                (15, 135, 0.055, 75, 10.0, 0.90),
                (7, 190, 0.05, 105, 6.0, 0.92),
                (12, 150, 0.05, 80, 9.0, 0.88),
            ]):
                if fraction == 1.0:
                    idx = np.arange(n * _NCLASS)
                else:
                    rows = rng.choice(
                        n, size=int(n * fraction), replace=False
                    )
                    idx = (
                        rows[:, None] * _NCLASS
                        + np.arange(_NCLASS)[None, :]
                    ).ravel()

                model = HistGradientBoostingClassifier(
                    max_iter=iterations,
                    learning_rate=rate,
                    max_leaf_nodes=leaves,
                    min_samples_leaf=leaf,
                    l2_regularization=reg,
                    max_bins=192,
                    early_stopping=False,
                    random_state=seed + 701 + i,
                )
                model.fit(meta_x[idx], meta_y[idx])
                self.meta_models.append(model)

            del meta_x, meta_y, oof_base, oof_local
            self.base = _Base().fit(d, y, seed + 7919, final=True)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        with self._controller.limit(limits=1):
            d = _features(X)
            base, local = self.base.predict(d)
            meta_x, blend = _meta_features(base, local, d)
            prob = np.zeros((len(X), _NCLASS), dtype=np.float64)
            for model in self.meta_models:
                prob += model.predict_proba(meta_x)[:, 1].reshape(
                    len(X), _NCLASS
                )
            prob = _normalize(prob)
            result = 0.92 * prob + 0.08 * blend
            return np.argmax(result, axis=1).astype(np.int64)
