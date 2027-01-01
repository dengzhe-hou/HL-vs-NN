import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float64)
        elevation, aspect, slope, water, vertical, road = x[:, :6].T
        fire = x[:, 9]
        aspect = np.deg2rad(aspect)
        tilt = np.deg2rad(slope)
        north = np.cos(aspect) * np.sin(tilt)
        east = np.sin(aspect) * np.sin(tilt)
        soil = x[:, 14:54].argmax(1)
        wild = x[:, 10:14].argmax(1)
        tree = np.column_stack((
            x, north, east, elevation - vertical, np.hypot(water, vertical),
            vertical / (water + 30), road - fire, road + fire,
            road - water, fire - water, soil, wild,
            x[:, 6] - x[:, 8], x[:, 7] - x[:, 6]
        )).astype(np.float32)
        loc = np.column_stack((elevation, water, vertical, road, fire))
        topo = np.column_stack((north, east, slope, x[:, 6:9]))
        groups = (
            loc / [105, 165, 62, 450, 450],
            topo / [0.23, 0.23, 17, 95, 95, 110],
            np.column_stack((elevation, elevation - vertical, water, road, fire))
            / [44, 70, 130, 165, 165],
            wild, soil
        )
        return tree, tuple(torch.as_tensor(np.ascontiguousarray(g), device="cuda")
                           for g in groups)

    @staticmethod
    def _take(groups, ids):
        return tuple(g[ids] for g in groups)

    @staticmethod
    def _dist(a, b):
        return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square()

    def _kernel(self, a, b, mode):
        wild = (a[3][:, None] != b[3][None, :]).double()
        soil = (a[4][:, None] != b[4][None, :]).double()
        t = self._dist(a[1], b[1])
        if mode == 2:
            d2 = self._dist(a[2], b[2]) + 0.085 * t
            cat = (1 - 0.985 * wild) * (1 - 0.24 * soil)
            d = d2.sqrt()
            return cat * ((1 + d) * torch.exp(-d) * 0.75
                          + 0.25 * torch.exp(-0.45 * d))
        loc = self._dist(a[0], b[0])
        if mode == 0:
            d2 = loc + 0.16 * t
            return (1 - 0.86 * wild) * (1 - 0.39 * soil) * (
                0.65 * torch.exp(-0.78 * d2.sqrt()) + 0.35 * torch.exp(-0.31 * d2)
            )
        d2 = 0.45 * loc + 0.68 * t
        return (1 - 0.70 * wild) * (1 - 0.62 * soil) * (
            0.55 * torch.exp(-0.49 * d2.sqrt()) + 0.45 / (1 + 0.42 * d2)
        )

    def _fit_grid(self, tree):
        # Each bit represents one possible displacement on the 30 m raster,
        # up to rotations and reflections. Two distance fields can support
        # the same displacement even when their nearest landmarks differ.
        radius = 9
        offsets = sorted((i * i + j * j, i, j)
                         for i in range(radius + 1) for j in range(i + 1)
                         if i * i + j * j <= radius * radius)
        self.lengths = np.array([30 * np.sqrt(v[0]) for v in offsets] + [360.0])
        self.delta = radius * 30 + 1
        data = np.rint(tree[:, [3, 5, 9]]).astype(np.int32)
        maximum = int(data.max()) + 1
        axis = np.arange(maximum // 30 + 3)
        u, v = np.tril_indices(len(axis))
        base = 30 * np.hypot(u, v)
        grids = []
        for bias in (0.000001, 0.500001):
            values = (base + bias).astype(np.int32)
            grids.append((np.isin(data, np.unique(values)).mean(), bias, values))
        _, bias, values = max(grids, key=lambda item: item[0])
        keep = np.isin(values, np.unique(data))
        u, v, values = u[keep], v[keep], values[keep]
        width = 2 * self.delta + 1
        self.grid = np.zeros((maximum, width), dtype=np.uint64)
        flat = self.grid.ravel()
        for bit, (_, i, j) in enumerate(offsets):
            directions = {(sx * a, sy * b) for a, b in ((i, j), (j, i))
                          for sx in (-1, 1) for sy in (-1, 1)}
            keys = []
            for dx, dy in directions:
                end = (30 * np.hypot(u + dx, v + dy) + bias).astype(np.int32)
                keys.append(values * width + self.delta + end - values)
            flat[np.unique(np.concatenate(keys))] |= np.uint64(1 << bit)

    def _mask(self, ref, query):
        start = np.rint(ref).astype(np.int32)
        diff = np.rint(query).astype(np.int32) - start
        ok = (start >= 0) & (start < len(self.grid)) & (np.abs(diff) <= self.delta)
        return np.where(ok, self.grid[np.clip(start, 0, len(self.grid) - 1),
                                      np.clip(diff + self.delta, 0, 2 * self.delta)], 0)

    def _length(self, mask):
        lowest = mask & (~mask + np.uint64(1))
        index = np.frexp(lowest.astype(np.float64))[1] - 1
        return self.lengths[index]

    def _neighbor_features(self, tree, ids):
        ref = self.tree_train[ids]
        q = tree[:, None, :]
        water, road, fire = (self._mask(ref[:, :, col], q[:, :, col])
                             for col in (3, 5, 9))
        shared = self._length(road & fire)
        triple = self._length(road & fire & water)
        diff = np.abs(ref[:, :, :10] - q[:, :, :10])
        horizontal = diff[:, :, [3, 5, 9]].max(2)
        height = diff[:, :, 0]
        tilt = np.maximum(ref[:, :, 2], q[:, :, 2])
        height_dist = height / (0.16 + np.tan(np.deg2rad(np.minimum(tilt, 70))))
        terrain = np.hypot(ref[:, :, 54] - q[:, :, 54], ref[:, :, 55] - q[:, :, 55])
        soil_diff = ref[:, :, 63] != q[:, :, 63]
        wild_diff = ref[:, :, 64] != q[:, :, 64]
        base = np.maximum(horizontal, 0.80 * height_dist)
        physical = np.maximum(base, np.minimum(shared, base + 95))
        physical += 0.28 * np.maximum(0, np.minimum(triple, physical + 95) - physical)
        cost = physical + 65 * terrain + 16 * soil_diff + 1500 * wild_diff
        continuous = (np.sqrt((diff[:, :, 5] ** 2 + diff[:, :, 9] ** 2)
                              + (1.8 * height) ** 2 + (0.72 * diff[:, :, 3]) ** 2
                              + (1.3 * diff[:, :, 4]) ** 2)
                      + 100 * terrain + 35 * soil_diff + 1500 * wild_diff)
        labels = self.y[ids]
        columns = []
        for metric in (cost, continuous):
            weight = (25 + metric) ** -2.7
            total = weight.sum(1)
            for c in range(7):
                same = labels == c
                nearest = np.partition(np.where(same, metric, 4000.0), 2, axis=1)[:, :3]
                columns.extend((nearest.min(1), nearest.mean(1),
                                (weight * same).sum(1) / total))
        return np.column_stack(columns).astype(np.float32)

    def _neighbors(self, tree, groups, indices):
        ref = self._take(self.groups, indices)
        pieces = []
        for start in range(0, len(tree), 96):
            sl = slice(start, start + 96)
            a = self._take(groups, sl)
            d = self._dist(a[2], ref[2]) + 0.09 * self._dist(a[1], ref[1])
            d += 120 * (a[3][:, None] != ref[3][None, :]).double()
            d += 0.35 * (a[4][:, None] != ref[4][None, :]).double()
            d += indices[None, :] * 1e-12
            ix = indices[d.topk(min(128, len(indices)), largest=False).indices]
            pieces.append(self._neighbor_features(tree[sl], ix.cpu().numpy()))
        return np.concatenate(pieces)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.y = np.asarray(y_train, dtype=np.int64)
        tree, self.groups = self._features(X_train)
        self.tree_train = tree
        self._fit_grid(tree)
        n = len(tree)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [(torch.as_tensor(tr, device="cuda"), torch.as_tensor(va, device="cuda"))
                 for tr, va in cv.split(tree, self.y)]
        targets = torch.as_tensor(np.eye(7)[self.y], device="cuda")
        self.alpha = []
        kernel_oof = np.empty((n, 3, 7), dtype=np.float32)
        for mode, ridge in enumerate((0.032, 0.05, 0.018)):
            gram = torch.empty((n, n), dtype=torch.float64, device="cuda")
            for start in range(0, n, 192):
                sl = slice(start, start + 192)
                gram[sl] = self._kernel(self._take(self.groups, sl), self.groups, mode)
            gram.diagonal().add_(ridge)
            for tr, va in folds:
                sub = gram[tr[:, None], tr]
                factor = torch.linalg.cholesky(sub)
                del sub
                coef = torch.cholesky_solve(targets[tr], factor)
                kernel_oof[va.cpu().numpy(), mode] = (gram[va[:, None], tr] @ coef).cpu().numpy()
                del factor
            factor = torch.linalg.cholesky(gram)
            self.alpha.append(torch.cholesky_solve(targets, factor))
            del gram, factor

        neighbors = np.empty((n, 42), dtype=np.float32)
        for tr, va in folds:
            rows = va.cpu().numpy()
            neighbors[rows] = self._neighbors(tree[rows], self._take(self.groups, va), tr)
        self.all_ids = torch.arange(n, device="cuda")
        meta = self._meta(tree, neighbors, kernel_oof)
        self.model = HistGradientBoostingClassifier(
            learning_rate=0.045, max_iter=310, max_leaf_nodes=15,
            min_samples_leaf=24, l2_regularization=4.0,
            early_stopping=False, random_state=seed
        ).fit(meta, self.y)
        return self

    @staticmethod
    def _meta(tree, neighbors, kernels):
        return np.column_stack((tree, neighbors, kernels.reshape(len(tree), 21),
                                kernels.mean(1)))

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return np.empty(0, dtype=np.int64)
        tree, groups = self._features(X)
        neighbors = self._neighbors(tree, groups, self.all_ids)
        kernels = np.empty((len(tree), 3, 7), dtype=np.float32)
        for start in range(0, len(tree), 64):
            sl = slice(start, start + 64)
            rows = self._take(groups, sl)
            for mode in range(3):
                k = self._kernel(rows, self.groups, mode)
                for c in range(7):
                    kernels[sl, mode, c] = (k * self.alpha[mode][:, c]).sum(1).cpu().numpy()
        prob = self.model.predict_proba(self._meta(tree, neighbors, kernels))
        scores = 0.74 * prob + 0.26 * kernels.mean(1)
        return scores.argmax(1).astype(np.int64)
