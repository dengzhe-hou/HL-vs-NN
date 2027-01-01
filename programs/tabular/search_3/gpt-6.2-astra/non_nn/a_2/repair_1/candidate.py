import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    @staticmethod
    def _make_grid(values):
        limit = int(np.ceil(values.max() / 30.0)) + 2
        u, v = np.triu_indices(limit + 1)
        radii = 30.0 * np.sqrt(u.astype(np.float64) ** 2 + v.astype(np.float64) ** 2)
        observed, counts = np.unique(values.astype(np.int32), return_counts=True)
        best = -1
        for offset in (0.5, 0.0):
            bins = np.floor(radii + offset).astype(np.int32)
            hits = np.isin(observed, bins)
            coverage = counts[hits].sum()
            if coverage > best:
                best = coverage
                chosen = bins
        order = np.lexsort((u, np.abs(radii - chosen), chosen))
        bins, first, multiplicity = np.unique(
            chosen[order], return_index=True, return_counts=True)
        size = bins[-1] + 1
        table = np.zeros((size, 3), dtype=np.float64)
        picked = order[first]
        table[bins, 0] = 30.0 * u[picked]
        table[bins, 1] = 30.0 * v[picked]
        table[bins, 2] = multiplicity
        return table

    def _features(self, X):
        x = np.asarray(X, dtype=np.float32)
        h, aspect, slope, water, drop, road, am, noon, pm, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        grade = np.tan(np.deg2rad(np.clip(slope, 0, 85)))
        east = grade * np.sin(angle)
        north = grade * np.cos(angle)
        soil = np.argmax(x[:, 14:54], axis=1)
        wild = np.argmax(x[:, 10:14], axis=1)
        extra = np.column_stack((
            h - drop, np.hypot(water, drop), drop / (water + 10),
            east, north, np.sin(angle), np.cos(angle),
            fire + road, fire - road, np.minimum(fire, road),
            fire + water, road + water, fire - water, road - water,
            am - pm, am + pm, noon - (am + pm) * .5, soil, wild
        ))
        grids = []
        for dist in (fire, road, water):
            ids = dist.astype(np.int64)
            g = self.grid_[ids.clip(0, len(self.grid_) - 1)].copy()
            g[(ids < 0) | (ids >= len(self.grid_))] = 0
            grids.append(g)
        trees = np.ascontiguousarray(np.column_stack((x, extra, *grids)), dtype=np.float32)
        terrain = np.column_stack((
            h / 160, (h - drop) / 280, water / 240, drop / 90,
            road / 950, fire / 900, east / .40, north / .40, slope / 30
        ))
        spatial = np.column_stack((
            h / 115, water / 330, drop / 140, road / 480, fire / 480,
            east / .85, north / .85
        ))
        coords = np.column_stack((h / 70, road / 200, fire / 200, water / 260,
                                  drop / 140, east / 1.3, north / 1.3))
        return (trees, np.ascontiguousarray(terrain, dtype=np.float64),
                np.ascontiguousarray(spatial, dtype=np.float64),
                np.ascontiguousarray(coords, dtype=np.float64), soil, wild, grids)

    def _neighbors(self, d, detailed):
        k = min(48, d.shape[1] - 1)
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        ds = np.take_along_axis(d, idx, axis=1)
        order = np.argsort(ds, axis=1, kind="stable")
        ds = np.take_along_axis(ds, order, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        labels = self.targets_[idx]
        out = []
        for count in (5, 16, k):
            near = ds[:, :count]
            radius = np.maximum(near[:, -1:], .012)
            weights = np.exp(-near / radius) / np.sqrt(.018 + near)
            out.append((weights[:, :, None] * labels[:, :count]).sum(axis=1)
                       / weights.sum(axis=1, keepdims=True))
        out.append(np.log1p(ds[:, [0, -1]]))
        if detailed:
            for indices in self.groups_:
                near = d[:, indices]
                kth = min(near.shape[1] - 1, 3)
                closest = np.partition(near, kth, axis=1)[:, :kth + 1]
                out.append(np.log1p(np.minimum(closest.min(axis=1), 1000))[:, None])
                out.append(np.log1p(np.minimum(closest.mean(axis=1), 1000))[:, None])
        return np.column_stack(out)

    def _block(self, features, start, stop, training):
        _, terrain, spatial, coords, soil, wild, grids = features
        _, rt, rs, rc, rsoil, rwild, rgrids = self.reference_
        sl = slice(start, stop)
        a = cdist(terrain[sl], rt, "sqeuclidean")
        b = cdist(spatial[sl], rs, "sqeuclidean")
        geo = cdist(coords[sl], rc, "sqeuclidean")
        soil_diff = soil[sl, None] != rsoil
        wild_diff = wild[sl, None] != rwild
        a += 1.25 * soil_diff + 4.0 * wild_diff
        b += .65 * soil_diff + 5.0 * wild_diff
        geo += .33 * soil_diff + 12.0 * wild_diff

        grid_distance = geo.copy()
        for g, ref, scale, cap in zip(grids, rgrids, (165, 210, 170), (9, 5, 2)):
            delta = cdist(g[sl, :2], ref[:, :2], "sqeuclidean") / scale ** 2
            valid = (g[sl, 2:3] == 1) & (ref[:, 2] == 1)
            grid_distance += np.minimum(delta, cap) * valid

        kernel = (.28 * np.exp(-.42 * a) + .14 * np.exp(-.085 * a)
                  + .23 * np.exp(-.72 * b) + .20 * np.exp(-.48 * geo)
                  + .15 * np.exp(-.45 * grid_distance))
        if training:
            rows = np.arange(stop - start)
            for d in (a, b, geo, grid_distance):
                d[rows, start + rows] = np.inf
        local = np.column_stack((
            self._neighbors(a, False), self._neighbors(b, True),
            self._neighbors(geo, True), self._neighbors(grid_distance, True)
        ))
        return kernel, local.astype(np.float32)

    def _ridge(self, matrix):
        n = len(matrix)
        ridge = .055
        matrix.diagonal().add_(ridge)
        # Pair-dependent grid penalties can make the kernel indefinite.
        # Increase the diagonal shift only if factorization fails.
        while True:
            chol, info = torch.linalg.cholesky_ex(matrix)
            if info.item() == 0:
                break
            del chol
            if ridge >= n:
                raise ValueError("Kernel factorization failed after diagonal regularization")
            matrix.diagonal().add_(ridge)
            ridge *= 2

        y = torch.as_tensor(self.targets_, dtype=matrix.dtype, device=matrix.device)
        alpha = torch.cholesky_solve(y, chol)
        inverse_diag = torch.empty(n, device=matrix.device, dtype=matrix.dtype)
        for start in range(0, n, 256):
            stop = min(n, start + 256)
            width = stop - start
            rhs = matrix.new_zeros((n, width))
            idx = torch.arange(width, device=matrix.device)
            rhs[start + idx, idx] = 1
            cols = torch.linalg.solve_triangular(chol[start:, start:], rhs[start:], upper=False)
            inverse_diag[start:stop] = cols.square().sum(dim=0)
        self.alpha_ = alpha.cpu().numpy().copy()
        return (y - alpha / inverse_diag[:, None]).cpu().numpy().astype(np.float32)

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1), torch.inference_mode():
            torch.set_num_threads(1)
            x = np.asarray(X_train, dtype=np.float32)
            self.grid_ = self._make_grid(x[:, [5, 9, 3]].ravel())
            features = self._features(x)
            self.reference_ = features
            trees = features[0]
            self.classes_, y = np.unique(y_train, return_inverse=True)
            self.targets_ = np.eye(len(self.classes_), dtype=np.float32)[y]
            self.groups_ = [np.flatnonzero(y == i) for i in range(len(self.classes_))]
            n = len(trees)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            matrix = torch.empty((n, n), dtype=torch.float64, device=device)
            parts = []
            for start in range(0, n, 80):
                stop = min(start + 80, n)
                kernel, local = self._block(features, start, stop, True)
                matrix[start:stop].copy_(torch.from_numpy(kernel))
                parts.append(local)
            ridge = self._ridge(matrix)
            del matrix
            self.base_ = HistGradientBoostingClassifier(
                max_iter=520, learning_rate=.055, max_leaf_nodes=29,
                min_samples_leaf=12, l2_regularization=1.7,
                early_stopping=False, random_state=seed)
            self.base_.fit(trees, y)
            self.forest_ = ExtraTreesClassifier(
                n_estimators=480, max_features=.72, min_samples_leaf=1,
                n_jobs=1, random_state=seed)
            self.forest_.fit(trees, y)
            augmented = np.column_stack((trees, np.concatenate(parts), ridge))
            self.local_ = HistGradientBoostingClassifier(
                max_iter=240, learning_rate=.04, max_leaf_nodes=16,
                min_samples_leaf=26, l2_regularization=5,
                early_stopping=False, random_state=seed)
            self.local_.fit(augmented, y)
        return self

    def predict(self, X):
        if not len(X):
            return np.empty(0, dtype=self.classes_.dtype)
        with _get_threadpool_controller().limit(limits=1):
            features = self._features(X)
            trees = features[0]
            scores = .17 * self.forest_.predict_proba(trees)
            scores += .14 * self.base_.predict_proba(trees)
            local_parts = []
            for start in range(0, len(trees), 80):
                stop = min(start + 80, len(trees))
                kernel, local = self._block(features, start, stop, False)
                ridge = np.einsum("ij,jk->ik", kernel, self.alpha_, optimize=False)
                local_parts.append(np.column_stack((local, ridge.astype(np.float32))))
                prob = np.exp(5.0 * (ridge - ridge.max(axis=1, keepdims=True)))
                scores[start:stop] += .19 * prob / prob.sum(axis=1, keepdims=True)
            augmented = np.column_stack((trees, np.concatenate(local_parts)))
            scores += .50 * self.local_.predict_proba(augmented)
            return self.classes_[np.argmax(scores, axis=1)]
