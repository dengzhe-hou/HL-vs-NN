import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float64)
        elev, aspect, slope, water, vert, road, morning, noon, evening, fire = x[:, :10].T
        angle = np.deg2rad(aspect)
        tilt = np.sin(np.deg2rad(slope))
        north = np.cos(angle) * tilt
        east = np.sin(angle) * tilt
        soil = np.argmax(x[:, 14:54], axis=1)
        wild = np.argmax(x[:, 10:14], axis=1)
        soil = np.where(x[:, 14:54].max(axis=1) > 0, soil, 40)
        wild = np.where(x[:, 10:14].max(axis=1) > 0, wild, 4)
        tree = np.column_stack((
            x, north, east, np.cos(angle), np.sin(angle),
            elev - vert, np.hypot(water, vert), vert / (water + 30),
            road - fire, road + fire, road - water, fire - water,
            np.minimum(road, fire), morning - evening, noon - morning, soil
        )).astype(np.float32)
        loc = np.column_stack((elev / 105, water / 165, vert / 62,
                               road / 450, fire / 450))
        topo = np.column_stack((north / .23, east / .23, slope / 17,
                                morning / 95, noon / 95, evening / 110))
        # Road and fire distances change slowly between adjacent survey cells.
        # Keep their joint position at higher resolution in the spatial models.
        geo = np.column_stack((elev / 36, road / 125, fire / 125))
        groups = tuple(torch.as_tensor(np.ascontiguousarray(v), device="cuda")
                       for v in (loc, topo, geo, wild, soil))
        return tree, groups

    @staticmethod
    def _take(groups, ids):
        return tuple(g[ids] for g in groups)

    @staticmethod
    def _dist(a, b):
        return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square_()

    def _parts(self, a, b):
        loc = self._dist(a[0], b[0])
        terrain = self._dist(a[1], b[1])
        geo = self._dist(a[2], b[2])
        wild = (a[3][:, None] != b[3][None, :]).double()
        soil = (a[4][:, None] != b[4][None, :]).double()
        return loc, terrain, geo, wild, soil

    @staticmethod
    def _kernels(parts):
        loc, terrain, geo, wild, soil = parts
        d = loc + .16 * terrain
        yield ((1 - .86 * wild) * (1 - .39 * soil)
               * (.65 * torch.exp(-.78 * d.sqrt()) + .35 * torch.exp(-.31 * d)))
        d = .45 * loc + .68 * terrain
        yield ((1 - .70 * wild) * (1 - .62 * soil)
               * (.55 * torch.exp(-.49 * d.sqrt()) + .45 / (1 + .42 * d)))
        # A mixture lets observations on opposite soil boundaries still
        # contribute when their geographic signatures nearly coincide.
        d = geo + .70 * loc + .65 * terrain
        yield ((1 - .97 * wild) * (1 - .37 * soil)
               * (.55 * torch.exp(-.59 * d.sqrt()) + .45 / (1 + .36 * d))
               + .18 * (1 - wild) * torch.exp(-.65 * geo.sqrt()))

    @staticmethod
    def _solve(matrix, targets):
        factor = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(targets, factor)

    @staticmethod
    def _neighbors(parts, by_class):
        loc, terrain, geo, wild, soil = parts
        values = []
        for distance in (geo + .18 * loc + .09 * terrain + 160 * wild + .38 * soil,
                         geo * .22 + loc + .42 * terrain + 32 * wild + .9 * soil,
                         geo + 90 * wild):
            for ids in by_class:
                nearest = distance.index_select(1, ids).topk(
                    min(16, len(ids)), largest=False, sorted=True
                ).values
                # Multiple class-conditional radii distinguish isolated matches
                # from several nearby samples that support the same label.
                cols = [nearest[:, 0], nearest[:, :4].mean(1),
                        nearest[:, :16].mean(1)]
                values.extend(cols)
        return torch.stack(values, dim=1).log1p().cpu().numpy().astype(np.float32)

    @staticmethod
    def _boost(seed, meta=False):
        return HistGradientBoostingClassifier(
            max_iter=285 if meta else 420,
            learning_rate=.055 if meta else .075,
            max_leaf_nodes=15 if meta else 31,
            min_samples_leaf=28 if meta else 12,
            l2_regularization=5 if meta else 1.5,
            early_stopping=False, random_state=seed
        )

    @staticmethod
    def _extra(seed, count):
        return ExtraTreesClassifier(n_estimators=count, max_features=.88,
                                    min_samples_leaf=1, random_state=seed, n_jobs=1)

    @staticmethod
    def _class_ids(y):
        return [torch.as_tensor(np.flatnonzero(y == c), device="cuda")
                for c in range(7)]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        tree, self.groups = self._features(X_train)
        n = len(y)
        self.by_class = self._class_ids(y)
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tree, y))
        y_gpu = torch.as_tensor(np.eye(7)[y], device="cuda")
        grams = [torch.empty((n, n), dtype=torch.float64, device="cuda")
                 for _ in range(3)]
        for start in range(0, n, 160):
            rows = slice(start, start + 160)
            parts = self._parts(self._take(self.groups, rows), self.groups)
            for gram, kernel in zip(grams, self._kernels(parts)):
                gram[rows] = kernel
        del parts, kernel
        self.alpha = []
        base = np.empty((n, 5, 7), dtype=np.float64)
        for j, gram in enumerate(grams):
            gram.diagonal().add_((.035, .055, .023)[j])
            for train, valid in folds:
                tr = torch.as_tensor(train, device="cuda")
                va = torch.as_tensor(valid, device="cuda")
                coef = self._solve(gram[tr[:, None], tr], y_gpu[tr])
                base[valid, j] = (gram[va[:, None], tr] @ coef).cpu().numpy()
            self.alpha.append(self._solve(gram, y_gpu))
        del grams, gram

        near = np.empty((n, 63), dtype=np.float32)
        for k, (train, valid) in enumerate(folds):
            ref = self._take(self.groups, torch.as_tensor(train, device="cuda"))
            ids = self._class_ids(y[train])
            for pos in range(0, len(valid), 128):
                idx = valid[pos:pos + 128]
                rows = self._take(self.groups, torch.as_tensor(idx, device="cuda"))
                near[idx] = self._neighbors(self._parts(rows, ref), ids)
            extra = self._extra(seed + k, 192).fit(tree[train], y[train])
            base[valid, 3] = extra.predict_proba(tree[valid])
            boost = self._boost(seed + k).fit(tree[train], y[train])
            base[valid, 4] = boost.predict_proba(tree[valid])
            del extra, boost

        # Fit the second stage to predictions and radii measured with each
        # training observation excluded from all its reference sets.
        stacked = self._stack(tree, near, base)
        self.meta = self._boost(seed, meta=True).fit(stacked, y)
        self.extra = self._extra(seed, 448).fit(tree, y)
        self.boost = self._boost(seed).fit(tree, y)

        # Select a smooth blend of the first-stage estimates using OOF scores.
        rng = np.random.RandomState(seed)
        weights = rng.dirichlet(np.ones(5), size=640)
        weights = np.vstack((weights, np.eye(5)))
        quality = []
        for w in weights:
            score = np.einsum("nmc,m->nc", base, w)
            correct = score[np.arange(n), y]
            score[np.arange(n), y] = -np.inf
            margin = correct - score.max(axis=1)
            quality.append(np.mean(1 / (1 + np.exp(-18 * margin))))
        self.weights = weights[np.argsort(quality)[-24:]].mean(axis=0)
        return self

    @staticmethod
    def _stack(tree, near, base):
        return np.column_stack((near, base.reshape(len(tree), 35),
                                tree[:, :10], tree[:, 10:14], tree[:, -1],
                                tree[:, 54:56])).astype(np.float32)

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        tree, groups = self._features(X)
        base = np.empty((len(tree), 5, 7), dtype=np.float64)
        base[:, 3] = self.extra.predict_proba(tree)
        base[:, 4] = self.boost.predict_proba(tree)
        near = np.empty((len(tree), 63), dtype=np.float32)
        for start in range(0, len(tree), 128):
            rows = slice(start, start + 128)
            parts = self._parts(self._take(groups, rows), self.groups)
            near[rows] = self._neighbors(parts, self.by_class)
            for j, kernel in enumerate(self._kernels(parts)):
                p = torch.stack([(kernel * self.alpha[j][:, c]).sum(1)
                                 for c in range(7)], dim=1)
                base[rows, j] = p.cpu().numpy()
        meta = self.meta.predict_proba(self._stack(tree, near, base))
        blend = np.einsum("nmc,m->nc", base, self.weights)
        return (.59 * meta + .41 * blend).argmax(axis=1).astype(np.int64)
