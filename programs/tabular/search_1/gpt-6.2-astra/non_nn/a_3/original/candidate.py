import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.parallel import _get_threadpool_controller


class Classifier:
    @staticmethod
    def _features(X):
        x = np.asarray(X, dtype=np.float64)
        elevation, aspect, slope, water, vertical, road = x[:, :6].T
        fire = x[:, 9]
        angle = np.deg2rad(aspect)
        tilt = np.sin(np.deg2rad(slope))
        north = np.cos(angle) * tilt
        east = np.sin(angle) * tilt
        drainage = elevation - vertical
        soil = np.argmax(x[:, 14:54], axis=1)
        wild = np.argmax(x[:, 10:14], axis=1)
        tree = np.column_stack((
            x, north, east, np.cos(angle), np.sin(angle), drainage,
            np.hypot(water, vertical), vertical / (water + 30),
            (road + fire + water) / 3, np.minimum(road, fire),
            np.maximum(road, fire), road - fire, road + fire,
            road - water, fire - water, x[:, 6] - x[:, 8],
            x[:, 7] - x[:, 6], soil, soil // 5
        )).astype(np.float32)
        location = np.column_stack((
            elevation / 105, water / 165, vertical / 62, road / 450, fire / 450
        ))
        terrain = np.column_stack((
            north / .23, east / .23, slope / 17,
            x[:, 6] / 95, x[:, 7] / 95, x[:, 8] / 110
        ))
        spatial = np.column_stack((
            elevation / 34, drainage / 46, water / 235, road / 160, fire / 160
        ))
        return tree, tuple(torch.as_tensor(np.ascontiguousarray(a), device="cuda")
                           for a in (location, terrain, spatial, wild, soil))

    @staticmethod
    def _take(groups, index):
        return tuple(a[index] for a in groups)

    @staticmethod
    def _dist(a, b):
        return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")

    @classmethod
    def _similarity(cls, a, b, mode):
        terrain = cls._dist(a[1], b[1])
        wild = (a[3][:, None] != b[3][None, :]).double()
        soil = (a[4][:, None] != b[4][None, :]).double()
        if mode < 2:
            loc = cls._dist(a[0], b[0])
            if mode == 0:
                d2 = loc.square() + .16 * terrain.square()
                k = .65 * torch.exp(-.78 * d2.sqrt()) + .35 * torch.exp(-.31 * d2)
                return k * (1 - .86 * wild) * (1 - .39 * soil)
            d2 = .45 * loc.square() + .68 * terrain.square()
            k = .55 * torch.exp(-.49 * d2.sqrt()) + .45 / (1 + .42 * d2)
            return k * (1 - .70 * wild) * (1 - .62 * soil)
        spatial = cls._dist(a[2], b[2])
        if mode == 2:
            k = (.52 * torch.exp(-.68 * spatial)
                 + .48 * torch.exp(-.19 * spatial.square()))
            return k * (.64 + .36 * torch.exp(-.65 * terrain)) * (
                1 - .97 * wild) * (1 - .23 * soil)
        d = torch.abs(a[2][:, None, 3] - b[2][None, :, 3])
        d += torch.abs(a[2][:, None, 4] - b[2][None, :, 4])
        d += 1.5 * torch.abs(a[2][:, None, 0] - b[2][None, :, 0])
        d += .45 * torch.abs(a[2][:, None, 1] - b[2][None, :, 1])
        d += .8 * torch.abs(a[2][:, None, 2] - b[2][None, :, 2])
        k = .60 * torch.exp(-.35 * d) + .40 / (1 + .31 * d)
        return k * (.45 + .55 * torch.exp(-.48 * terrain)) * (
            1 - .96 * wild) * (1 - .48 * soil)

    @staticmethod
    def _scores(kernel, coef):
        return torch.stack([(kernel * col).sum(dim=1)
                            for col in coef.T], dim=1)

    @staticmethod
    def _neighbors(kernel, class_indices):
        values = []
        for indices in class_indices:
            if indices.numel() == 0:
                values.extend([kernel.new_zeros(kernel.shape[0])] * 2)
                continue
            near = kernel.index_select(1, indices).topk(
                min(5, indices.numel()), dim=1).values
            values.extend((near[:, 0], near.mean(dim=1)))
        return torch.stack(values, dim=1)

    @staticmethod
    def _extra(seed):
        return ExtraTreesClassifier(n_estimators=384, max_features=.85,
                                    random_state=seed, n_jobs=1)

    @staticmethod
    def _prob(model, x):
        result = np.zeros((len(x), 7), dtype=np.float64)
        result[:, model.classes_] = model.predict_proba(x)
        return result

    @staticmethod
    def _stack_features(tree, base):
        return np.column_stack((tree, *base)).astype(np.float32)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            return self._fit(X_train, y_train, seed)

    def _fit(self, X_train, y_train, seed):
        tree, self.groups = self._features(X_train)
        y = np.asarray(y_train, dtype=np.int64)
        labels = torch.as_tensor(y, device="cuda")
        targets = torch.as_tensor(np.eye(7)[y], device="cuda")
        self.class_indices = [torch.where(labels == c)[0] for c in range(7)]
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed)
                     .split(tree, y))
        gpu_folds = [(torch.as_tensor(t, device="cuda"),
                      torch.as_tensor(v, device="cuda")) for t, v in folds]
        n = len(y)
        self.coefs = []
        base = []
        ridge_parts = []
        for mode, reg in enumerate((.032, .050, .022, .025)):
            gram = torch.empty((n, n), device="cuda", dtype=torch.float64)
            for i in range(0, n, 192):
                rows = slice(i, i + 192)
                gram[rows] = self._similarity(self._take(self.groups, rows),
                                              self.groups, mode)
            gram.diagonal().add_(reg)
            ridge = np.empty((n, 7))
            neighbors = np.empty((n, 14))
            for (_, valid), (t, v) in zip(folds, gpu_folds):
                factor = torch.linalg.cholesky(gram[t[:, None], t[None, :]])
                coef = torch.cholesky_solve(targets[t], factor)
                del factor
                class_indices = [torch.where(labels[t] == c)[0] for c in range(7)]
                for start in range(0, len(valid), 192):
                    chunk = slice(start, start + 192)
                    k = gram[v[chunk, None], t[None, :]]
                    ridge[valid[chunk]] = self._scores(k, coef).cpu().numpy()
                    if mode != 1:
                        neighbors[valid[chunk]] = self._neighbors(
                            k, class_indices).cpu().numpy()
            factor = torch.linalg.cholesky(gram)
            self.coefs.append(torch.cholesky_solve(targets, factor))
            del factor, gram
            ridge_parts.append(len(base))
            base.append(ridge)
            if mode != 1:
                base.append(neighbors)

        forest = np.empty((n, 7))
        for train, valid in folds:
            extra = self._extra(seed).fit(tree[train], y[train])
            forest[valid] = self._prob(extra, tree[valid])
            del extra
        base.append(forest)
        self.extra = self._extra(seed).fit(tree, y)

        # Learn local corrections using only out-of-fold base predictions.
        stacked = self._stack_features(tree, base)
        self.meta = HistGradientBoostingClassifier(
            max_iter=240, learning_rate=.045, max_leaf_nodes=12,
            min_samples_leaf=36, l2_regularization=6.0,
            early_stopping=False, random_state=seed
        ).fit(stacked, y)
        components = [base[j] for j in ridge_parts] + [forest]
        rng = np.random.RandomState(seed)
        weights = rng.dirichlet([2, 1.5, 2, 2, 1.3], size=480)
        utilities = []
        target = np.eye(7)[y]
        for w in weights:
            p = sum(a * b for a, b in zip(w, components))
            utilities.append(np.mean(p.argmax(axis=1) == y)
                             - .12 * np.mean((p - target) ** 2))
        self.weights = weights[np.argsort(utilities)[-30:]].mean(axis=0)
        self._pack_meta()
        return self

    def _pack_meta(self):
        # Evaluate all shallow boosting trees together for low singleton latency.
        predictors = [p for stage in self.meta._predictors for p in stage]
        counts = np.array([len(p.nodes) for p in predictors])
        offsets = np.cumsum(counts) - counts
        nodes = np.concatenate([p.nodes for p in predictors])
        origin = np.repeat(offsets, counts)
        leaf = nodes["is_leaf"].astype(bool)
        ids = np.arange(len(nodes))
        self.roots = offsets
        self.left = np.where(leaf, ids, origin + nodes["left"])
        self.right = np.where(leaf, ids, origin + nodes["right"])
        self.split = nodes["feature_idx"].astype(np.intp)
        self.threshold = nodes["num_threshold"]
        self.value = nodes["value"]
        self.depth = int(nodes["depth"].max())
        self.bias = self.meta._baseline_prediction.copy()
        self.meta_classes = self.meta.classes_.copy()
        del self.meta

    def _meta_prob(self, features):
        rows = np.arange(len(features))[:, None]
        nodes = np.broadcast_to(self.roots, (len(features), len(self.roots)))
        for _ in range(self.depth):
            left = features[rows, self.split[nodes]] <= self.threshold[nodes]
            nodes = np.where(left, self.left[nodes], self.right[nodes])
        width = self.bias.size
        logits = self.value[nodes].reshape(len(features), -1, width).sum(axis=1)
        logits += self.bias
        if width == 1:
            logits = np.column_stack((np.zeros(len(features)), logits[:, 0]))
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        result = np.zeros((len(features), 7))
        result[:, self.meta_classes] = prob / prob.sum(axis=1, keepdims=True)
        return result

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        tree, groups = self._features(X)
        forest = self._prob(self.extra, tree)
        labels = np.empty(len(tree), dtype=np.int64)
        for start in range(0, len(tree), 64):
            chunk = slice(start, start + 64)
            rows = self._take(groups, chunk)
            base = []
            scores = self.weights[-1] * forest[chunk]
            for mode, coef in enumerate(self.coefs):
                k = self._similarity(rows, self.groups, mode)
                p = self._scores(k, coef).cpu().numpy()
                scores += self.weights[mode] * p
                base.append(p)
                if mode != 1:
                    base.append(self._neighbors(k, self.class_indices).cpu().numpy())
            base.append(forest[chunk])
            meta = self._meta_prob(self._stack_features(tree[chunk], base))
            labels[chunk] = (.55 * scores + .45 * meta).argmax(axis=1)
        return labels
