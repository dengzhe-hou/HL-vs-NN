import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")
        self.views = []
        self.linear_models = []

    @staticmethod
    def _clean(X):
        return [
            s.replace("&quot;", " ")
             .replace("&amp;", " and ")
             .replace("&lt;", " ")
             .replace("&gt;", " ")
             .replace("&#39;", "'")
             .replace("#39;", "'")
             .replace("&#36;", "$")
             .replace("#36;", "$")
             .replace("\\", " ")
             .replace("<br>", " ")
             .replace("<br />", " ")
            for s in X
        ]

    @staticmethod
    def _make_vectorizer(kind):
        if kind == 0:
            return TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w\w+\b",
                sublinear_tf=True,
                min_df=2,
                max_df=0.65,
                dtype=np.float32,
                norm="l2",
            )
        if kind == 1:
            return TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w\w+\b",
                ngram_range=(2, 3),
                sublinear_tf=True,
                min_df=2,
                max_features=750000,
                dtype=np.float32,
                norm="l2",
            )
        return TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=5,
            max_features=420000,
            dtype=np.float32,
            norm="l2",
        )

    @staticmethod
    def _reweight(x, factors):
        x = x.tocsr()
        x.sort_indices()
        if factors is not None:
            x.data *= factors[x.indices]
            normalize(x, norm="l2", copy=False)
        return x

    @staticmethod
    def _linear_features(word, phrase):
        z = sp.hstack(
            (word * np.float32(0.82), phrase * np.float32(0.57236)),
            format="csr",
            dtype=np.float32,
        )
        normalize(z, norm="l2", copy=False)
        z.sort_indices()
        return z

    def _fit_linear(self, x, y, seed):
        ordinary = LinearSVC(
            C=1.45,
            dual=True,
            tol=0.0004,
            max_iter=1800,
            random_state=seed,
        )
        ordinary.fit(x, y)
        w = ordinary.coef_.astype(np.float32)
        b = ordinary.intercept_.astype(np.float32)

        binary = x.copy()
        binary.data.fill(1.0)
        totals = np.asarray(binary.sum(axis=0)).ravel()
        nb_models = []

        for c in range(4):
            positive = y == c
            npos = int(positive.sum())
            nneg = len(y) - npos
            counts = np.asarray(binary[positive].sum(axis=0)).ravel()
            ratio = np.log(
                (counts + np.float32(1.0))
                / (
                    (totals - counts) * np.float32(npos / nneg)
                    + np.float32(1.0)
                )
            )
            factor = (
                np.float32(0.16)
                + np.minimum(np.abs(ratio), np.float32(4.5))
            ).astype(np.float32)
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, norm="l2", copy=False)

            model = LinearSVC(
                C=0.85,
                dual=True,
                tol=0.0005,
                max_iter=1500,
                random_state=seed + c + 1,
            )
            model.fit(z, positive.astype(np.int32))
            nb_models.append(
                (
                    factor,
                    model.coef_[0].astype(np.float32),
                    np.float32(model.intercept_[0]),
                )
            )
            del z, model

        return w, b, nb_models

    @staticmethod
    def _linear_scores(x, models):
        w, b, nb_models = models
        ordinary = np.asarray(x @ w.T, dtype=np.float32)
        ordinary += b
        nb = np.empty((x.shape[0], 4), dtype=np.float32)

        for c, (factor, coef, intercept) in enumerate(nb_models):
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, norm="l2", copy=False)
            nb[:, c] = np.asarray(z @ coef).ravel() + intercept

        return ordinary, nb

    def _dense_head(self, x, ids):
        n = x.shape[0]
        h = len(ids)
        dense = torch.empty(
            (h, n), dtype=torch.float16, device=self.device
        )
        xt = x.T.tocsr()
        for start in range(0, h, 512):
            end = min(start + 512, h)
            block = xt[ids[start:end]].toarray()
            dense[start:end].copy_(torch.from_numpy(block))
            del block
        return dense

    def _fit_latent(self, head):
        h, n = head.shape
        d = min(8192, h)
        rank = min(768, d)
        covariance = torch.zeros(
            (d, d), dtype=torch.float32, device=self.device
        )

        for start in range(0, n, 4096):
            end = min(start + 4096, n)
            a = head[:d, start:end].float()
            covariance.addmm_(a, a.T)
            del a

        values, vectors = torch.linalg.eigh(covariance)
        del covariance
        values = values[-rank:].clamp_min(1.0e-5)
        projection = vectors[:, -rank:].contiguous()
        projection.mul_(values.pow(-0.16).unsqueeze(0))
        del vectors, values

        latent = torch.empty(
            (n, rank), device=self.device, dtype=torch.float32
        )
        for start in range(0, n, 4096):
            end = min(start + 4096, n)
            a = head[:d, start:end].T.float()
            z = a @ projection
            z.div_(torch.linalg.vector_norm(
                z, dim=1, keepdim=True
            ).clamp_min_(1.0e-8))
            latent[start:end].copy_(z)
            del a, z

        self.projection = projection
        self.latent = latent
        self.latent_dim = d

    def _add_view(self, gram, x, kind, weight, vectorizer, factors):
        n, p = x.shape
        df = np.bincount(x.indices, minlength=p)
        limits = (10000, 4500, 18000)
        thresholds = (48, 90, 140)
        ids = np.flatnonzero(df >= thresholds[kind])
        ids = ids[np.argsort(-df[ids], kind="stable")]
        ids = ids[:limits[kind]].astype(np.int32)

        if kind == 0 and len(ids) < min(8192, p):
            ids = np.argsort(-df, kind="stable")[:min(10000, p)]
            ids = ids.astype(np.int32)

        lookup = np.full(p, -1, dtype=np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)

        head = self._dense_head(x, ids)

        if kind == 0:
            self._fit_latent(head)

        tail = x.copy()
        tail.data[lookup[tail.indices] >= 0] = 0.0
        tail.eliminate_zeros()
        postings = tail.T.tocsr()
        postings.sort_indices()

        for start in range(0, n, 512):
            end = min(start + 512, n)
            product = tail[start:end] @ postings
            host = product.toarray()
            del product

            block = torch.from_numpy(host).to(self.device)
            if len(ids):
                common = head[:, start:end].T @ head
                block.add_(common)
                del common
            block.mul_(weight)
            gram[start:end].add_(block)
            del host, block

        self.views.append(
            (vectorizer, factors, lookup, head, postings, float(weight))
        )
        del tail, df

    @staticmethod
    def _kernel_a(s):
        return s * (0.65 + 0.35 * s)

    @staticmethod
    def _kernel_b(s, latent_similarity):
        t = latent_similarity
        return (
            s * (0.23 + 0.12 * s)
            + t * (0.18 + t * (0.34 + 0.13 * t))
        )

    def _convert_kernel_b(self, gram):
        n = gram.shape[0]
        for start in range(0, n, 768):
            end = min(start + 768, n)
            s = gram[start:end].float()
            t = self.latent[start:end] @ self.latent.T
            t.clamp_(-1.0, 1.0)
            k = self._kernel_b(s, t)
            gram[start:end].copy_(k)
            del s, t, k

    @staticmethod
    def _local_coordinates(
        kernel, prediction, beta, target, cost, rng, sweeps
    ):
        k = len(beta)
        old = beta.copy()
        diagonal = np.maximum(kernel.diagonal(), 1.0e-7)
        lower = np.where(target > 0.0, 0.0, -cost)
        upper = np.where(target > 0.0, cost, 0.0)
        for sweep in range(sweeps):
            order = rng.permutation(k)
            largest = 0.0
            for j in order:
                current = beta[j]
                change = (target[j] - prediction[j]) / diagonal[j]
                value = current + change
                if value < lower[j]:
                    value = lower[j]
                elif value > upper[j]:
                    value = upper[j]
                change = value - current
                if abs(change) > 1.0e-8:
                    beta[j] = value
                    prediction += change * kernel[j]
                    if abs(change) > largest:
                        largest = abs(change)
            if largest < 0.0005:
                break
        return beta, beta - old

    def _solve_class(self, gram, y, c, cost, kind, split, rng):
        n = len(y)
        target_np = np.where(y == c, 1.0, -1.0).astype(np.float32)
        target = torch.from_numpy(target_np).to(self.device)
        beta = torch.zeros(n, device=self.device, dtype=torch.float32)
        scores = torch.zeros_like(beta)
        lo = torch.where(target > 0, 0.0, -cost)
        hi = torch.where(target > 0, cost, 0.0)

        validation = None
        bias_kernel = 0.012
        for stage, size in enumerate((split, n)):
            tolerance = 0.005 if stage == 0 else 0.003
            block_size = min(512, size)
            max_blocks = 4200 if stage == 0 else 2400

            for iteration in range(max_blocks):
                trial = beta[:size] + target[:size] - scores[:size]
                trial = torch.minimum(
                    torch.maximum(trial, lo[:size]), hi[:size]
                )
                violation = (trial - beta[:size]).abs()
                values, indices = torch.topk(
                    violation, block_size, sorted=True
                )

                if values[0].item() < tolerance:
                    break

                if values[-1].item() < tolerance * 0.2:
                    active = int(
                        (values > tolerance * 0.2).sum().item()
                    )
                    indices = indices[:max(1, active)]

                rows = torch.index_select(gram, 0, indices).float()
                if kind == 0:
                    rows.mul_(0.65 + 0.35 * rows)
                rows.add_(bias_kernel)

                local = torch.index_select(rows, 1, indices)
                local_np = local.cpu().numpy().astype(np.float64)
                pred_np = scores[indices].cpu().numpy().astype(np.float64)
                beta_np = beta[indices].cpu().numpy().astype(np.float64)
                target_local = target[indices].cpu().numpy().astype(
                    np.float64
                )

                updated, delta = self._local_coordinates(
                    local_np,
                    pred_np,
                    beta_np,
                    target_local,
                    cost,
                    rng,
                    3,
                )

                updated_t = torch.from_numpy(
                    updated.astype(np.float32)
                ).to(self.device)
                delta_t = updated_t - beta[indices]
                beta[indices] = updated_t
                scores.addmv_(rows.T, delta_t)

                del rows, local, local_np, pred_np, beta_np
                del target_local, updated_t, delta_t, delta, updated

            if stage == 0:
                validation = scores[split:].cpu().numpy().copy()

        bias = float(beta.sum().item()) * bias_kernel
        return beta, bias, validation

    def _train_kernel(self, gram, y, split, kind, seed):
        rng = np.random.RandomState(seed + 671 + 97 * kind)
        cost = 2.65 if kind == 0 else 2.15
        coefficients = []
        intercepts = []
        validation = []

        for c in range(4):
            coef, bias, val = self._solve_class(
                gram, y, c, cost, kind, split, rng
            )
            coefficients.append(coef)
            intercepts.append(bias)
            validation.append(val)

        coef = torch.stack(coefficients, dim=0).contiguous()
        bias = torch.tensor(
            intercepts, dtype=torch.float32, device=self.device
        )
        return (coef, bias), np.stack(validation, axis=1)

    def _nearest_validation(self, gram, y, split):
        rows = []
        for c in range(4):
            ids = np.flatnonzero(y[:split] == c).astype(np.int64)
            ids = torch.from_numpy(ids).to(self.device)
            pieces = []
            for start in range(split, len(y), 512):
                end = min(start + 512, len(y))
                a = gram[start:end, :split].index_select(1, ids)
                pieces.append(a.amax(dim=1).float())
                del a
            rows.append(torch.cat(pieces))
        return torch.stack(rows, dim=1).cpu().numpy()

    @staticmethod
    def _fit_blend(features, y):
        f = np.stack(features, axis=2).astype(np.float64)
        n, classes, count = f.shape
        correct = f[np.arange(n), y]
        difference = correct[:, None, :] - f
        mask = np.arange(classes)[None, :] != y[:, None]
        difference = difference[mask]

        scale = np.sqrt(np.mean(difference * difference, axis=0))
        scale = np.maximum(scale, 1.0e-6)
        z = difference / scale
        central = z[:, :4].mean(axis=1)
        weights = 1.0 / (0.32 + central * central)
        weights /= weights.mean()

        prior = np.array(
            [0.31, 0.27, 0.19, 0.16, 0.045, 0.025],
            dtype=np.float64,
        )
        regularization = 0.014 * len(z)
        a = z.T @ (z * weights[:, None])
        a += regularization * np.eye(count)
        b = z.T @ weights + regularization * prior
        coefficients = np.linalg.solve(a, b)

        return coefficients / scale

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.views = []
        self.linear_models = []
        self.device = torch.device("cuda")

        rng = np.random.RandomState(seed)
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        permutation = rng.permutation(n)
        y = labels[permutation]
        texts = self._clean(np.asarray(X_train, dtype=object)[permutation])
        validation_size = min(10000, max(1, n // 9))
        split = n - validation_size
        self.n_train = n

        gram = torch.zeros(
            (n, n), dtype=torch.float16, device=self.device
        )
        view_weights = (0.535, 0.205, 0.260)
        word = None
        phrase = None

        for kind in range(3):
            vectorizer = self._make_vectorizer(kind)
            x = vectorizer.fit_transform(texts).tocsr()
            if kind == 0:
                factors = np.power(
                    vectorizer.idf_.astype(np.float32), -0.18
                ).astype(np.float32)
            elif kind == 2:
                factors = np.power(
                    vectorizer.idf_.astype(np.float32), -0.12
                ).astype(np.float32)
            else:
                factors = None

            x = self._reweight(x, factors)
            self._add_view(
                gram,
                x,
                kind,
                view_weights[kind],
                vectorizer,
                factors,
            )

            if kind == 0:
                word = x
            elif kind == 1:
                phrase = x
            else:
                del x

        del texts

        linear_x = self._linear_features(word, phrase)
        del word, phrase

        partial_linear = self._fit_linear(
            linear_x[:split], y[:split], seed
        )
        ordinary_val, nb_val = self._linear_scores(
            linear_x[split:], partial_linear
        )
        del partial_linear

        self.linear_models = self._fit_linear(linear_x, y, seed)
        del linear_x

        near_a = self._nearest_validation(gram, y, split)
        self.kernel_a, val_a = self._train_kernel(
            gram, y, split, 0, seed
        )

        self._convert_kernel_b(gram)

        near_b = self._nearest_validation(gram, y, split)
        self.kernel_b, val_b = self._train_kernel(
            gram, y, split, 1, seed
        )

        self.blend = self._fit_blend(
            [val_a, val_b, ordinary_val, nb_val, near_a, near_b],
            y[split:],
        )

        self.class_indices = [
            torch.from_numpy(
                np.flatnonzero(y == c).astype(np.int64)
            ).to(self.device)
            for c in range(4)
        ]

        del gram
        torch.cuda.empty_cache()
        return self

    def _query_head(self, x, row, lookup, head):
        start = x.indptr[row]
        end = x.indptr[row + 1]
        indices = x.indices[start:end]
        values = x.data[start:end]
        mapped = lookup[indices]
        keep = mapped >= 0

        ids = torch.from_numpy(
            mapped[keep].astype(np.int64)
        ).to(self.device)
        weights = torch.from_numpy(
            values[keep].astype(np.float32, copy=False)
        ).to(self.device)

        if len(ids):
            selected = head.index_select(0, ids)
            similarity = torch.mv(
                selected.T, weights.to(torch.float16)
            ).float()
        else:
            similarity = torch.zeros(
                self.n_train, dtype=torch.float32, device=self.device
            )
        return similarity, ids, weights

    def _query_latent(self, ids, weights):
        valid = ids < self.latent_dim
        latent_ids = ids[valid]
        latent_weights = weights[valid]
        if len(latent_ids):
            selected = self.projection.index_select(0, latent_ids)
            q = torch.mv(
                selected.T, latent_weights.half().float()
            )
            q.div_(torch.linalg.vector_norm(q).clamp_min_(1.0e-8))
            return torch.mv(self.latent, q).clamp_(-1.0, 1.0)
        return torch.zeros(
            self.n_train, dtype=torch.float32, device=self.device
        )

    def _class_max(self, values):
        return torch.stack([
            torch.index_select(values, 0, ids).amax()
            for ids in self.class_indices
        ])

    def _predict_chunk(self, texts):
        m = len(texts)
        matrices = []
        tails = []

        for vectorizer, factors, lookup, head, postings, weight in self.views:
            x = vectorizer.transform(texts).tocsr()
            x = self._reweight(x, factors)
            matrices.append(x)
            sparse_product = x @ postings
            tails.append(
                torch.from_numpy(sparse_product.toarray()).to(self.device)
            )
            del sparse_product

        linear_x = self._linear_features(matrices[0], matrices[1])
        ordinary, nb = self._linear_scores(
            linear_x, self.linear_models
        )

        gpu_features = []
        coef_a, bias_a = self.kernel_a
        coef_b, bias_b = self.kernel_b

        for row in range(m):
            s = torch.zeros(
                self.n_train, dtype=torch.float32, device=self.device
            )
            latent_similarity = None

            for kind, view in enumerate(self.views):
                _, _, lookup, head, _, weight = view
                common, ids, values = self._query_head(
                    matrices[kind], row, lookup, head
                )
                common.add_(tails[kind][row])
                s.add_(common, alpha=weight)
                if kind == 0:
                    latent_similarity = self._query_latent(ids, values)
                del common, ids, values

            k_a = self._kernel_a(s)
            k_b = self._kernel_b(s, latent_similarity)
            a = torch.mv(coef_a, k_a) + bias_a
            b = torch.mv(coef_b, k_b) + bias_b
            near_a = self._class_max(s)
            near_b = self._class_max(k_b)
            gpu_features.append(
                torch.stack((a, b, near_a, near_b), dim=1)
            )
            del s, k_a, k_b, latent_similarity

        gpu_features = torch.stack(gpu_features).cpu().numpy()
        features = np.stack(
            (
                gpu_features[:, :, 0],
                gpu_features[:, :, 1],
                ordinary,
                nb,
                gpu_features[:, :, 2],
                gpu_features[:, :, 3],
            ),
            axis=2,
        )
        scores = np.sum(
            features.astype(np.float64) * self.blend[None, None, :],
            axis=2,
        )
        return scores.argmax(axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 32):
            end = min(start + 32, n)
            texts = self._clean(X[start:end])
            result[start:end] = self._predict_chunk(texts)
        return result
