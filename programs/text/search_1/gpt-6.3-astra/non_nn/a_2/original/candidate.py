import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeRegressor


_TOKENIZE = TfidfVectorizer(
    lowercase=False,
    token_pattern=r"(?u)\b\w+\b|[^\w\s]",
).build_tokenizer()


def _case_analyzer(text):
    tokens = _TOKENIZE(text)
    words = []
    shapes = []
    result = []
    previous = ""
    previous_shape = ""
    for token in tokens:
        lower = token.lower()
        if token[0].isalnum() or token[0] == "_":
            if token.isdigit():
                shape = "D" + str(min(6, len(token)))
                normalized = shape
            elif token.isupper():
                shape = "U"
                normalized = token
            elif token.istitle():
                shape = "T"
                normalized = token
            elif token.islower():
                shape = "L"
                normalized = lower
            else:
                shape = "M"
                normalized = token

            if len(words) < 10:
                result.append("h:" + lower)
            if len(words) < 4:
                result.append("f:" + normalized)
            if shape in ("T", "U", "M"):
                result.append("c:" + normalized)
            if shape == "U" and len(token) > 1:
                result.append("u:" + token)

            words.append(lower)
            result.append("w:" + normalized)
        else:
            shape = token
            normalized = token
            result.append("p:" + token)

        if previous:
            result.append("b:" + previous + " " + normalized)
            if previous_shape != "L" or shape != "L":
                result.append("s:" + previous_shape + " " + shape)

        previous = normalized
        previous_shape = shape
        shapes.append(shape)

    for i in range(min(15, len(shapes) - 2)):
        result.append("t:" + " ".join(shapes[i:i + 3]))

    if words:
        result.append("first:" + words[0])
        result.append("last:" + words[-1])
    if len(words) >= 2:
        result.append("start:" + words[0] + " " + words[1])

    return result


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")
        self.views = []
        self.pairs = (
            (0, 1), (0, 2), (0, 3),
            (1, 2), (1, 3), (2, 3),
        )

    @staticmethod
    def _clean(X):
        return [
            s.replace("&quot;", '"')
             .replace("&amp;", " and ")
             .replace("&lt;", " ")
             .replace("&gt;", " ")
             .replace("&#39;", "'")
             .replace("#39;", "'")
             .replace("&#36;", "$")
             .replace("#36;", "$")
             .replace("&#34;", '"')
             .replace("#34;", '"')
             .replace("&nbsp;", " ")
             .replace("\\", " ")
             .replace("<br />", " ")
             .replace("<br>", " ")
            for s in X
        ]

    @staticmethod
    def _style(raw, texts):
        out = np.empty((len(texts), 40), dtype=np.float32)
        for i, (original, text) in enumerate(zip(raw, texts)):
            tokens = text.split()
            count = max(1, len(tokens))
            length = max(1, len(text))
            lower = text.lower()
            upper = 0
            title = 0
            numeric = 0
            capital_run = 0
            in_run = True
            for token in tokens:
                if token.isupper() and len(token) > 1:
                    upper += 1
                if token[0].isupper():
                    title += 1
                if any(ch.isdigit() for ch in token):
                    numeric += 1
                if in_run:
                    if token[0].isupper() or token.isdigit():
                        capital_run += 1
                    else:
                        in_run = False

            lead = lower[:130]
            out[i] = (
                np.log1p(length),
                np.log1p(count),
                length / count,
                upper / count,
                title / count,
                numeric / count,
                min(capital_run, 12),
                min(upper, 12),
                min(numeric, 12),
                min(text.count("."), 12),
                min(text.count(","), 12),
                min(text.count("-"), 10),
                min(text.count(":"), 6),
                min(text.count(";"), 5),
                min(text.count('"'), 8),
                min(text.count("'"), 8),
                min(text.count("("), 6),
                min(text.count("/"), 6),
                min(text.count("$"), 6),
                min(text.count("%"), 6),
                min(text.count("?"), 3),
                min(text.count("!"), 3),
                min(original.count("\\"), 8),
                min(original.count("#39;"), 6),
                min(original.count("&"), 8),
                min(text.count("  "), 6),
                float("reuters" in lead),
                float("(ap)" in lead or "ap -" in lead),
                float("afp" in lead),
                float("associated press" in lead),
                float("cnn" in lead),
                float("news" in lead),
                float(" - " in lead),
                float(" -- " in lead),
                float(text.endswith(".")),
                float(text.endswith("...")),
                float(bool(text) and text[0].isupper()),
                float(bool(tokens) and tokens[0].isupper()),
                min(lower.find(" - ") if " - " in lower else 150, 150),
                min(lower.find("(") if "(" in lower else 150, 150),
            )
        return out

    def _style_kernel_features(self, style):
        z = (style - self.style_mean) / self.style_scale
        z = np.clip(z, -2.8, 2.8).astype(np.float32)
        z = np.column_stack(
            (z, np.full(len(z), 3.5, dtype=np.float32))
        )
        return normalize(z, copy=False)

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
        if kind == 2:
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
        return TfidfVectorizer(
            analyzer=_case_analyzer,
            lowercase=False,
            sublinear_tf=True,
            min_df=3,
            max_features=400000,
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
            (
                word * np.float32(0.835),
                phrase * np.float32(0.55025),
            ),
            format="csr",
            dtype=np.float32,
        )
        normalize(z, norm="l2", copy=False)
        z.sort_indices()
        return z

    @staticmethod
    def _fit_svc(x, y, seed, cost):
        model = LinearSVC(
            C=cost,
            dual=True,
            tol=0.00045,
            max_iter=1800,
            random_state=seed,
        )
        model.fit(x, y)
        return (
            model.coef_.astype(np.float32),
            model.intercept_.astype(np.float32),
        )

    @staticmethod
    def _svc_scores(x, model):
        w, b = model
        scores = np.asarray(x @ w.T, dtype=np.float32)
        scores += b
        return scores

    def _fit_linear(self, x, y, seed):
        ordinary = self._fit_svc(x, y, seed, 1.55)
        binary = x.copy()
        binary.data.fill(1.0)
        totals = np.asarray(binary.sum(axis=0)).ravel()
        nb_models = []
        class_counts = np.empty((4, x.shape[1]), dtype=np.float32)

        for c in range(4):
            positive = y == c
            npos = int(positive.sum())
            nneg = len(y) - npos
            counts = np.asarray(binary[positive].sum(axis=0)).ravel()
            class_counts[c] = counts
            ratio = np.log(
                (counts + np.float32(1.0))
                / (
                    (totals - counts) * np.float32(npos / nneg)
                    + np.float32(1.0)
                )
            )
            factor = (
                np.float32(0.20)
                + np.minimum(np.abs(ratio), np.float32(4.5))
            ).astype(np.float32)
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, norm="l2", copy=False)
            coef, intercept = self._fit_svc(
                z, positive.astype(np.int32), seed + 17 + c, 0.90
            )
            nb_models.append((factor, coef[0], intercept[0]))
            del z

        del binary
        pair_models = []
        for k, (a, b) in enumerate(self.pairs):
            mask = (y == a) | (y == b)
            target = (y[mask] == a).astype(np.int32)
            ca = class_counts[a]
            cb = class_counts[b]
            n_a = int(target.sum())
            n_b = len(target) - n_a
            ratio = np.log(
                (ca + np.float32(1.5))
                / (cb * np.float32(n_a / n_b) + np.float32(1.5))
            )
            factor = (
                np.float32(0.55)
                + np.float32(0.65)
                * np.minimum(np.abs(ratio), np.float32(4.0))
            ).astype(np.float32)
            z = x[mask]
            z.data *= factor[z.indices]
            normalize(z, norm="l2", copy=False)
            coef, intercept = self._fit_svc(
                z, target, seed + 37 + k, 1.35
            )
            pair_models.append((factor, coef[0], intercept[0]))
            del z

        return ordinary, nb_models, pair_models

    @staticmethod
    def _weighted_scores(x, models):
        result = np.empty((x.shape[0], len(models)), dtype=np.float32)
        for c, (factor, coef, intercept) in enumerate(models):
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, norm="l2", copy=False)
            result[:, c] = np.asarray(z @ coef).ravel() + intercept
        return result

    def _linear_scores(self, x, models):
        ordinary, nb_models, pair_models = models
        return (
            self._svc_scores(x, ordinary),
            self._weighted_scores(x, nb_models),
            self._weighted_scores(x, pair_models),
        )

    def _dense_head(self, x, ids):
        n = x.shape[0]
        h = len(ids)
        dense = torch.empty(
            (h, n), dtype=torch.float16, device=self.device
        )
        xt = x.T.tocsr()
        for start in range(0, h, 384):
            end = min(start + 384, h)
            block = xt[ids[start:end]].toarray()
            dense[start:end].copy_(torch.from_numpy(block))
            del block
        return dense

    def _fit_latent(self, head):
        h, n = head.shape
        d = min(8192, h)
        rank = min(896, d)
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
        projection.mul_(values.pow(-0.17).unsqueeze(0))
        del vectors, values

        latent = torch.empty(
            (n, rank), device=self.device, dtype=torch.float32
        )
        for start in range(0, n, 4096):
            end = min(start + 4096, n)
            a = head[:d, start:end].T.float()
            z = a @ projection
            z.div_(
                torch.linalg.vector_norm(
                    z, dim=1, keepdim=True
                ).clamp_min_(1.0e-8)
            )
            latent[start:end].copy_(z)
            del a, z

        self.projection = projection
        self.latent = latent
        self.latent_dim = d

    def _add_view(self, gram, x, kind, weight, vectorizer, factors):
        n, p = x.shape
        df = np.bincount(x.indices, minlength=p)
        limits = (10000, 4500, 18000, 6500)
        thresholds = (48, 90, 140, 90)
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

    @staticmethod
    def _kernel_a(s):
        return s * (0.61 + 0.39 * s)

    @staticmethod
    def _kernel_b(s, t, u):
        return (
            s * (0.205 + 0.105 * s)
            + t * (0.155 + t * (0.305 + 0.105 * t))
            + u * (0.070 * s + 0.050 * t + 0.005)
        )

    def _convert_kernel_b(self, gram):
        n = gram.shape[0]
        for start in range(0, n, 512):
            end = min(start + 512, n)
            s = gram[start:end].float()
            t = self.latent[start:end] @ self.latent.T
            t.clamp_(-1.0, 1.0)
            u = self.style_gpu[start:end] @ self.style_gpu.T
            u.clamp_(-1.0, 1.0)
            k = self._kernel_b(s, t, u)
            gram[start:end].copy_(k)
            del s, t, u, k

    @staticmethod
    def _local_coordinates(
        kernel, prediction, beta, target, cost, rng, sweeps
    ):
        k = len(beta)
        diagonal = np.maximum(kernel.diagonal(), 1.0e-7)
        lower = np.where(target > 0.0, 0.0, -cost)
        upper = np.where(target > 0.0, cost, 0.0)

        for sweep in range(sweeps):
            largest = 0.0
            for j in rng.permutation(k):
                current = beta[j]
                value = current + (
                    target[j] - prediction[j]
                ) / diagonal[j]
                if value < lower[j]:
                    value = lower[j]
                elif value > upper[j]:
                    value = upper[j]
                change = value - current
                if abs(change) > 1.0e-8:
                    beta[j] = value
                    prediction += change * kernel[j]
                    largest = max(largest, abs(change))
            if largest < 0.0005:
                break
        return beta

    def _solve_class(self, gram, y, c, cost, kind, split, rng):
        n = len(y)
        target_np = np.where(y == c, 1.0, -1.0).astype(np.float32)
        target = torch.from_numpy(target_np).to(self.device)
        beta = torch.zeros(n, device=self.device, dtype=torch.float32)
        scores = torch.zeros_like(beta)
        lo = torch.where(target > 0, 0.0, -cost)
        hi = torch.where(target > 0, cost, 0.0)
        bias_kernel = 0.012
        validation = None

        for stage, size in enumerate((split, n)):
            tolerance = 0.005 if stage == 0 else 0.0035
            block_size = min(512, size)
            max_blocks = 4100 if stage == 0 else 2700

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
                    rows.mul_(0.61 + 0.39 * rows)
                rows.add_(bias_kernel)

                local = torch.index_select(rows, 1, indices)
                local_np = local.cpu().numpy().astype(np.float64)
                pred_np = scores[indices].cpu().numpy().astype(np.float64)
                beta_np = beta[indices].cpu().numpy().astype(np.float64)
                target_local = target[indices].cpu().numpy().astype(
                    np.float64
                )

                updated = self._local_coordinates(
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
                del target_local, updated_t, delta_t, updated

            if stage == 0:
                validation = scores[split:].cpu().numpy().copy()

        bias = float(beta.sum().item()) * bias_kernel
        return beta, bias, validation

    def _train_kernel(self, gram, y, split, kind, seed):
        rng = np.random.RandomState(seed + 671 + 97 * kind)
        cost = 2.70 if kind == 0 else 2.25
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

    @staticmethod
    def _neighbor_summary(top):
        return torch.stack(
            (
                top[..., 0],
                top[..., :3].mean(dim=-1),
                top.mean(dim=-1),
            ),
            dim=-1,
        )

    def _nearest_validation(self, gram, y, split):
        rows = []
        for c in range(4):
            ids = np.flatnonzero(y[:split] == c).astype(np.int64)
            ids = torch.from_numpy(ids).to(self.device)
            pieces = []
            for start in range(split, len(y), 384):
                end = min(start + 384, len(y))
                a = gram[start:end, :split].index_select(1, ids)
                top = torch.topk(
                    a, min(12, len(ids)), dim=1, sorted=True
                ).values.float()
                pieces.append(self._neighbor_summary(top))
                del a, top
            rows.append(torch.cat(pieces))
        return torch.stack(rows, dim=1).cpu().numpy()

    @staticmethod
    def _assemble_features(
        val_a, val_b, ordinary, nb, char, case, near_a, near_b
    ):
        return np.concatenate(
            (
                np.stack(
                    (val_a, val_b, ordinary, nb, char, case),
                    axis=2,
                ),
                near_a,
                near_b,
            ),
            axis=2,
        ).astype(np.float32, copy=False)

    def _pair_differences(self, features, pair_scores):
        left = np.array([a for a, b in self.pairs], dtype=np.int64)
        right = np.array([b for a, b in self.pairs], dtype=np.int64)
        diffs = features[:, left, :] - features[:, right, :]
        return np.concatenate(
            (diffs, pair_scores[:, :, None]), axis=2
        ).astype(np.float64)

    def _fit_blend(self, differences, y):
        pair_a = np.array([a for a, b in self.pairs])
        pair_b = np.array([b for a, b in self.pairs])
        target = (
            (y[:, None] == pair_a[None, :]).astype(np.float64)
            - (y[:, None] == pair_b[None, :]).astype(np.float64)
        )
        valid = target != 0
        z = differences[valid] * target[valid, None]
        scale = np.maximum(
            np.sqrt(np.mean(z * z, axis=0)), 1.0e-6
        )
        z = z / scale

        prior = np.array(
            [
                0.270, 0.215, 0.130, 0.105, 0.055, 0.080,
                0.020, 0.010, 0.010, 0.015, 0.005, 0.005,
                0.080,
            ],
            dtype=np.float64,
        )
        central = np.sum(z * prior[None, :], axis=1)
        weights = 1.0 / (0.26 + central * central)
        weights /= weights.mean()

        regularization = 0.018 * len(z)
        matrix = z.T @ (z * weights[:, None])
        matrix += regularization * np.eye(z.shape[1])
        rhs = z.T @ weights + regularization * prior
        coefficients = np.linalg.solve(matrix, rhs)

        self.blend = coefficients / scale
        self.pair_scale = scale
        return target

    def _meta_features(self, features, differences, margins, style):
        n = len(features)
        blocks = []
        base = (
            0.35 * features[:, :, 0]
            + 0.28 * features[:, :, 1]
            + 0.15 * features[:, :, 2]
            + 0.10 * features[:, :, 3]
            + 0.05 * features[:, :, 4]
            + 0.07 * features[:, :, 5]
        )
        style_columns = (
            0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 12,
            14, 16, 18, 19, 22, 23, 24, 26, 27, 28,
            32, 33, 34, 37, 38,
        )
        compact_style = style[:, style_columns]

        for k, (a, b) in enumerate(self.pairs):
            remaining = [j for j in range(4) if j != a and j != b]
            fa = features[:, a, :]
            fb = features[:, b, :]
            d = differences[:, k, :] / self.pair_scale
            rival = np.maximum(
                base[:, remaining[0]], base[:, remaining[1]]
            )
            block = np.column_stack(
                (
                    margins[:, k],
                    d,
                    np.full(n, a, dtype=np.float32),
                    np.full(n, b, dtype=np.float32),
                    np.full(n, k, dtype=np.float32),
                    base[:, a],
                    base[:, b],
                    rival,
                    np.maximum(base[:, a], base[:, b]) - rival,
                    np.minimum(base[:, a], base[:, b]) - rival,
                    fa[:, :6],
                    fb[:, :6],
                    fa[:, 6],
                    fb[:, 6],
                    fa[:, 8],
                    fb[:, 8],
                    fa[:, 9],
                    fb[:, 9],
                    fa[:, 11],
                    fb[:, 11],
                    np.max(features[:, :, 6], axis=1),
                    np.max(features[:, :, 9], axis=1),
                    np.std(d[:, :6], axis=1),
                    compact_style,
                )
            )
            blocks.append(block.astype(np.float32))
        return np.stack(blocks, axis=1)

    @staticmethod
    def _fit_trees(x, y, seed):
        rng = np.random.RandomState(seed + 9281)
        y = y.astype(np.float64)
        n = len(y)
        prediction = np.zeros(n, dtype=np.float64)
        trees = []
        rate = 0.085
        sample_size = max(1, int(0.87 * n))

        for iteration in range(125):
            probability = 1.0 / (
                1.0 + np.exp(-np.clip(prediction, -20.0, 20.0))
            )
            residual = y - probability
            curvature = probability * (1.0 - probability)
            selected = rng.choice(n, sample_size, replace=False)
            tree = DecisionTreeRegressor(
                max_leaf_nodes=15,
                max_depth=5,
                min_samples_leaf=max(35, min(100, n // 450)),
                max_features=0.78,
                random_state=seed + 11003 + iteration,
            )
            tree.fit(x[selected], residual[selected])
            leaves = tree.apply(x)
            length = tree.tree_.node_count
            numerator = np.bincount(
                leaves[selected],
                weights=residual[selected],
                minlength=length,
            )
            denominator = np.bincount(
                leaves[selected],
                weights=curvature[selected],
                minlength=length,
            )
            updates = rate * np.clip(
                numerator / (denominator + 2.5), -2.5, 2.5
            )
            prediction += updates[leaves]
            trees.append((tree, updates))

        return trees

    def _fit_meta(self, features, pair_scores, style, y, seed):
        differences = self._pair_differences(features, pair_scores)
        target = self._fit_blend(differences, y)
        margins = np.sum(
            differences * self.blend[None, None, :], axis=2
        )
        meta = self._meta_features(
            features, differences, margins, style
        )
        mask = target != 0
        training = np.ascontiguousarray(meta[mask], dtype=np.float32)
        labels = (target[mask] > 0).astype(np.float64)
        self.trees = self._fit_trees(training, labels, seed)

        true_margin = margins[mask] * target[mask]
        typical = np.median(np.abs(true_margin))
        self.margin_unit = max(0.1, float(typical))

    def _evaluate_meta(self, features, pair_scores, style):
        differences = self._pair_differences(features, pair_scores)
        margins = np.sum(
            differences * self.blend[None, None, :], axis=2
        )
        meta = self._meta_features(
            features, differences, margins, style
        )
        x = np.ascontiguousarray(
            meta.reshape(-1, meta.shape[2]), dtype=np.float32
        )
        tree_scores = np.zeros(len(x), dtype=np.float64)
        for tree, updates in self.trees:
            tree_scores += updates[tree.apply(x, check_input=False)]

        tree_scores = tree_scores.reshape(len(features), len(self.pairs))
        combined = (
            0.68 * margins / self.margin_unit
            + 0.32 * tree_scores / 5.0
        )
        support = np.full(
            (len(features), 4), np.inf, dtype=np.float64
        )
        votes = np.zeros((len(features), 4), dtype=np.float64)

        for k, (a, b) in enumerate(self.pairs):
            v = combined[:, k]
            support[:, a] = np.minimum(support[:, a], v)
            support[:, b] = np.minimum(support[:, b], -v)
            soft = v / (0.24 + np.abs(v))
            votes[:, a] += soft
            votes[:, b] -= soft

        scores = support + 0.018 * votes
        return scores.argmax(axis=1).astype(np.int64)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.views = []
        self.trees = []
        rng = np.random.RandomState(seed)
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        permutation = rng.permutation(n)
        y = labels[permutation]
        raw = np.asarray(X_train, dtype=object)[permutation]
        texts = self._clean(raw)
        style = self._style(raw, texts)
        del raw

        validation_size = min(16000, max(1, n // 6))
        split = n - validation_size
        self.n_train = n
        self.style_mean = style.mean(axis=0, dtype=np.float64).astype(
            np.float32
        )
        self.style_scale = np.maximum(
            style.std(axis=0, dtype=np.float64), 0.12
        ).astype(np.float32)
        style_kernel = self._style_kernel_features(style)
        self.style_gpu = torch.from_numpy(style_kernel).to(self.device)
        del style_kernel

        gram = torch.zeros(
            (n, n), dtype=torch.float16, device=self.device
        )
        view_weights = (0.475, 0.180, 0.225, 0.120)
        word = None
        phrase = None
        auxiliary_val = []
        self.auxiliary_models = []

        for kind in range(4):
            vectorizer = self._make_vectorizer(kind)
            x = vectorizer.fit_transform(texts).tocsr()
            powers = (-0.18, 0.0, -0.12, -0.10)
            if powers[kind] != 0.0:
                factors = np.power(
                    vectorizer.idf_.astype(np.float32), powers[kind]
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
                cost = 1.5 if kind == 2 else 1.75
                partial = self._fit_svc(
                    x[:split], y[:split], seed + 101 + kind, cost
                )
                auxiliary_val.append(
                    self._svc_scores(x[split:], partial)
                )
                del partial
                self.auxiliary_models.append(
                    self._fit_svc(x, y, seed + 101 + kind, cost)
                )
                del x

        del texts, vectorizer, factors

        linear_x = self._linear_features(word, phrase)
        del word, phrase
        partial_linear = self._fit_linear(
            linear_x[:split], y[:split], seed
        )
        ordinary_val, nb_val, pair_val = self._linear_scores(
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

        del gram
        torch.cuda.empty_cache()

        validation_features = self._assemble_features(
            val_a,
            val_b,
            ordinary_val,
            nb_val,
            auxiliary_val[0],
            auxiliary_val[1],
            near_a,
            near_b,
        )
        self._fit_meta(
            validation_features,
            pair_val,
            style[split:],
            y[split:],
            seed,
        )

        self.class_indices = [
            torch.from_numpy(
                np.flatnonzero(y == c).astype(np.int64)
            ).to(self.device)
            for c in range(4)
        ]
        return self

    def _query_head(self, x, row, lookup, head):
        start = x.indptr[row]
        end = x.indptr[row + 1]
        indices = x.indices[start:end]
        values = x.data[start:end]
        mapped = lookup[indices]
        keep = mapped >= 0

        ids_np = mapped[keep].astype(np.int64)
        weights_np = values[keep].astype(np.float32, copy=False)
        ids = torch.from_numpy(ids_np).to(self.device)
        weights = torch.from_numpy(weights_np).to(self.device)

        if len(ids_np):
            selected = head.index_select(0, ids)
            similarity = torch.mv(
                selected.T, weights.to(torch.float16)
            ).float()
        else:
            similarity = torch.zeros(
                self.n_train, dtype=torch.float32, device=self.device
            )
        return similarity, ids_np, weights_np

    def _query_latent(self, ids, weights):
        valid = ids < self.latent_dim
        latent_ids = torch.from_numpy(ids[valid]).to(self.device)
        latent_weights = torch.from_numpy(weights[valid]).to(
            self.device
        )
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

    def _class_neighbors(self, values):
        pieces = []
        for ids in self.class_indices:
            selected = torch.index_select(values, 0, ids)
            top = torch.topk(
                selected, min(12, len(ids)), sorted=True
            ).values.float()
            pieces.append(self._neighbor_summary(top))
        return torch.stack(pieces, dim=0)

    def _predict_chunk(self, raw):
        texts = self._clean(raw)
        style = self._style(raw, texts)
        style_kernel = self._style_kernel_features(style)
        query_style = torch.from_numpy(style_kernel).to(self.device)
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
        ordinary, nb, pair_scores = self._linear_scores(
            linear_x, self.linear_models
        )
        char = self._svc_scores(
            matrices[2], self.auxiliary_models[0]
        )
        case = self._svc_scores(
            matrices[3], self.auxiliary_models[1]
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

            style_similarity = torch.mv(
                self.style_gpu, query_style[row]
            ).clamp_(-1.0, 1.0)
            k_a = self._kernel_a(s)
            k_b = self._kernel_b(
                s, latent_similarity, style_similarity
            )
            a = torch.mv(coef_a, k_a) + bias_a
            b = torch.mv(coef_b, k_b) + bias_b
            near_a = self._class_neighbors(s)
            near_b = self._class_neighbors(k_b)
            gpu_features.append(
                torch.cat(
                    (a[:, None], b[:, None], near_a, near_b),
                    dim=1,
                )
            )
            del s, k_a, k_b, latent_similarity, style_similarity

        gpu_features = torch.stack(gpu_features).cpu().numpy()
        features = self._assemble_features(
            gpu_features[:, :, 0],
            gpu_features[:, :, 1],
            ordinary,
            nb,
            char,
            case,
            gpu_features[:, :, 2:5],
            gpu_features[:, :, 5:8],
        )
        return self._evaluate_meta(features, pair_scores, style)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 48):
            end = min(start + 48, n)
            result[start:end] = self._predict_chunk(X[start:end])
        return result
