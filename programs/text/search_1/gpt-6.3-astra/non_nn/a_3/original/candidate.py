import math
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.parallel import _get_threadpool_controller


class _StyleAnalyzer:
    def __init__(self):
        self.tokenize = TfidfVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\w+|[^\w\s]+|\s{2,}",
        ).build_tokenizer()

    @staticmethod
    def _shape(t):
        if t.isspace():
            return "_"
        if t.isdecimal():
            return "D" + str(min(len(t), 5))
        if t.isupper():
            return "U" if len(t) > 1 else "I"
        if t.istitle():
            return "T"
        if t.islower():
            return "L"
        if t.isalnum():
            return "M"
        return t[:6]

    def __call__(self, text):
        tokens = self.tokenize(text)
        shapes = [self._shape(t) for t in tokens]
        n = len(tokens)
        yield "LEN" + str(min(30, n // 5))
        yield "SIZE" + str(min(35, len(text) // 20))
        if not n:
            return

        for i, (token, shape) in enumerate(zip(tokens, shapes)):
            if token.isspace():
                token = "_"
            if token.isdecimal():
                token = shape
            if len(token) > 36:
                token = token[:36]
            yield "W" + token
            if i < 8:
                yield "H" + token
            if i < 3:
                yield "B" + str(i) + "=" + token
            if i >= n - 4:
                yield "E" + token

            if i:
                prev = tokens[i - 1]
                if (
                    not token.isalnum()
                    or not prev.isalnum()
                    or token.isupper()
                    or prev.isupper()
                ):
                    yield "P" + prev[:24] + " " + token
                if i < 10:
                    yield "F" + prev[:24] + " " + token

            if i >= 2:
                yield "S" + "".join(shapes[i - 2:i + 1])
            if i >= 4:
                yield "Q" + "".join(shapes[i - 4:i + 1])
            if i < 18 and i >= 3:
                yield "A" + "".join(shapes[i - 3:i + 1])

            if not token.isalnum():
                yield "J" + token + str(min(8, i // 5))
                if i and i + 1 < n:
                    yield (
                        "C" + shapes[i - 1] + token + shapes[i + 1]
                    )
                    if token in ("(", ")", "-", "--", ":", "/", "\\"):
                        yield (
                            "R" + tokens[i - 1][:20]
                            + token + tokens[i + 1][:20]
                        )

        yield "START" + "".join(shapes[:7])
        yield "END" + "".join(shapes[-5:])


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")
        self.views = []
        self.kernel_models = []
        self.pair_models = []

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
             .replace("&#038;", " and ")
             .replace("&nbsp;", " ")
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
            )
        if kind == 3:
            return TfidfVectorizer(
                analyzer="char",
                lowercase=False,
                ngram_range=(3, 5),
                min_df=7,
                max_features=650000,
                sublinear_tf=True,
                dtype=np.float32,
            )
        return TfidfVectorizer(
            analyzer=_StyleAnalyzer(),
            lowercase=False,
            min_df=3,
            max_df=0.80,
            max_features=350000,
            sublinear_tf=True,
            dtype=np.float32,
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
                word * np.float32(0.815),
                phrase * np.float32(0.57946),
            ),
            format="csr",
            dtype=np.float32,
        )
        normalize(z, norm="l2", copy=False)
        z.sort_indices()
        return z

    @staticmethod
    def _fit_linear(x, y, seed):
        model = LinearSVC(
            C=1.65,
            dual=True,
            tol=0.0005,
            max_iter=1600,
            random_state=seed,
        )
        model.fit(x, y)
        w = model.coef_.astype(np.float32)
        b = model.intercept_.astype(np.float32)
        del model

        binary = x.copy()
        binary.data.fill(1.0)
        totals = np.asarray(binary.sum(axis=0)).ravel()
        nb_models = []
        evidence = np.empty((4, x.shape[1]), dtype=np.float32)

        for c in range(4):
            positive = y == c
            npos = int(positive.sum())
            nneg = len(y) - npos
            counts = np.asarray(binary[positive].sum(axis=0)).ravel()
            others = (totals - counts) * np.float32(npos / nneg)
            ratio = np.log(
                (counts + np.float32(1.0))
                / (others + np.float32(1.0))
            )
            evidence[c] = (
                np.log(
                    (counts + np.float32(2.0))
                    / (others + np.float32(2.0))
                )
                * np.sqrt(totals / (totals + np.float32(4.0)))
            )
            factor = (
                np.float32(0.17)
                + np.minimum(np.abs(ratio), np.float32(4.5))
            ).astype(np.float32)
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, norm="l2", copy=False)
            model = LinearSVC(
                C=0.95,
                dual=True,
                tol=0.0006,
                max_iter=1400,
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

        return w, b, nb_models, evidence

    @staticmethod
    def _linear_scores(x, models):
        w, b, nb_models, evidence = models
        ordinary = np.asarray(x @ w.T, dtype=np.float32)
        ordinary += b
        nb = np.empty((x.shape[0], 4), dtype=np.float32)
        for c, (factor, coef, intercept) in enumerate(nb_models):
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, norm="l2", copy=False)
            nb[:, c] = np.asarray(z @ coef).ravel() + intercept

        generative = np.asarray(x @ evidence.T, dtype=np.float32)
        strongest = np.zeros_like(generative)
        for i in range(x.shape[0]):
            a, b0 = x.indptr[i:i + 2]
            if b0 > a:
                e = evidence[:, x.indices[a:b0]]
                strongest[i] = e.max(axis=1)

        return np.stack(
            (ordinary, nb, generative, strongest), axis=2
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
            z = head[:d, start:end].T.float() @ projection
            z.div_(
                torch.linalg.vector_norm(
                    z, dim=1, keepdim=True
                ).clamp_min_(1.0e-8)
            )
            latent[start:end].copy_(z)
            del z

        self.projection = projection
        self.latent = latent
        self.latent_dim = d

    def _add_view(self, gram, x, kind, weight, vectorizer, factors):
        n, p = x.shape
        df = np.bincount(x.indices, minlength=p)
        limits = (10000, 4500, 18000, 21000, 3500)
        thresholds = (45, 80, 130, 120, 75)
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

        for start in range(0, n, 384):
            end = min(start + 384, n)
            product = tail[start:end] @ postings
            host = product.toarray()
            del product
            block = torch.from_numpy(host).to(self.device)
            if len(ids):
                common = head[:, start:end].T @ head
                block.add_(common)
                del common
            gram[start:end].add_(block, alpha=weight)
            del host, block

        self.views[kind] = (
            vectorizer, factors, lookup, head, postings, float(weight)
        )

    @staticmethod
    def _kernel_a(s):
        return s * (0.65 + 0.35 * s)

    @staticmethod
    def _kernel_b(s, t):
        return (
            s * (0.23 + 0.12 * s)
            + t * (0.18 + t * (0.34 + 0.13 * t))
        )

    @staticmethod
    def _kernel_style(s):
        return s * (0.58 + 0.42 * s)

    def _convert_kernel_b(self, gram):
        n = gram.shape[0]
        for start in range(0, n, 512):
            end = min(start + 512, n)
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
        diagonal = np.maximum(kernel.diagonal(), 1.0e-7)
        lower = np.where(target > 0.0, 0.0, -cost)
        upper = np.where(target > 0.0, cost, 0.0)
        for _ in range(sweeps):
            largest = 0.0
            for j in rng.permutation(len(beta)):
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
                    if abs(change) > largest:
                        largest = abs(change)
            if largest < 0.0005:
                break
        return beta

    def _solve_class(
        self, gram, target, cost, kind, excluded, rng,
        initial=None, final=False
    ):
        n = len(target)
        bias_kernel = 0.012
        lo = torch.where(target > 0, 0.0, -cost)
        hi = torch.where(target > 0, cost, 0.0)
        if excluded is not None:
            left, right = excluded
            lo[left:right] = 0.0
            hi[left:right] = 0.0

        if initial is None:
            beta = torch.zeros(n, device=self.device)
            scores = torch.zeros_like(beta)
        else:
            beta, scores = initial
            beta = beta.clone()
            scores = scores.clone()

        tolerance = 0.0035 if final else 0.008
        block_size = min(512, n)
        max_blocks = 2600 if final else 2200

        for iteration in range(max_blocks):
            trial = beta + target - scores
            trial.clamp_(min=lo, max=hi)
            violation = (trial - beta).abs()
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
            elif kind == 2:
                rows.mul_(0.58 + 0.42 * rows)
            rows.add_(bias_kernel)

            local = torch.index_select(rows, 1, indices)
            local_np = local.cpu().numpy().astype(np.float64)
            pred_np = scores[indices].cpu().numpy().astype(np.float64)
            beta_np = beta[indices].cpu().numpy().astype(np.float64)
            target_np = target[indices].cpu().numpy().astype(np.float64)

            updated = self._local_coordinates(
                local_np, pred_np, beta_np, target_np,
                cost, rng, 3 if final else 2
            )
            updated_t = torch.from_numpy(
                updated.astype(np.float32)
            ).to(self.device)
            delta = updated_t - beta[indices]
            beta[indices] = updated_t
            scores.addmv_(rows.T, delta)
            del rows, local, local_np, pred_np, beta_np
            del target_np, updated_t, delta, updated

        return beta, scores

    def _train_kernel(self, gram, y, folds, kind, seed):
        n = len(y)
        rng = np.random.RandomState(seed + 671 + 97 * kind)
        cost = (2.65, 2.15, 2.6)[kind]
        coefficients = []
        intercepts = []
        validation = np.empty((n, 4), dtype=np.float32)

        for c in range(4):
            target = torch.from_numpy(
                np.where(y == c, 1.0, -1.0).astype(np.float32)
            ).to(self.device)
            initial = None

            for fi, (left, right) in enumerate(folds):
                beta, scores = self._solve_class(
                    gram, target, cost, kind, (left, right), rng
                )
                validation[left:right, c] = (
                    scores[left:right].cpu().numpy()
                )
                if fi == len(folds) - 1:
                    initial = (beta, scores)
                else:
                    del beta, scores

            beta, scores = self._solve_class(
                gram, target, cost, kind, None, rng,
                initial=initial, final=True
            )
            coefficients.append(beta)
            intercepts.append(float(beta.sum().item()) * 0.012)
            del scores, initial, target

        coef = torch.stack(coefficients).contiguous()
        bias = torch.tensor(
            intercepts, dtype=torch.float32, device=self.device
        )
        return (coef, bias), validation

    @staticmethod
    def _neighbor_statistics(values):
        k = min(64, values.shape[-1])
        top = torch.topk(values, k, dim=-1, sorted=True).values.float()
        return torch.stack(
            (
                top[..., 0],
                top[..., :min(4, k)].mean(dim=-1),
                top[..., :min(16, k)].mean(dim=-1),
                top.mean(dim=-1),
            ),
            dim=-1,
        )

    def _nearest_validation(self, gram, y, folds):
        n = len(y)
        result = np.empty((n, 4, 4), dtype=np.float32)
        positions = np.arange(n)
        for left, right in folds:
            train = (positions < left) | (positions >= right)
            for c in range(4):
                ids = np.flatnonzero(train & (y == c))
                ids = torch.from_numpy(ids).to(self.device)
                for start in range(left, right, 512):
                    end = min(start + 512, right)
                    a = gram[start:end].index_select(1, ids)
                    result[start:end, c] = (
                        self._neighbor_statistics(a).cpu().numpy()
                    )
                    del a
        return result

    @staticmethod
    def _metadata(texts):
        out = np.empty((len(texts), 25), dtype=np.float32)
        for i, s in enumerate(texts):
            length = max(1, len(s))
            words = s.split()
            count = max(1, len(words))
            upper = sum(t.isupper() for t in words)
            title = sum(t.istitle() for t in words)
            digits = sum(ch.isdigit() for ch in s)
            lead = s[:100]
            out[i] = (
                math.log1p(length),
                math.log1p(count),
                length / count,
                upper / count,
                title / count,
                digits / length,
                min(8, s.count("$") + s.count("#36;")),
                min(8, s.count("%")),
                min(8, s.count(":")),
                min(8, s.count("(")),
                min(8, s.count("-")),
                min(8, s.count("\\")),
                min(8, s.count("#")),
                min(8, s.count("&")),
                min(8, s.count("'")),
                min(8, s.count('"')),
                min(8, s.count(",")),
                min(8, s.count(".")),
                int("Reuters" in s),
                int("(AP)" in s or "AP -" in s),
                int("AFP" in s),
                int("PRNewswire" in s or "Business Wire" in s),
                int("http" in s or "www." in s),
                lead.find(" - "),
                lead.find("("),
            )
        return out

    @staticmethod
    def _stack_features(base, meta):
        n = len(base)
        parts = [base.reshape(n, -1), meta]
        core = base[:, :, [0, 1, 2, 3, 4]]
        average = (
            0.31 * core[:, :, 0]
            + 0.25 * core[:, :, 1]
            + 0.18 * core[:, :, 2]
            + 0.13 * core[:, :, 3]
            + 0.13 * core[:, :, 4]
        )
        parts.append(average)
        parts.append(core.std(axis=2))
        parts.append(core.max(axis=2) - core.min(axis=2))
        for j in (0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 14, 15, 16, 18):
            a = base[:, :, j]
            ordered = np.sort(a, axis=1)
            parts.append(a - a.max(axis=1, keepdims=True))
            parts.append((ordered[:, -1] - ordered[:, -2])[:, None])
        for j in (7, 11, 15):
            parts.append(base[:, :, j] - base[:, :, j + 1])
            parts.append(base[:, :, j + 1] - base[:, :, j + 3])
        parts.append(core[:, :, 2] - core[:, :, 0])
        parts.append(core[:, :, 1] - core[:, :, 0])
        for c in range(4):
            for d in range(c + 1, 4):
                parts.append(
                    (average[:, c] - average[:, d])[:, None]
                )
        return np.ascontiguousarray(
            np.concatenate(parts, axis=1), dtype=np.float32
        )

    @staticmethod
    def _pair_features(base, meta, c, d):
        a = base[:, c, :]
        b = base[:, d, :]
        rest = [j for j in range(4) if j != c and j != d]
        other = base[:, rest, :].max(axis=1)
        delta = a - b
        parts = [
            delta,
            a,
            b,
            other[:, :7],
            a[:, :5] - other[:, :5],
            b[:, :5] - other[:, :5],
            delta[:, :5].mean(axis=1, keepdims=True),
            delta[:, :5].std(axis=1, keepdims=True),
            meta,
        ]
        for j in (7, 11, 15):
            parts.append(
                (delta[:, j] - delta[:, j + 3])[:, None]
            )
            parts.append(
                (a[:, j] - a[:, j + 1])[:, None]
            )
            parts.append(
                (b[:, j] - b[:, j + 1])[:, None]
            )
        return np.ascontiguousarray(
            np.concatenate(parts, axis=1), dtype=np.float32
        )

    @staticmethod
    def _prior_scores(base):
        return (
            0.30 * base[:, :, 0]
            + 0.24 * base[:, :, 1]
            + 0.19 * base[:, :, 2]
            + 0.14 * base[:, :, 3]
            + 0.13 * base[:, :, 4]
        )

    def _fit_stack(self, base, meta, y, seed):
        features = self._stack_features(base, meta)
        self.stack_model = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.075,
            max_iter=155,
            max_leaf_nodes=14,
            min_samples_leaf=58,
            l2_regularization=4.5,
            max_bins=192,
            early_stopping=False,
            random_state=seed + 987,
        )
        self.stack_model.fit(features, y)
        del features

        self.pair_models = []
        for c in range(4):
            for d in range(c + 1, 4):
                keep = (y == c) | (y == d)
                features = self._pair_features(
                    base[keep], meta[keep], c, d
                )
                target = (y[keep] == c).astype(np.int32)
                model = HistGradientBoostingClassifier(
                    loss="log_loss",
                    learning_rate=0.075,
                    max_iter=125,
                    max_leaf_nodes=11,
                    min_samples_leaf=50,
                    l2_regularization=4.0,
                    max_bins=192,
                    early_stopping=False,
                    random_state=seed + 1201 + 4 * c + d,
                )
                model.fit(features, target)
                self.pair_models.append((c, d, model))
                del features

    def _stack_predict(self, base, meta):
        features = self._stack_features(base, meta)
        main = self.stack_model.decision_function(features)
        prior = self._prior_scores(base).astype(np.float64)
        scores = 0.78 * main + 0.22 * 3.6 * prior
        order = np.argsort(scores, axis=1)
        first = order[:, -1]
        second = order[:, -2]
        result = first.copy()

        for c, d, model in self.pair_models:
            mask = (
                ((first == c) & (second == d))
                | ((first == d) & (second == c))
            )
            ids = np.flatnonzero(mask)
            if len(ids) == 0:
                continue
            pair_x = self._pair_features(
                base[ids], meta[ids], c, d
            )
            pair = model.decision_function(pair_x)
            margin = (
                0.47 * (main[ids, c] - main[ids, d])
                + 0.38 * pair
                + 0.15 * 3.6 * (prior[ids, c] - prior[ids, d])
            )
            result[ids] = np.where(margin >= 0.0, c, d)
        return result.astype(np.int64)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda")
        self.views = [None] * 5
        self.kernel_models = [None] * 3
        self.pair_models = []
        self.linear_models = None
        self._thread_limits = _get_threadpool_controller().limit(limits=1)

        rng = np.random.RandomState(seed)
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        permutation = rng.permutation(n)
        y = labels[permutation]
        raw = np.asarray(X_train, dtype=object)[permutation]
        texts = self._clean(raw)
        meta = self._metadata(raw)
        self.n_train = n

        edges = np.linspace(0, n, 5, dtype=np.int64)
        folds = [
            (int(edges[i]), int(edges[i + 1])) for i in range(4)
        ]
        base = np.empty((n, 4, 19), dtype=np.float32)
        gram = torch.zeros(
            (n, n), dtype=torch.float16, device=self.device
        )

        for kind, weight in ((3, 0.755), (4, 0.245)):
            vectorizer = self._make_vectorizer(kind)
            x = vectorizer.fit_transform(raw).tocsr()
            exponent = -0.10 if kind == 3 else -0.06
            factors = np.power(
                vectorizer.idf_.astype(np.float32), exponent
            ).astype(np.float32)
            x = self._reweight(x, factors)
            self._add_view(
                gram, x, kind, weight, vectorizer, factors
            )
            del x, vectorizer, factors

        base[:, :, 15:19] = self._nearest_validation(gram, y, folds)
        self.kernel_models[2], base[:, :, 2] = self._train_kernel(
            gram, y, folds, 2, seed
        )
        gram.zero_()
        del raw
        torch.cuda.empty_cache()

        word = None
        phrase = None
        weights = (0.535, 0.205, 0.260)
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
                gram, x, kind, weights[kind], vectorizer, factors
            )
            if kind == 0:
                word = x
            elif kind == 1:
                phrase = x
            del x, vectorizer, factors
        del texts

        linear_x = self._linear_features(word, phrase)
        del word, phrase
        positions = np.arange(n)
        for fi, (left, right) in enumerate(folds):
            train = (positions < left) | (positions >= right)
            models = self._fit_linear(
                linear_x[train], y[train], seed + 17 * fi
            )
            base[left:right, :, 3:7] = self._linear_scores(
                linear_x[left:right], models
            )
            del models

        self.linear_models = self._fit_linear(linear_x, y, seed)
        del linear_x

        base[:, :, 7:11] = self._nearest_validation(gram, y, folds)
        self.kernel_models[0], base[:, :, 0] = self._train_kernel(
            gram, y, folds, 0, seed
        )

        self._convert_kernel_b(gram)
        base[:, :, 11:15] = self._nearest_validation(gram, y, folds)
        self.kernel_models[1], base[:, :, 1] = self._train_kernel(
            gram, y, folds, 1, seed
        )
        del gram
        torch.cuda.empty_cache()

        self.class_indices = [
            torch.from_numpy(
                np.flatnonzero(y == c).astype(np.int64)
            ).to(self.device)
            for c in range(4)
        ]
        self._fit_stack(base, meta, y, seed)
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
                selected.T, weights.half()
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
            q = torch.mv(selected.T, latent_weights.half().float())
            q.div_(torch.linalg.vector_norm(q).clamp_min_(1.0e-8))
            return torch.mv(self.latent, q).clamp_(-1.0, 1.0)
        return torch.zeros(
            self.n_train, dtype=torch.float32, device=self.device
        )

    def _query_neighbors(self, values):
        return torch.stack(
            [
                self._neighbor_statistics(
                    torch.index_select(values, 0, ids)
                )
                for ids in self.class_indices
            ],
            dim=0,
        )

    def _predict_chunk(self, raw):
        m = len(raw)
        texts = self._clean(raw)
        meta = self._metadata(raw)
        matrices = []
        tails = []

        for kind, view in enumerate(self.views):
            vectorizer, factors, lookup, head, postings, weight = view
            source = texts if kind < 3 else raw
            x = vectorizer.transform(source).tocsr()
            x = self._reweight(x, factors)
            matrices.append(x)
            sparse_product = x @ postings
            tails.append(
                torch.from_numpy(sparse_product.toarray()).to(self.device)
            )
            del sparse_product

        linear_x = self._linear_features(matrices[0], matrices[1])
        base = np.empty((m, 4, 19), dtype=np.float32)
        base[:, :, 3:7] = self._linear_scores(
            linear_x, self.linear_models
        )

        coef_a, bias_a = self.kernel_models[0]
        coef_b, bias_b = self.kernel_models[1]
        coef_s, bias_s = self.kernel_models[2]
        gpu_features = []

        for row in range(m):
            s = torch.zeros(
                self.n_train, dtype=torch.float32, device=self.device
            )
            style = torch.zeros_like(s)
            latent_similarity = None

            for kind, view in enumerate(self.views):
                _, _, lookup, head, _, weight = view
                common, ids, values = self._query_head(
                    matrices[kind], row, lookup, head
                )
                common.add_(tails[kind][row])
                if kind < 3:
                    s.add_(common, alpha=weight)
                else:
                    style.add_(common, alpha=weight)
                if kind == 0:
                    latent_similarity = self._query_latent(ids, values)
                del common, ids, values

            k_a = self._kernel_a(s)
            k_b = self._kernel_b(s, latent_similarity)
            k_s = self._kernel_style(style)
            a = torch.mv(coef_a, k_a) + bias_a
            b = torch.mv(coef_b, k_b) + bias_b
            c = torch.mv(coef_s, k_s) + bias_s
            near_a = self._query_neighbors(s)
            near_b = self._query_neighbors(k_b)
            near_s = self._query_neighbors(style)
            gpu_features.append(
                torch.cat(
                    (
                        torch.stack((a, b, c), dim=1),
                        near_a, near_b, near_s,
                    ),
                    dim=1,
                )
            )
            del s, style, k_a, k_b, k_s, latent_similarity

        gpu_features = torch.stack(gpu_features).cpu().numpy()
        base[:, :, :3] = gpu_features[:, :, :3]
        base[:, :, 7:19] = gpu_features[:, :, 3:15]
        return self._stack_predict(base, meta)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 32):
            end = min(start + 32, n)
            result[start:end] = self._predict_chunk(X[start:end])
        return result
