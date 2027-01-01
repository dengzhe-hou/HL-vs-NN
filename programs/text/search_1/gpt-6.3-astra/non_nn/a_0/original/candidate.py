import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.ensemble import GradientBoostingClassifier


def _surface_tokens(text):
    words = text.split()
    tokens = []
    shapes = []
    previous = None
    previous_shape = None
    punctuation = ".,:;!?()[]{}\"'`$%&/\\<>#@+-=*"
    for i, raw in enumerate(words):
        word = raw.strip(punctuation)
        lower = word.lower()
        if word:
            if word.isdigit():
                shape = "D" + str(min(len(word), 5))
            elif word.isupper():
                shape = "U"
            elif word.istitle():
                shape = "T"
            elif word.islower():
                shape = "L"
            elif any(ch.isdigit() for ch in word):
                shape = "N"
            else:
                shape = "M"
            tokens.append("w=" + word)
            if shape in ("U", "T", "M", "N"):
                tokens.append("e=" + lower)
            if i < 9:
                tokens.append("h=" + lower)
            if i < 3:
                tokens.append("p" + str(i) + "=" + lower)
            if i >= len(words) - 4:
                tokens.append("f=" + lower)
            if previous is not None:
                tokens.append("b=" + previous + "_" + lower)
                if i < 10:
                    tokens.append("hb=" + previous + "_" + lower)
            previous = lower
        else:
            shape = "P"

        left = raw[:1] if raw[:1] in punctuation else ""
        right = raw[-1:] if raw[-1:] in punctuation else ""
        current = left + shape + right
        shapes.append(current)
        tokens.append("s=" + current)
        if previous_shape is not None:
            tokens.append("ss=" + previous_shape + "_" + current)
        if len(shapes) >= 3:
            tokens.append("sss=" + "_".join(shapes[-3:]))
        if i < 12:
            tokens.append("pos" + str(i) + "=" + current)
        if left or right:
            tokens.append("r=" + raw)
            if word:
                tokens.append("a=" + left + lower + right)
        if "\\" in raw or "#" in raw or "&" in raw:
            tokens.append("html=" + raw.lower())
        previous_shape = current

    if shapes:
        tokens.append("start=" + "_".join(shapes[:3]))
        tokens.append("end=" + "_".join(shapes[-3:]))
    return tokens


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")
        self.views = []
        self.tile = 3200
        self.pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]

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
             .replace("&#38;", " and ")
             .replace("&nbsp;", " ")
             .replace("\\", " ")
             .replace("<br>", " ")
             .replace("<br />", " ")
            for s in X
        ]

    @staticmethod
    def _vectorizer(kind):
        common = dict(
            sublinear_tf=True,
            dtype=np.float32,
            norm=None,
        )
        if kind == 0:
            return TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w\w+\b",
                min_df=2,
                max_df=0.70,
                **common,
            )
        if kind == 1:
            return TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w\w+\b",
                ngram_range=(2, 3),
                min_df=2,
                max_features=720000,
                **common,
            )
        if kind == 2:
            return TfidfVectorizer(
                analyzer="char_wb",
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(3, 5),
                min_df=5,
                max_features=410000,
                **common,
            )
        return TfidfVectorizer(
            analyzer=_surface_tokens,
            min_df=3,
            max_df=0.94,
            max_features=340000,
            **common,
        )

    @staticmethod
    def _prepare(x, factors):
        x = x.tocsr()
        x.sort_indices()
        if factors is not None:
            x.data *= factors[x.indices]
        normalize(x, norm="l2", copy=False)
        return x

    @staticmethod
    def _join(matrices, weights):
        x = sp.hstack(
            [a * np.float32(w) for a, w in zip(matrices, weights)],
            format="csr",
            dtype=np.float32,
        )
        x.sort_indices()
        normalize(x, norm="l2", copy=False)
        return x

    @staticmethod
    def _style(X):
        out = np.empty((len(X), 33), dtype=np.float32)
        for i, s in enumerate(X):
            words = s.split()
            n = max(len(words), 1)
            length = max(len(s), 1)
            low = s.lower()
            first = words[:12]
            uppercase = sum(w.isupper() for w in words)
            titled = sum(w.istitle() for w in words)
            numbers = sum(any(c.isdigit() for c in w) for w in words)
            out[i] = (
                len(s),
                len(words),
                length / n,
                uppercase / n,
                titled / n,
                numbers / n,
                sum(w.isupper() for w in first),
                sum(w.istitle() for w in first),
                sum(c.isdigit() for c in s) / length,
                s.count("."),
                s.count(","),
                s.count(":"),
                s.count(";"),
                s.count("-"),
                s.count("("),
                s.count(")"),
                s.count("$") + s.count("#36;"),
                s.count("%"),
                s.count("\\"),
                s.count("#"),
                s.count("&"),
                s.count("'") + s.count("#39;"),
                s.count('"') + s.count("&quot;"),
                s.count("  "),
                float(s.rstrip().endswith(".")),
                float("(ap)" in low),
                float("(reuters)" in low),
                float("(afp)" in low),
                float("reuters" in low),
                float(" -- " in s),
                float(" - " in s),
                min(s.find("(") if "(" in s else 500, 500),
                min(s.find(".") if "." in s else 500, 500),
            )
        return out

    def _dense_head(self, x, ids):
        n = x.shape[0]
        h = len(ids)
        head = torch.empty(
            (h, n), dtype=torch.float16, device=self.device
        )
        xt = x.T.tocsr()
        for a in range(0, h, 384):
            b = min(a + 384, h)
            host = xt[ids[a:b]].toarray()
            head[a:b].copy_(torch.from_numpy(host))
            del host
        del xt
        return head

    def _latent_fit(self, head):
        h, n = head.shape
        d = min(h, 8192)
        rank = min(d, 1024)
        covariance = torch.zeros(
            (d, d), dtype=torch.float32, device=self.device
        )
        for a in range(0, n, 3072):
            b = min(a + 3072, n)
            block = head[:d, a:b].float()
            covariance.addmm_(block, block.T)
            del block

        values, vectors = torch.linalg.eigh(covariance)
        del covariance
        values = values[-rank:].clamp_min(1.0e-5)
        projection = vectors[:, -rank:].contiguous()
        projection.mul_(values.pow(-0.19).unsqueeze(0))
        del vectors, values

        latent = torch.empty(
            (n, rank), device=self.device, dtype=torch.float32
        )
        for a in range(0, n, 3072):
            b = min(a + 3072, n)
            z = head[:d, a:b].T.float() @ projection
            z.div_(
                torch.linalg.vector_norm(z, dim=1, keepdim=True)
                .clamp_min_(1.0e-8)
            )
            latent[a:b].copy_(z)
            del z

        self.latent_dim = d
        self.projection = projection
        self.latent = latent

    def _make_gram(self, n):
        self.bounds = [
            (a, min(a + self.tile, n)) for a in range(0, n, self.tile)
        ]
        return [
            [
                torch.zeros(
                    (b - a, d - c),
                    device=self.device,
                    dtype=torch.float16,
                )
                for c, d in self.bounds[:i + 1]
            ]
            for i, (a, b) in enumerate(self.bounds)
        ]

    def _add_view(self, gram, x, kind, weight, vectorizer, factors):
        n, p = x.shape
        df = np.bincount(x.indices, minlength=p)
        limits = (9500, 3600, 15500, 7200)
        thresholds = (45, 80, 115, 65)
        ids = np.flatnonzero(df >= thresholds[kind])
        ids = ids[np.argsort(-df[ids], kind="stable")]
        ids = ids[:limits[kind]].astype(np.int32)
        if kind == 0 and len(ids) < min(8192, p):
            ids = np.argsort(-df, kind="stable")[:min(9500, p)]
            ids = ids.astype(np.int32)

        lookup = np.full(p, -1, dtype=np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)
        head = self._dense_head(x, ids)
        if kind == 0:
            self._latent_fit(head)

        tail = x.copy()
        tail.data[lookup[tail.indices] >= 0] = 0.0
        tail.eliminate_zeros()
        postings = tail.T.tocsr()
        postings.sort_indices()
        del df

        for i, (a, b) in enumerate(self.bounds):
            for start in range(a, b, 400):
                end = min(start + 400, b)
                product = tail[start:end] @ postings
                host = product.toarray()
                del product
                block = torch.from_numpy(host[:, :b].copy()).to(self.device)
                del host
                if len(ids):
                    common = head[:, start:end].T @ head[:, :b]
                    block.add_(common)
                    del common
                block.mul_(weight)
                for j, (c, d) in enumerate(self.bounds[:i + 1]):
                    gram[i][j][start - a:end - a].add_(block[:, c:d])
                del block

        self.views.append(
            (vectorizer, factors, lookup, head, postings, float(weight))
        )
        del tail

    @staticmethod
    def _kernel(s, t, kind):
        if kind == 0:
            return s * (0.60 + s * (0.32 + 0.08 * s))
        if kind == 1:
            return (
                s * (0.22 + 0.10 * s)
                + t * (0.16 + t * (0.31 + 0.11 * t))
                + 0.10 * s * t
            )
        return (
            s * (0.49 + 0.31 * s)
            + t * (0.055 + 0.075 * t)
            + 0.07 * s * t
        )

    def _kernel_tile(self, gram, i, j, kind):
        a, b = self.bounds[i]
        c, d = self.bounds[j]
        s = gram[i][j].float()
        if kind == 2:
            s.mul_(1.0 / 1.34)
        if kind == 0:
            t = None
        else:
            t = self.latent[a:b] @ self.latent[c:d].T
            t.clamp_(-1.0, 1.0)
        k = self._kernel(s, t, kind)
        k.add_(0.018)
        if i == j:
            k = torch.tril(k) + torch.tril(k, diagonal=-1).T
        return k

    def _ridge_loo(self, gram, y, kind, ridge):
        device = self.device
        n = len(y)
        target = np.eye(4, dtype=np.float32)[y] - np.float32(0.25)
        target = torch.from_numpy(target).to(device)
        lower = []
        count = len(self.bounds)

        for i, (a, b) in enumerate(self.bounds):
            row = []
            for j in range(i + 1):
                k = self._kernel_tile(gram, i, j, kind)
                if i == j:
                    for q in range(j):
                        k.addmm_(row[q], row[q].T, alpha=-1.0)
                    k.diagonal().add_(ridge)
                    factor = torch.linalg.cholesky(k)
                else:
                    for q in range(j):
                        k.addmm_(row[q], lower[j][q].T, alpha=-1.0)
                    factor = torch.linalg.solve_triangular(
                        lower[j][j], k.T, upper=False
                    ).T.contiguous()
                row.append(factor)
                del k, factor
            lower.append(row)

        rhs = []
        for i, (a, b) in enumerate(self.bounds):
            r = target[a:b].clone()
            for j in range(i):
                r.addmm_(lower[i][j], rhs[j], alpha=-1.0)
            rhs.append(
                torch.linalg.solve_triangular(
                    lower[i][i], r, upper=False
                )
            )
            del r

        alpha = torch.empty((n, 4), device=device, dtype=torch.float32)
        for i in range(count - 1, -1, -1):
            a, b = self.bounds[i]
            r = rhs[i].clone()
            for j in range(i + 1, count):
                c, d = self.bounds[j]
                r.addmm_(lower[j][i].T, alpha[c:d], alpha=-1.0)
            alpha[a:b].copy_(
                torch.linalg.solve_triangular(
                    lower[i][i].T, r, upper=True
                )
            )
            del r
        del rhs

        inverse_diag = torch.zeros(
            n, device=device, dtype=torch.float32
        )
        for i, (a, b) in enumerate(self.bounds):
            diagonal = lower[i][i]
            for j in range(i):
                c, d = self.bounds[j]
                r = lower[i][j] @ lower[j][j]
                for q in range(j + 1, i):
                    r.addmm_(lower[i][q], lower[q][j])
                r.neg_()
                inv = torch.linalg.solve_triangular(
                    diagonal, r, upper=False
                )
                lower[i][j] = inv
                inverse_diag[c:d].add_((inv * inv).sum(dim=0))
                del r, inv

            identity = torch.eye(
                b - a, device=device, dtype=torch.float32
            )
            inv = torch.linalg.solve_triangular(
                diagonal, identity, upper=False
            )
            lower[i][i] = inv
            inverse_diag[a:b].add_((inv * inv).sum(dim=0))
            del identity, diagonal, inv

        loo = target - alpha / inverse_diag.clamp_min(1.0e-7)[:, None]
        bias = alpha.sum(dim=0) * 0.018
        result = (alpha.T.contiguous(), bias)
        validation = loo.cpu().numpy().copy()
        del lower, target, inverse_diag, loo, alpha
        torch.cuda.empty_cache()
        return result, validation

    def _gram_rows(self, gram, i, start, end):
        a, b = self.bounds[i]
        result = torch.empty(
            (end - start, self.n_train),
            dtype=torch.float16,
            device=self.device,
        )
        for j, (c, d) in enumerate(self.bounds):
            if j <= i:
                result[:, c:d].copy_(gram[i][j][start - a:end - a])
            else:
                result[:, c:d].copy_(
                    gram[j][i][:, start - a:end - a].T
                )
        return result

    @staticmethod
    def _neighbor_values(values, class_indices):
        maxima = []
        local = []
        broad = []
        for ids in class_indices:
            v = values.index_select(1, ids)
            k = min(32, v.shape[1])
            best = torch.topk(v, k, dim=1, sorted=True).values.float()
            maxima.append(best[:, 0])
            local.append(best[:, :min(6, k)].mean(dim=1))
            broad.append(best.mean(dim=1))
            del v, best
        return torch.stack(
            (
                torch.stack(maxima, dim=1),
                torch.stack(local, dim=1),
                torch.stack(broad, dim=1),
            ),
            dim=2,
        )

    def _nearest_loo(self, gram, latent):
        features = np.empty(
            (self.n_train, 4, 3), dtype=np.float32
        )
        for i, (a, b) in enumerate(self.bounds):
            for start in range(a, b, 320):
                end = min(start + 320, b)
                s = self._gram_rows(gram, i, start, end)
                if latent:
                    t = self.latent[start:end] @ self.latent.T
                    t.clamp_(-1.0, 1.0)
                    values = self._kernel(s.float(), t, 1)
                    del t, s
                else:
                    values = s
                rows = torch.arange(end - start, device=self.device)
                values[rows, rows + start] = -1.0
                features[start:end] = self._neighbor_values(
                    values, self.class_indices
                ).cpu().numpy()
                del values, rows
        return features

    @staticmethod
    def _svm(x, y, seed, cost):
        model = LinearSVC(
            C=cost,
            dual=True,
            tol=0.0006,
            max_iter=1400,
            intercept_scaling=0.12,
            random_state=seed,
        )
        model.fit(x, y)
        return (
            np.ascontiguousarray(model.coef_, dtype=np.float32),
            np.asarray(model.intercept_, dtype=np.float32),
        )

    @staticmethod
    def _score_svm(x, model):
        w, b = model
        return np.asarray(x @ w.T, dtype=np.float32) + b

    @staticmethod
    def _weighted(x, factor):
        z = x.copy()
        z.data *= factor[z.indices]
        normalize(z, norm="l2", copy=False)
        return z

    def _train_linear(self, x, surface, y, seed):
        ordinary = self._svm(x, y, seed, 1.55)
        surface_model = self._svm(surface, y, seed + 11, 1.10)

        binary = x.copy()
        binary.data.fill(1.0)
        totals = np.asarray(binary.sum(axis=0)).ravel()
        counts = [
            np.asarray(binary[y == c].sum(axis=0)).ravel()
            for c in range(4)
        ]
        del binary

        sizes = np.bincount(y, minlength=4)
        nb = []
        for c in range(4):
            positive = y == c
            ratio = np.log(
                (counts[c] + np.float32(1.2))
                / (
                    (totals - counts[c])
                    * np.float32(sizes[c] / (len(y) - sizes[c]))
                    + np.float32(1.2)
                )
            )
            factor = (
                np.float32(0.19)
                + np.minimum(np.abs(ratio), np.float32(4.5))
            ).astype(np.float32)
            z = self._weighted(x, factor)
            model = self._svm(
                z, positive.astype(np.int32), seed + 20 + c, 0.92
            )
            nb.append((factor, model))
            del z

        pairs = []
        for k, (a, b) in enumerate(self.pairs):
            mask = (y == a) | (y == b)
            ratio = np.log(
                (counts[a] + np.float32(1.6))
                / (
                    counts[b] * np.float32(sizes[a] / sizes[b])
                    + np.float32(1.6)
                )
            )
            factor = (
                np.float32(0.45)
                + np.minimum(np.abs(ratio), np.float32(4.0))
            ).astype(np.float32)
            z = self._weighted(x[mask], factor)
            model = self._svm(
                z,
                (y[mask] == a).astype(np.int32),
                seed + 40 + k,
                1.10,
            )
            pairs.append((factor, model))
            del z
        return ordinary, surface_model, nb, pairs

    def _linear_scores(self, x, surface, models):
        ordinary, surface_model, nb, pairs = models
        n = x.shape[0]
        scores = np.empty((n, 4, 3), dtype=np.float32)
        scores[:, :, 0] = self._score_svm(x, ordinary)
        scores[:, :, 1] = self._score_svm(surface, surface_model)
        for c, (factor, model) in enumerate(nb):
            z = self._weighted(x, factor)
            scores[:, c, 2] = self._score_svm(z, model).ravel()
            del z
        margins = np.empty((n, len(pairs)), dtype=np.float32)
        for k, (factor, model) in enumerate(pairs):
            z = self._weighted(x, factor)
            margins[:, k] = self._score_svm(z, model).ravel()
            del z
        return scores, margins

    def _linear_oof(self, x, surface, y, seed):
        n = len(y)
        scores = np.empty((n, 4, 3), dtype=np.float32)
        margins = np.empty((n, 6), dtype=np.float32)
        indices = np.arange(n)
        for fold in range(5):
            valid = indices[fold::5]
            train = indices[indices % 5 != fold]
            models = self._train_linear(
                x[train], surface[train], y[train],
                seed + 101 * (fold + 1),
            )
            scores[valid], margins[valid] = self._linear_scores(
                x[valid], surface[valid], models
            )
            del models
        self.linear_models = self._train_linear(
            x, surface, y, seed + 1001
        )
        return scores, margins

    @staticmethod
    def _pair_features(scores, margins, style, a, b, k):
        diff = scores[:, a] - scores[:, b]
        sa = scores[:, a]
        sb = scores[:, b]
        other = [c for c in range(4) if c != a and c != b]
        strongest = np.maximum(
            scores[:, other[0], :6], scores[:, other[1], :6]
        )
        confidence = np.maximum(sa[:, :6], sb[:, :6]) - strongest

        base = (
            np.float32(0.28) * diff[:, 0]
            + np.float32(0.22) * diff[:, 1]
            + np.float32(0.24) * diff[:, 2]
            + np.float32(0.13) * diff[:, 3]
            + np.float32(0.06) * diff[:, 4]
            + np.float32(0.07) * diff[:, 5]
        )
        pair = margins[:, k]
        extra = np.column_stack((
            base,
            pair,
            base + np.float32(0.26) * pair,
            diff[:, 0] + diff[:, 1] + diff[:, 2],
            diff[:, 3] + diff[:, 4] + diff[:, 5],
            diff[:, 0] - diff[:, 1],
            diff[:, 2] - diff[:, 0],
            diff[:, 4] - diff[:, 3],
            np.maximum(sa[:, 6], sb[:, 6]),
            np.maximum(sa[:, 9], sb[:, 9]),
            sa[:, 6] - sa[:, 7],
            sb[:, 6] - sb[:, 7],
            sa[:, 9] - sa[:, 10],
            sb[:, 9] - sb[:, 10],
            np.maximum(sa[:, 0], sb[:, 0]),
            np.maximum(sa[:, 1], sb[:, 1]),
            np.minimum(sa[:, 0], sb[:, 0]),
            np.minimum(sa[:, 1], sb[:, 1]),
        ))
        return np.ascontiguousarray(
            np.hstack((
                diff,
                sa[:, :6],
                sb[:, :6],
                confidence,
                extra,
                style,
            )),
            dtype=np.float32,
        )

    def _fit_meta(self, scores, margins, style, y, seed):
        self.meta = []
        for k, (a, b) in enumerate(self.pairs):
            mask = (y == a) | (y == b)
            f = self._pair_features(
                scores[mask], margins[mask], style[mask], a, b, k
            )
            target = (y[mask] == a).astype(np.int32)
            model = GradientBoostingClassifier(
                loss="log_loss",
                learning_rate=0.075,
                n_estimators=145,
                max_depth=3,
                min_samples_leaf=85,
                max_features=0.68,
                subsample=0.88,
                random_state=seed + 3000 + k,
            )
            model.fit(f, target)
            self.meta.append(model)
            del f, target

    def _meta_predict(self, scores, margins, style):
        n = len(scores)
        votes = np.zeros((n, 4), dtype=np.float64)
        support = np.zeros((n, 4), dtype=np.float64)
        log_support = np.zeros((n, 4), dtype=np.float64)
        for k, (a, b) in enumerate(self.pairs):
            f = self._pair_features(scores, margins, style, a, b, k)
            decision = self.meta[k].decision_function(f)
            decision = np.clip(decision, -13.0, 13.0)
            p = 1.0 / (1.0 + np.exp(-decision))
            votes[:, a] += decision >= 0.0
            votes[:, b] += decision < 0.0
            support[:, a] += p
            support[:, b] += 1.0 - p
            log_support[:, a] += np.log(p)
            log_support[:, b] += np.log1p(-p)
        combined = (
            votes
            + 0.19 * support
            + 0.035 * np.maximum(log_support, -15.0)
        )
        return combined.argmax(axis=1).astype(np.int64)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device("cuda")
        self.views = []
        self.kernel_models = []
        self.linear_models = None
        self.meta = []
        rng = np.random.RandomState(seed)
        permutation = rng.permutation(len(y_train))
        y = np.asarray(y_train, dtype=np.int64)[permutation]
        raw = np.asarray(X_train, dtype=object)[permutation]
        texts = self._clean(raw)
        style = self._style(raw)
        n = len(y)
        self.n_train = n
        self.class_indices = [
            torch.from_numpy(
                np.flatnonzero(y == c).astype(np.int64)
            ).to(self.device)
            for c in range(4)
        ]

        gram = self._make_gram(n)
        weights = (0.545, 0.205, 0.250)
        word = None
        phrase = None

        for kind in range(3):
            vectorizer = self._vectorizer(kind)
            x = vectorizer.fit_transform(texts)
            if kind == 0:
                factors = np.power(
                    vectorizer.idf_.astype(np.float32), -0.17
                ).astype(np.float32)
            elif kind == 2:
                factors = np.power(
                    vectorizer.idf_.astype(np.float32), -0.10
                ).astype(np.float32)
            else:
                factors = None
            x = self._prepare(x, factors)
            self._add_view(
                gram, x, kind, weights[kind], vectorizer, factors
            )
            if kind == 0:
                word = x
            elif kind == 1:
                phrase = x
            del x
        del texts

        linear_x = self._join((word, phrase), (0.825, 0.565))
        del word, phrase

        near_a = self._nearest_loo(gram, False)
        near_b = self._nearest_loo(gram, True)
        torch.cuda.empty_cache()

        validations = []
        for kind, ridge in ((0, 0.23), (1, 0.27)):
            model, val = self._ridge_loo(gram, y, kind, ridge)
            self.kernel_models.append(model)
            validations.append(val)
            del model, val

        vectorizer = self._vectorizer(3)
        surface = vectorizer.fit_transform(raw)
        factors = np.power(
            vectorizer.idf_.astype(np.float32), -0.13
        ).astype(np.float32)
        surface = self._prepare(surface, factors)
        self._add_view(
            gram, surface, 3, 0.34, vectorizer, factors
        )
        del raw
        torch.cuda.empty_cache()

        model, val = self._ridge_loo(gram, y, 2, 0.145)
        self.kernel_models.append(model)
        validations.append(val)
        del gram, model, val
        torch.cuda.empty_cache()

        linear_scores, pair_margins = self._linear_oof(
            linear_x, surface, y, seed
        )
        del linear_x, surface

        scores = np.concatenate((
            np.stack(validations, axis=2),
            linear_scores,
            near_a,
            near_b,
        ), axis=2).astype(np.float32, copy=False)

        self._fit_meta(scores, pair_margins, style, y, seed)
        return self

    def _query_head(self, x, row, lookup, head):
        a, b = x.indptr[row:row + 2]
        mapped = lookup[x.indices[a:b]]
        keep = mapped >= 0
        ids = torch.from_numpy(
            mapped[keep].astype(np.int64)
        ).to(self.device)
        weights = torch.from_numpy(
            x.data[a:b][keep].astype(np.float32, copy=False)
        ).to(self.device)
        if len(ids):
            selected = head.index_select(0, ids)
            similarity = torch.mv(
                selected.T, weights.half()
            ).float()
            del selected
        else:
            similarity = torch.zeros(
                self.n_train, dtype=torch.float32, device=self.device
            )
        return similarity, ids, weights

    def _query_latent(self, ids, weights):
        valid = ids < self.latent_dim
        selected_ids = ids[valid]
        if len(selected_ids):
            selected = self.projection.index_select(0, selected_ids)
            q = torch.mv(selected.T, weights[valid].half().float())
            q.div_(torch.linalg.vector_norm(q).clamp_min_(1.0e-8))
            return torch.mv(self.latent, q).clamp_(-1.0, 1.0)
        return torch.zeros(
            self.n_train, dtype=torch.float32, device=self.device
        )

    def _predict_chunk(self, raw):
        texts = self._clean(raw)
        style = self._style(raw)
        matrices = []
        tails = []

        for kind, view in enumerate(self.views):
            vectorizer, factors, lookup, head, postings, weight = view
            x = vectorizer.transform(raw if kind == 3 else texts)
            x = self._prepare(x, factors)
            matrices.append(x)
            product = x @ postings
            tails.append(
                torch.from_numpy(product.toarray()).to(self.device)
            )
            del product

        linear_x = self._join(
            (matrices[0], matrices[1]), (0.825, 0.565)
        )
        linear_scores, margins = self._linear_scores(
            linear_x, matrices[3], self.linear_models
        )
        del linear_x

        result = []
        for row in range(len(raw)):
            s = torch.zeros(
                self.n_train, dtype=torch.float16, device=self.device
            )
            latent = None
            for kind in range(3):
                _, _, lookup, head, _, weight = self.views[kind]
                common, ids, values = self._query_head(
                    matrices[kind], row, lookup, head
                )
                common.add_(tails[kind][row])
                common.mul_(weight)
                s.add_(common)
                if kind == 0:
                    latent = self._query_latent(ids, values)
                del common, ids, values

            base = s.float()
            ka = self._kernel(base, latent, 0)
            kb = self._kernel(base, latent, 1)
            coef, bias = self.kernel_models[0]
            score_a = torch.mv(coef, ka) + bias
            coef, bias = self.kernel_models[1]
            score_b = torch.mv(coef, kb) + bias
            near_a = self._neighbor_values(
                s.unsqueeze(0), self.class_indices
            )[0]
            near_b = self._neighbor_values(
                kb.unsqueeze(0), self.class_indices
            )[0]
            del base, ka, kb

            _, _, lookup, head, _, weight = self.views[3]
            common, ids, values = self._query_head(
                matrices[3], row, lookup, head
            )
            common.add_(tails[3][row])
            common.mul_(weight)
            s.add_(common)
            del common, ids, values
            kc = self._kernel(s.float() * (1.0 / 1.34), latent, 2)
            coef, bias = self.kernel_models[2]
            score_c = torch.mv(coef, kc) + bias

            result.append(torch.cat((
                torch.stack((score_a, score_b, score_c), dim=1),
                near_a,
                near_b,
            ), dim=1))
            del s, latent, kc, near_a, near_b
            del score_a, score_b, score_c

        features = torch.stack(result).cpu().numpy()
        scores = np.concatenate((
            features[:, :, :3],
            linear_scores,
            features[:, :, 3:],
        ), axis=2)
        return self._meta_predict(scores, margins, style)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 32):
            end = min(start + 32, n)
            result[start:end] = self._predict_chunk(X[start:end])
        return result
