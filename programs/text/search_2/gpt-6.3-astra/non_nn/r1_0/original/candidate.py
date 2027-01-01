import time
import numpy as np
import scipy.sparse as sp
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_DIGITS = str.maketrans("0123456789", "0000000000")


def _clean(s):
    s = s.lower()
    s = s.replace("&amp;", " and ")
    s = s.replace("&quot;", " ").replace("&lt;", " ").replace("&gt;", " ")
    s = s.replace("&#39;", "'").replace("#39;", "'")
    s = s.replace("&#36;", "$").replace("#36;", "$")
    s = s.replace("&#34;", " ").replace("#34;", " ")
    s = s.replace("&nbsp;", " ").replace("\\", " ")
    s = s.replace("'s ", " ").replace("’s ", " ")
    s = s.replace("$", " usdollar ").replace("%", " percent ")
    s = s.replace("£", " gbpound ").replace("€", " euro ")
    s = s.replace("u.s.", " us ").replace("u.n.", " un ")
    s = s.replace("u.k.", " uk ")
    return " ".join(s.split())


def _prefix(s):
    return " ".join(s.split(None, 10)[:10])


def _word_vectorizer(ngram_range, min_df, max_df, max_features=None):
    return TfidfVectorizer(
        lowercase=False,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )


class Classifier:
    def __init__(self):
        self.views = []
        self.nb_vec = None
        self.nb_weights = None
        self.nb_intercept = None
        self.ovr_coef = None
        self.multi_coef = None

    def _fit_nb(self, texts, y, seed):
        vec = _word_vectorizer((1, 3), 2, 0.65, 850000)
        x = vec.fit_transform(texts).tocsr()
        x.sort_indices()
        n, d = x.shape

        counts = np.bincount(x.indices, minlength=d).astype(np.float64)
        weights = np.empty((d, 4), dtype=np.float32)
        intercept = np.empty(4, dtype=np.float32)

        for c in range(4):
            positive = y == c
            xp = x[positive]
            pos = np.bincount(xp.indices, minlength=d).astype(np.float64)
            del xp

            npos = int(positive.sum())
            nneg = n - npos

            ratio = np.log(
                (pos + 1.0) * (nneg + 2.0)
                / ((counts - pos + 1.0) * (npos + 2.0))
            )
            scale = (0.35 + np.minimum(np.abs(ratio), 4.5)).astype(np.float32)

            z = x.copy()
            z.data *= scale[z.indices]
            normalize(z, norm="l2", copy=False)

            model = LinearSVC(
                C=1.6,
                dual=True,
                loss="squared_hinge",
                tol=0.0002,
                max_iter=1500,
                random_state=seed + c,
            )
            model.fit(z, positive.astype(np.int32))

            weights[:, c] = model.coef_[0].astype(np.float32) * scale
            intercept[c] = model.intercept_[0]

            if c == 0:
                scales = np.empty((d, 4), dtype=np.float32)
            scales[:, c] = scale
            del z, model, pos, ratio, scale

        self.nb_vec = vec
        self.nb_weights = weights
        self.nb_scales = scales
        self.nb_intercept = intercept

    @staticmethod
    def _add_gram(gram, x, weight):
        n, d = x.shape
        df = np.bincount(x.indices, minlength=d)
        common = np.flatnonzero(df >= 160)
        rare = np.flatnonzero(df < 160)

        if common.size:
            xc = x[:, common].tocsc()
            width = 8192
            block = torch.empty(
                (n, min(width, common.size)),
                device="cuda",
                dtype=torch.float16,
            )

            for start in range(0, common.size, width):
                end = min(start + width, common.size)
                k = end - start
                part = block[:, :k]
                part.zero_()

                lo = int(xc.indptr[start])
                hi = int(xc.indptr[end])
                rows = xc.indices[lo:hi].astype(np.int64, copy=False)
                cols = np.repeat(
                    np.arange(k, dtype=np.int64),
                    np.diff(xc.indptr[start:end + 1]),
                )
                rr = torch.from_numpy(rows).to("cuda")
                cc = torch.from_numpy(cols).to("cuda")
                vv = torch.from_numpy(xc.data[lo:hi]).to(
                    device="cuda", dtype=torch.float16
                )
                part[rr, cc] = vv
                del rr, cc, vv, rows, cols

                for i in range(0, n, 4096):
                    j = min(i + 4096, n)
                    gram[i:j].addmm_(
                        part[i:j], part.t(), beta=1.0, alpha=weight
                    )

            del block, part, xc

        if rare.size:
            xr = x[:, rare].tocsr()
            xr.sort_indices()
            xt = xr.transpose().tocsr()

            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                product = xr[start:end] @ xt
                dense = product.toarray()
                del product
                gpu = torch.from_numpy(dense).to(
                    device="cuda", dtype=torch.float16
                )
                gram[start:end].add_(gpu, alpha=weight)
                del dense, gpu

            del xr, xt

    @staticmethod
    def _refresh_scores(gram, coef, scores):
        n = gram.shape[0]
        for start in range(0, n, 2048):
            end = min(start + 2048, n)
            block = gram[start:end].float()
            scores[:, start:end].copy_(torch.mm(coef.t(), block.t()))
            del block

    @staticmethod
    def _solve_ovr(gram, y, rng, deadline):
        n = len(y)
        device = gram.device
        labels = torch.from_numpy(y.astype(np.int64)).to(device)
        targets = torch.full((n, 4), -1.0, device=device)
        targets.scatter_(1, labels[:, None], 1.0)

        coef = torch.zeros((n, 4), device=device)
        scores = torch.zeros((4, n), device=device)
        diag = gram.diagonal().float().contiguous()
        reg = 0.20
        inv = (diag + reg).reciprocal()
        changes = torch.empty((n, 4), device=device)
        active = np.arange(n, dtype=np.int64)
        all_rows = active.copy()

        for epoch in range(38):
            if epoch and time.monotonic() >= deadline:
                break

            if epoch % 5 == 0:
                active = all_rows.copy()
            rng.shuffle(active)

            changes.zero_()
            for idx in active:
                i = int(idx)
                old = coef[i]
                sign = targets[i]
                residual = sign - scores[:, i] - reg * old
                new = torch.clamp_min(
                    (old + residual * inv[i]) * sign, 0.0
                ) * sign
                delta = new - old
                scores.addcmul_(delta[:, None], gram[i][None, :])
                old.copy_(new)
                changes[i].copy_(delta)

            max_change = float(changes.abs().max().item())

            if epoch % 5 == 0 and epoch >= 5 and max_change < 0.0006:
                break

            if epoch % 8 == 7:
                Classifier._refresh_scores(gram, coef, scores)

            if epoch >= 1:
                margin = targets * scores.t()
                keep = ((coef.abs() > 1.0e-7) | (margin < 1.025)).any(dim=1)
                active = torch.nonzero(keep, as_tuple=False).flatten().cpu().numpy()

        return coef.cpu().numpy().copy()

    @staticmethod
    def _solve_multiclass(gram, y, rng, deadline):
        n = len(y)
        device = gram.device
        labels = torch.from_numpy(y.astype(np.int64)).to(device)
        target = torch.zeros((n, 4), device=device)
        target.scatter_(1, labels[:, None], 1.0)

        coef = torch.zeros((n, 4), device=device)
        scores = torch.zeros((4, n), device=device)
        diag = gram.diagonal().float().contiguous()
        inv = diag.reciprocal()
        capacity = 1.25
        center = target * capacity
        divisor = torch.arange(1, 5, device=device, dtype=torch.float32)
        changes = torch.empty((n, 4), device=device)
        all_rows = np.arange(n, dtype=np.int64)
        active = all_rows.copy()

        for epoch in range(27):
            if epoch and time.monotonic() >= deadline:
                break

            if epoch % 5 == 0:
                active = all_rows.copy()
            rng.shuffle(active)
            changes.zero_()

            for idx in active:
                i = int(idx)
                old = coef[i]
                v = center[i] - old + (scores[:, i] - target[i]) * inv[i]
                ordered = torch.sort(v, descending=True).values
                threshold = ((ordered.cumsum(0) - capacity) / divisor).max()
                new = center[i] - torch.clamp_min(v - threshold, 0.0)
                delta = new - old
                scores.addcmul_(delta[:, None], gram[i][None, :])
                old.copy_(new)
                changes[i].copy_(delta)

            max_change = float(changes.abs().max().item())

            if epoch % 5 == 0 and epoch >= 5 and max_change < 0.0007:
                break

            if epoch % 8 == 7:
                Classifier._refresh_scores(gram, coef, scores)

            if epoch >= 1:
                correct = scores.t().gather(1, labels[:, None]).flatten()
                competitor = (scores.t() - target * 100.0).amax(dim=1)
                keep = (
                    (coef.abs().amax(dim=1) > 1.0e-6)
                    | (correct - competitor < 1.025)
                )
                active = torch.nonzero(keep, as_tuple=False).flatten().cpu().numpy()

        return coef.cpu().numpy().copy()

    @staticmethod
    def _first_kernel(gram):
        n = gram.shape[0]
        for start in range(0, n, 2048):
            end = min(start + 2048, n)
            x = gram[start:end].float()
            z = x * (1.0 + x * (0.60 + 0.15 * x))
            z.add_(0.025)
            gram[start:end].copy_(z)
            del x, z

    @staticmethod
    def _second_kernel(gram):
        n = gram.shape[0]
        for start in range(0, n, 2048):
            end = min(start + 2048, n)
            x = gram[start:end].float()
            x.addcmul_(x, x, value=0.50)
            gram[start:end].copy_(x)
            del x

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)

        y = np.asarray(y_train, dtype=np.int64)
        n = len(y)
        self.n_train = n
        self.views = []
        self.ovr_coef = None
        self.multi_coef = None

        texts = [_clean(s) for s in X_train]
        numeric = [s.translate(_DIGITS) for s in texts]
        prefixes = [_prefix(s) for s in texts]

        self._fit_nb(texts, y, int(seed))

        gram = torch.zeros((n, n), dtype=torch.float16, device="cuda")

        specifications = [
            (
                "word",
                _word_vectorizer((1, 1), 1, 0.40),
                texts,
                0.395,
            ),
            (
                "phrase",
                _word_vectorizer((2, 2), 2, 0.30, 900000),
                numeric,
                0.185,
            ),
            (
                "title",
                _word_vectorizer((1, 2), 2, 0.45, 400000),
                prefixes,
                0.105,
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=False,
                    min_df=3,
                    max_df=0.22,
                    max_features=650000,
                    sublinear_tf=True,
                    norm="l2",
                    dtype=np.float32,
                ),
                numeric,
                0.315,
            ),
        ]

        for kind, vec, source, weight in specifications:
            x = vec.fit_transform(source).tocsr()
            x.sort_indices()
            self._add_gram(gram, x, weight)
            inverted = x.transpose().tocsr()
            inverted.sort_indices()
            self.views.append((kind, vec, inverted, np.float32(weight)))
            del x

        del specifications, texts, numeric, prefixes

        self._first_kernel(gram)
        torch.cuda.synchronize()

        now = time.monotonic()
        remaining = max(0.0, started + 4080.0 - now)
        ovr_deadline = now + remaining * 0.53
        self.ovr_coef = self._solve_ovr(gram, y, rng, ovr_deadline)

        if time.monotonic() < started + 3890.0:
            self._second_kernel(gram)
            self.multi_coef = self._solve_multiclass(
                gram, y, rng, started + 4080.0
            )

        del gram
        torch.cuda.empty_cache()
        return self

    def _nb_scores(self, text):
        row = self.nb_vec.transform([text])
        ids = row.indices
        values = row.data
        if ids.size == 0:
            return self.nb_intercept.astype(np.float64)

        scaled = self.nb_scales[ids] * values[:, None]
        lengths = np.sqrt(
            np.sum(scaled * scaled, axis=0, dtype=np.float64)
        )
        lengths[lengths == 0.0] = 1.0
        numerator = np.sum(
            self.nb_weights[ids] * values[:, None],
            axis=0,
            dtype=np.float64,
        )
        return numerator / lengths + self.nb_intercept

    def _predict_one(self, raw):
        text = _clean(raw)
        numeric = text.translate(_DIGITS)
        prefix = _prefix(text)
        similarity = np.zeros(self.n_train, dtype=np.float32)

        for kind, vec, inverted, weight in self.views:
            if kind == "word":
                source = text
            elif kind == "title":
                source = prefix
            else:
                source = numeric

            row = vec.transform([source])
            product = row @ inverted
            similarity[product.indices] += weight * product.data

        kernel = similarity * (
            np.float32(1.0)
            + similarity * (
                np.float32(0.60) + np.float32(0.15) * similarity
            )
        )
        kernel += np.float32(0.025)

        ovr = np.einsum(
            "i,ij->j",
            kernel,
            self.ovr_coef,
            dtype=np.float64,
            optimize=False,
        )
        nb = self._nb_scores(text)

        if self.multi_coef is not None:
            kernel *= np.float32(1.0) + np.float32(0.50) * kernel
            multi = np.einsum(
                "i,ij->j",
                kernel,
                self.multi_coef,
                dtype=np.float64,
                optimize=False,
            )
            scores = 0.55 * ovr + 0.54 * multi + 0.18 * nb
        else:
            scores = 0.80 * ovr + 0.20 * nb

        return int(np.argmax(scores))

    def predict(self, X):
        return np.fromiter(
            (self._predict_one(s) for s in X),
            dtype=np.int64,
            count=len(X),
        )
