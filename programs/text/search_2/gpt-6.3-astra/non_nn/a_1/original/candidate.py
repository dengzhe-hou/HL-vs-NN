import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier


_TOKENIZE = CountVectorizer(
    token_pattern=r"(?u)\b\w\w+\b"
).build_tokenizer()

_CASE_TOKENIZE = CountVectorizer(
    token_pattern=r"(?u)\b\w+\b"
).build_tokenizer()


def _clean(s):
    s = s.replace("\\", " ").replace("\n", " ").replace("\r", " ")
    s = s.replace("&amp;", " and ").replace("&quot;", " ")
    s = s.replace("&#39;", "'").replace("#39;", "'")
    s = s.replace("&#34;", '"').replace("#34;", '"')
    s = s.replace("&lt;", " ").replace("&gt;", " ")
    s = s.replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    return " ".join(s.lower().split())


def _skipgrams(s):
    w = _TOKENIZE(s)
    for d in (2, 3):
        for a, b in zip(w, w[d:]):
            yield a + " " + b


def _wordphrases(s):
    w = _TOKENIZE(s)
    for a, b in zip(w, w[1:]):
        yield a + " " + b
    for a, b, c in zip(w, w[1:], w[2:]):
        yield a + " " + b + " " + c


def _case_tokens(s):
    w = _CASE_TOKENIZE(s)
    for i, t in enumerate(w):
        if t.isdigit():
            yield "D" + str(min(len(t), 6))
        elif t.isupper() and len(t) > 1:
            yield "U" + t
        elif t[0].isupper() and len(t) > 2:
            yield "C" + t.lower()
        elif len(t) > 2:
            yield "L" + t.lower()
        if i < 6 and len(t) > 2:
            yield "H" + t.lower()

    for a, b in zip(w, w[1:]):
        if a[0].isupper() and b[0].isupper():
            yield "P" + a.lower() + " " + b.lower()


def _stem_token(w):
    if len(w) <= 4:
        return w
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 6:
        t = w[:-3]
        if len(t) > 3 and t[-1] == t[-2]:
            t = t[:-1]
        return t
    if w.endswith("ed") and len(w) > 5:
        t = w[:-2]
        if len(t) > 3 and t[-1] == t[-2]:
            t = t[:-1]
        return t
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _morphology(s):
    w = _TOKENIZE(s)
    for t in w:
        if t.isdigit():
            yield "N" + str(min(len(t), 6))
        else:
            yield "S" + _stem_token(t)
            if len(t) >= 6:
                yield "P" + t[:5]
            if len(t) >= 8:
                yield "Q" + t[:7]


def _content_phrases(s):
    w = _TOKENIZE(s)
    w = [
        _stem_token(t)
        for t in w
        if len(t) >= 3 and not t.isdigit()
    ]
    for a, b in zip(w, w[1:]):
        yield a + " " + b
    for a, b in zip(w, w[2:]):
        yield a + "~" + b


def _column_scale(x, scale):
    for i in range(0, x.nnz, 2000000):
        j = i + 2000000
        x.data[i:j] *= scale[x.indices[i:j]]


def _row_sum(x, values):
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float32)
    rows = np.flatnonzero(x.indptr[1:] != x.indptr[:-1])
    if rows.size:
        out[rows] = np.add.reduceat(
            values, x.indptr[rows], dtype=np.float32
        )
    return out


def _row_max(x, values):
    n = x.shape[0]
    out = np.zeros(n, dtype=np.float32)
    rows = np.flatnonzero(x.indptr[1:] != x.indptr[:-1])
    if rows.size:
        out[rows] = np.maximum.reduceat(values, x.indptr[rows])
    return out


class _View:
    def __init__(
        self, vectorizer, weight, power, cap,
        raw=False, offset=1.0, tf_power=None
    ):
        self.vectorizer = vectorizer
        self.weight = np.float32(weight ** 0.5)
        self.power = power
        self.cap = cap
        self.raw = raw
        self.offset = offset
        self.tf_power = tf_power

    def transform(self, texts, fitting):
        if fitting:
            x = self.vectorizer.fit_transform(texts)
        else:
            x = self.vectorizer.transform(texts)
        x = x.tocsr()
        x.sort_indices()

        if fitting:
            df = np.bincount(
                x.indices, minlength=x.shape[1]
            ).astype(np.float32)
            idf = np.log((x.shape[0] + 1.0) / (df + 1.0))
            idf += self.offset
            np.clip(idf, 0.08, self.cap, out=idf)
            self.idf = np.power(idf, self.power).astype(np.float32)

        if self.tf_power is None:
            np.log(x.data, out=x.data)
            x.data += 1.0
        else:
            np.power(x.data, self.tf_power, out=x.data)

        _column_scale(x, self.idf)
        normalize(x, norm="l2", copy=False)
        x.data *= self.weight
        return x


def _main_views():
    return [
        _View(
            CountVectorizer(
                lowercase=False,
                min_df=1,
                dtype=np.float32,
                token_pattern=r"(?u)\b\w\w+\b",
            ),
            0.39, 0.87, 9.0,
        ),
        _View(
            CountVectorizer(
                analyzer=_wordphrases,
                min_df=2,
                dtype=np.float32,
            ),
            0.215, 0.78, 9.0,
        ),
        _View(
            CountVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                lowercase=False,
                min_df=3,
                dtype=np.float32,
            ),
            0.285, 0.90, 9.0,
        ),
        _View(
            CountVectorizer(
                analyzer=_skipgrams,
                min_df=4,
                dtype=np.float32,
            ),
            0.065, 0.75, 8.5,
        ),
        _View(
            CountVectorizer(
                analyzer=_case_tokens,
                min_df=3,
                dtype=np.float32,
            ),
            0.045, 0.82, 8.5, raw=True,
        ),
    ]


def _topic_views():
    return [
        _View(
            CountVectorizer(
                lowercase=False,
                min_df=1,
                dtype=np.float32,
                token_pattern=r"(?u)\b\w\w+\b",
            ),
            0.61, 0.72, 7.2, offset=-0.90, tf_power=0.40,
        ),
        _View(
            CountVectorizer(
                analyzer=_morphology,
                min_df=2,
                dtype=np.float32,
            ),
            0.255, 0.76, 7.5, offset=-0.80, tf_power=0.40,
        ),
        _View(
            CountVectorizer(
                analyzer=_content_phrases,
                min_df=3,
                dtype=np.float32,
            ),
            0.135, 0.65, 8.0, offset=0.0, tf_power=0.35,
        ),
    ]


def _features(views, raw, cleaned, fitting=False):
    parts = [
        v.transform(raw if v.raw else cleaned, fitting)
        for v in views
    ]
    x = sparse.hstack(parts, format="csr", dtype=np.float32)
    del parts
    normalize(x, norm="l2", copy=False)
    x.sort_indices()
    return x


def _style_features(raw, cleaned):
    out = np.empty((len(raw), 24), dtype=np.float32)
    for i, (s, t) in enumerate(zip(raw, cleaned)):
        words = s.split()
        tokens = _TOKENIZE(t)
        n = max(len(words), 1)
        m = max(len(s), 1)
        nums = sum(c.isdigit() for c in s)
        uppercase = sum(c.isupper() for c in s)
        first = words[:8]
        out[i] = (
            len(s),
            len(tokens),
            len(set(tokens)) / max(len(tokens), 1),
            len(s) / n,
            nums,
            nums / m,
            uppercase / m,
            sum(w.isupper() for w in words) / n,
            sum(w[0].isupper() for w in words) / n,
            sum(w[0].isupper() for w in first) / max(len(first), 1),
            s.count("$"),
            s.count("%"),
            s.count("("),
            s.count(":"),
            s.count("-"),
            s.count("#"),
            s.count("\\"),
            s.count("."),
            s.count(","),
            int("reuters" in t),
            int("(ap)" in t or " ap -" in t),
            int("(afp)" in t or " afp -" in t),
            int("..." in s),
            int("www." in t or ".com" in t),
        )
    return out


class _WordEvidence:
    def fit(self, x, y):
        n, p = x.shape
        self.counts = np.empty((4, p), dtype=np.float32)
        self.sizes = np.bincount(y, minlength=4).astype(np.float32)
        for k in range(4):
            z = x[y == k]
            self.counts[k] = np.bincount(
                z.indices, minlength=p
            ).astype(np.float32)
            del z
        self.total = self.counts.sum(axis=0)
        self.n = n
        return self

    def transform(self, x, y=None):
        n = x.shape[0]
        cols = x.indices
        fitting = y is not None
        if fitting:
            labels = np.repeat(y, np.diff(x.indptr))
            total = self.total[cols] - 1.0
        else:
            total = self.total[cols]

        valid = (total > 0).astype(np.float32)
        support = _row_sum(x, valid)
        mass = _row_sum(x, x.data * valid)
        denominator = np.maximum(mass, 1e-6)

        out = np.empty((n, 22), dtype=np.float32)
        for k in range(4):
            pos = self.counts[k, cols]
            if fitting:
                pos = pos - (labels == k)
            neg = total - pos
            neg *= self.sizes[k] / (self.n - self.sizes[k])

            ratio = np.log((pos + 0.65) / (neg + 0.65))
            np.clip(ratio, -4.5, 4.5, out=ratio)
            out[:, k] = _row_sum(x, ratio * x.data) / denominator
            out[:, 4 + k] = _row_sum(x, ratio) / np.sqrt(
                np.maximum(support, 1.0)
            )
            out[:, 8 + k] = _row_max(x, np.maximum(ratio, 0.0))
            out[:, 12 + k] = _row_sum(
                x, (ratio > 1.6).astype(np.float32)
            )
            reliable = ratio * (total / (total + 6.0))
            out[:, 16 + k] = _row_sum(
                x, reliable * x.data
            ) / denominator

        out[:, 20] = support
        out[:, 21] = support / np.maximum(np.diff(x.indptr), 1)
        return out


def _neighbor_features(values, indices, labels):
    n, k = values.shape
    classes = labels[indices]
    values = np.maximum(values, 0.0).astype(np.float32, copy=False)
    out = np.zeros((n, 27), dtype=np.float32)

    nearest = values[:, 0]
    out[:, 0] = nearest
    out[:, 1] = nearest - values[:, min(1, k - 1)]
    out[:, 2] = values[:, min(4, k - 1)]
    out[:, 3] = values[:, min(15, k - 1)]
    out[:, 4] = values[:, -1]
    out[:, 5] = values.mean(axis=1)
    out[:, 6] = values.std(axis=1)

    weights = np.exp(
        (values - nearest[:, None]) * np.float32(24.0)
    )
    weights *= values
    weights /= np.maximum(
        weights.sum(axis=1, keepdims=True), 1e-8
    )

    power = values ** np.float32(4.0)
    power /= np.maximum(
        power.sum(axis=1, keepdims=True), 1e-12
    )

    for c in range(4):
        mask = classes == c
        out[:, 7 + c] = np.max(values * mask, axis=1)
        out[:, 11 + c] = np.sum(weights * mask, axis=1)
        out[:, 15 + c] = np.sum(power * mask, axis=1)
        out[:, 19 + c] = mask[:, :min(8, k)].mean(axis=1)
        out[:, 23 + c] = mask.mean(axis=1)
    return out


def _margin_features(scores):
    ordered = np.sort(scores, axis=1)
    return np.column_stack((
        scores,
        ordered[:, -1],
        ordered[:, -1] - ordered[:, -2],
        ordered[:, -2] - ordered[:, -3],
        scores.std(axis=1),
        scores.sum(axis=1),
    )).astype(np.float32)


class _KernelModel:
    def __init__(self, quadratic, quartic, ridge, neighbors):
        self.quadratic = quadratic
        self.quartic = quartic
        self.ridge = ridge
        self.neighbors = neighbors

    def _kernel_torch(self, s):
        q = s.square()
        q.mul_(self.quartic).add_(self.quadratic)
        q.mul_(s).add_(1.0)
        s.mul_(q)
        del q

    def _kernel_numpy(self, s):
        q = np.square(s)
        q *= np.float32(self.quartic)
        q += np.float32(self.quadratic)
        q *= s
        q += np.float32(1.0)
        s *= q
        return s

    @staticmethod
    def _split_features(x):
        p = x.shape[1]
        df = np.bincount(x.indices, minlength=p)
        common = np.flatnonzero(df >= 550)
        if common.size > 16384:
            common = common[
                np.argpartition(df[common], -16384)[-16384:]
            ]
        common = np.sort(common)
        mask = np.ones(p, dtype=bool)
        mask[common] = False
        tail = x[:, mask].tocsr()
        tail.sort_indices()
        return common, tail

    @staticmethod
    def _inverse_diagonal(factors, ranges, n, device):
        width = max(b - a for a, b in ranges)
        work = torch.empty(
            (n, width), dtype=torch.float32, device=device
        )
        result = torch.empty(n, dtype=torch.float32, device=device)

        for j, (a, b) in enumerate(ranges):
            m = b - a
            diagonal = factors[j][:, a:b]
            identity = torch.eye(m, dtype=torch.float32, device=device)
            initial = torch.linalg.solve_triangular(
                diagonal, identity, upper=False
            )
            work[a:b, :m].copy_(initial)
            del identity, initial

            for i in range(j + 1, len(ranges)):
                lo, hi = ranges[i]
                row = factors[i]
                r = torch.mm(row[:, a:lo], work[a:lo, :m])
                r.neg_()
                solved = torch.linalg.solve_triangular(
                    row[:, lo:hi], r, upper=False
                )
                work[lo:hi, :m].copy_(solved)
                del r, solved

            sums = torch.zeros(m, dtype=torch.float32, device=device)
            for lo in range(a, n, 8192):
                hi = min(lo + 8192, n)
                sums.add_(work[lo:hi, :m].square().sum(dim=0))
            result[a:b].copy_(sums)
            del sums

        del work
        return result

    def fit(self, x, y):
        n = x.shape[0]
        device = torch.device("cuda")
        block = 4096
        chunk = 256
        self.k = min(self.neighbors, n - 1)
        self.labels = y.copy()

        common, tail = self._split_features(x)
        tail_t = tail.T.tocsr()
        tail_t.sort_indices()

        width = ((len(common) + 15) // 16) * 16
        dense = torch.zeros(
            (n, width), dtype=torch.float16, device=device
        )
        if len(common):
            for a in range(0, n, 1024):
                b = min(a + 1024, n)
                values = x[a:b, common].toarray()
                dense[a:b, :len(common)].copy_(
                    torch.from_numpy(values)
                )
                del values

        target = np.full((n, 4), -0.25, dtype=np.float32)
        target[np.arange(n), y] = 0.75
        rhs = torch.from_numpy(target).to(device)

        factors = []
        ranges = []
        forward = []
        neighbor_features = np.empty((n, 27), dtype=np.float32)
        old_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")

        try:
            for a in range(0, n, block):
                b = min(a + block, n)
                m = b - a
                row = torch.empty(
                    (m, b), dtype=torch.float32, device=device
                )

                for u in range(a, b, chunk):
                    v = min(u + chunk, b)
                    sim = torch.empty(
                        (v - u, n), dtype=torch.float32, device=device
                    )
                    if width:
                        torch.mm(
                            dense[u:v],
                            dense.T,
                            out_dtype=torch.float32,
                            out=sim,
                        )
                    else:
                        sim.zero_()

                    sparse_dot = tail[u:v] @ tail_t
                    values = sparse_dot.toarray()
                    del sparse_dot
                    sim.add_(torch.from_numpy(values).to(device))
                    del values

                    part = row[u - a:v - a]
                    part.copy_(sim[:, :b])
                    self._kernel_torch(part)

                    pos = torch.arange(v - u, device=device)
                    sim[pos, pos + u] = -1.0
                    vals, inds = torch.topk(
                        sim, self.k, dim=1, largest=True, sorted=True
                    )
                    neighbor_features[u:v] = _neighbor_features(
                        vals.cpu().numpy(),
                        inds.cpu().numpy(),
                        y,
                    )
                    del vals, inds, pos, sim, part

                diagonal = row[:, a:b]
                diagonal.diagonal().add_(self.ridge)

                for (lo, hi), previous in zip(ranges, factors):
                    section = row[:, lo:hi]
                    if lo:
                        section.addmm_(
                            row[:, :lo],
                            previous[:, :lo].T,
                            beta=1.0,
                            alpha=-1.0,
                        )
                    solved = torch.linalg.solve_triangular(
                        previous[:, lo:hi].T,
                        section,
                        upper=True,
                        left=False,
                    )
                    section.copy_(solved)
                    del solved, section

                if a:
                    diagonal.addmm_(
                        row[:, :a],
                        row[:, :a].T,
                        beta=1.0,
                        alpha=-1.0,
                    )

                chol = torch.linalg.cholesky(diagonal)
                diagonal.copy_(chol)
                del chol

                r = rhs[a:b].clone()
                for (lo, hi), f in zip(ranges, forward):
                    r.addmm_(row[:, lo:hi], f, alpha=-1.0)

                f = torch.linalg.solve_triangular(
                    diagonal, r, upper=False
                )
                forward.append(f)
                factors.append(row)
                ranges.append((a, b))
                del r, diagonal

            del dense, tail, tail_t
            torch.cuda.empty_cache()

            alpha = torch.empty_like(rhs)
            for i in range(len(factors) - 1, -1, -1):
                a, b = ranges[i]
                r = forward[i].clone()
                for j in range(i + 1, len(factors)):
                    lo, hi = ranges[j]
                    r.addmm_(
                        factors[j][:, a:b].T,
                        alpha[lo:hi],
                        alpha=-1.0,
                    )
                alpha[a:b].copy_(
                    torch.linalg.solve_triangular(
                        factors[i][:, a:b].T,
                        r,
                        upper=True,
                    )
                )
                del r

            inverse_diag = self._inverse_diagonal(
                factors, ranges, n, device
            )
            loo = rhs - alpha / inverse_diag[:, None]
            train_scores = loo.cpu().numpy().copy()
            self.alpha = np.ascontiguousarray(
                alpha.cpu().numpy(), dtype=np.float64
            )
            del inverse_diag, loo, alpha, rhs, forward, factors, row
        finally:
            torch.set_float32_matmul_precision(old_precision)

        torch.cuda.empty_cache()
        self.train_t = x.T.tocsr()
        self.train_t.sort_indices()
        return train_scores, neighbor_features

    def predict_features(self, x):
        sim = (x @ self.train_t).toarray()
        n = x.shape[0]
        vals = np.empty((n, self.k), dtype=np.float32)
        inds = np.empty((n, self.k), dtype=np.int32)

        for i in range(n):
            row = sim[i]
            top = np.argpartition(row, -self.k)[-self.k:]
            order = np.lexsort((top, -row[top]))
            top = top[order]
            inds[i] = top
            vals[i] = row[top]

        neighbor = _neighbor_features(vals, inds, self.labels)
        kernel = self._kernel_numpy(sim)
        scores = np.einsum(
            "ij,jk->ik",
            kernel,
            self.alpha,
            dtype=np.float64,
            optimize=False,
        )
        return scores.astype(np.float32), neighbor


class Classifier:
    def __init__(self):
        self.main_views = _main_views()
        self.topic_views = _topic_views()
        self.main_kernel = _KernelModel(
            quadratic=0.62,
            quartic=0.23,
            ridge=0.34,
            neighbors=64,
        )
        self.topic_kernel = _KernelModel(
            quadratic=1.45,
            quartic=0.55,
            ridge=0.46,
            neighbors=64,
        )

    @staticmethod
    def _linear_model(x, y, seed):
        model = LinearSVC(
            C=2.3,
            dual=True,
            tol=0.008,
            max_iter=200,
            random_state=seed,
            intercept_scaling=0.6,
        )
        model.fit(x, y)
        return (
            np.ascontiguousarray(model.coef_.T, dtype=np.float32),
            model.intercept_.astype(np.float32),
        )

    @staticmethod
    def _nb_model(x, y, seed):
        n, p = x.shape
        counts = np.zeros((4, p), dtype=np.float32)
        for k in range(4):
            sub = x[y == k]
            counts[k] = np.bincount(
                sub.indices, minlength=p
            ).astype(np.float32)
            del sub

        total = counts.sum(axis=0)
        sizes = np.bincount(y, minlength=4).astype(np.float32)
        coef = np.empty((p, 4), dtype=np.float32)
        bias = np.empty(4, dtype=np.float32)

        for k in range(4):
            positive = counts[k]
            negative = total - positive
            negative *= sizes[k] / (n - sizes[k])
            r = np.log((positive + 0.85) / (negative + 0.85))
            np.abs(r, out=r)
            np.minimum(r, 4.0, out=r)
            scale = np.sqrt(0.28 + r * r).astype(np.float32)

            z = x.copy()
            _column_scale(z, scale)
            model = LinearSVC(
                C=1.35,
                dual=True,
                tol=0.012,
                max_iter=200,
                random_state=seed + 13 * k,
                intercept_scaling=0.6,
            )
            model.fit(z, (y == k).astype(np.int32))
            coef[:, k] = model.coef_[0].astype(np.float32) * scale
            bias[k] = model.intercept_[0]
            del z, model, negative, r, scale
        return coef, bias

    @staticmethod
    def _meta_features(main, topic, near_main, near_topic, word, style):
        combined = 0.68 * main + 0.32 * topic
        evidence = word[:, :4]
        nearest = 0.6 * near_main[:, 11:15] + 0.4 * near_topic[:, 11:15]

        return np.ascontiguousarray(
            np.column_stack((
                _margin_features(main),
                _margin_features(topic),
                _margin_features(combined),
                main - topic,
                np.abs(main - topic),
                near_main,
                near_topic,
                word,
                style,
                combined - nearest,
                combined * evidence,
                main[:, 2] - main[:, 3],
                topic[:, 2] - topic[:, 3],
                evidence[:, 2] - evidence[:, 3],
                nearest[:, 2] - nearest[:, 3],
                combined[:, 0] - combined[:, 2],
                combined[:, 0] - combined[:, 3],
            )),
            dtype=np.float32,
        )

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int32)
        raw = list(X_train)
        cleaned = [_clean(s) for s in raw]
        style = _style_features(raw, cleaned)

        x = _features(self.main_views, raw, cleaned, fitting=True)
        self.word_width = len(self.main_views[0].vectorizer.vocabulary_)
        words = x[:, :self.word_width].tocsr()
        normalize(words, norm="l2", copy=False)
        self.word_evidence = _WordEvidence().fit(words, y)
        word = self.word_evidence.transform(words, y)
        del words

        self.linear_coef, self.linear_bias = self._linear_model(
            x, y, seed
        )
        self.nb_coef, self.nb_bias = self._nb_model(
            x, y, seed
        )

        with torch.inference_mode():
            main, near_main = self.main_kernel.fit(x, y)
        del x

        x_topic = _features(
            self.topic_views, raw, cleaned, fitting=True
        )
        with torch.inference_mode():
            topic, near_topic = self.topic_kernel.fit(x_topic, y)
        del x_topic

        meta = self._meta_features(
            main, topic, near_main, near_topic, word, style
        )

        self.stacker = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.065,
            max_iter=145,
            max_leaf_nodes=15,
            max_depth=6,
            min_samples_leaf=85,
            l2_regularization=3.5,
            max_bins=192,
            early_stopping=False,
            random_state=seed,
        )
        self.stacker.fit(meta, y)

        self.prior = np.bincount(y, minlength=4).astype(np.float64)
        self.prior /= self.prior.sum()
        return self

    def _predict_block(self, raw):
        cleaned = [_clean(s) for s in raw]
        style = _style_features(raw, cleaned)

        x = _features(self.main_views, raw, cleaned)
        linear = x @ self.linear_coef
        linear += self.linear_bias
        nb = x @ self.nb_coef
        nb += self.nb_bias

        words = x[:, :self.word_width].tocsr()
        normalize(words, norm="l2", copy=False)
        word = self.word_evidence.transform(words)
        del words

        main, near_main = self.main_kernel.predict_features(x)
        del x

        x_topic = _features(self.topic_views, raw, cleaned)
        topic, near_topic = self.topic_kernel.predict_features(x_topic)
        del x_topic

        meta = self._meta_features(
            main, topic, near_main, near_topic, word, style
        )
        tree = self.stacker.decision_function(meta)
        tree -= tree.mean(axis=1, keepdims=True)
        np.clip(tree, -8.0, 8.0, out=tree)

        scores = 0.52 * tree
        scores += 1.48 * main
        scores += 0.48 * topic
        scores += 0.73 * linear
        scores += 0.73 * nb
        scores += 0.015 * self.prior

        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for a in range(0, n, 96):
            b = min(a + 96, n)
            result[a:b] = self._predict_block(list(X[a:b]))
        return result
