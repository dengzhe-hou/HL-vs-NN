import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.parallel import _get_threadpool_controller


_TOKENIZE = CountVectorizer(
    token_pattern=r"(?u)\b\w\w+\b"
).build_tokenizer()

_PARENS = CountVectorizer(
    token_pattern=r"\(([^()\n]{2,48})\)"
).build_tokenizer()

_NUMBERS = CountVectorizer(
    token_pattern=r"(?u)\b\d+(?:[.,]\d+)*%?"
).build_tokenizer()

_STOP = frozenset(ENGLISH_STOP_WORDS)


def _clean(s):
    s = s.replace("\\", " ").replace("\n", " ").replace("\r", " ")
    s = s.replace("&amp;", " and ").replace("&quot;", " ")
    s = s.replace("&#39;", "'").replace("#39;", "'")
    s = s.replace("&lt;", " ").replace("&gt;", " ")
    s = s.replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    return " ".join(s.split())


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


def _content_phrases(s):
    words = [
        w for w in _TOKENIZE(s)
        if w not in _STOP and not w.isdigit()
    ]
    for a, b in zip(words, words[1:]):
        yield a + " " + b
    for a, b in zip(words, words[2:]):
        yield a + " ~ " + b


def _headline(s):
    words = _TOKENIZE(s)
    head = words[:12]
    for i, w in enumerate(head):
        if w not in _STOP:
            yield w
            if i < 6:
                yield w
    for a, b in zip(head, head[1:]):
        yield a + " " + b


def _case_words(s):
    words = _TOKENIZE(s)
    previous = None
    for w in words:
        if w.isdigit():
            previous = None
            continue
        if w[0].isupper() or any(c.isupper() for c in w[1:]):
            yield w
            if previous is not None:
                yield previous + " " + w
            previous = w
        else:
            previous = None


def _source_features(s):
    for p in _PARENS(s):
        p = p.lower().strip()
        if p:
            yield "parenthesis " + p
            for w in _TOKENIZE(p):
                yield "source " + w

    words = _TOKENIZE(s)
    for w in words[:5]:
        if w.isupper():
            yield "upper " + w

    lower = s.lower()
    for marker in (
        "reuters", "associated press", "afp", "ap ", "ap)",
        "businessweek", "pc world", "infoworld", "the street",
        "usatoday", "new york times", "washington post",
        "cnn", "bbc", "bloomberg", "forbes", "marketwatch",
        "financial times", "computerworld", "internetnews",
        "newsfactor", "techweb", "space.com", "live science",
        "espn", "sports network", "prnewswire", "business wire",
        "dow jones", "nasdaq", "nyse", "wall street",
    ):
        if marker in lower:
            yield "marker " + marker

    if " - " in s:
        yield "dash"
    if " -- " in s:
        yield "double dash"
    if "http" in lower or "www." in lower:
        yield "url"
    if "$" in s:
        yield "dollar"
    if "%" in s:
        yield "percent"
    if ":" in s[:80]:
        yield "colon"
    if "?" in s[:100]:
        yield "question"


def _style_matrix(texts):
    result = np.empty((len(texts), 26), dtype=np.float32)
    for i, s in enumerate(texts):
        words = _TOKENIZE(s)
        lower = s.lower()
        numbers = _NUMBERS(s)
        parens = _PARENS(s)
        nw = len(words)
        n = len(s)
        upper = sum(w.isupper() for w in words)
        capital = sum(w[0].isupper() for w in words)
        mixed = sum(
            any(c.isupper() for c in w[1:]) and not w.isupper()
            for w in words
        )
        result[i] = (
            n,
            nw,
            len(numbers),
            sum(c.isdigit() for c in s) / max(1, n),
            upper,
            capital / max(1, nw),
            mixed,
            len(parens),
            s.count("$"),
            s.count("%"),
            s.count("."),
            s.count(","),
            s.count("-"),
            s.count(":"),
            s.count('"'),
            s.count("'"),
            s.count("/"),
            s.count("?"),
            int("reuters" in lower),
            int("(ap)" in lower),
            int("(afp)" in lower),
            int(" - " in s),
            int(" -- " in s),
            int("http" in lower or "www." in lower),
            len(set(w.lower() for w in words)) / max(1, nw),
            sum(w.lower() in _STOP for w in words) / max(1, nw),
        )
    return result


def _column_scale(x, scale):
    for i in range(0, x.nnz, 2000000):
        j = i + 2000000
        x.data[i:j] *= scale[x.indices[i:j]]


class _View:
    def __init__(self, vectorizer, weight, power, cap, raw=False,
                 binary=False):
        self.vectorizer = vectorizer
        self.weight = np.float32(weight ** 0.5)
        self.power = power
        self.cap = cap
        self.raw = raw
        self.binary = binary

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
            idf = np.log((x.shape[0] + 1.0) / (df + 1.0)) + 1.0
            np.minimum(idf, self.cap, out=idf)
            self.idf = np.power(idf, self.power).astype(np.float32)

        if self.binary:
            x.data.fill(1.0)
        else:
            np.log(x.data, out=x.data)
            x.data += 1.0

        _column_scale(x, self.idf)
        normalize(x, norm="l2", copy=False)
        x.data *= self.weight
        return x


def _make_views(kind):
    if kind == 0:
        return [
            _View(
                CountVectorizer(
                    lowercase=False,
                    min_df=1,
                    dtype=np.float32,
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
                0.40, 0.87, 9.0,
            ),
            _View(
                CountVectorizer(
                    analyzer=_wordphrases,
                    min_df=2,
                    dtype=np.float32,
                ),
                0.23, 0.78, 9.0,
            ),
            _View(
                CountVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    lowercase=False,
                    min_df=3,
                    dtype=np.float32,
                ),
                0.29, 0.90, 9.0,
            ),
            _View(
                CountVectorizer(
                    analyzer=_skipgrams,
                    min_df=4,
                    dtype=np.float32,
                ),
                0.08, 0.75, 8.5,
            ),
        ]

    return [
        _View(
            CountVectorizer(
                lowercase=False,
                min_df=2,
                dtype=np.float32,
                token_pattern=r"(?u)\b\w\w+\b",
            ),
            0.43, 0.63, 8.0, binary=True,
        ),
        _View(
            CountVectorizer(
                analyzer=_content_phrases,
                min_df=3,
                dtype=np.float32,
            ),
            0.15, 0.72, 8.0,
        ),
        _View(
            CountVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 4),
                lowercase=False,
                min_df=4,
                dtype=np.float32,
            ),
            0.17, 0.76, 8.0, raw=True,
        ),
        _View(
            CountVectorizer(
                analyzer=_headline,
                min_df=2,
                dtype=np.float32,
            ),
            0.115, 0.78, 8.5,
        ),
        _View(
            CountVectorizer(
                analyzer=_case_words,
                min_df=3,
                dtype=np.float32,
            ),
            0.085, 0.74, 8.0, raw=True,
        ),
        _View(
            CountVectorizer(
                analyzer=_source_features,
                min_df=3,
                dtype=np.float32,
            ),
            0.05, 0.70, 7.0, raw=True,
        ),
    ]


def _make_matrix(views, raw, lower, fitting):
    parts = [
        v.transform(raw if v.raw else lower, fitting)
        for v in views
    ]
    x = sparse.hstack(parts, format="csr", dtype=np.float32)
    del parts
    normalize(x, norm="l2", copy=False)
    x.sort_indices()
    return x


def _neighbor_features(values, indices, labels):
    classes = labels[indices]
    m, k = values.shape
    out = np.empty((m, 4, 10), dtype=np.float32)
    peak = values[:, :1]
    safe_peak = np.maximum(peak, np.float32(1e-6))
    ratio = np.maximum(values, 0.0) / safe_peak
    w4 = ratio * ratio
    w4 *= w4
    w12 = w4 * w4 * w4
    wexp = np.exp((values - peak) * np.float32(32.0))
    sum4 = np.maximum(w4.sum(axis=1), 1e-6)
    sum12 = np.maximum(w12.sum(axis=1), 1e-6)
    sumexp = np.maximum(wexp.sum(axis=1), 1e-6)
    k3 = min(3, k)
    k10 = min(10, k)
    k32 = min(32, k)
    for c in range(4):
        match = classes == c
        selected = np.where(match, values, 0.0)
        best = selected.max(axis=1)
        out[:, c, 0] = best
        out[:, c, 1] = best - peak[:, 0]
        out[:, c, 2] = match[:, 0]
        out[:, c, 3] = match[:, :k3].sum(axis=1) / k3
        out[:, c, 4] = match[:, :k10].sum(axis=1) / k10
        out[:, c, 5] = match[:, :k32].sum(axis=1) / k32
        out[:, c, 6] = match.sum(axis=1) / k
        out[:, c, 7] = (match * w4).sum(axis=1) / sum4
        out[:, c, 8] = (match * w12).sum(axis=1) / sum12
        out[:, c, 9] = (match * wexp).sum(axis=1) / sumexp

    global_features = np.column_stack((
        peak[:, 0],
        values[:, min(1, k - 1)],
        values[:, min(4, k - 1)],
        values[:, min(15, k - 1)],
        values[:, -1],
        peak[:, 0] - values[:, min(1, k - 1)],
        sum4,
        sum12,
    )).astype(np.float32, copy=False)
    return out, global_features


class _KernelModel:
    def __init__(self, kind):
        self.kind = kind
        self.views = _make_views(kind)
        if kind == 0:
            self.quadratic = 0.62
            self.quartic = 0.23
            self.ridge = 0.34
        else:
            self.quadratic = 1.15
            self.quartic = 0.48
            self.ridge = 0.46

    def features(self, raw, lower, fitting=False):
        return _make_matrix(self.views, raw, lower, fitting)

    def _prepare_index(self, x):
        self.n = x.shape[0]
        self.p = x.shape[1]
        self.k = min(128, self.n - 1)
        df = np.bincount(x.indices, minlength=self.p)
        common = np.flatnonzero(df >= 550)
        if common.size > 16384:
            chosen = np.argpartition(df[common], -16384)[-16384:]
            common = common[chosen]
        common = np.sort(common).astype(np.int32)
        self.common = common
        self.width = ((common.size + 15) // 16) * 16
        self.lookup = np.full(self.p, -1, dtype=np.int32)
        self.lookup[common] = np.arange(common.size, dtype=np.int32)

        self.dense = torch.zeros(
            (self.n, self.width), device="cuda", dtype=torch.float16
        )

        if self.width:
            common_matrix = x[:, common].tocsr()
            for a in range(0, self.n, 1024):
                b = min(a + 1024, self.n)
                values = common_matrix[a:b].toarray()
                self.dense[a:b, :common.size].copy_(
                    torch.from_numpy(values)
                )
                del values
            del common_matrix

        tail = x.copy()
        for a in range(0, tail.nnz, 2000000):
            b = a + 2000000
            mask = self.lookup[tail.indices[a:b]] >= 0
            tail.data[a:b][mask] = 0.0
        tail.eliminate_zeros()
        tail.sort_indices()
        self.tail_t = tail.T.tocsr()
        self.tail_t.sort_indices()
        return tail

    def _query_parts(self, x):
        cols = self.lookup[x.indices]
        common_mask = cols >= 0
        dense = np.zeros((x.shape[0], self.width), dtype=np.float32)
        if self.width and common_mask.any():
            rows = np.repeat(
                np.arange(x.shape[0], dtype=np.int32),
                np.diff(x.indptr),
            )
            dense[rows[common_mask], cols[common_mask]] = (
                x.data[common_mask]
            )
        x.data[common_mask] = 0.0
        x.eliminate_zeros()
        return dense, x

    def _kernel(self, s):
        q = s.square()
        q.mul_(self.quartic).add_(self.quadratic)
        q.mul_(s).add_(1.0)
        s.mul_(q)
        del q

    def _neighbors(self, s):
        values, indices = torch.topk(
            s, self.k, dim=1, largest=True, sorted=True
        )
        v = values.cpu().numpy()
        i = indices.cpu().numpy()
        return _neighbor_features(v, i, self.labels)

    def _training_row(self, a, b, tail, local, global_features):
        row = torch.empty(
            (b - a, b), device="cuda", dtype=torch.float32
        )
        chunk = 256
        for u in range(a, b, chunk):
            v = min(u + chunk, b)
            m = v - u
            sim = torch.empty(
                (m, self.n), device="cuda", dtype=torch.float32
            )
            if self.width:
                torch.mm(
                    self.dense[u:v],
                    self.dense.T,
                    out_dtype=torch.float32,
                    out=sim,
                )
            else:
                sim.zero_()

            dots = tail[u:v] @ self.tail_t
            values = dots.toarray()
            del dots
            sim.add_(torch.from_numpy(values).to("cuda"))
            del values

            part = row[u - a:v - a]
            part.copy_(sim[:, :b])
            self._kernel(part)

            sim[:, u:v].diagonal().fill_(-1.0)
            lf, gf = self._neighbors(sim)
            local[u:v] = lf
            global_features[u:v] = gf
            del sim, part, lf, gf
        return row

    @staticmethod
    def _inverse_diagonal(factors, ranges, n):
        diagonal = torch.zeros(n, dtype=torch.float32, device="cuda")
        for i, (a, b) in enumerate(ranges):
            row = factors[i]
            block = row[:, a:b]
            for j in range(i):
                lo, hi = ranges[j]
                product = torch.mm(
                    row[:, lo:hi], factors[j][:, lo:hi]
                )
                for k in range(j + 1, i):
                    left, right = ranges[k]
                    product.addmm_(
                        row[:, left:right],
                        factors[k][:, lo:hi],
                    )
                row[:, lo:hi].copy_(product)
                del product

            if a:
                for lo in range(0, a, 8192):
                    hi = min(lo + 8192, a)
                    invpart = torch.linalg.solve_triangular(
                        block, row[:, lo:hi], upper=False
                    )
                    row[:, lo:hi].copy_(invpart.neg_())
                    del invpart

            identity = torch.eye(
                b - a, device="cuda", dtype=torch.float32
            )
            inverse = torch.linalg.solve_triangular(
                block, identity, upper=False
            )
            block.copy_(inverse)
            del identity, inverse

            for lo in range(0, b, 8192):
                hi = min(lo + 8192, b)
                diagonal[lo:hi].add_(
                    row[:, lo:hi].square().sum(dim=0)
                )
            del row, block
        return diagonal

    def fit(self, x, y):
        self.labels = np.asarray(y, dtype=np.int32).copy()
        tail = self._prepare_index(x)
        n = self.n
        block_size = 3072

        target = np.full((n, 4), -0.5, dtype=np.float32)
        target[np.arange(n), y] = 1.5
        rhs = torch.from_numpy(target).to("cuda")
        local = np.empty((n, 4, 10), dtype=np.float32)
        global_features = np.empty((n, 8), dtype=np.float32)
        factors = []
        ranges = []
        forward = []

        for a in range(0, n, block_size):
            b = min(a + block_size, n)
            row = self._training_row(
                a, b, tail, local, global_features
            )
            diagonal = row[:, a:b]
            diagonal.diagonal().add_(self.ridge)

            for (lo, hi), previous in zip(ranges, factors):
                section = row[:, lo:hi]
                if lo:
                    section.addmm_(
                        row[:, :lo], previous[:, :lo].T,
                        alpha=-1.0,
                    )
                solved = torch.linalg.solve_triangular(
                    previous[:, lo:hi].T,
                    section,
                    upper=True,
                    left=False,
                )
                section.copy_(solved)
                del section, solved

            if a:
                diagonal.addmm_(
                    row[:, :a], row[:, :a].T, alpha=-1.0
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

        del tail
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
                    factors[i][:, a:b].T, r, upper=True
                )
            )
            del r

        del forward, row
        if len(factors) > 1:
            del previous
        invdiag = self._inverse_diagonal(factors, ranges, n)
        loo = rhs - alpha / invdiag[:, None]
        self.alpha = alpha.contiguous()
        scores = loo.cpu().numpy().copy()
        del factors, ranges, invdiag, rhs, loo
        torch.cuda.empty_cache()
        return scores, local, global_features

    def predict_features(self, x):
        m = x.shape[0]
        dense, tail = self._query_parts(x)
        padded = 128

        if self.width:
            query = torch.zeros(
                (padded, self.width),
                dtype=torch.float16,
                device="cuda",
            )
            query[:m].copy_(torch.from_numpy(dense))
            sim = torch.mm(
                query, self.dense.T, out_dtype=torch.float32
            )
            del query
        else:
            sim = torch.zeros(
                (padded, self.n), dtype=torch.float32, device="cuda"
            )

        dots = tail @ self.tail_t
        values = dots.toarray()
        del dots
        sim[:m].add_(torch.from_numpy(values).to("cuda"))
        del values, dense, tail

        local, global_features = self._neighbors(sim[:m])
        self._kernel(sim)
        scores = torch.mm(sim, self.alpha)[:m].cpu().numpy().copy()
        del sim
        return scores, local, global_features


def _class_margins(scores):
    result = np.empty_like(scores)
    for c in range(4):
        others = [j for j in range(4) if j != c]
        result[:, c] = scores[:, c] - scores[:, others].max(axis=1)
    return result


def _stack_features(first, second, style):
    s0, local0, global0 = first
    s1, local1, global1 = second
    n = len(s0)
    mean = 0.58 * s0 + 0.42 * s1
    margin0 = _class_margins(s0)
    margin1 = _class_margins(s1)
    margin_mean = _class_margins(mean)
    sorted0 = np.sort(s0, axis=1)
    sorted1 = np.sort(s1, axis=1)
    sorted_mean = np.sort(mean, axis=1)

    shared = np.column_stack((
        s0,
        s1,
        sorted0[:, -1],
        sorted0[:, -2],
        sorted1[:, -1],
        sorted1[:, -2],
        sorted_mean[:, -1] - sorted_mean[:, -2],
        np.max(np.abs(s0 - s1), axis=1),
        global0,
        global1,
        style,
    )).astype(np.float32, copy=False)

    width = 4 + 11 + 20 + 6 + shared.shape[1]
    result = np.empty((n, 4, width), dtype=np.float32)
    eye = np.eye(4, dtype=np.float32)

    for c in range(4):
        others = [j for j in range(4) if j != c]
        competitor = mean[:, others].argmax(axis=1)
        competitor = np.asarray(others, dtype=np.int32)[competitor]
        rows = np.arange(n)

        result[:, c, :4] = eye[c]
        result[:, c, 4:15] = np.column_stack((
            s0[:, c],
            s1[:, c],
            mean[:, c],
            margin0[:, c],
            margin1[:, c],
            margin_mean[:, c],
            s0[:, c] - s1[:, c],
            np.abs(s0[:, c] - s1[:, c]),
            s0[:, c] - s0.mean(axis=1),
            s1[:, c] - s1.mean(axis=1),
            (mean > mean[:, c:c + 1]).sum(axis=1),
        ))
        result[:, c, 15:25] = local0[:, c]
        result[:, c, 25:35] = local1[:, c]
        result[:, c, 35:41] = np.column_stack((
            local0[:, c, 0] - local0[rows, competitor, 0],
            local1[:, c, 0] - local1[rows, competitor, 0],
            local0[:, c, 7] - local0[rows, competitor, 7],
            local1[:, c, 7] - local1[rows, competitor, 7],
            local0[:, c, 9] - local0[rows, competitor, 9],
            local1[:, c, 9] - local1[rows, competitor, 9],
        ))
        result[:, c, 41:] = shared

    return result.reshape(n * 4, width)


class Classifier:
    def __init__(self):
        self.models = [_KernelModel(0), _KernelModel(1)]

    @staticmethod
    def _linear_model(x, y, seed):
        model = LinearSVC(
            C=2.3,
            dual=True,
            tol=0.008,
            max_iter=180,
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
                max_iter=180,
                random_state=seed + 13 * k,
                intercept_scaling=0.6,
            )
            model.fit(z, (y == k).astype(np.int32))
            coef[:, k] = model.coef_[0].astype(np.float32) * scale
            bias[k] = model.intercept_[0]
            del z, model, negative, r, scale

        return coef, bias

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int32)
        raw = [_clean(s) for s in X_train]
        lower = [s.lower() for s in raw]
        style = _style_matrix(raw)
        old_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")

        with _get_threadpool_controller().limit(limits=1):
            with torch.inference_mode():
                x = self.models[0].features(raw, lower, fitting=True)

                self.linear_coef, self.linear_bias = self._linear_model(
                    x, y, seed
                )
                self.nb_coef, self.nb_bias = self._nb_model(
                    x, y, seed
                )

                first = self.models[0].fit(x, y)
                del x
                torch.cuda.empty_cache()

                z = self.models[1].features(raw, lower, fitting=True)
                second = self.models[1].fit(z, y)
                del z
                torch.cuda.empty_cache()

            meta = _stack_features(first, second, style)
            target = (
                y[:, None] == np.arange(4, dtype=np.int32)[None, :]
            ).astype(np.int32).ravel()
            del first, second, style, raw, lower

            self.stacker = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=0.075,
                max_iter=145,
                max_leaf_nodes=15,
                max_depth=6,
                min_samples_leaf=110,
                l2_regularization=3.0,
                max_bins=192,
                early_stopping=False,
                random_state=seed,
            )
            self.stacker.fit(meta, target)
            del meta, target

        torch.set_float32_matmul_precision(old_precision)
        return self

    def _predict_block(self, texts):
        raw = [_clean(s) for s in texts]
        lower = [s.lower() for s in raw]
        style = _style_matrix(raw)

        x = self.models[0].features(raw, lower)
        linear = x @ self.linear_coef
        linear += self.linear_bias
        nb = x @ self.nb_coef
        nb += self.nb_bias
        first = self.models[0].predict_features(x)
        del x

        z = self.models[1].features(raw, lower)
        second = self.models[1].predict_features(z)
        del z

        meta = _stack_features(first, second, style)
        boosted = self.stacker.decision_function(meta).reshape(-1, 4)
        scores = boosted.astype(np.float64, copy=False)
        scores += 1.20 * linear
        scores += 1.05 * nb
        scores += 0.58 * first[0]
        scores += 0.36 * second[0]
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        old_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        with _get_threadpool_controller().limit(limits=1):
            with torch.inference_mode():
                for a in range(0, n, 128):
                    b = min(a + 128, n)
                    result[a:b] = self._predict_block(X[a:b])
        torch.set_float32_matmul_precision(old_precision)
        return result
