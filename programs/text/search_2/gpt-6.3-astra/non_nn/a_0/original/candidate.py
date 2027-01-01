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

_DIGITS = str.maketrans("0123456789", "0000000000")


def _clean(s):
    s = s.replace("\\", " ").replace("\n", " ").replace("\r", " ")
    s = s.replace("&amp;", " and ").replace("&quot;", '"')
    s = s.replace("&#39;", "'").replace("#39;", "'")
    s = s.replace("&lt;", " ").replace("&gt;", " ")
    s = s.replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    return " ".join(s.lower().split())


def _wordphrases(s):
    w = _TOKENIZE(s)
    for a, b in zip(w, w[1:]):
        yield a + " " + b
    for a, b, c in zip(w, w[1:], w[2:]):
        yield a + " " + b + " " + c


def _skipgrams(s):
    w = _TOKENIZE(s)
    for d in (2, 3):
        for a, b in zip(w, w[d:]):
            yield a + " " + b


def _style(s):
    w = _TOKENIZE(s)
    lower = [a.lower().translate(_DIGITS) for a in w]

    for a, b in zip(w, lower):
        if a.isupper():
            yield "U:" + b
        elif a.istitle():
            yield "T:" + b
        elif not a.islower():
            yield "M:" + b

    for a in lower[:12]:
        yield "H:" + a
    for a in lower[:4]:
        yield "F:" + a
    for a in lower[-7:]:
        yield "E:" + a

    for a, b in zip(lower[:11], lower[1:12]):
        yield "P:" + a + " " + b

    for a, b in zip(lower[-7:-1], lower[-6:]):
        yield "Q:" + a + " " + b

    raw = s.translate(_DIGITS)
    shape = []
    previous = ""
    for c in raw:
        if c.isupper():
            t = "A"
        elif c.islower():
            t = "a"
        elif c.isdigit():
            t = "0"
        elif c.isspace():
            t = " "
        else:
            t = c
        if t != previous or t not in ("A", "a", "0", " "):
            shape.append(t)
        previous = t

    shape = "".join(shape)
    for d in (3, 5, 7):
        for i in range(len(shape) - d + 1):
            yield "S:" + shape[i:i + d]

    low = raw.lower()
    for marker in (
        "(reuters)", "(ap)", "(afp)", "(usatoday.com)",
        "(business wire)", "(prnewswire)", "reuters -",
        "ap -", "afp -", "http", "www.", "com/",
        "&quot;", "#00;", " #", " -- ", " - ", " / ",
        "\\", "$", "%", ":", "(", ")", "!", "?",
        " inc.", " corp.", " ltd.", ".com", " vs.",
    ):
        if marker in low:
            yield "R:" + marker

    for token in low.split():
        if "(" in token or ")" in token or "." in token or "/" in token:
            if len(token) <= 32:
                yield "D:" + token

    yield "L:" + str(min(len(w) // 5, 20))
    yield "C:" + str(min(len(s) // 30, 20))
    yield "B:" + shape[:9]
    yield "Z:" + shape[-9:]


def _column_scale(x, scale):
    for i in range(0, x.nnz, 2000000):
        j = i + 2000000
        x.data[i:j] *= scale[x.indices[i:j]]


class _View:
    def __init__(self, vectorizer, weight, power, cap):
        self.vectorizer = vectorizer
        self.weight = np.float32(weight ** 0.5)
        self.power = power
        self.cap = cap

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

        np.log(x.data, out=x.data)
        x.data += 1.0
        _column_scale(x, self.idf)
        normalize(x, norm="l2", copy=False)
        x.data *= self.weight
        return x


def _make_views():
    return [
        _View(
            CountVectorizer(
                lowercase=False,
                token_pattern=r"(?u)\b\w\w+\b",
                min_df=1,
                dtype=np.float32,
            ),
            0.395, 0.87, 9.0,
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
                analyzer=_skipgrams,
                min_df=4,
                dtype=np.float32,
            ),
            0.065, 0.75, 8.5,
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
                analyzer=_style,
                min_df=4,
                dtype=np.float32,
            ),
            0.040, 0.72, 8.0,
        ),
    ]


def _linear_fit(x, y, seed, c):
    model = LinearSVC(
        C=c,
        dual=True,
        tol=0.006,
        max_iter=220,
        random_state=seed,
        intercept_scaling=0.5,
    )
    model.fit(x, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        model.intercept_.astype(np.float32),
    )


def _linear_predict(x, model):
    coef, bias = model
    result = x @ coef
    result += bias
    return result


def _counts_by_class(x, y):
    p = x.shape[1]
    counts = np.empty((4, p), dtype=np.float32)
    for k in range(4):
        z = x[y == k]
        counts[k] = np.bincount(z.indices, minlength=p)
        del z
    return counts


def _nb_fit(x, y, seed, unigram_count):
    n, p = x.shape
    counts = _counts_by_class(x, y)
    total = counts.sum(axis=0)
    sizes = np.bincount(y, minlength=4).astype(np.float32)
    coef = np.empty((p, 4), dtype=np.float32)
    bias = np.empty(4, dtype=np.float32)
    evidence = np.empty((unigram_count, 4), dtype=np.float32)

    for k in range(4):
        pos = counts[k]
        neg = total - pos
        neg *= sizes[k] / (n - sizes[k])

        r = np.log((pos + 0.85) / (neg + 0.85))
        evidence[:, k] = np.log(
            (pos[:unigram_count] + 1.5) /
            (neg[:unigram_count] + 1.5)
        )

        np.abs(r, out=r)
        np.minimum(r, 4.0, out=r)
        scale = np.sqrt(0.30 + r * r).astype(np.float32)

        z = x.copy()
        _column_scale(z, scale)
        model = LinearSVC(
            C=1.65,
            dual=True,
            tol=0.009,
            max_iter=200,
            random_state=seed + 13 * k,
            intercept_scaling=0.5,
        )
        model.fit(z, (y == k).astype(np.int32))
        coef[:, k] = model.coef_[0].astype(np.float32) * scale
        bias[k] = model.intercept_[0]
        del z, model, neg, r, scale

    return (coef, bias), evidence


def _evidence_features(x, evidence):
    n = x.shape[0]
    result = np.zeros((n, 12), dtype=np.float32)
    result[:, :4] = x @ evidence

    for a in range(0, n, 1024):
        b = min(a + 1024, n)
        lo = x.indptr[a]
        hi = x.indptr[b]
        ptr = x.indptr[a:b + 1] - lo
        lengths = np.diff(ptr)
        valid = np.flatnonzero(lengths)
        if not len(valid):
            continue
        idx = x.indices[lo:hi]
        e = evidence[idx]
        starts = ptr[valid]
        result[a + valid, 4:8] = np.maximum.reduceat(
            e, starts, axis=0
        )
        result[a + valid, 8:12] = (
            np.add.reduceat(e, starts, axis=0)
            / np.sqrt(lengths[valid, None].astype(np.float32))
        )
    return result


def _document_features(texts):
    z = np.empty((len(texts), 15), dtype=np.float32)
    for i, s in enumerate(texts):
        w = _TOKENIZE(s)
        nw = max(1, len(w))
        length = max(1, len(s))
        low = s.lower()
        z[i] = (
            len(s),
            len(w),
            sum(a.isupper() for a in w) / nw,
            sum(a.istitle() for a in w) / nw,
            sum(c.isdigit() for c in s) / length,
            len(set(a.lower() for a in w)) / nw,
            s.count("$"),
            s.count("%"),
            s.count("\\"),
            s.count(":"),
            s.count("("),
            s.count("#"),
            float("reuters" in low),
            float("(ap)" in low or "ap -" in low),
            float("(afp)" in low or "afp -" in low),
        )
    return z


def _neighbor_features(values, labels):
    values = np.asarray(values, dtype=np.float32)
    labels = np.asarray(labels)
    n, k = values.shape
    out = np.zeros((n, 31), dtype=np.float32)
    out[:, 0] = values[:, 0]
    out[:, 1] = values[:, min(2, k - 1)]
    out[:, 2] = values[:, min(9, k - 1)]
    out[:, 3] = values[:, min(31, k - 1)]
    out[:, 4] = values[:, -1]
    out[:, 5] = values[:, 0] - values[:, min(1, k - 1)]
    out[:, 6] = values[:, 0] - values[:, min(9, k - 1)]

    baseline = values[:, -1:]
    weights = np.maximum(values - baseline, 0.0)
    weights2 = weights * weights
    weights4 = weights2 * weights2
    denom2 = weights2.sum(axis=1) + 1e-10
    denom4 = weights4.sum(axis=1) + 1e-12

    for c in range(4):
        mask = labels == c
        masked = values * mask
        out[:, 7 + c] = masked.max(axis=1)
        out[:, 11 + c] = mask[:, :min(k, 5)].mean(axis=1)
        out[:, 15 + c] = mask[:, :min(k, 21)].mean(axis=1)
        out[:, 19 + c] = mask.mean(axis=1)
        out[:, 23 + c] = (weights2 * mask).sum(axis=1) / denom2
        out[:, 27 + c] = (weights4 * mask).sum(axis=1) / denom4

    return out


def _kernel_numpy(s):
    q = s * s
    q *= np.float32(0.23)
    q += np.float32(0.62)
    q *= s
    q += np.float32(1.0)
    q *= s
    return q


def _kernel_torch(s):
    q = s.square()
    q.mul_(0.23).add_(0.62)
    q.mul_(s).add_(1.0)
    s.mul_(q)
    return s


class _Gram:
    def __init__(self, x):
        self.n = x.shape[0]
        self.device = torch.device("cuda")
        self.block = 4000
        self.ranges = [
            (a, min(a + self.block, self.n))
            for a in range(0, self.n, self.block)
        ]
        self.blocks = []
        self._build(x)

    def _build(self, x):
        n, p = x.shape
        df = np.bincount(x.indices, minlength=p)
        common = np.flatnonzero(df >= 300)
        if len(common) > 24576:
            common = common[
                np.argpartition(df[common], -24576)[-24576:]
            ]
        common.sort()
        mask = np.ones(p, dtype=bool)
        mask[common] = False
        tail = x[:, mask].tocsr()
        tail.sort_indices()
        tail_t = tail.T.tocsr()
        tail_t.sort_indices()
        del df, mask

        width = ((len(common) + 15) // 16) * 16
        dense = torch.zeros(
            (n, width), dtype=torch.float16, device=self.device
        )

        if width:
            xc = x[:, common].tocsr()
            for a in range(0, n, 1024):
                b = min(a + 1024, n)
                values = xc[a:b].toarray()
                dense[a:b, :len(common)].copy_(
                    torch.from_numpy(values)
                )
                del values
            del xc

        for i, (a, b) in enumerate(self.ranges):
            blocks = [
                torch.empty(
                    (b - a, hi - lo),
                    dtype=torch.float16,
                    device=self.device,
                )
                for lo, hi in self.ranges[:i + 1]
            ]
            for u in range(a, b, 256):
                v = min(u + 256, b)
                part = torch.empty(
                    (v - u, b),
                    dtype=torch.float32,
                    device=self.device,
                )
                if width:
                    torch.mm(
                        dense[u:v],
                        dense[:b].T,
                        out_dtype=torch.float32,
                        out=part,
                    )
                else:
                    part.zero_()

                product = tail[u:v] @ tail_t
                values = product[:, :b].toarray()
                del product
                part.add_(torch.from_numpy(values).to(self.device))
                del values

                for j, (lo, hi) in enumerate(self.ranges[:i + 1]):
                    blocks[j][u - a:v - a].copy_(part[:, lo:hi])
                del part

            self.blocks.append(blocks)

        del dense, tail, tail_t
        torch.cuda.empty_cache()

    def get(self, i, j):
        if i >= j:
            return self.blocks[i][j]
        return self.blocks[j][i].T

    def solve(self, ids, y, ridge=0.32):
        ranges = []
        offset = 0
        for i in ids:
            a, b = self.ranges[i]
            ranges.append((offset, offset + b - a))
            offset += b - a

        target = np.full((offset, 4), -0.5, dtype=np.float32)
        for i, (lo, hi) in zip(ids, ranges):
            a, b = self.ranges[i]
            target[np.arange(lo, hi), y[a:b]] = 1.5

        rhs = torch.from_numpy(target).to(self.device)
        factors = []
        forward = []

        for t, i in enumerate(ids):
            a, b = ranges[t]
            m = b - a
            row = torch.empty(
                (m, b),
                dtype=torch.float32,
                device=self.device,
            )

            for j, (lo, hi) in zip(ids[:t + 1], ranges[:t + 1]):
                section = row[:, lo:hi]
                section.copy_(self.get(i, j))
                _kernel_torch(section)
                del section

            diagonal = row[:, a:b]
            diagonal.diagonal().add_(ridge)

            for j in range(t):
                lo, hi = ranges[j]
                previous = factors[j]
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
                del solved, section, previous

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
            for j in range(t):
                lo, hi = ranges[j]
                r.addmm_(
                    row[:, lo:hi], forward[j], alpha=-1.0
                )
            f = torch.linalg.solve_triangular(
                diagonal, r, upper=False
            )
            forward.append(f)
            factors.append(row)
            del r, diagonal, row, f

        alpha = torch.empty_like(rhs)
        for t in range(len(ids) - 1, -1, -1):
            a, b = ranges[t]
            r = forward[t].clone()
            for j in range(t + 1, len(ids)):
                lo, hi = ranges[j]
                r.addmm_(
                    factors[j][:, a:b].T,
                    alpha[lo:hi],
                    alpha=-1.0,
                )
            alpha[a:b].copy_(
                torch.linalg.solve_triangular(
                    factors[t][:, a:b].T,
                    r,
                    upper=True,
                )
            )
            del r

        del factors, forward, rhs
        result = {}
        for i, (a, b) in zip(ids, ranges):
            result[i] = alpha[a:b].clone()
        del alpha
        return result

    def validate(self, train_ids, valid_ids, alpha, y):
        nval = sum(
            self.ranges[i][1] - self.ranges[i][0]
            for i in valid_ids
        )
        pred = np.empty((nval, 4), dtype=np.float32)
        neighbors = np.empty((nval, 31), dtype=np.float32)

        train_y = np.concatenate([
            y[self.ranges[i][0]:self.ranges[i][1]]
            for i in train_ids
        ])
        ty = torch.from_numpy(train_y).to(self.device)
        k = min(128, len(train_y))
        offset = 0

        for i in valid_ids:
            a, b = self.ranges[i]
            for u in range(0, b - a, 512):
                v = min(u + 512, b - a)
                scores = torch.zeros(
                    (v - u, 4),
                    device=self.device,
                    dtype=torch.float32,
                )
                sims = torch.empty(
                    (v - u, len(train_y)),
                    device=self.device,
                    dtype=torch.float16,
                )

                pos = 0
                for j in train_ids:
                    source = self.get(i, j)[u:v]
                    width = source.shape[1]
                    sims[:, pos:pos + width].copy_(source)
                    pos += width
                    kernel = source.float()
                    _kernel_torch(kernel)
                    scores.addmm_(kernel, alpha[j])
                    del source, kernel

                vals, idx = torch.topk(
                    sims, k, dim=1, largest=True, sorted=True
                )
                labels = ty[idx]
                lo = offset + u
                hi = offset + v
                pred[lo:hi] = scores.cpu().numpy()
                neighbors[lo:hi] = _neighbor_features(
                    vals.float().cpu().numpy(),
                    labels.cpu().numpy(),
                )
                del scores, sims, vals, idx, labels
            offset += b - a

        return pred, neighbors


def _score_features(scores):
    scores = np.asarray(scores, dtype=np.float32)
    ordered = np.sort(scores, axis=1)
    top = ordered[:, -1:]
    second = ordered[:, -2:-1]
    margin = scores - top
    return np.hstack((
        scores,
        margin,
        top,
        top - second,
        second - ordered[:, -3:-2],
    )).astype(np.float32, copy=False)


def _meta_features(kernel, word, char, nb, style, evidence, near, doc):
    mix = (
        0.60 * kernel
        + 0.19 * word
        + 0.13 * char
        + 0.20 * nb
        + 0.035 * style
    )
    consensus = np.zeros_like(kernel)
    rows = np.arange(len(kernel))
    for s in (kernel, word, char, nb, style):
        consensus[rows, np.argmax(s, axis=1)] += 1.0

    return np.hstack((
        _score_features(mix),
        _score_features(kernel),
        _score_features(word),
        _score_features(char),
        _score_features(nb),
        _score_features(style),
        consensus,
        kernel - word,
        word - char,
        nb - word,
        evidence,
        near,
        doc,
    )).astype(np.float32, copy=False)


class Classifier:
    def __init__(self):
        self.views = _make_views()

    def _parts(self, texts, fitting):
        clean = [_clean(s) for s in texts]
        parts = [
            v.transform(clean if i < 4 else texts, fitting)
            for i, v in enumerate(self.views)
        ]

        if fitting:
            self.unigram_count = parts[0].shape[1]

        word = sparse.hstack(
            parts[:3], format="csr", dtype=np.float32
        )
        char = parts[3]
        style = parts[4]
        del parts, clean
        word.sort_indices()
        return word, char, style

    @staticmethod
    def _combine(word, char, style):
        x = sparse.hstack(
            (word, char, style),
            format="csr",
            dtype=np.float32,
        )
        normalize(x, norm="l2", copy=False)
        x.sort_indices()
        return x

    @staticmethod
    def _normalize_parts(word, char, style):
        normalize(word, norm="l2", copy=False)
        normalize(char, norm="l2", copy=False)
        normalize(style, norm="l2", copy=False)

    def _fit_linear_bundle(self, word, char, style, y, seed):
        word_model = _linear_fit(word, y, seed, 2.5)
        char_model = _linear_fit(char, y, seed + 1, 2.8)
        style_model = _linear_fit(style, y, seed + 2, 1.2)
        nb_model, evidence = _nb_fit(
            word, y, seed + 3, self.unigram_count
        )
        return word_model, char_model, nb_model, style_model, evidence

    def _linear_scores(self, word, char, style, bundle):
        wm, cm, nm, sm, evidence = bundle
        return (
            _linear_predict(word, wm),
            _linear_predict(char, cm),
            _linear_predict(word, nm),
            _linear_predict(style, sm),
            _evidence_features(
                word[:, :self.unigram_count], evidence
            ),
        )

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(X_train))
        texts = np.asarray(X_train, dtype=object)[order]
        y = np.asarray(y_train, dtype=np.int32)[order]
        n = len(y)
        self.y = y
        doc = _document_features(texts)

        word, char, style = self._parts(texts, True)
        x = self._combine(word, char, style)
        self._normalize_parts(word, char, style)
        del texts

        old_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")

        with torch.inference_mode():
            gram = _Gram(x)
            all_ids = list(range(len(gram.ranges)))
            fold_ids = [
                list(map(int, f))
                for f in np.array_split(
                    np.arange(len(all_ids)), 4
                )
                if len(f)
            ]

            kernel_oof = np.empty((n, 4), dtype=np.float32)
            near_oof = np.empty((n, 31), dtype=np.float32)

            for valid_ids in fold_ids:
                train_ids = [
                    i for i in all_ids if i not in valid_ids
                ]
                a = gram.ranges[valid_ids[0]][0]
                b = gram.ranges[valid_ids[-1]][1]
                alpha = gram.solve(train_ids, y)
                ks, ns = gram.validate(
                    train_ids, valid_ids, alpha, y
                )
                kernel_oof[a:b] = ks
                near_oof[a:b] = ns
                del alpha, ks, ns
                torch.cuda.empty_cache()

            alpha = gram.solve(all_ids, y)
            self.alpha = np.ascontiguousarray(
                np.concatenate([
                    alpha[i].cpu().numpy() for i in all_ids
                ], axis=0),
                dtype=np.float64,
            )
            folds = [
                (
                    gram.ranges[ids[0]][0],
                    gram.ranges[ids[-1]][1],
                )
                for ids in fold_ids
            ]
            del gram, alpha
            torch.cuda.empty_cache()

        torch.set_float32_matmul_precision(old_precision)

        self.train_t = x.T.tocsr()
        self.train_t.sort_indices()
        del x

        word_oof = np.empty((n, 4), dtype=np.float32)
        char_oof = np.empty((n, 4), dtype=np.float32)
        nb_oof = np.empty((n, 4), dtype=np.float32)
        style_oof = np.empty((n, 4), dtype=np.float32)
        evidence_oof = np.empty((n, 12), dtype=np.float32)

        for fold_number, (a, b) in enumerate(folds):
            train = np.ones(n, dtype=bool)
            train[a:b] = False
            yt = y[train]
            fold_seed = seed + 101 * (fold_number + 1)

            wt = word[train]
            wm = _linear_fit(wt, yt, fold_seed, 2.5)
            nm, ev = _nb_fit(
                wt, yt, fold_seed + 3, self.unigram_count
            )
            del wt
            wv = word[a:b]
            word_oof[a:b] = _linear_predict(wv, wm)
            nb_oof[a:b] = _linear_predict(wv, nm)
            evidence_oof[a:b] = _evidence_features(
                wv[:, :self.unigram_count], ev
            )
            del wv, wm, nm, ev

            ct = char[train]
            cm = _linear_fit(ct, yt, fold_seed + 1, 2.8)
            del ct
            char_oof[a:b] = _linear_predict(char[a:b], cm)
            del cm

            st = style[train]
            sm = _linear_fit(st, yt, fold_seed + 2, 1.2)
            del st
            style_oof[a:b] = _linear_predict(style[a:b], sm)
            del sm, train, yt

        meta = _meta_features(
            kernel_oof, word_oof, char_oof, nb_oof,
            style_oof, evidence_oof, near_oof, doc,
        )
        del kernel_oof, word_oof, char_oof, nb_oof
        del style_oof, evidence_oof, near_oof, doc

        self.meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.075,
            max_iter=155,
            max_leaf_nodes=11,
            max_depth=5,
            min_samples_leaf=85,
            l2_regularization=4.0,
            max_bins=200,
            early_stopping=False,
            random_state=seed,
        )
        self.meta.fit(meta, y)
        del meta

        self.bundle = self._fit_linear_bundle(
            word, char, style, y, seed
        )
        del word, char, style
        return self

    def _predict_block(self, texts):
        word, char, style = self._parts(texts, False)
        x = self._combine(word, char, style)
        self._normalize_parts(word, char, style)
        ws, cs, ns, ss, evidence = self._linear_scores(
            word, char, style, self.bundle
        )
        del word, char, style

        similarity = (x @ self.train_t).toarray()
        del x
        k = min(128, similarity.shape[1])
        vals = np.empty((len(texts), k), dtype=np.float32)
        labels = np.empty((len(texts), k), dtype=np.int32)

        for i in range(len(texts)):
            row = similarity[i]
            idx = np.argpartition(row, -k)[-k:]
            idx = idx[np.argsort(-row[idx], kind="stable")]
            vals[i] = row[idx]
            labels[i] = self.y[idx]

        near = _neighbor_features(vals, labels)
        del vals, labels

        kernel = _kernel_numpy(similarity)
        del similarity
        ks = np.einsum(
            "ij,jk->ik",
            kernel,
            self.alpha,
            dtype=np.float64,
            optimize=False,
        ).astype(np.float32)
        del kernel

        meta = _meta_features(
            ks, ws, cs, ns, ss, evidence, near,
            _document_features(texts),
        )
        logits = self.meta.decision_function(meta)

        base = (
            0.60 * ks
            + 0.19 * ws
            + 0.13 * cs
            + 0.20 * ns
            + 0.035 * ss
        )
        logits += 0.72 * base
        return np.argmax(logits, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for a in range(0, n, 96):
            b = min(a + 96, n)
            result[a:b] = self._predict_block(X[a:b])
        return result
