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

_ALLTOKENS = CountVectorizer(
    token_pattern=r"(?u)\b\w+\b"
).build_tokenizer()


def _clean(s):
    s = s.replace("\\", " ").replace("\n", " ").replace("\r", " ")
    s = s.replace("&amp;", " and ").replace("&quot;", " ")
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


def _case_features(s):
    s = s.replace("\\", " ").replace("&#39;", "'").replace("#39;", "'")
    s = s.replace("&quot;", " ").replace("&amp;", " and ")
    words = _ALLTOKENS(s)
    previous = ""
    for i, w in enumerate(words):
        low = w.lower()
        if w.isdigit():
            if len(w) == 4 and w[:2] in ("19", "20"):
                shape = "YEAR"
            else:
                shape = "NUM" + str(min(len(w), 5))
            yield shape
        elif w.isupper() and len(w) > 1:
            shape = "UP"
            yield "U:" + w
        elif w.istitle():
            shape = "CAP"
            yield "C:" + low
        elif not w.islower() and len(w) > 1:
            shape = "MIX"
            yield "M:" + w
        else:
            shape = "LOW"
        if previous:
            yield "S:" + previous + ":" + shape
        previous = shape
        if i < 9 and len(w) > 1:
            yield "H:" + low
        if i < 16 and w.isupper() and len(w) > 2:
            yield "D:" + low
    for c, name in (
        ("$", "DOLLAR"),
        ("%", "PERCENT"),
        ("(", "PAREN"),
        (":", "COLON"),
        ("?", "QUESTION"),
        ("!", "EXCLAMATION"),
        ("#", "HASH"),
        ("\\", "BACKSLASH"),
        ("/", "SLASH"),
    ):
        if c in s:
            yield "P:" + name


def _style(s):
    words = _ALLTOKENS(s)
    n = len(words)
    size = max(1, n)
    length = max(1, len(s))
    upper = sum(w.isupper() and len(w) > 1 for w in words)
    title = sum(w.istitle() for w in words)
    numeric = sum(w.isdigit() for w in words)
    mixed = sum(
        not w.islower() and not w.isupper()
        and not w.istitle() and not w.isdigit()
        for w in words
    )
    first = words[:12]
    return (
        np.log1p(n),
        np.log1p(length),
        length / size,
        upper / size,
        title / size,
        numeric / size,
        mixed / size,
        sum(w.isupper() and len(w) > 1 for w in first),
        sum(w.istitle() for w in first),
        sum(w.isdigit() for w in first),
        len(set(w.lower() for w in words)) / size,
        s.count("$"),
        s.count("%"),
        s.count("("),
        s.count(":"),
        s.count("?"),
        s.count("!"),
        s.count("\\"),
        s.count("/"),
        s.count("-"),
        s.count(","),
        s.count("."),
        s.count("#"),
        s.count('"'),
        s.count("'"),
        s.count("&"),
        s.count("="),
        sum(c.isdigit() for c in s) / length,
        sum(c.isupper() for c in s) / length,
    )


def _column_scale(x, scale):
    for i in range(0, x.nnz, 2000000):
        j = i + 2000000
        x.data[i:j] *= scale[x.indices[i:j]]


def _class_counts(x, y):
    p = x.shape[1]
    counts = np.empty((4, p), dtype=np.float32)
    for k in range(4):
        sub = x[y == k]
        counts[k] = np.bincount(sub.indices, minlength=p)
        del sub
    return counts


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


class Classifier:
    def __init__(self):
        self.views = [
            _View(
                CountVectorizer(
                    lowercase=False,
                    min_df=1,
                    dtype=np.float32,
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
                0.405, 0.86, 9.0,
            ),
            _View(
                CountVectorizer(
                    analyzer=_wordphrases,
                    min_df=2,
                    dtype=np.float32,
                ),
                0.215, 0.76, 9.0,
            ),
            _View(
                CountVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    lowercase=False,
                    min_df=3,
                    dtype=np.float32,
                ),
                0.275, 0.89, 9.0,
            ),
            _View(
                CountVectorizer(
                    analyzer=_skipgrams,
                    min_df=4,
                    dtype=np.float32,
                ),
                0.065, 0.76, 8.5,
            ),
            _View(
                CountVectorizer(
                    analyzer=_case_features,
                    min_df=3,
                    dtype=np.float32,
                ),
                0.040, 0.78, 8.5,
            ),
        ]
        self.neighbors = 64
        self.ridge = 0.32

    def _features(self, X, fitting=False):
        texts = [_clean(s) for s in X]
        parts = []
        for i, view in enumerate(self.views):
            source = X if i == 4 else texts
            parts.append(view.transform(source, fitting))
        if fitting:
            self.word_end = parts[0].shape[1]
            self.phrase_end = self.word_end + parts[1].shape[1]
        x = sparse.hstack(parts, format="csr", dtype=np.float32)
        del parts
        normalize(x, norm="l2", copy=False)
        x.sort_indices()
        return x

    @staticmethod
    def _linear_model(x, y, seed):
        model = LinearSVC(
            C=2.5,
            dual=True,
            tol=0.006,
            max_iter=220,
            random_state=seed,
            intercept_scaling=0.18,
        )
        model.fit(x, y)
        return (
            np.ascontiguousarray(model.coef_.T, dtype=np.float32),
            model.intercept_.astype(np.float32),
        )

    @staticmethod
    def _nb_model(x, y, counts, seed):
        n, p = x.shape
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
                tol=0.009,
                max_iter=220,
                random_state=seed + 13 * k,
                intercept_scaling=0.18,
            )
            model.fit(z, (y == k).astype(np.int32))
            coef[:, k] = model.coef_[0].astype(np.float32) * scale
            bias[k] = model.intercept_[0]
            del z, model, negative, r, scale
        return coef, bias

    @staticmethod
    def _kernel_numpy(s):
        return s * (1.0 + s * (0.68 + 0.24 * s * s))

    @staticmethod
    def _kernel_torch(s):
        q = s.square()
        q.mul_(0.24).add_(0.68)
        q.mul_(s).add_(1.0)
        s.mul_(q)
        del q

    @staticmethod
    def _split_features(x):
        p = x.shape[1]
        df = np.bincount(x.indices, minlength=p)
        common = np.flatnonzero(df >= 480)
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
        diag = torch.empty(n, dtype=torch.float32, device=device)
        for i, (a, b) in enumerate(ranges):
            width = b - a
            z = torch.empty(
                (n - a, width), dtype=torch.float32, device=device
            )
            eye = torch.eye(width, dtype=torch.float32, device=device)
            z[:width].copy_(
                torch.linalg.solve_triangular(
                    factors[i][:, a:b], eye, upper=False
                )
            )
            del eye
            for j in range(i + 1, len(factors)):
                lo, hi = ranges[j]
                r = torch.mm(
                    factors[j][:, a:lo], z[:lo - a]
                )
                r.neg_()
                z[lo - a:hi - a].copy_(
                    torch.linalg.solve_triangular(
                        factors[j][:, lo:hi], r, upper=False
                    )
                )
                del r
            z.square_()
            diag[a:b].copy_(z.sum(dim=0))
            del z
        return diag

    def _fit_kernel(self, x, y):
        n = x.shape[0]
        device = torch.device("cuda")
        block = 4096
        chunk = 384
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

        target = np.full((n, 4), -0.5, dtype=np.float32)
        target[np.arange(n), y] = 1.5
        rhs = torch.from_numpy(target).to(device)
        factors = []
        ranges = []
        forward = []
        knn_values = np.empty((n, self.neighbors), dtype=np.float32)
        knn_indices = np.empty((n, self.neighbors), dtype=np.int32)
        old_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")

        for a in range(0, n, block):
            b = min(a + block, n)
            m = b - a
            row = torch.empty(
                (m, b), dtype=torch.float32, device=device
            )
            for u in range(a, b, chunk):
                v = min(u + chunk, b)
                if width:
                    part = torch.mm(
                        dense[u:v],
                        dense.T,
                        out_dtype=torch.float32,
                    )
                else:
                    part = torch.zeros(
                        (v - u, n), dtype=torch.float32, device=device
                    )

                sparse_dot = tail[u:v] @ tail_t
                values = sparse_dot.toarray()
                del sparse_dot
                part.add_(torch.from_numpy(values).to(device))
                del values

                ii = torch.arange(v - u, device=device)
                jj = ii + u
                part[ii, jj] = -1.0
                near_values, near_indices = torch.topk(
                    part, self.neighbors, dim=1, sorted=True
                )
                knn_values[u:v] = near_values.cpu().numpy()
                knn_indices[u:v] = near_indices.int().cpu().numpy()
                del near_values, near_indices

                part[ii, jj] = 1.0
                destination = row[u - a:v - a]
                destination.copy_(part[:, :b])
                del part, ii, jj
                self._kernel_torch(destination)
                del destination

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
        loo_scores = loo.cpu().numpy().copy()
        result = alpha.cpu().numpy().copy()

        del factors, forward, alpha, rhs, row, inverse_diag, loo
        torch.set_float32_matmul_precision(old_precision)
        torch.cuda.empty_cache()
        return (
            np.ascontiguousarray(result, dtype=np.float64),
            loo_scores,
            knn_values,
            knn_indices,
        )

    @staticmethod
    def _neighbor_features(values, labels):
        values = np.clip(values, 0.0, 1.0).astype(
            np.float32, copy=False
        )
        n = len(values)
        out = [
            values[:, [0, 1, 2, 4, 9, 19, 39, 63]],
            (values[:, 0] - values[:, 1])[:, None],
            (values[:, 0] - values[:, 4])[:, None],
            (values[:, 0] - values[:, 19])[:, None],
            values.mean(axis=1, keepdims=True),
        ]

        w2 = values * values
        w4 = w2 * w2
        w8 = w4 * w4
        expw = np.exp(
            13.0 * (values - values[:, :1])
        ).astype(np.float32)
        rank = 1.0 / (
            1.0 + np.arange(values.shape[1], dtype=np.float32)
        )
        weights = (w2, w4, w8, expw, w2 * rank[None, :])
        denoms = [
            np.maximum(w.sum(axis=1), 1e-12) for w in weights
        ]

        maxima = np.empty((n, 4), dtype=np.float32)
        for k in range(4):
            mask = labels == k
            selected = values * mask
            best = selected.max(axis=1)
            maxima[:, k] = best
            second = np.partition(
                selected, -2, axis=1
            )[:, -2]
            third = np.partition(
                selected, -3, axis=1
            )[:, -3]
            columns = [
                best,
                second,
                third,
                best - second,
                mask[:, 0].astype(np.float32),
                mask[:, :3].mean(axis=1),
                mask[:, :8].mean(axis=1),
                mask[:, :20].mean(axis=1),
                mask.mean(axis=1),
                (selected > 0.90).sum(axis=1),
                (selected > 0.65).sum(axis=1),
            ]
            for w, denom in zip(weights, denoms):
                columns.append((w * mask).sum(axis=1) / denom)
            out.append(np.column_stack(columns))

        ordered = np.sort(maxima, axis=1)
        out.append((ordered[:, -1] - ordered[:, -2])[:, None])
        return np.ascontiguousarray(np.hstack(out), dtype=np.float32)

    def _lexical_features(self, x, y=None):
        n = x.shape[0]
        outputs = []
        for lo, hi in (
            (0, self.word_end),
            (self.word_end, self.phrase_end),
        ):
            sub = x[:, lo:hi].tocsr()
            lengths = np.diff(sub.indptr)
            rows = np.repeat(
                np.arange(n, dtype=np.int32), lengths
            )
            cols = sub.indices + lo
            values = sub.data
            total = self.lex_total[cols].copy()
            if y is not None:
                total -= 1.0
            denominator = np.maximum(
                lengths, 1
            ).astype(np.float32)
            known = total > 0
            known_counts = np.bincount(
                rows, weights=known, minlength=n
            )
            rare_counts = np.bincount(
                rows, weights=(total > 0) & (total <= 8), minlength=n
            )
            view = [
                np.log1p(lengths),
                known_counts / denominator,
                rare_counts / denominator,
                np.bincount(
                    rows, weights=np.log1p(total), minlength=n
                ) / denominator,
            ]

            for k in range(4):
                pos = self.lex_counts[k, cols].copy()
                if y is not None:
                    pos -= (y[rows] == k).astype(np.float32)
                neg = (total - pos) / 3.0
                r = np.log((pos + 0.65) / (neg + 0.65))
                r = np.clip(r, -5.0, 5.0)
                reliability = total / (total + 3.0)
                evidence = r * reliability
                peak = np.zeros(n, dtype=np.float32)
                np.maximum.at(peak, rows, evidence)
                trough = np.zeros(n, dtype=np.float32)
                np.minimum.at(trough, rows, evidence)
                positive = np.maximum(evidence, 0.0)
                weighted = evidence * values
                view.extend((
                    np.bincount(
                        rows, weights=evidence, minlength=n
                    ) / np.sqrt(denominator),
                    np.bincount(
                        rows, weights=weighted, minlength=n
                    ),
                    np.bincount(
                        rows, weights=positive, minlength=n
                    ) / np.sqrt(denominator),
                    np.bincount(
                        rows, weights=positive * positive, minlength=n
                    ) / denominator,
                    np.bincount(
                        rows, weights=evidence > 1.0, minlength=n
                    ) / denominator,
                    np.bincount(
                        rows, weights=evidence > 2.0, minlength=n
                    ),
                    peak,
                    trough,
                ))
            outputs.append(np.column_stack(view).astype(np.float32))
            del sub, rows, cols, values, total
        return np.ascontiguousarray(np.hstack(outputs), dtype=np.float32)

    @staticmethod
    def _score_features(scores):
        scores = np.asarray(scores, dtype=np.float32)
        ordered = np.sort(scores, axis=1)
        cols = [
            scores,
            ordered,
            scores - scores.max(axis=1, keepdims=True),
            (ordered[:, 3] - ordered[:, 2])[:, None],
            (ordered[:, 2] - ordered[:, 1])[:, None],
            np.sqrt(np.sum(scores * scores, axis=1, keepdims=True)),
        ]
        for i in range(4):
            for j in range(i):
                cols.append((scores[:, i] - scores[:, j])[:, None])
        return np.ascontiguousarray(np.hstack(cols), dtype=np.float32)

    def _meta_features(self, texts, x, scores, values, indices, y=None):
        neighbor_labels = self.y_train[indices]
        near = self._neighbor_features(values, neighbor_labels)
        lexical = self._lexical_features(x, y)
        style = np.asarray([_style(s) for s in texts], dtype=np.float32)
        score_features = self._score_features(scores)
        return np.ascontiguousarray(
            np.hstack((score_features, near, lexical, style)),
            dtype=np.float32,
        )

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int32)
        self.y_train = y.copy()
        x = self._features(X_train, fitting=True)

        self.linear_coef, self.linear_bias = self._linear_model(
            x, y, seed
        )
        counts = _class_counts(x, y)
        self.lex_counts = counts[:, :self.phrase_end].copy()
        self.lex_total = self.lex_counts.sum(axis=0)
        self.nb_coef, self.nb_bias = self._nb_model(
            x, y, counts, seed
        )
        del counts

        with torch.inference_mode():
            (
                self.alpha,
                loo_scores,
                knn_values,
                knn_indices,
            ) = self._fit_kernel(x, y)

        meta_parts = []
        for a in range(0, len(y), 2048):
            b = min(a + 2048, len(y))
            meta_parts.append(
                self._meta_features(
                    X_train[a:b],
                    x[a:b],
                    loo_scores[a:b],
                    knn_values[a:b],
                    knn_indices[a:b],
                    y[a:b],
                )
            )
        meta_x = np.vstack(meta_parts)
        del meta_parts, loo_scores, knn_values, knn_indices

        self.meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.067,
            max_iter=155,
            max_leaf_nodes=15,
            max_depth=6,
            min_samples_leaf=85,
            l2_regularization=3.0,
            max_bins=255,
            early_stopping=False,
            random_state=seed,
        )
        self.meta.fit(meta_x, y)
        del meta_x

        self.train_t = x.T.tocsr()
        self.train_t.sort_indices()
        self.prior = np.bincount(y, minlength=4).astype(np.float64)
        self.prior /= self.prior.sum()
        return self

    def _nearest(self, similarity):
        k = self.neighbors
        indices = np.argpartition(
            similarity, similarity.shape[1] - k, axis=1
        )[:, -k:].copy()
        values = np.take_along_axis(similarity, indices, axis=1)
        order = np.lexsort((indices, -values), axis=1)
        indices = np.take_along_axis(indices, order, axis=1)
        values = np.take_along_axis(values, order, axis=1)
        return values, indices

    def _predict_block(self, texts):
        x = self._features(texts)
        linear = x @ self.linear_coef
        linear += self.linear_bias
        nb = x @ self.nb_coef
        nb += self.nb_bias

        similarity = (x @ self.train_t).toarray()
        near_values, near_indices = self._nearest(similarity)
        kernel = self._kernel_numpy(similarity)
        del similarity

        ridge_scores = np.einsum(
            "ij,jk->ik",
            kernel,
            self.alpha,
            dtype=np.float64,
            optimize=False,
        )
        del kernel

        meta_x = self._meta_features(
            texts, x, ridge_scores, near_values, near_indices
        )
        tree_scores = self.meta.decision_function(meta_x)
        tree_scores -= tree_scores.mean(axis=1, keepdims=True)

        scores = 0.43 * ridge_scores
        scores += 0.24 * linear
        scores += 0.23 * nb
        scores += 0.115 * tree_scores
        scores += 0.015 * self.prior
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for a in range(0, n, 128):
            b = min(a + 128, n)
            result[a:b] = self._predict_block(X[a:b])
        return result
