import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from scipy import sparse


_TOKENIZE = CountVectorizer(token_pattern=r"(?u)\b\w\w+\b").build_tokenizer()


def _clean(s):
    s = s.replace("\\", " ").replace("\n", " ").replace("\r", " ")
    s = s.replace("&amp;", " and ").replace("&quot;", " ")
    s = s.replace("&#39;", "'").replace("#39;", "'")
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


def _column_scale(x, scale):
    step = 2000000
    for i in range(0, x.nnz, step):
        j = i + step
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

    def _features(self, X, fitting=False):
        texts = [_clean(s) for s in X]
        parts = [v.transform(texts, fitting) for v in self.views]
        x = sparse.hstack(parts, format="csr", dtype=np.float32)
        del parts
        normalize(x, norm="l2", copy=False)
        x.sort_indices()
        return x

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

    @staticmethod
    def _kernel_numpy(s):
        return s * (1.0 + s * (0.62 + 0.23 * s * s))

    @staticmethod
    def _kernel_torch(s):
        q = s.square()
        q.mul_(0.23).add_(0.62)
        q.mul_(s).add_(1.0)
        s.mul_(q)
        del q

    @staticmethod
    def _split_features(x):
        p = x.shape[1]
        df = np.bincount(x.indices, minlength=p)
        common = np.flatnonzero(df >= 650)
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

    def _fit_kernel(self, x, y):
        n = x.shape[0]
        device = torch.device("cuda")
        block = 4096
        chunk = 320
        ridge = 0.34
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
                part = row[u - a:v - a]
                if width:
                    torch.mm(
                        dense[u:v],
                        dense[:b].T,
                        out_dtype=torch.float32,
                        out=part,
                    )
                else:
                    part.zero_()

                sparse_dot = tail[u:v] @ tail_t
                values = sparse_dot[:, :b].toarray()
                del sparse_dot
                part.add_(torch.from_numpy(values).to(device))
                del values
                self._kernel_torch(part)
                del part

            diagonal = row[:, a:b]
            diagonal.diagonal().add_(ridge)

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

        result = alpha.cpu().numpy()
        del factors, forward, alpha, rhs, row
        torch.set_float32_matmul_precision(old_precision)
        torch.cuda.empty_cache()
        return np.ascontiguousarray(result, dtype=np.float64)

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int32)
        x = self._features(X_train, fitting=True)

        self.linear_coef, self.linear_bias = self._linear_model(
            x, y, seed
        )
        self.nb_coef, self.nb_bias = self._nb_model(x, y, seed)

        with torch.inference_mode():
            self.alpha = self._fit_kernel(x, y)

        self.train_t = x.T.tocsr()
        self.train_t.sort_indices()
        self.prior = np.bincount(y, minlength=4).astype(np.float64)
        self.prior /= self.prior.sum()
        return self

    def _predict_block(self, texts):
        x = self._features(texts)
        linear = x @ self.linear_coef
        linear += self.linear_bias
        nb = x @ self.nb_coef
        nb += self.nb_bias

        similarity = (x @ self.train_t).toarray()
        kernel = self._kernel_numpy(similarity)
        scores = np.einsum(
            "ij,jk->ik",
            kernel,
            self.alpha,
            dtype=np.float64,
            optimize=False,
        )
        scores *= 0.64
        scores += 0.24 * linear
        scores += 0.23 * nb
        scores += 0.015 * self.prior
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for a in range(0, n, 128):
            b = min(a + 128, n)
            result[a:b] = self._predict_block(X[a:b])
        return result
