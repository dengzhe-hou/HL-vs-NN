import math
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_TOKENIZE = CountVectorizer(
    token_pattern=r"(?u)\b\w+(?:[.]\w+)*\b|[$%]"
).build_tokenizer()


def _clean(s):
    s = s.lower()
    s = s.replace("&amp;", " and ")
    s = s.replace("&quot;", " ").replace("&apos;", "'")
    s = s.replace("&lt;", " ").replace("&gt;", " ")
    s = s.replace("&nbsp;", " ")
    s = s.replace("&#39;", "'").replace("#39;", "'")
    s = s.replace("&#36;", " $ ").replace("#36;", " $ ")
    s = s.replace("&#34;", " ").replace("#34;", " ")
    s = s.replace("&#8217;", "'").replace("&#8216;", "'")
    s = s.replace("’", "'").replace("‘", "'")
    s = s.replace("\\", " ").replace("_", " ")
    s = s.replace("'s ", " ").replace("n't ", " not ")
    return " ".join(_TOKENIZE(s))


def _stem(w):
    n = len(w)
    if n < 5:
        return w
    if w.endswith("ies") and n > 5:
        return w[:-3] + "y"
    if w.endswith("ing") and n > 6:
        w = w[:-3]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
        return w
    if w.endswith("ed") and n > 5:
        w = w[:-2]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
        return w
    if w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "ous")):
        return w[:-1]
    return w


class _ContextAnalyzer:
    def __init__(self, common):
        self.common = common

    def __call__(self, doc):
        words = doc.split()
        stems = [_stem(w) for w in words]
        for w in stems:
            yield w
        for a, b in zip(stems, stems[1:]):
            yield a + " " + b
        content = [
            s for w, s in zip(words, stems)
            if w not in self.common and len(w) > 1
        ]
        for i, a in enumerate(content):
            for b in content[i + 1:i + 4]:
                if a < b:
                    yield a + "~" + b
                elif b < a:
                    yield b + "~" + a


def _document_frequency(x):
    return np.bincount(x.indices, minlength=x.shape[1]).astype(np.float32)


def _scale_columns(x, weights):
    data = x.data
    indices = x.indices
    for start in range(0, data.size, 2000000):
        end = start + 2000000
        data[start:end] *= weights[indices[start:end]]
    return x


def _tfidf(x, weights):
    np.log(x.data, out=x.data)
    x.data += np.float32(1.0)
    _scale_columns(x, weights)
    normalize(x, norm="l2", copy=False)
    x.sort_indices()
    return x


def _fit_vectorizer(vec, docs, power, bigram_weight=None):
    x = vec.fit_transform(docs).tocsr()
    x.sort_indices()
    df = _document_frequency(x)
    weights = np.log((x.shape[0] + 1.0) / (df + 1.0))
    weights += np.float32(0.20)
    np.power(weights, power, out=weights)
    if bigram_weight is not None:
        for term, j in vec.vocabulary_.items():
            if " " in term:
                weights[j] *= bigram_weight
    return _tfidf(x, weights), weights


def _join_features(word, char):
    word.data *= np.float32(math.sqrt(0.68))
    char.data *= np.float32(math.sqrt(0.32))
    x = sp.hstack((word, char), format="csr", dtype=np.float32)
    x.sort_indices()
    return x


def _linear_fit(x, y, seed, c):
    model = LinearSVC(
        C=c,
        dual=True,
        tol=0.001,
        max_iter=1200,
        random_state=seed,
        intercept_scaling=1.0,
    )
    model.fit(x, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        model.intercept_.astype(np.float32),
    )


def _linear_predict(x, model):
    coef, bias = model
    return x.dot(coef) + bias


def _nb_fit(x, y, seed, c, smoothing, floor):
    n, d = x.shape
    df = _document_frequency(x)
    positive = np.empty((4, d), dtype=np.float32)
    for k in range(4):
        rows = np.flatnonzero(y == k)
        positive[k] = _document_frequency(x[rows])

    coef = np.empty((d, 4), dtype=np.float32)
    bias = np.empty(4, dtype=np.float32)
    scales = np.empty((4, d), dtype=np.float32)

    for k in range(4):
        count = float(np.count_nonzero(y == k))
        ratio = count / (n - count)
        p = positive[k]
        r = np.log(
            (p + smoothing) /
            ((df - p) * ratio + smoothing)
        )
        np.abs(r, out=r)
        np.minimum(r, 5.0, out=r)
        r += np.float32(floor)
        scales[k] = r

        z = x.copy()
        _scale_columns(z, r)
        normalize(z, norm="l2", copy=False)

        model = LinearSVC(
            C=c,
            dual=True,
            tol=0.001,
            max_iter=1200,
            random_state=seed + k,
            intercept_scaling=1.0,
        )
        model.fit(z, (y == k).astype(np.int32))
        coef[:, k] = model.coef_[0]
        bias[k] = model.intercept_[0]
        del z, model

    return coef, bias, scales


def _nb_predict(x, model):
    coef, bias, scales = model
    result = np.empty((x.shape[0], 4), dtype=np.float32)
    for k in range(4):
        z = x.copy()
        _scale_columns(z, scales[k])
        normalize(z, norm="l2", copy=False)
        result[:, k] = z.dot(coef[:, k]) + bias[k]
    return result


def _kernel_numpy(a):
    sq = np.square(a)
    a += np.float32(0.65) * sq
    np.square(sq, out=sq)
    a += np.float32(0.35) * sq
    return a


def _kernel_torch(a):
    sq = a.square()
    a.add_(sq, alpha=0.65)
    sq.square_()
    a.add_(sq, alpha=0.35)


def _targets(y):
    t = np.zeros((len(y), 5), dtype=np.float32)
    t[np.arange(len(y)), y] = 1.0
    t[:, 4] = 1.0
    return t


def _finish_ridge(solution):
    bias = solution[:, :4].sum(axis=0, dtype=np.float64)
    bias /= solution[:, 4].sum(dtype=np.float64)
    bias = bias.astype(np.float32)
    coef = solution[:, :4] - solution[:, 4:5] * bias
    return np.ascontiguousarray(coef), bias


def _cpu_ridge(x, y, split, regularization):
    from scipy.linalg import cho_factor, cho_solve

    gram = (x @ x.T).toarray()
    _kernel_numpy(gram)
    gram.flat[::len(y) + 1] += np.float32(regularization)
    targets = _targets(y)

    first = cho_factor(
        gram[:split, :split], lower=True, check_finite=False
    )
    solution = cho_solve(first, targets[:split], check_finite=False)
    coef, bias = _finish_ridge(solution)
    validation = gram[split:, :split] @ coef + bias
    del first, solution

    full = cho_factor(
        gram, lower=True, overwrite_a=True, check_finite=False
    )
    solution = cho_solve(full, targets, check_finite=False)
    return _finish_ridge(solution), validation


def _gpu_gram(x, bounds):
    device = torch.device("cuda")
    n = x.shape[0]
    nb = len(bounds) - 1
    blocks = []

    for i in range(nb):
        ni = bounds[i + 1] - bounds[i]
        row = []
        for j in range(i + 1):
            nj = bounds[j + 1] - bounds[j]
            row.append(
                torch.zeros(
                    (nj, ni), device=device, dtype=torch.float32
                ).t()
            )
        blocks.append(row)

    xc = x.tocsc()
    xc.sort_indices()
    chunk = 4096
    dense = torch.empty(
        (chunk, n), device=device, dtype=torch.float32
    )

    for start in range(0, xc.shape[1], chunk):
        end = min(start + chunk, xc.shape[1])
        lo = xc.indptr[start]
        hi = xc.indptr[end]
        width = end - start
        a = dense[:width]
        a.zero_()

        counts = np.diff(xc.indptr[start:end + 1])
        feature_ids = np.repeat(
            np.arange(width, dtype=np.int64), counts
        )
        feature_ids *= n
        feature_ids += xc.indices[lo:hi]
        indexes = torch.from_numpy(feature_ids).to(device)
        values = torch.from_numpy(xc.data[lo:hi]).to(device)
        a.view(-1).index_copy_(0, indexes, values)

        slices = [
            a[:, bounds[i]:bounds[i + 1]]
            for i in range(nb)
        ]
        for i in range(nb):
            left = slices[i].t()
            for j in range(i + 1):
                blocks[i][j].addmm_(left, slices[j])

        del indexes, values, feature_ids, slices, left, a

    del dense, xc
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return blocks


def _gpu_ridge(x, y, split, regularization):
    n = len(y)
    device = torch.device("cuda")
    n_train_blocks = max(1, math.ceil(split / 24000))
    bounds = [
        (i * split) // n_train_blocks
        for i in range(n_train_blocks + 1)
    ]
    bounds.append(n)
    nb = len(bounds) - 1
    previous_precision = torch.get_float32_matmul_precision()

    try:
        torch.set_float32_matmul_precision("high")
        blocks = _gpu_gram(x, bounds)
        torch.set_float32_matmul_precision("highest")

        for i in range(nb):
            for j in range(i + 1):
                block = blocks[i][j]
                for r in range(0, block.shape[0], 4096):
                    _kernel_torch(block[r:r + 4096])
                if i == j:
                    block.diagonal().add_(regularization)
        del block

        target = torch.from_numpy(_targets(y)).to(device)
        forward = []
        validation_product = torch.zeros(
            (n - split, 5), dtype=torch.float32, device=device
        )

        for k in range(nb):
            diagonal = blocks[k][k]
            factor, info = torch.linalg.cholesky_ex(
                diagonal, upper=False, check_errors=False
            )
            if info.item() != 0:
                raise RuntimeError("Kernel Cholesky factorization failed")
            blocks[k][k] = factor
            del diagonal, info

            rhs = target[bounds[k]:bounds[k + 1]].clone()
            for j in range(k):
                rhs.addmm_(blocks[k][j], forward[j], alpha=-1.0)

            z = torch.linalg.solve_triangular(
                factor, rhs, upper=False
            )
            forward.append(z)

            for i in range(k + 1, nb):
                old = blocks[i][k]
                solved = torch.linalg.solve_triangular(
                    factor, old.t(), upper=False
                ).t()
                blocks[i][k] = solved
                del old, solved

            if k < nb - 1:
                validation_product.addmm_(blocks[-1][k], z)

            for i in range(k + 1, nb):
                for j in range(k + 1, i + 1):
                    blocks[i][j].addmm_(
                        blocks[i][k],
                        blocks[j][k].t(),
                        alpha=-1.0,
                    )

            del factor, rhs, z

        def backsolve(count):
            result = [None] * count
            for k in range(count - 1, -1, -1):
                rhs = forward[k].clone()
                for j in range(k + 1, count):
                    rhs.addmm_(
                        blocks[j][k].t(), result[j], alpha=-1.0
                    )
                result[k] = torch.linalg.solve_triangular(
                    blocks[k][k].t(), rhs, upper=True
                )
            return torch.cat(result, dim=0).cpu().numpy()

        partial = backsolve(nb - 1)
        _, partial_bias = _finish_ridge(partial)
        vp = validation_product.cpu().numpy()
        validation = (
            vp[:, :4]
            - vp[:, 4:5] * partial_bias
            + partial_bias
        )
        solution = backsolve(nb)
        model = _finish_ridge(solution)
        del blocks, forward, target, validation_product

    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.cuda.empty_cache()

    return model, validation


def _softmax(scores):
    z = scores.astype(np.float64, copy=True)
    z -= np.max(z, axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    return z


def _blend_features(predictions, scales):
    features = []
    for scores, scale in zip(predictions, scales):
        centered = scores.astype(np.float64)
        centered -= centered.mean(axis=1, keepdims=True)
        centered *= scale
        features.append(_softmax(centered * 1.65) - 0.25)
        features.append(_softmax(centered * 3.25) - 0.25)
    return features


def _fit_blend(predictions, y):
    scales = []
    for scores in predictions:
        z = scores.astype(np.float64)
        z -= z.mean(axis=1, keepdims=True)
        scales.append(1.0 / max(np.sqrt(np.mean(z * z)), 1e-8))

    features = _blend_features(predictions, scales)
    design = np.stack(
        [f.reshape(-1) for f in features], axis=1
    )
    target = np.eye(4, dtype=np.float64)[y] - 0.25
    target = target.reshape(-1)

    prior = np.array(
        [0.20, 0.20, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
        dtype=np.float64,
    )
    penalty = max(2.0, len(y) * 0.0025)
    matrix = design.T @ design
    matrix.flat[::matrix.shape[0] + 1] += penalty
    rhs = design.T @ target + penalty * prior
    weights = np.linalg.solve(matrix, rhs)
    return scales, weights


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        rng = np.random.RandomState(seed)
        n = len(y_train)
        order = rng.permutation(n)
        y = np.asarray(y_train, dtype=np.int32)[order]
        docs = [_clean(X_train[i]) for i in order]

        validation_size = min(8000, max(1, n // 10))
        split = n - validation_size
        min_word = 2 if n >= 2000 else 1
        min_char = 6 if n >= 20000 else 2 if n >= 2000 else 1
        min_context = 3 if n >= 20000 else min_word

        self.word_vec = CountVectorizer(
            lowercase=False,
            tokenizer=str.split,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=min_word,
            max_df=0.65,
            dtype=np.float32,
        )
        word, self.word_idf = _fit_vectorizer(
            self.word_vec, docs, 0.78, 0.68
        )

        self.char_vec = CountVectorizer(
            lowercase=False,
            analyzer="char",
            ngram_range=(3, 5),
            min_df=min_char,
            max_df=0.70,
            dtype=np.float32,
        )
        char, self.char_idf = _fit_vectorizer(
            self.char_vec, docs, 0.85
        )

        x = _join_features(word, char)
        del word, char

        if torch.cuda.is_available() and n >= 4000:
            self.ridge, ridge_val = _gpu_ridge(
                x, y, split, 0.38
            )
        else:
            self.ridge, ridge_val = _cpu_ridge(
                x, y, split, 0.38
            )

        x_fit = x[:split]
        x_val = x[split:]

        temporary = _linear_fit(
            x_fit, y[:split], seed, 2.4
        )
        linear_val = _linear_predict(x_val, temporary)
        del temporary

        temporary = _nb_fit(
            x_fit, y[:split], seed, 1.5, 1.2, 0.32
        )
        nb_val = _nb_predict(x_val, temporary)
        del temporary, x_fit, x_val

        self.linear = _linear_fit(x, y, seed, 2.4)
        self.nb = _nb_fit(x, y, seed, 1.5, 1.2, 0.32)

        self.train_transpose = x.T.tocsr()
        self.train_transpose.sort_indices()
        del x

        frequencies = Counter()
        for doc in docs:
            frequencies.update(set(doc.split()))
        common = frozenset(
            w for w, count in frequencies.most_common(70)
            if count >= n * 0.055
        )
        del frequencies

        self.context_vec = CountVectorizer(
            analyzer=_ContextAnalyzer(common),
            min_df=min_context,
            max_df=0.70,
            dtype=np.float32,
        )
        context, self.context_idf = _fit_vectorizer(
            self.context_vec, docs, 0.56
        )
        del docs

        temporary = _nb_fit(
            context[:split], y[:split], seed + 17,
            1.8, 0.85, 0.26
        )
        context_val = _nb_predict(context[split:], temporary)
        del temporary

        self.context_nb = _nb_fit(
            context, y, seed + 17, 1.8, 0.85, 0.26
        )
        del context

        self.scales, self.blend = _fit_blend(
            [ridge_val, linear_val, nb_val, context_val],
            y[split:],
        )

        self.ridge_coef = np.ascontiguousarray(
            self.ridge[0].T, dtype=np.float64
        )
        self.ridge_bias = self.ridge[1].astype(np.float64)
        del self.ridge
        return self

    def _ridge_predict(self, x):
        gram = (x @ self.train_transpose).toarray(order="C")
        _kernel_numpy(gram)
        output = np.empty((x.shape[0], 4), dtype=np.float64)
        for k in range(4):
            output[:, k] = np.einsum(
                "ij,j->i",
                gram,
                self.ridge_coef[k],
                dtype=np.float64,
                optimize=False,
            )
        output += self.ridge_bias
        return output

    def _predict_chunk(self, docs):
        word = _tfidf(
            self.word_vec.transform(docs).tocsr(),
            self.word_idf,
        )
        char = _tfidf(
            self.char_vec.transform(docs).tocsr(),
            self.char_idf,
        )
        x = _join_features(word, char)
        del word, char

        ridge_scores = self._ridge_predict(x)
        linear_scores = _linear_predict(x, self.linear)
        nb_scores = _nb_predict(x, self.nb)
        del x

        context = _tfidf(
            self.context_vec.transform(docs).tocsr(),
            self.context_idf,
        )
        context_scores = _nb_predict(context, self.context_nb)

        predictions = [
            ridge_scores,
            linear_scores,
            nb_scores,
            context_scores,
        ]
        features = _blend_features(predictions, self.scales)
        scores = np.zeros((len(docs), 4), dtype=np.float64)
        for weight, feature in zip(self.blend, features):
            scores += weight * feature
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 96):
            end = min(start + 96, len(X))
            docs = [_clean(s) for s in X[start:end]]
            result[start:end] = self._predict_chunk(docs)
        return result
