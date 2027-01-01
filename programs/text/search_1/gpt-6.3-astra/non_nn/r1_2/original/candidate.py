import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_column_scale


_TOKENIZE = TfidfVectorizer(
    token_pattern=r"(?u)\b[\w]+(?:[.'-][\w]+)*\b"
).build_tokenizer()

_STOP = frozenset(
    "a an the and or but if then than as at by for from in into of on to "
    "with is are was were be been being has have had do does did will would "
    "can could may might shall should that this these those it its he she "
    "they them their his her we our you your who whom which what when where "
    "how there here about up out over after before during through according "
    "said says say also more most new some other such very just now".split()
)


def _clean(text):
    return (
        text.replace("&#39;", "'")
        .replace("#39;", "'")
        .replace("&quot;", " ")
        .replace("&amp;", " and ")
        .replace("&lt;", " ")
        .replace("&gt;", " ")
        .replace("\\", " ")
        .replace("’", "'")
        .replace("–", "-")
        .replace("—", "-")
    )


def _stem(w):
    if w.endswith("'s"):
        w = w[:-2]
    n = len(w)
    if n < 5:
        return w
    if w.endswith("ies") and n > 5:
        return w[:-3] + "y"
    if w.endswith("ing") and n > 6:
        s = w[:-3]
        if len(s) > 3 and s[-1] == s[-2] and s[-1] in "bdgmnprt":
            s = s[:-1]
        return s
    if w.endswith("ied") and n > 5:
        return w[:-3] + "y"
    if w.endswith("ed") and n > 5:
        s = w[:-2]
        if len(s) > 3 and s[-1] == s[-2] and s[-1] in "bdgmnprt":
            s = s[:-1]
        return s
    if w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "ous", "ics")):
        return w[:-1]
    return w


def _content_analyzer(text):
    words = _TOKENIZE(text)
    prev = None
    prev2 = None
    for pos, raw in enumerate(words):
        w = raw.lower()
        if len(w) < 2:
            continue
        if raw.isupper() and 2 <= len(raw) <= 8 and raw.isalpha():
            yield "A=" + raw
        if w in _STOP:
            continue
        if w.isdigit():
            if len(w) == 4 and w[:2] in ("19", "20"):
                pass
            else:
                w = "NUM" + str(min(len(w), 5))
        else:
            w = _stem(w)
        if not w:
            continue
        yield w
        if pos < 8:
            yield w
            yield "T=" + w
        if prev is not None:
            yield prev + " " + w
        if prev2 is not None:
            yield prev2 + "~" + w
        prev2, prev = prev, w


def _word_preprocessor(text):
    return text.lower()


def _scale_features(vec, mat, kind):
    names = vec.get_feature_names_out()
    idf = vec.idf_.astype(np.float32, copy=False)
    if kind == 0:
        weights = np.fromiter(
            (1.0 if " " not in w else 0.76 if w.count(" ") == 1 else 0.46
             for w in names),
            dtype=np.float32,
            count=len(names),
        )
        weights *= np.power(idf, -0.19)
    elif kind == 1:
        weights = np.fromiter(
            (0.78 if len(w) == 3 else 1.0 if len(w) == 4 else 1.08
             for w in names),
            dtype=np.float32,
            count=len(names),
        )
        weights *= np.power(idf, -0.12)
    else:
        weights = np.fromiter(
            (0.45 if "~" in w else
             0.70 if " " in w else
             0.60 if w.startswith("T=") else
             0.85 if w.startswith("A=") else 1.0
             for w in names),
            dtype=np.float32,
            count=len(names),
        )
        weights *= np.power(idf, -0.23)
    inplace_column_scale(mat, weights)
    normalize(mat, copy=False)
    mat.sort_indices()
    return weights


def _linear_fit(mat, y, seed, c):
    model = LinearSVC(
        C=c,
        dual=True,
        loss="squared_hinge",
        tol=0.001,
        max_iter=500,
        random_state=seed,
        intercept_scaling=0.5,
    )
    model.fit(mat, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        model.intercept_.astype(np.float64),
    )


def _nb_linear_fit(mat, y, seed):
    n, d = mat.shape
    total = np.bincount(mat.indices, minlength=d).astype(np.float64)
    coefs = np.empty((d, 4), dtype=np.float32)
    biases = np.empty(4, dtype=np.float64)
    for k in range(4):
        positive = y == k
        nk = int(positive.sum())
        pos = np.bincount(mat[positive].indices, minlength=d).astype(np.float64)
        neg = total - pos
        ratio = np.log(
            ((pos + 1.0) * (n - nk + 3.0))
            / ((neg + 3.0) * (nk + 1.0))
        )
        reliability = np.sqrt(total / (total + 3.0))
        scale = (
            0.38 + np.minimum(np.abs(ratio), 4.0) * reliability
        ).astype(np.float32)
        scaled = mat.copy()
        inplace_column_scale(scaled, scale)
        normalize(scaled, copy=False)
        model = LinearSVC(
            C=1.25,
            dual=True,
            loss="squared_hinge",
            tol=0.001,
            max_iter=450,
            random_state=seed + k,
            intercept_scaling=0.5,
        )
        model.fit(scaled, positive.astype(np.int32))
        coefs[:, k] = model.coef_[0].astype(np.float32)
        biases[k] = model.intercept_[0]
        if k == 0:
            scales = np.empty((d, 4), dtype=np.float32)
        scales[:, k] = scale
        del scaled, model, pos, neg, ratio, reliability, scale
    return coefs, biases, scales


def _make_blocks(n, width):
    return [(i, min(i + width, n)) for i in range(0, n, width)]


def _prepare_kernel_features(matrices, mixture, blocks, device):
    n = matrices[0].shape[0]
    frequencies = [
        np.bincount(m.indices, minlength=m.shape[1]) for m in matrices
    ]
    threshold = 384
    dense_limit = 18000
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        factor_bytes = 4 * sum((b - a) * b for a, b in blocks)
        available = free_bytes - factor_bytes - 7 * 1024 ** 3
        dense_limit = min(dense_limit, max(0, available // (2 * n)))
    else:
        dense_limit = min(dense_limit, 4096)
    all_freq = np.concatenate(frequencies)
    if dense_limit == 0:
        threshold = n + 1
    elif np.count_nonzero(all_freq >= threshold) > dense_limit:
        threshold = max(
            threshold,
            int(np.partition(all_freq, -int(dense_limit))[-int(dense_limit)]) + 1,
        )
    del all_freq
    dense_columns = [np.flatnonzero(f >= threshold) for f in frequencies]
    dense_dim = sum(len(cols) for cols in dense_columns)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    dense = None
    if dense_dim:
        dense = torch.empty((n, dense_dim), device=device, dtype=dtype)
    tails = []
    offset = 0
    for mat, weight, freq, cols in zip(
        matrices, mixture, frequencies, dense_columns
    ):
        root = np.float32(np.sqrt(weight))
        if len(cols):
            for a, b in blocks:
                part = mat[a:b, cols].toarray()
                part *= root
                dense[a:b, offset:offset + len(cols)].copy_(
                    torch.from_numpy(part)
                )
                del part
            offset += len(cols)
        tail = mat[:, freq < threshold].tocsr()
        tail.data *= root
        tail.sort_indices()
        tails.append(tail)
    from scipy.sparse import hstack
    tail = hstack(tails, format="csr", dtype=np.float32)
    del tails
    tail.sort_indices()
    tail_blocks = [tail[a:b] for a, b in blocks]
    del tail
    inverted = [m.T.tocsr() for m in tail_blocks]
    return dense, tail_blocks, inverted


def _kernel_block(dense, tails, inverted, blocks, i, j, device):
    a, b = blocks[i]
    c, d = blocks[j]
    if dense is not None:
        if device.type == "cuda":
            gram = torch.mm(
                dense[a:b], dense[c:d].T, out_dtype=torch.float32
            )
        else:
            gram = torch.mm(dense[a:b], dense[c:d].T)
    else:
        gram = torch.zeros((b - a, d - c), device=device, dtype=torch.float32)
    sparse_product = tails[i] @ inverted[j]
    host = sparse_product.toarray()
    del sparse_product
    gram.add_(torch.from_numpy(host).to(device))
    del host
    gram.clamp_(0.0, 1.0)
    square = gram.square()
    gram.mul_(0.57)
    gram.add_(square, alpha=0.29)
    square.mul_(square.sqrt())
    gram.add_(square, alpha=0.14)
    return gram


def _kernel_fit(matrices, mixture, y):
    n = len(y)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    width = 4096 if device.type == "cuda" else 1024
    blocks = _make_blocks(n, width)
    dense, tails, inverted = _prepare_kernel_features(
        matrices, mixture, blocks, device
    )
    factors = [
        torch.empty((b - a, b), dtype=torch.float32, device=device)
        for a, b in blocks
    ]
    rhs_np = np.zeros((n, 5), dtype=np.float32)
    rhs_np[np.arange(n), y] = 1.0
    rhs_np[:, 4] = 1.0
    rhs = torch.from_numpy(rhs_np).to(device)
    for i, (a, b) in enumerate(blocks):
        row = factors[i]
        for j in range(i + 1):
            c, d = blocks[j]
            gram = _kernel_block(
                dense, tails, inverted, blocks, i, j, device
            )
            if c:
                gram.addmm_(
                    row[:, :c],
                    factors[j][:, :c].T,
                    beta=1.0,
                    alpha=-1.0,
                )
            if i == j:
                gram.diagonal().add_(0.34)
                diagonal = torch.linalg.cholesky(gram)
                row[:, c:d].copy_(diagonal)
                del diagonal
            else:
                diagonal = factors[j][:, c:d]
                solved = torch.linalg.solve_triangular(
                    diagonal.T,
                    gram,
                    upper=True,
                    left=False,
                )
                row[:, c:d].copy_(solved)
                del solved, diagonal
            del gram
        part = rhs[a:b]
        if a:
            part.addmm_(row[:, :a], rhs[:a], alpha=-1.0)
        part.copy_(
            torch.linalg.solve_triangular(
                row[:, a:b], part, upper=False
            )
        )
    del dense, tails, inverted
    for i in range(len(blocks) - 1, -1, -1):
        a, b = blocks[i]
        row = factors[i]
        part = rhs[a:b]
        part.copy_(
            torch.linalg.solve_triangular(
                row[:, a:b].T, part, upper=True
            )
        )
        if a:
            rhs[:a].addmm_(row[:, :a].T, part, alpha=-1.0)
        factors[i] = None
    solution = rhs.cpu().numpy().astype(np.float64)
    denominator = solution[:, 4].sum()
    bias = solution[:, :4].sum(axis=0) / denominator
    coef = solution[:, :4] - solution[:, 4:5] * bias
    del factors, rhs, row, part
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.ascontiguousarray(coef.T), bias


class Classifier:
    def __init__(self):
        self.mixture = (0.49, 0.31, 0.20)
        self.linear_weights = (0.205, 0.125, 0.105)
        self.nb_weight = 0.125
        self.kernel_weight = 0.44

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        texts = [_clean(s) for s in X_train]
        min_word = 2 if len(texts) >= 1000 else 1
        min_char = 4 if len(texts) >= 1000 else 1
        min_content = 3 if len(texts) >= 1000 else 1

        self.vectorizers = [
            TfidfVectorizer(
                preprocessor=_word_preprocessor,
                token_pattern=r"(?u)\b\w\w+\b",
                ngram_range=(1, 3),
                min_df=min_word,
                max_df=0.80,
                sublinear_tf=True,
                norm=None,
                dtype=np.float32,
            ),
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=min_char,
                max_df=0.85,
                sublinear_tf=True,
                norm=None,
                dtype=np.float32,
            ),
            TfidfVectorizer(
                analyzer=_content_analyzer,
                min_df=min_content,
                max_df=0.75,
                sublinear_tf=True,
                norm=None,
                dtype=np.float32,
            ),
        ]
        self.feature_weights = []
        self.linear_models = []
        matrices = []
        for kind, vec in enumerate(self.vectorizers):
            mat = vec.fit_transform(texts).tocsr()
            weights = _scale_features(vec, mat, kind)
            self.feature_weights.append(weights)
            self.linear_models.append(
                _linear_fit(mat, y, seed + 17 * kind, (1.6, 2.0, 1.35)[kind])
            )
            if kind == 0:
                self.nb_model = _nb_linear_fit(mat, y, seed + 41)
            matrices.append(mat)
        del texts

        with torch.inference_mode():
            self.kernel_coef, self.kernel_bias = _kernel_fit(
                matrices, self.mixture, y
            )

        self.inverted = []
        for i in range(len(matrices)):
            inv = matrices[i].T.tocsr()
            inv.sort_indices()
            self.inverted.append(inv)
            matrices[i] = None
        self.n_train = len(y)
        return self

    def _transform(self, texts, kind):
        mat = self.vectorizers[kind].transform(texts).tocsr()
        inplace_column_scale(mat, self.feature_weights[kind])
        normalize(mat, copy=False)
        mat.sort_indices()
        return mat

    def _nb_scores(self, mat):
        coefs, biases, scales = self.nb_model
        scores = np.empty((mat.shape[0], 4), dtype=np.float64)
        for k in range(4):
            scaled = mat.copy()
            inplace_column_scale(scaled, scales[:, k])
            normalize(scaled, copy=False)
            scores[:, k] = scaled @ coefs[:, k]
            scores[:, k] += biases[k]
        return scores

    def _predict_block(self, texts):
        size = len(texts)
        similarities = np.zeros((size, self.n_train), dtype=np.float32)
        scores = np.zeros((size, 4), dtype=np.float64)
        for kind in range(3):
            mat = self._transform(texts, kind)
            coef, bias = self.linear_models[kind]
            linear = (mat @ coef).astype(np.float64)
            linear += bias
            scores += (0.5 * self.linear_weights[kind]) * linear
            if kind == 0:
                scores += (0.5 * self.nb_weight) * self._nb_scores(mat)
            product = mat @ self.inverted[kind]
            product.data *= np.float32(self.mixture[kind])
            similarities += product.toarray()
            del product, mat

        np.clip(similarities, 0.0, 1.0, out=similarities)
        for i in range(size):
            s = similarities[i]
            kernel = s * (
                np.float32(0.57)
                + s * (np.float32(0.29) + np.float32(0.14) * s)
            )
            decision = np.einsum(
                "ij,j->i",
                self.kernel_coef,
                kernel,
                dtype=np.float64,
                optimize=False,
            )
            scores[i] += self.kernel_weight * (decision + self.kernel_bias)
        return np.argmax(scores, axis=1).astype(np.int64, copy=False)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 64):
            end = min(start + 64, n)
            texts = [_clean(s) for s in X[start:end]]
            result[start:end] = self._predict_block(texts)
        return result
