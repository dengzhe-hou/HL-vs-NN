import math
import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_TOKENIZE = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+(?:[.'-]\w+)*\b"
).build_tokenizer()

_STOP = frozenset(ENGLISH_STOP_WORDS) - {
    "us", "uk", "un", "bill", "system", "computer", "interest",
    "market", "top", "win", "move", "fire", "show", "game",
    "bank", "world", "war", "president", "oil"
}

_SPECIAL = {
    "US": "usa",
    "U.S": "usa",
    "U.S.A": "usa",
    "UK": "britain",
    "U.K": "britain",
    "UN": "unitednations",
    "U.N": "unitednations",
    "EU": "europeanunion",
    "IT": "infotech",
    "AI": "artificialintelligence",
    "AP": "apnews",
    "AOL": "aol",
    "PC": "personalcomputer",
    "TV": "television",
}


def _clean_document(doc):
    doc = doc.replace("\\", " ").replace("&#39;", "'")
    doc = doc.replace("&quot;", " ").replace("&amp;", " and ")
    doc = doc.replace("quot;", " ").replace("&#36;", " dollar ")
    tokens = _TOKENIZE(doc)
    result = []
    append = result.append
    for token in tokens:
        word = _SPECIAL.get(token)
        if word is None:
            word = token.lower()
        if word.endswith("'s"):
            word = word[:-2]
        if not word:
            continue
        if word.isdigit():
            if len(word) == 4 and word[:2] in ("19", "20"):
                append(word)
            elif len(word) <= 2:
                append(word)
            else:
                append("num" + str(min(len(word), 8)))
        elif len(word) > 1:
            append(word)
            if "-" in word:
                for part in word.split("-"):
                    if len(part) > 1:
                        append(part)
    return " ".join(result)


def _stem(word):
    n = len(word)
    if n < 5:
        return word
    if word.endswith("ies") and n > 5:
        return word[:-3] + "y"
    if word.endswith("ing") and n > 6:
        root = word[:-3]
        if len(root) > 3 and root[-1] == root[-2]:
            root = root[:-1]
        return root
    if word.endswith("ied") and n > 5:
        return word[:-3] + "y"
    if word.endswith("ed") and n > 5:
        root = word[:-2]
        if len(root) > 3 and root[-1] == root[-2]:
            root = root[:-1]
        return root
    if word.endswith(("ches", "shes", "xes", "zes", "sses")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "ous")):
        return word[:-1]
    return word


def _context_analyzer(doc):
    words = [
        _stem(w) for w in doc.split()
        if len(w) > 1 and w not in _STOP and not w.isdigit()
    ]
    for w in words:
        yield w
    for i in range(len(words)):
        a = words[i]
        for j in range(i + 1, min(i + 4, len(words))):
            b = words[j]
            if a != b:
                if a < b:
                    yield a + "|" + b
                else:
                    yield b + "|" + a


def _make_vectorizers():
    return [
        (
            0.30,
            TfidfVectorizer(
                analyzer="word",
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 1),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                dtype=np.float32,
                norm="l2",
            ),
        ),
        (
            0.22,
            TfidfVectorizer(
                analyzer="word",
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False,
                ngram_range=(2, 2),
                min_df=2,
                max_features=400000,
                sublinear_tf=True,
                dtype=np.float32,
                norm="l2",
            ),
        ),
        (
            0.16,
            TfidfVectorizer(
                analyzer=_context_analyzer,
                min_df=3,
                max_features=320000,
                sublinear_tf=True,
                dtype=np.float32,
                norm="l2",
            ),
        ),
        (
            0.32,
            TfidfVectorizer(
                analyzer="char_wb",
                lowercase=False,
                ngram_range=(3, 5),
                min_df=4,
                max_features=340000,
                sublinear_tf=True,
                dtype=np.float32,
                norm="l2",
            ),
        ),
    ]


def _assemble_features(vectorizers, docs, fitting):
    parts = []
    for weight, vectorizer in vectorizers:
        if fitting:
            part = vectorizer.fit_transform(docs)
        else:
            part = vectorizer.transform(docs)
        part = part.tocsr()
        part.sort_indices()
        part.data *= np.float32(math.sqrt(weight))
        parts.append(part)
    matrix = sparse.hstack(parts, format="csr", dtype=np.float32)
    matrix.sort_indices()
    normalize(matrix, norm="l2", copy=False)
    return matrix


def _linear_models(matrix, y, seed):
    base = LinearSVC(
        C=2.0,
        dual=True,
        loss="squared_hinge",
        tol=0.0003,
        max_iter=1200,
        random_state=seed,
    )
    base.fit(matrix, y)
    coef = np.asarray(base.coef_, dtype=np.float64).copy()
    intercept = np.asarray(base.intercept_, dtype=np.float64).copy()
    del base

    counts = np.empty((4, matrix.shape[1]), dtype=np.float64)
    for c in range(4):
        counts[c] = np.asarray(matrix[y == c].sum(axis=0)).ravel()
    total = counts.sum(axis=0)
    nb_coef = np.empty_like(coef)
    nb_intercept = np.empty(4, dtype=np.float64)

    for c in range(4):
        positive = counts[c]
        negative = total - positive
        ratio = np.log((positive + 0.45) / (negative / 3.0 + 0.45))
        weight = np.sqrt(0.18 + np.minimum(np.abs(ratio), 3.5))
        weight = weight.astype(np.float32)
        weighted = matrix.copy()
        for start in range(0, weighted.nnz, 4000000):
            end = min(start + 4000000, weighted.nnz)
            weighted.data[start:end] *= weight[weighted.indices[start:end]]
        model = LinearSVC(
            C=1.35,
            dual=True,
            loss="squared_hinge",
            tol=0.0004,
            max_iter=1200,
            random_state=seed + c + 1,
        )
        model.fit(weighted, (y == c).astype(np.int32))
        nb_coef[c] = model.coef_[0] * weight
        nb_intercept[c] = model.intercept_[0]
        del model, weighted

    return coef, intercept, nb_coef, nb_intercept


def _cuda_csr(matrix, device):
    crow = torch.as_tensor(
        matrix.indptr.astype(np.int32, copy=False), device=device
    )
    col = torch.as_tensor(
        matrix.indices.astype(np.int32, copy=False), device=device
    )
    values = torch.as_tensor(
        matrix.data.astype(np.float32, copy=False), device=device
    )
    return torch.sparse_csr_tensor(
        crow, col, values, size=matrix.shape,
        dtype=torch.float32, device=device
    )


def _kernel_inplace(block):
    block.mul_(0.30).add_(0.70).mul_(1.0)


def _build_kernel_blocks(matrix, block_size, width, device):
    n, d = matrix.shape
    bounds = list(range(0, n, block_size)) + [n]
    nb = len(bounds) - 1
    rows = []
    for i in range(nb):
        rows.append(_cuda_csr(matrix[bounds[i]:bounds[i + 1]], device))

    rhs = torch.empty((d, width), dtype=torch.float32, device=device)
    blocks = [[None] * nb for _ in range(nb)]

    for j in range(nb):
        lo, hi = bounds[j], bounds[j + 1]
        for i in range(j, nb):
            blocks[i][j] = torch.empty(
                (bounds[i + 1] - bounds[i], hi - lo),
                dtype=torch.float32,
                device=device,
            )

        for start in range(lo, hi, width):
            end = min(start + width, hi)
            size = end - start
            p0 = int(matrix.indptr[start])
            p1 = int(matrix.indptr[end])
            feature_array = matrix.indices[p0:p1].astype(np.int64, copy=False)
            sample_array = np.repeat(
                np.arange(size, dtype=np.int64),
                np.diff(matrix.indptr[start:end + 1]),
            )
            features = torch.as_tensor(feature_array, device=device)
            samples = torch.as_tensor(sample_array, device=device)
            values = torch.as_tensor(matrix.data[p0:p1], device=device)
            rhs.zero_()
            rhs[features, samples] = values

            for i in range(j, nb):
                product = torch.sparse.mm(rows[i], rhs)
                current = product[:, :size]
                result = blocks[i][j][:, start - lo:end - lo]
                result.copy_(current)
                result.mul_(0.30).add_(0.70).mul_(current)
                del product, current, result
            del features, samples, values

        blocks[j][j].diagonal().add_(0.16)

    del rhs, rows
    torch.cuda.empty_cache()
    return blocks, bounds


def _blocked_cholesky_solve(blocks, bounds, targets, device):
    nb = len(bounds) - 1
    work = [
        torch.as_tensor(
            targets[bounds[i]:bounds[i + 1]],
            dtype=torch.float32,
            device=device,
        ).contiguous()
        for i in range(nb)
    ]

    for k in range(nb):
        diagonal = blocks[k][k]
        factor = torch.linalg.cholesky(diagonal, upper=False)
        blocks[k][k] = factor
        del diagonal

        work[k] = torch.linalg.solve_triangular(
            factor, work[k], upper=False
        )

        for i in range(k + 1, nb):
            original = blocks[i][k]
            solved = torch.linalg.solve_triangular(
                factor,
                original.transpose(0, 1),
                upper=False,
            ).transpose(0, 1).contiguous()
            blocks[i][k] = solved
            del original
            work[i].addmm_(solved, work[k], beta=1.0, alpha=-1.0)
            del solved

        for j in range(k + 1, nb):
            right = blocks[j][k].transpose(0, 1)
            for i in range(j, nb):
                blocks[i][j].addmm_(
                    blocks[i][k], right, beta=1.0, alpha=-1.0
                )
            del right
        del factor

    for k in range(nb - 1, -1, -1):
        work[k] = torch.linalg.solve_triangular(
            blocks[k][k].transpose(0, 1),
            work[k],
            upper=True,
        )
        for i in range(k):
            work[i].addmm_(
                blocks[k][i].transpose(0, 1),
                work[k],
                beta=1.0,
                alpha=-1.0,
            )
        blocks[k] = None

    return torch.cat(work, dim=0).cpu().numpy().astype(np.float64)


def _kernel_model(matrix, y):
    n = matrix.shape[0]
    targets = np.full((n, 5), -1.0, dtype=np.float32)
    targets[np.arange(n), y] = 1.0
    targets[:, 4] = 1.0

    device = torch.device("cuda")
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        block_size = 12000
        width = 750
        blocks, bounds = _build_kernel_blocks(
            matrix, block_size, width, device
        )
        solution = _blocked_cholesky_solve(
            blocks, bounds, targets, device
        )
        del blocks
        torch.cuda.empty_cache()
    finally:
        torch.set_float32_matmul_precision(old_precision)

    inv_one = solution[:, 4]
    intercept = solution[:, :4].sum(axis=0) / inv_one.sum()
    alpha = solution[:, :4] - inv_one[:, None] * intercept[None, :]
    return np.ascontiguousarray(alpha), intercept


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        docs = [_clean_document(doc) for doc in X_train]
        self.vectorizers = _make_vectorizers()
        matrix = _assemble_features(self.vectorizers, docs, True)
        del docs

        self.alpha, self.kernel_bias = _kernel_model(matrix, y)
        coef, bias, nb_coef, nb_bias = _linear_models(matrix, y, seed)

        self.linear_coef = np.ascontiguousarray(
            (0.30 * coef + 0.23 * nb_coef).T
        )
        self.linear_bias = 0.30 * bias + 0.23 * nb_bias
        self.postings = matrix.transpose().tocsr()
        self.postings.sort_indices()
        return self

    def predict(self, X):
        n = len(X)
        predictions = np.empty(n, dtype=np.int64)
        if n == 0:
            return predictions

        for start in range(0, n, 96):
            end = min(start + 96, n)
            docs = [_clean_document(doc) for doc in X[start:end]]
            features = _assemble_features(self.vectorizers, docs, False)
            linear_scores = features @ self.linear_coef
            linear_scores += self.linear_bias

            similarities = (features @ self.postings).toarray()
            kernels = similarities.copy()
            kernels *= np.float32(0.30)
            kernels += np.float32(0.70)
            kernels *= similarities
            del similarities

            kernel_scores = np.einsum(
                "ij,jk->ik",
                kernels,
                self.alpha,
                dtype=np.float64,
                optimize=False,
            )
            kernel_scores += self.kernel_bias
            scores = linear_scores + 0.65 * kernel_scores
            predictions[start:end] = np.argmax(scores, axis=1)

        return predictions
