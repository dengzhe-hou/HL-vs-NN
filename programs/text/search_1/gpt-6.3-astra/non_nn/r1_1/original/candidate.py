import numpy as np
import torch
import math
from functools import lru_cache
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold


_TRANSLATION = str.maketrans({
    "\\": " ",
    "_": " ",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\xa0": " ",
})


def _clean(text):
    text = text.translate(_TRANSLATION).lower()
    text = text.replace("&#39;", "'").replace("#39;", "'")
    text = text.replace("&apos;", "'").replace("&quot;", " ")
    text = text.replace("&amp;", " and ")
    text = text.replace("&lt;", " ").replace("&gt;", " ")
    text = text.replace("'s ", " ")
    return " ".join(text.split())


_TOKENIZER = CountVectorizer(
    token_pattern=r"(?u)\b[^\W_]+\b"
).build_tokenizer()


@lru_cache(maxsize=180000)
def _stem(word):
    n = len(word)
    if word.isdigit():
        if n == 4 and word[:2] in ("19", "20"):
            return word
        return "num" + str(min(n, 5))
    if n <= 3 or not word.isalpha():
        return word

    if n > 5 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif n > 5 and word.endswith(("sses", "ches", "shes", "xes", "zes")):
        word = word[:-2]
    elif n > 4 and word.endswith("s") and not word.endswith(
        ("ss", "us", "is", "ous", "ics", "ews")
    ):
        word = word[:-1]

    n = len(word)
    if n > 6 and word.endswith("ingly"):
        word = word[:-5]
    elif n > 5 and word.endswith("ing"):
        word = word[:-3]
        if len(word) > 3 and word[-1] == word[-2] and word[-1] in "bdgmnprt":
            word = word[:-1]
        elif word.endswith(("at", "iz", "iv")):
            word += "e"
    elif n > 5 and word.endswith("ied"):
        word = word[:-3] + "y"
    elif n > 5 and word.endswith("ed"):
        word = word[:-2]
        if len(word) > 3 and word[-1] == word[-2] and word[-1] in "bdgmnprt":
            word = word[:-1]
        elif word.endswith(("at", "iz", "iv")):
            word += "e"

    if len(word) > 6 and word.endswith("ly"):
        word = word[:-2]
    if len(word) > 7 and word.endswith("ation"):
        word = word[:-5] + "ate"
    elif len(word) > 7 and word.endswith("ization"):
        word = word[:-7] + "ize"
    if len(word) > 4 and word.endswith("e") and not word.endswith(("ee", "ye")):
        word = word[:-1]
    return word


_STOP = frozenset(
    "a an the of in on at to for by with from and or but as is are was were "
    "be been being has have had that this these those it its he she they "
    "their his her them who which what will would could should can may "
    "about into over after before out up down more than also said says "
    "new one two first last year years day days monday tuesday wednesday "
    "thursday friday saturday sunday".split()
)


def _stem_features(text):
    words = _TOKENIZER(text)
    previous = None
    position = -10
    for i, word in enumerate(words):
        if word in _STOP or len(word) < 2:
            continue
        token = _stem(word)
        yield token
        if previous is not None and i - position <= 3:
            yield previous + "~" + token
        previous = token
        position = i


def _make_vectorizer(kind):
    if kind == 0:
        return CountVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\b[^\W_]+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.65,
            dtype=np.float32,
        )
    if kind == 1:
        return CountVectorizer(
            analyzer=_stem_features,
            lowercase=False,
            min_df=2,
            max_df=0.75,
            dtype=np.float32,
        )
    return CountVectorizer(
        analyzer="char_wb",
        lowercase=False,
        ngram_range=(3, 5),
        min_df=4,
        max_df=0.60,
        dtype=np.float32,
    )


def _feature_weights(vectorizer, counts, kind):
    n, p = counts.shape
    df = np.bincount(counts.indices, minlength=p).astype(np.float32)
    idf = np.log((n + 1.0) / (df + 1.0)).astype(np.float32)
    if kind == 0:
        weights = (idf + 0.35) ** 0.82
        factors = np.empty(p, dtype=np.float32)
        for feature, index in vectorizer.vocabulary_.items():
            spaces = feature.count(" ")
            factors[index] = (1.0, 0.72, 0.44)[spaces]
        weights *= factors
    elif kind == 1:
        weights = (idf + 0.5) ** 0.86
        factors = np.empty(p, dtype=np.float32)
        for feature, index in vectorizer.vocabulary_.items():
            factors[index] = 0.56 if "~" in feature else 1.0
        weights *= factors
    else:
        weights = (idf + 0.20) ** 0.86
        factors = np.empty(p, dtype=np.float32)
        for feature, index in vectorizer.vocabulary_.items():
            factors[index] = (0.70, 1.0, 1.12)[len(feature) - 3]
        weights *= factors
    return weights.astype(np.float32, copy=False), df


def _tfidf(counts, weights):
    counts = counts.tocsr()
    counts.sort_indices()
    data = counts.data
    np.log(data, out=data)
    data += 1.0
    data *= weights[counts.indices]
    normalize(counts, norm="l2", copy=False)
    return counts


def _nb_binary_features(counts):
    result = counts.copy()
    result.data.fill(1.0)
    return result


def _fit_nb_models(x, y, seed, test=None):
    n, p = x.shape
    total = np.asarray(x.sum(axis=0)).ravel().astype(np.float32)
    ratios = np.empty((4, p), dtype=np.float32)
    coefs = np.empty((4, p), dtype=np.float32)
    intercepts = np.empty(4, dtype=np.float64)
    if test is not None:
        scores = np.empty((test.shape[0], 4), dtype=np.float64)

    for c in range(4):
        target = y == c
        positives = np.asarray(x[target].sum(axis=0)).ravel().astype(np.float32)
        scale = float(target.sum()) / float(n - target.sum())
        ratio = np.log(
            (positives + 1.0) / ((total - positives) * scale + 1.0)
        ).astype(np.float32)
        ratio = np.clip(ratio, -4.0, 4.0)
        ratio = np.sqrt(ratio * ratio + 0.09).astype(np.float32)
        ratios[c] = ratio

        weighted = x.copy()
        weighted.data *= ratio[weighted.indices]
        normalize(weighted, norm="l2", copy=False)
        model = LinearSVC(
            C=2.5,
            dual=True,
            tol=0.001,
            max_iter=1200,
            random_state=seed + c,
        )
        model.fit(weighted, target.astype(np.int32))
        del weighted
        coefs[c] = model.coef_[0].astype(np.float32) * ratio
        intercepts[c] = model.intercept_[0]

        if test is not None:
            numerator = np.asarray(test @ coefs[c]).ravel()
            denominator = np.sqrt(
                np.maximum(np.asarray(test @ (ratio * ratio)).ravel(), 1e-20)
            )
            scores[:, c] = numerator / denominator + intercepts[c]

    if test is not None:
        return scores
    return ratios, coefs, intercepts


def _nb_predict(x, params):
    ratios, coefs, intercepts = params
    result = np.empty((x.shape[0], 4), dtype=np.float64)
    for c in range(4):
        numerator = np.asarray(x @ coefs[c]).ravel()
        denominator = np.sqrt(
            np.maximum(np.asarray(x @ (ratios[c] * ratios[c])).ravel(), 1e-20)
        )
        result[:, c] = numerator / denominator + intercepts[c]
    return result


def _kernel_inplace(x, quadratic, cubic):
    if quadratic == 0.0 and cubic == 0.0:
        return
    for start in range(0, x.shape[0], 2048):
        part = x[start:start + 2048]
        if cubic:
            factor = part.mul(cubic)
            factor.add_(quadratic)
            factor.mul_(part)
            factor.add_(1.0)
            part.mul_(factor)
        else:
            part.addcmul_(part, part, value=quadratic)


def _kernel_numpy(x, quadratic, cubic):
    if cubic:
        return x * (1.0 + x * (quadratic + cubic * x))
    if quadratic:
        return x * (1.0 + quadratic * x)
    return x


class _KernelEngine:
    def __init__(self, n, device):
        self.n = n
        self.device = device
        self.block = 4096
        self.starts = list(range(0, n, self.block))
        self.widths = [min(self.block, n - s) for s in self.starts]
        self.columns = [
            torch.empty((n - s, w), dtype=torch.float32, device=device)
            for s, w in zip(self.starts, self.widths)
        ]
        self.mixture = [
            torch.zeros((n - s, w), dtype=torch.float16, device=device)
            for s, w in zip(self.starts, self.widths)
        ]

    def gram(self, x, df):
        for column in self.columns:
            column.zero_()

        dense_indices = np.flatnonzero(df >= 600)
        sparse_indices = np.flatnonzero(df < 600)

        if dense_indices.size:
            panel_width = 3072
            for first in range(0, dense_indices.size, panel_width):
                indices = dense_indices[first:first + panel_width]
                panel_sparse = x[:, indices].tocsr()
                panel = torch.empty(
                    (self.n, len(indices)),
                    dtype=torch.float32,
                    device=self.device,
                )
                for row in range(0, self.n, 4096):
                    end = min(self.n, row + 4096)
                    array = panel_sparse[row:end].toarray(order="C")
                    panel[row:end].copy_(torch.from_numpy(array))
                del panel_sparse, array
                for s, w, column in zip(self.starts, self.widths, self.columns):
                    column.addmm_(panel[s:], panel[s:s + w].T)
                del panel

        if sparse_indices.size:
            tail = x[:, sparse_indices].tocsr()
            tail.sort_indices()
            postings = tail.T.tocsr()
            for s, w, column in zip(self.starts, self.widths, self.columns):
                for offset in range(0, w, 384):
                    width = min(384, w - offset)
                    rows = tail[s + offset:s + offset + width]
                    product = rows @ postings
                    array = product.toarray(order="C")
                    del product
                    tensor = torch.from_numpy(array[:, s:].copy()).to(self.device)
                    column[:, offset:offset + width].add_(tensor.T)
                    del tensor, array
            del tail, postings

        for w, column in zip(self.widths, self.columns):
            column.clamp_(0.                 0, 1.0)
            column[:w].diagonal().fill_(1.0)

    def accumulate(self, weight):
        for source, destination in zip(self.columns, self.mixture):
            for row in range(0, source.shape[0], 2048):
                src = source[row:row + 2048]
                dst = destination[row:row + 2048]
                temporary = dst.float()
                temporary.add_(src, alpha=weight)
                dst.copy_(temporary)

    def restore_mixture(self):
        for w, source, destination in zip(
            self.widths, self.mixture, self.columns
        ):
            destination.copy_(source)
            destination[:w].diagonal().fill_(1.0)

    def apply_kernel(self, quadratic, cubic, ridge):
        for w, column in zip(self.widths, self.columns):
            _kernel_inplace(column, quadratic, cubic)
            column[:w].diagonal().add_(ridge)

    def factor(self):
        for i, (s, w, column) in enumerate(
            zip(self.starts, self.widths, self.columns)
        ):
            diagonal = column[:w]
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            if s + w == self.n:
                continue
            below = column[w:]
            for row in range(0, below.shape[0], 8192):
                part = below[row:row + 8192]
                solved = torch.linalg.solve_triangular(
                    factor.T, part, upper=True, left=False
                )
                part.copy_(solved)
            for j in range(i + 1, len(self.columns)):
                offset = self.starts[j] - s - w
                width = self.widths[j]
                self.columns[j].addmm_(
                    below[offset:],
                    below[offset:offset + width].T,
                    alpha=-1.0,
                )

    def solve(self, targets):
        result = torch.as_tensor(
            targets, dtype=torch.float32, device=self.device
        ).clone()
        for s, w, column in zip(self.starts, self.widths, self.columns):
            current = result[s:s + w]
            current.copy_(
                torch.linalg.solve_triangular(column[:w], current, upper=False)
            )
            if s + w < self.n:
                result[s + w:].addmm_(column[w:], current, alpha=-1.0)

        for i in range(len(self.columns) - 1, -1, -1):
            s = self.starts[i]
            w = self.widths[i]
            column = self.columns[i]
            current = result[s:s + w]
            if s + w < self.n:
                current.addmm_(column[w:].T, result[s + w:], alpha=-1.0)
            current.copy_(
                torch.linalg.solve_triangular(
                    column[:w].T, current, upper=True
                )
            )
        return result

    def inverse_diagonal(self):
        result = torch.empty(
            self.n, dtype=torch.float32, device=self.device
        )
        for i in range(len(self.columns) - 1, -1, -1):
            s = self.starts[i]
            w = self.widths[i]
            column = self.columns[i]
            identity = torch.eye(w, dtype=torch.float32, device=self.device)
            inverse = torch.linalg.solve_triangular(
                column[:w], identity, upper=False
            )
            del identity
            if s + w < self.n:
                below = column[w:]
                temporary = below @ inverse
                below.zero_()
                for j in range(i + 1, len(self.columns)):
                    offset = self.starts[j] - s - w
                    width = self.widths[j]
                    below[offset:].addmm_(
                        self.columns[j],
                        temporary[offset:offset + width],
                        alpha=-1.0,
                    )
                del temporary
            column[:w].copy_(inverse)
            del inverse
            result[s:s + w] = torch.linalg.vector_norm(
                column, ord=2, dim=0
            ).square()
        return result

    def train(self, targets, quadratic, cubic, ridge):
        self.apply_kernel(quadratic, cubic, ridge)
        self.factor()
        alpha = self.solve(targets)
        inverse_diag = self.inverse_diagonal()
        target_tensor = torch.as_tensor(
            targets, dtype=torch.float32, device=self.device
        )
        loo = target_tensor - alpha / inverse_diag[:, None]
        return alpha.cpu().numpy(), loo.cpu().numpy()


def _center(scores):
    scores = np.asarray(scores, dtype=np.float64)
    return scores - scores.mean(axis=1, keepdims=True)


def _stack_weights(predictions, targets):
    matrices = [_center(p) for p in predictions]
    design = np.column_stack([p.reshape(-1) for p in matrices])
    target = targets.astype(np.float64).reshape(-1)
    scales = np.sqrt(np.mean(design * design, axis=0))
    scales = np.maximum(scales, 1e-8)
    design /= scales
    gram = design.T @ design
    rhs = design.T @ target
    gram.flat[::gram.shape[0] + 1] += 0.002 * design.shape[0]
    coefficients = np.linalg.solve(gram, rhs)
    return coefficients / scales


class Classifier:
    def __init__(self):
        self.views = []
        self.models = []
        self.mix_weights = (0.44, 0.29, 0.27)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        self.views = []
        self.models = []
        texts = [_clean(text) for text in X_train]
        y = np.asarray(y_train, dtype=np.int32)
        n = len(y)
        targets = np.eye(4, dtype=np.float32)[y] - np.float32(0.25)
        predictions = []
        device = torch.device("cuda")
        engine = _KernelEngine(n, device)
        settings = (
            (0.55, 0.20, 0.20),
            (0.65, 0.25, 0.23),
            (0.90, 0.35, 0.27),
        )

        for kind in range(3):
            vectorizer = _make_vectorizer(kind)
            counts = vectorizer.fit_transform(texts).tocsr()
            counts.sort_indices()
            weights, df = _feature_weights(vectorizer, counts, kind)

            if kind == 0:
                binary = _nb_binary_features(counts)
                nb_oof = np.empty((n, 4), dtype=np.float64)
                splitter = StratifiedKFold(
                    n_splits=4, shuffle=True, random_state=seed
                )
                for fold, (train_indices, valid_indices) in enumerate(
                    splitter.split(np.zeros(n, dtype=np.int8), y)
                ):
                    nb_oof[valid_indices] = _fit_nb_models(
                        binary[train_indices],
                        y[train_indices],
                        seed + 17 * fold,
                        binary[valid_indices],
                    )
                self.nb_params = _fit_nb_models(binary, y, seed)
                predictions.append(nb_oof)
                del binary, nb_oof

            matrix = _tfidf(counts, weights)
            del counts
            engine.gram(matrix, df)
            del df
            engine.accumulate(self.mix_weights[kind])
            quadratic, cubic, ridge = settings[kind]
            alpha, loo = engine.train(
                targets, quadratic, cubic, ridge
            )
            predictions.append(loo)
            self.models.append((kind, quadratic, cubic, alpha))
            postings = matrix.T.tocsr()
            postings.sort_indices()
            self.views.append((vectorizer, weights, postings))
            del matrix

        for quadratic, cubic, ridge in (
            (0.0, 0.0, 0.12),
            (1.70, 0.85, 0.25),
        ):
            engine.restore_mixture()
            alpha, loo = engine.train(targets, quadratic, cubic, ridge)
            predictions.append(loo)
            self.models.append((-1, quadratic, cubic, alpha))

        del engine
        torch.cuda.empty_cache()
        self.stack_weights = _stack_weights(predictions, targets)
        self.n_train = n
        return self

    def _predict_chunk(self, texts):
        m = len(texts)
        similarities = []
        nb_scores = None

        for kind, (vectorizer, weights, postings) in enumerate(self.views):
            counts = vectorizer.transform(texts).tocsr()
            counts.sort_indices()
            if kind == 0:
                binary = _nb_binary_features(counts)
                nb_scores = _nb_predict(binary, self.nb_params)
                del binary

            matrix = _tfidf(counts, weights)
            product = matrix @ postings
            similarity = product.toarray(order="C")
            np.clip(similarity, 0.0, 1.0, out=similarity)
            similarities.append(similarity)
            del product, matrix, counts

        mixture = np.zeros((m, self.n_train), dtype=np.float32)
        for weight, similarity in zip(self.mix_weights, similarities):
            mixture += np.float32(weight) * similarity
            mixture = mixture.astype(np.float16).astype(np.float32)

        scores = self.stack_weights[0] * _center(nb_scores)
        for index, (kind, quadratic, cubic, alpha) in enumerate(self.models):
            similarity = mixture if kind == -1 else similarities[kind]
            kernel = _kernel_numpy(similarity, quadratic, cubic)
            component = np.empty((m, 4), dtype=np.float64)
            for row in range(m):
                component[row] = np.einsum(
                    "i,ij->j",
                    kernel[row],
                    alpha,
                    dtype=np.float64,
                    optimize=False,
                )
            scores += self.stack_weights[index + 1] * _center(component)

        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 64):
            end = min(start + 64, n)
            texts = [_clean(text) for text in X[start:end]]
            result[start:end] = self._predict_chunk(texts)
        return result
