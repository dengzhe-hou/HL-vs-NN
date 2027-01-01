import math
import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.sparsefuncs import inplace_csr_column_scale
from sklearn.utils.parallel import _get_threadpool_controller


_TOKENIZE = CountVectorizer(
    token_pattern=r"(?u)[^\W_]+(?:['’][^\W_]+)?|[$€£¥%]"
).build_tokenizer()

_RAW_TOKENIZE = CountVectorizer(
    token_pattern=r"(?u)[^\W_]+(?:['’][^\W_]+)?|[^\w\s]"
).build_tokenizer()

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", " "),
    ("&lt;", " "),
    ("&gt;", " "),
    ("&#39;", "'"),
    ("#39;", "'"),
    ("&#36;", " $ "),
    ("#36;", " $ "),
    ("&nbsp;", " "),
    ("&apos;", "'"),
    ("\\", " "),
    ("’", "'"),
    ("‘", "'"),
    ("“", " "),
    ("”", " "),
    ("–", "-"),
    ("—", "-"),
)

_SOURCES = (
    "(reuters)", "(ap)", "(afp)", "(usatoday.com)",
    "(pc world)", "(newsfactor)", "(businessweek)",
    "(forbes.com)", "(washingtonpost.com)", "(cnet)",
    "(the motley fool)", "(space.com)", "(infoworld)",
)

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _clean(s):
    s = s.lower()
    for before, after in _REPLACEMENTS:
        if before in s:
            s = s.replace(before, after)
    return " ".join(s.split())


def _stem(w):
    if w[0].isdigit():
        if w.isdigit():
            if len(w) == 4 and w[:2] in ("19", "20"):
                return "year"
            return "num" + str(min(len(w), 5))
        return w

    if w.endswith("'s"):
        w = w[:-2]

    n = len(w)
    if n <= 3:
        return w

    if n > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if n > 5 and w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if n > 4 and w.endswith("s") and not w.endswith(
        ("ss", "us", "is", "ous", "ics", "news")
    ):
        w = w[:-1]

    n = len(w)
    if n > 6 and w.endswith("ing"):
        w = w[:-3]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] in "bdgmnprt":
            w = w[:-1]
    elif n > 5 and w.endswith("ied"):
        w = w[:-3] + "y"
    elif n > 5 and w.endswith("ed"):
        w = w[:-2]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] in "bdgmnprt":
            w = w[:-1]
    elif n > 6 and w.endswith("ly"):
        w = w[:-2]

    return w


def _identity(words):
    return words


def _word_features(words):
    for i, w in enumerate(words):
        yield w
        if i:
            yield words[i - 1] + " " + w
        if i >= 2:
            yield words[i - 2] + " " + words[i - 1] + " " + w


def _bigram_features(words):
    for i, w in enumerate(words):
        yield w
        if i:
            yield words[i - 1] + " " + w


def _stem_features(doc):
    stems, nt = doc
    for i, w in enumerate(stems):
        yield w
        if i < nt:
            yield "T:" + w
        if i:
            yield stems[i - 1] + " " + w
        if i >= 2:
            yield stems[i - 2] + "~" + w
        if i >= 3 and len(w) >= 4 and len(stems[i - 3]) >= 4:
            yield stems[i - 3] + "^" + w


def _shape(w):
    if w.isdigit():
        return "D" + str(min(5, len(w)))
    if w.isupper():
        return "A" + str(min(6, len(w)))
    if w.istitle():
        return "C"
    if w.islower():
        return "l"
    if w.isalnum():
        return "M"
    return w


def _style_features(doc):
    raw, nt, source = doc
    shapes = [_shape(w) for w in raw]
    lower = [w.lower() for w in raw]
    n = len(raw)

    if source >= 0:
        yield "source=" + str(source)

    for i, w in enumerate(raw):
        v = lower[i]
        sh = shapes[i]
        yield "w:" + v

        if w[0].isupper():
            yield "c:" + w
            if w.isupper():
                yield "a:" + v

        if i < nt:
            yield "h:" + v
            if i:
                yield "hb:" + lower[i - 1] + " " + v

        if i < 3:
            yield "p" + str(i) + ":" + v

        if i >= n - 3:
            yield "e:" + v

        if i:
            prev = raw[i - 1]
            if not w.isalpha() or not prev.isalpha():
                yield "b:" + lower[i - 1] + "|" + v
            if w[0].isupper() and prev[0].isupper():
                yield "name:" + lower[i - 1] + " " + v

            yield "s2:" + shapes[i - 1] + "|" + sh

        if i >= 2:
            shape3 = "|".join(shapes[i - 2:i + 1])
            yield "s3:" + shape3
            if i < 18:
                yield "lead:" + shape3

            if raw[i - 2] == "(" and w == ")":
                yield "br:" + lower[i - 1]
            if raw[i - 1] in ("-", ":", "/", ".", "\\"):
                yield "sep:" + lower[i - 2] + raw[i - 1] + v

        if 0 < i < n - 1 and not w.isalnum():
            yield "left:" + lower[i - 1] + w
            yield "right:" + w + lower[i + 1]

    if n:
        yield "first:" + "|".join(shapes[:5])
        yield "last:" + "|".join(shapes[-4:])


def _prepare(X):
    texts = []
    words = []
    titles = []
    stems = []
    stem_docs = []
    style = []
    word_texts = []
    lengths = np.zeros((len(X), 25), dtype=np.float32)

    for i, original in enumerate(X):
        s = _clean(original)
        toks = _TOKENIZE(s)
        raw = _RAW_TOKENIZE(original)
        st = [_stem(w) for w in toks]

        end = -1
        source = -1
        for j, src in enumerate(_SOURCES):
            pos = s.find(src, 0, 180)
            if pos >= 0 and (end < 0 or pos < end):
                end = pos
                source = j

        nt = min(9, len(toks))
        raw_nt = min(10, len(raw))

        if end >= 0:
            candidate = len(_TOKENIZE(s[:end]))
            if 2 <= candidate <= 24:
                nt = candidate
                raw_nt = min(len(raw), len(_RAW_TOKENIZE(s[:end])))
        else:
            for j in range(3, min(19, len(raw) - 1)):
                w = raw[j]
                if (
                    len(w) >= 3 and w.isupper()
                    and raw[j + 1] in ("(", "-", ",", ":")
                ):
                    raw_nt = j
                    nt = min(len(toks), sum(
                        t[0].isalnum() or t in ("$", "%", "£", "€", "¥")
                        for t in raw[:j]
                    ))
                    break

        texts.append(s)
        words.append(toks)
        titles.append(toks[:nt])
        stems.append(st)
        stem_docs.append((st, nt))
        style.append((raw, raw_nt, source))
        word_texts.append(" ".join(toks))

        row = lengths[i]
        row[0] = math.log1p(len(toks))
        row[1] = math.log1p(len(s))
        row[2] = nt
        row[3] = sum(w[0].isdigit() for w in toks)
        row[4] = sum(w in ("$", "£", "€", "¥", "%") for w in toks)
        row[5] = sum(w.isupper() and len(w) > 1 for w in raw)
        row[6] = sum(w.istitle() for w in raw)
        row[7] = original.count("\\")
        row[8] = original.count("(")
        row[9] = original.count(":")
        row[10] = original.count("-")
        row[11] = original.count(".")
        row[12] = original.count(",")
        row[13] = original.count("&")
        row[14] = original.count("#")
        row[15] = original.count("/")
        row[16] = int(original.rstrip().endswith((".", "!", "?")))
        row[17] = int(source >= 0)
        row[18] = int(source == 0)
        row[19] = int(source == 1)
        row[20] = int(source == 2)
        row[21] = sum(len(w) >= 9 for w in toks)
        row[22] = len(set(toks)) / max(1, len(toks))
        row[23] = sum(
            w.isupper() and 1 < len(w) <= 5
            and j and raw[j - 1] == "("
            for j, w in enumerate(raw)
        )
        row[24] = len(set(toks[:nt]).intersection(toks[nt:]))

    return {
        "text": texts,
        "words": words,
        "titles": titles,
        "stems": stems,
        "stem": stem_docs,
        "style": style,
        "word_text": word_texts,
        "lengths": lengths,
    }


def _csr(X):
    X = X.tocsr()
    X.sum_duplicates()
    X.sort_indices()
    return X


def _scale(X, weights):
    Z = X.copy()
    inplace_csr_column_scale(Z, weights)
    normalize(Z, norm="l2", copy=False)
    return Z


def _idf(X):
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float32)
    return (np.log((X.shape[0] + 1.0) / (df + 1.0)) + 1.0).astype(
        np.float32
    )


def _linear_fit(X, y, C, seed):
    model = LinearSVC(
        C=C,
        dual=True,
        loss="squared_hinge",
        penalty="l2",
        intercept_scaling=0.12,
        tol=0.001,
        max_iter=1400,
        random_state=seed,
    )
    model.fit(X, y)
    coef = np.ascontiguousarray(model.coef_.T, dtype=np.float32)
    intercept = np.asarray(model.intercept_, dtype=np.float32)
    return coef, intercept


def _linear_score(X, model):
    coef, intercept = model
    return np.asarray(X @ coef, dtype=np.float32) + intercept


def _class_counts(X, y):
    indicators = np.eye(4, dtype=np.float32)[y]
    return np.asarray(X.T @ indicators, dtype=np.float32)


def _joint_weights(counts, idf):
    total = counts.sum(axis=1, keepdims=True)
    prior = counts.sum(axis=0, keepdims=True) + 1.0
    prior /= prior.sum()
    posterior = (counts + 5.0 * prior) / (total + 5.0)
    ratio = np.log(posterior / prior)
    separation = np.sqrt(np.sum(posterior * ratio * ratio, axis=1))
    return np.asarray(
        (0.28 + np.minimum(separation, 1.65)) * idf ** 0.60,
        dtype=np.float32,
    )


def _nb_weights(counts, idf, k):
    pos = counts[:, k]
    neg = counts.sum(axis=1) - pos
    scale = (float(pos.sum()) + 1.0) / (float(neg.sum()) + 1.0)
    ratio = np.log((pos + 0.75) / (neg * scale + 0.75))
    magnitude = np.minimum(np.abs(ratio), 3.8)
    return np.asarray(
        (0.24 + magnitude) * idf ** 0.48, dtype=np.float32
    )


def _fit_weighted_model(X, y, idf, C, seed, mode):
    counts = _class_counts(X, y)
    if mode == "joint":
        weights = _joint_weights(counts, idf)
        Z = _scale(X, weights)
        return weights, _linear_fit(Z, y, C, seed)

    models = []
    for k in range(4):
        weights = _nb_weights(counts, idf, k)
        Z = _scale(X, weights)
        model = _linear_fit(Z, (y == k).astype(np.int32), C, seed + k)
        models.append((weights, model))
        del Z
    return models


def _weighted_score(X, model, mode):
    if mode == "joint":
        weights, linear = model
        return _linear_score(_scale(X, weights), linear)

    result = np.empty((X.shape[0], 4), dtype=np.float32)
    for k, (weights, linear) in enumerate(model):
        result[:, k] = _linear_score(_scale(X, weights), linear).ravel()
    return result


def _fit_pair_models(X, y, idf, seed):
    counts = _class_counts(X, y)
    models = []
    for j, (a, b) in enumerate(_PAIRS):
        ca = counts[:, a]
        cb = counts[:, b]
        ratio = np.abs(np.log((ca + 1.2) / (cb + 1.2)))
        weights = (
            (0.55 + np.minimum(ratio, 3.4)) * idf ** 0.60
        ).astype(np.float32)
        mask = (y == a) | (y == b)
        Z = _scale(X[mask], weights)
        model = _linear_fit(
            Z, (y[mask] == a).astype(np.int32), 1.8, seed + j
        )
        models.append((weights, model))
        del Z
    return models


def _pair_scores(X, models):
    result = np.empty((X.shape[0], 6), dtype=np.float32)
    for j, (weights, model) in enumerate(models):
        result[:, j] = _linear_score(_scale(X, weights), model).ravel()
    return result


def _pair_matrix(pair_scores):
    n = len(pair_scores)
    matrix = np.zeros((n, 4, 4), dtype=np.float32)
    for j, (a, b) in enumerate(_PAIRS):
        matrix[:, a, b] = pair_scores[:, j]
        matrix[:, b, a] = -pair_scores[:, j]
    return matrix


def _knn_features(query, inverted, labels):
    n = query.shape[0]
    output = np.zeros((n, 4, 8), dtype=np.float32)

    for start in range(0, n, 96):
        stop = min(start + 96, n)
        sims = (query[start:stop] @ inverted).tocsr()

        for row in range(stop - start):
            a, b = sims.indptr[row:row + 2]
            if a == b:
                continue

            values = sims.data[a:b]
            indices = sims.indices[a:b]

            if len(values) > 160:
                cut = np.partition(values, len(values) - 160)[-160]
                keep = values >= cut
                values = values[keep]
                indices = indices[keep]

            classes = labels[indices]
            values = values.astype(np.float64, copy=False)
            v2 = values * values
            v4 = v2 * v2
            v8 = v4 * v4
            dest = output[start + row]

            for j, weight in enumerate((v2, v4, v8)):
                votes = np.bincount(classes, weights=weight, minlength=4)
                dest[:, j] = votes / (votes.sum() + 1e-20)

            maximum = values.max()
            near = values >= max(0.12, maximum * 0.78)
            votes = np.bincount(
                classes[near], weights=v4[near], minlength=4
            )
            dest[:, 6] = votes / (votes.sum() + 1e-20)

            for k in range(4):
                v = values[classes == k]
                if len(v):
                    dest[k, 3] = v.max()
                    if len(v) > 3:
                        v = np.partition(v, len(v) - 3)[-3:]
                    dest[k, 4] = v.sum() / 3.0

            dest[:, 5] = maximum
            dest[:, 7] = np.bincount(
                classes[values >= maximum - 0.025], minlength=4
            )

        del sims

    return output


def _fit_evidence(X, y):
    counts = _class_counts(X, y)
    masses = np.bincount(y, minlength=4).astype(np.float32)
    prior = masses / masses.sum()
    total = counts.sum(axis=1, keepdims=True)
    posterior = (counts + 3.0 * prior) / (total + 3.0)
    odds = np.log(posterior / (1.0 - posterior))
    odds -= np.log(prior / (1.0 - prior))
    odds *= np.sqrt(total / (total + 3.0))
    return np.ascontiguousarray(np.clip(odds, -4.0, 5.5), dtype=np.float32)


def _evidence_features(X, title, odds):
    n = X.shape[0]
    out = np.zeros((n, 4, 10), dtype=np.float32)
    size = np.sqrt(np.maximum(np.diff(X.indptr), 1)).astype(np.float32)
    tsize = np.sqrt(np.maximum(np.diff(title.indptr), 1)).astype(np.float32)

    for start in range(0, n, 2048):
        stop = min(start + 2048, n)
        for is_title, matrix in enumerate((X, title)):
            block = matrix[start:stop]
            valid = np.flatnonzero(np.diff(block.indptr))
            if not len(valid):
                continue

            rows = start + valid
            offsets = block.indptr[valid]
            values = odds[block.indices]
            positive = np.maximum(values, 0.0)
            sums = np.add.reduceat(values, offsets, axis=0)
            sq = np.add.reduceat(positive * positive, offsets, axis=0)
            mx = np.maximum.reduceat(positive, offsets, axis=0)

            if is_title:
                out[rows, :, 4] = sums / tsize[rows, None]
                out[rows, :, 5] = np.sqrt(sq)
                out[rows, :, 7] = mx
                out[rows, :, 9] = np.add.reduceat(
                    (values > 1.4).astype(np.float32), offsets, axis=0
                )
            else:
                pos = np.add.reduceat(positive, offsets, axis=0)
                out[rows, :, 0] = sums / size[rows, None]
                out[rows, :, 1] = pos / size[rows, None]
                out[rows, :, 2] = (pos - sums) / size[rows, None]
                out[rows, :, 3] = np.sqrt(sq)
                out[rows, :, 6] = mx
                out[rows, :, 8] = np.add.reduceat(
                    (values > 1.4).astype(np.float32), offsets, axis=0
                )

    return out


def _kernel_transform(values):
    square = values * values
    return values + square * (0.95 + 0.35 * square)


def _kernel_score(X, inverted, alpha, bias):
    result = np.empty((X.shape[0], 4), dtype=np.float32)
    for start in range(0, len(result), 96):
        stop = min(start + 96, len(result))
        gram = (X[start:stop] @ inverted).tocsr()
        gram.data = _kernel_transform(gram.data)
        result[start:stop] = gram @ alpha + bias
        del gram
    return result


def _gpu_dense_csr(X, device):
    n, d = X.shape
    result = torch.zeros((n, d), dtype=torch.float16, device=device)
    for start in range(0, n, 4096):
        stop = min(n, start + 4096)
        block = X[start:stop]
        rows = np.repeat(
            np.arange(start, stop, dtype=np.int64),
            np.diff(block.indptr),
        )
        r = torch.as_tensor(rows, device=device)
        c = torch.as_tensor(
            block.indices.astype(np.int64, copy=False), device=device
        )
        v = torch.as_tensor(block.data, device=device, dtype=torch.float16)
        result[r, c] = v
        del r, c, v, rows, block
    return result


def _gpu_kernel_solve(X, y):
    device = torch.device("cuda")
    n = X.shape[0]
    block_size = 4096
    ridge = 0.42
    constant = 0.025

    starts = list(range(0, n, block_size))
    stops = [min(i + block_size, n) for i in starts]
    nblocks = len(starts)

    # Store only the lower block triangle. For 72,000 training rows,
    # the FP32 Gram blocks occupy approximately 10.2 GiB.
    gram = []

    # Keep at most two FP16 feature blocks resident during construction.
    for i in range(nblocks):
        left = _gpu_dense_csr(X[starts[i]:stops[i]], device)
        row = []

        for j in range(i + 1):
            if j == i:
                right = left
            else:
                right = _gpu_dense_csr(X[starts[j]:stops[j]], device)

            product = torch.mm(
                left, right.T, out_dtype=torch.float32
            )
            del right

            sq = product.square()
            product.add_(sq, alpha=0.95)
            sq.square_()
            product.add_(sq, alpha=0.35)
            product.add_(constant)
            del sq

            if i == j:
                product.diagonal().add_(ridge)

            row.append(product)
            del product

        gram.append(row)
        del row, left

    torch.cuda.empty_cache()

    rhs = torch.as_tensor(
        (np.eye(4, dtype=np.float32)[y] - 0.25) * 2.0,
        device=device,
    )

    # Block Cholesky factorization with simultaneous forward substitution.
    for i in range(nblocks):
        start = starts[i]
        stop = stops[i]

        diag = torch.linalg.cholesky(gram[i][i])
        gram[i][i] = diag

        rhs[start:stop].copy_(
            torch.linalg.solve_triangular(
                diag, rhs[start:stop], upper=False
            )
        )

        for j in range(i + 1, nblocks):
            js = starts[j]
            je = stops[j]
            panel = torch.linalg.solve_triangular(
                diag, gram[j][i].T, upper=False
            ).T

            gram[j][i].copy_(panel)
            rhs[js:je].addmm_(
                gram[j][i], rhs[start:stop], alpha=-1.0
            )
            del panel

        for j in range(i + 1, nblocks):
            left = gram[j][i]
            for k in range(i + 1, j + 1):
                gram[j][k].addmm_(
                    left, gram[k][i].T, alpha=-1.0
                )
            del left

        del diag

    # Back substitution releases each factor block after its final use.
    for i in range(nblocks - 1, -1, -1):
        start = starts[i]
        stop = stops[i]

        for j in range(i + 1, nblocks):
            js = starts[j]
            je = stops[j]
            rhs[start:stop].addmm_(
                gram[j][i].T, rhs[js:je], alpha=-1.0
            )
            gram[j][i] = None

        rhs[start:stop].copy_(
            torch.linalg.solve_triangular(
                gram[i][i].T, rhs[start:stop], upper=True
            )
        )
        gram[i][i] = None

    result = rhs.cpu().numpy().copy()
    del gram, rhs
    torch.cuda.empty_cache()
    return result


def _rival(scores):
    best_idx = np.argmax(scores, axis=1)
    best = np.max(scores, axis=1)
    second = np.partition(scores, 2, axis=1)[:, 2]
    result = np.broadcast_to(best[:, None], scores.shape).copy()
    result[np.arange(len(scores)), best_idx] = second
    return result


def _consensus(scores):
    return (
        1.15 * scores[:, :, 0]
        + scores[:, :, 1]
        + scores[:, :, 2]
        + 1.15 * scores[:, :, 3]
        + scores[:, :, 4]
        + 0.65 * scores[:, :, 5]
        + 0.75 * scores[:, :, 6]
    ) / 6.7


def _meta_features(scores, auxiliary, pair_scores, lengths):
    n = len(scores)
    parts = []

    for j in range(scores.shape[2]):
        s = scores[:, :, j]
        parts.extend((s, s - _rival(s), s - s.mean(axis=1, keepdims=True)))

    main = scores[:, :, :7]
    mean = _consensus(scores)
    rival = _rival(mean)
    parts.extend((
        mean,
        mean - mean.mean(axis=1, keepdims=True),
        mean - rival,
        main.std(axis=2),
        main.min(axis=2),
        main.max(axis=2),
        (main == main.max(axis=1, keepdims=True)).sum(axis=2),
    ))

    ordered = np.argsort(mean, axis=1)
    best = ordered[:, -1]
    second = ordered[:, -2]
    rows = np.arange(n)
    strongest = np.broadcast_to(best[:, None], (n, 4)).copy()
    strongest[rows, best] = second

    matrix = _pair_matrix(pair_scores)
    pair_rival = np.take_along_axis(
        matrix, strongest[:, :, None], axis=2
    )[:, :, 0]
    parts.extend((
        pair_rival,
        matrix.sum(axis=2) / 3.0,
        (matrix > 0).sum(axis=2),
        np.min(matrix + np.eye(4, dtype=np.float32)[None] * 100, axis=2),
        pair_rival - (mean - rival) * 0.5,
    ))

    for j in range(4):
        parts.append(np.broadcast_to(mean[:, j, None], (n, 4)))
        parts.append(matrix[:, :, j])
        parts.append((strongest == j).astype(np.float32))

    for j in range(auxiliary.shape[2]):
        a = auxiliary[:, :, j]
        parts.append(a)
        if j not in (5, 7, 10, 16, 17):
            parts.append(a - _rival(a))

    for j in range(lengths.shape[1]):
        parts.append(np.broadcast_to(lengths[:, j, None], (n, 4)))

    for k in range(4):
        indicator = np.zeros((n, 4), dtype=np.float32)
        indicator[:, k] = 1.0
        parts.append(indicator)

    return np.ascontiguousarray(
        np.stack(parts, axis=2, dtype=np.float32).reshape(n * 4, -1),
        dtype=np.float32,
    )


def _pair_meta_features(scores, auxiliary, pair_scores, lengths, j):
    a, b = _PAIRS[j]
    mean = _consensus(scores)
    parts = [
        pair_scores[:, j],
        mean[:, a] - mean[:, b],
        mean[:, a],
        mean[:, b],
        mean.max(axis=1),
    ]
    for k in range(scores.shape[2]):
        x = scores[:, a, k]
        z = scores[:, b, k]
        parts.extend((x - z, x, z))
    for k in (0, 1, 2, 3, 4, 6, 8, 9, 11, 12, 13, 14, 15):
        x = auxiliary[:, a, k]
        z = auxiliary[:, b, k]
        parts.extend((x - z, x, z))

    matrix = _pair_matrix(pair_scores)
    parts.extend((
        matrix[:, a].sum(axis=1),
        matrix[:, b].sum(axis=1),
        (scores[:, a, :7] > scores[:, b, :7]).sum(axis=1),
        auxiliary[:, a, 5],
    ))

    for k in range(4):
        parts.append(mean[:, k])

    return np.ascontiguousarray(
        np.column_stack(parts + [lengths]), dtype=np.float32
    )


class Classifier:
    def __init__(self):
        self.views = []

    def _fit_standard(
        self, data, y, folds, seed, scores, auxiliary,
        index, key, vectorizer, C, use_title=False, use_neighbors=False
    ):
        X = _csr(vectorizer.fit_transform(data[key]))
        if use_title:
            title = _csr(vectorizer.transform(data["titles"]))

        for fold, (train, valid) in enumerate(folds):
            Xtr = X[train]
            Xva = X[valid]
            model = _linear_fit(Xtr, y[train], C, seed + fold)
            scores[valid, :, index] = _linear_score(Xva, model)

            if use_title:
                scores[valid, :, 7] = _linear_score(title[valid], model)

            if use_neighbors:
                inverted = _csr(Xtr.T)
                auxiliary[valid, :, :8] = _knn_features(
                    Xva, inverted, y[train]
                )
                del inverted

            del Xtr, Xva, model

        model = _linear_fit(X, y, C, seed + 101)
        self.views.append(("standard", index, key, vectorizer, model))

        if use_neighbors:
            self.inverted = _csr(X.T)
            self.neighbor_labels = y.copy()

        if use_title:
            del title
        del X

    def _fit_weighted(
        self, data, y, folds, seed, scores, index, key,
        vectorizer, C, mode, pair_scores=None
    ):
        X = _csr(vectorizer.fit_transform(data[key]))
        idf = _idf(X)

        for fold, (train, valid) in enumerate(folds):
            Xtr = X[train]
            Xva = X[valid]
            model = _fit_weighted_model(
                Xtr, y[train], idf, C, seed + fold * 13, mode
            )
            scores[valid, :, index] = _weighted_score(Xva, model, mode)
            del model

            if pair_scores is not None:
                pairs = _fit_pair_models(
                    Xtr, y[train], idf, seed + 300 + fold * 11
                )
                pair_scores[valid] = _pair_scores(Xva, pairs)
                del pairs

            del Xtr, Xva

        model = _fit_weighted_model(X, y, idf, C, seed + 101, mode)
        self.views.append((mode, index, key, vectorizer, model))

        if pair_scores is not None:
            self.pair_models = _fit_pair_models(X, y, idf, seed + 501)

        del X

    def _fit_evidence_view(self, data, y, folds, auxiliary):
        vec = CountVectorizer(
            analyzer=_identity,
            binary=True,
            lowercase=False,
            min_df=2,
            max_df=0.58,
            dtype=np.float32,
        )
        X = _csr(vec.fit_transform(data["words"]))
        title = _csr(vec.transform(data["titles"]))

        for train, valid in folds:
            odds = _fit_evidence(X[train], y[train])
            auxiliary[valid, :, 8:] = _evidence_features(
                X[valid], title[valid], odds
            )

        self.evidence_vectorizer = vec
        self.odds = _fit_evidence(X, y)

    def _kernel_input(self, data, fitting):
        if fitting:
            self.kernel_word = CountVectorizer(
                analyzer=_identity,
                lowercase=False,
                min_df=3,
                max_df=0.105,
                max_features=31000,
                dtype=np.float32,
            )
            self.kernel_phrase = CountVectorizer(
                analyzer=_bigram_features,
                lowercase=False,
                min_df=8,
                max_df=0.075,
                max_features=17000,
                dtype=np.float32,
            )
            A = _csr(self.kernel_word.fit_transform(data["stems"]))
            B = _csr(self.kernel_phrase.fit_transform(data["words"]))
            self.kernel_idf_a = _idf(A) ** 0.80
            self.kernel_idf_b = _idf(B) ** 0.85
        else:
            A = _csr(self.kernel_word.transform(data["stems"]))
            B = _csr(self.kernel_phrase.transform(data["words"]))

        np.log(A.data, out=A.data)
        A.data += 1.0
        np.log(B.data, out=B.data)
        B.data += 1.0

        inplace_csr_column_scale(A, self.kernel_idf_a)
        inplace_csr_column_scale(B, self.kernel_idf_b)
        normalize(A, copy=False)
        normalize(B, copy=False)
        A.data *= np.float32(math.sqrt(0.73))
        B.data *= np.float32(math.sqrt(0.27))

        X = _csr(sparse.hstack((A, B), format="csr", dtype=np.float32))
        normalize(X, copy=False)
        X.data = X.data.astype(np.float16).astype(np.float32)
        return X

    def _fit_kernel(self, data, y, folds, scores, seed):
        X = self._kernel_input(data, True)

        if not torch.cuda.is_available():
            self.kernel_gpu = False
            for fold, (train, valid) in enumerate(folds):
                model = _linear_fit(X[train], y[train], 1.35, seed + fold)
                scores[valid, :, 6] = _linear_score(X[valid], model)
            self.kernel_linear = _linear_fit(X, y, 1.35, seed + 101)
            return

        self.kernel_gpu = True
        alpha = np.zeros((len(y), 4), dtype=np.float32)
        bias = np.zeros(4, dtype=np.float32)

        with torch.inference_mode():
            previous_precision = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            try:
                for train, valid in folds:
                    Xtr = X[train]
                    solution = _gpu_kernel_solve(Xtr, y[train])
                    fold_bias = (
                        0.025 * solution.sum(axis=0, dtype=np.float64)
                    ).astype(np.float32)

                    inverted = _csr(Xtr.T)
                    scores[valid, :, 6] = (
                        _kernel_score(
                            X[valid], inverted, solution, fold_bias
                        ) - 0.5
                    )
                    alpha[train] += solution / len(folds)
                    bias += fold_bias / len(folds)
                    del inverted, Xtr, solution
            finally:
                torch.set_float32_matmul_precision(previous_precision)

        self.kernel_inverted = _csr(X.T)
        self.kernel_alpha = alpha
        self.kernel_bias = bias

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            self._fit(X_train, y_train, int(seed))
        return self

    def _fit(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int32)
        n = len(y)
        self.views = []
        data = _prepare(X_train)

        folds = list(
            StratifiedKFold(
                n_splits=4,
                shuffle=True,
                random_state=seed,
            ).split(np.zeros(n, dtype=np.int8), y)
        )

        scores = np.zeros((n, 4, 8), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 18), dtype=np.float32)
        pair_scores = np.zeros((n, 6), dtype=np.float32)

        self._fit_kernel(data, y, folds, scores, seed + 1100)

        word_vec = TfidfVectorizer(
            analyzer=_word_features,
            lowercase=False,
            min_df=2,
            max_df=0.15,
            max_features=750000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self._fit_standard(
            data, y, folds, seed, scores, auxiliary,
            0, "words", word_vec, 2.5,
            use_title=True, use_neighbors=True,
        )

        char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            lowercase=False,
            min_df=4,
            max_df=0.65,
            max_features=650000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self._fit_standard(
            data, y, folds, seed + 200, scores, auxiliary,
            1, "text", char_vec, 4.0,
        )
        del data["text"]

        stem_vec = TfidfVectorizer(
            analyzer=_stem_features,
            lowercase=False,
            min_df=3,
            max_df=0.40,
            max_features=600000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self._fit_standard(
            data, y, folds, seed + 400, scores, auxiliary,
            2, "stem", stem_vec, 2.0,
        )
        del data["stem"], data["stems"]

        nb_vec = CountVectorizer(
            analyzer=_bigram_features,
            lowercase=False,
            binary=True,
            min_df=2,
            max_df=0.50,
            max_features=550000,
            dtype=np.float32,
        )
        self._fit_weighted(
            data, y, folds, seed + 600, scores,
            3, "words", nb_vec, 1.5, "nb", pair_scores,
        )

        wb_vec = CountVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 6),
            lowercase=False,
            binary=True,
            min_df=4,
            max_df=0.60,
            max_features=500000,
            dtype=np.float32,
        )
        self._fit_weighted(
            data, y, folds, seed + 800, scores,
            4, "word_text", wb_vec, 2.0, "joint",
        )
        del data["word_text"]

        style_vec = TfidfVectorizer(
            analyzer=_style_features,
            lowercase=False,
            min_df=3,
            max_df=0.55,
            max_features=390000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self._fit_standard(
            data, y, folds, seed + 1000, scores, auxiliary,
            5, "style", style_vec, 1.6,
        )
        del data["style"]

        self._fit_evidence_view(data, y, folds, auxiliary)
        lengths = data["lengths"]
        del data

        meta_X = _meta_features(scores, auxiliary, pair_scores, lengths)
        meta_y = (y[:, None] == np.arange(4)[None, :]).astype(
            np.int32
        ).ravel()

        self.meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.075,
            max_iter=175,
            max_leaf_nodes=19,
            max_depth=6,
            min_samples_leaf=115,
            l2_regularization=6.0,
            max_bins=255,
            early_stopping=False,
            random_state=seed,
        )
        self.meta.fit(meta_X, meta_y)
        del meta_X, meta_y

        self.pair_meta = []
        for j, (a, b) in enumerate(_PAIRS):
            mask = (y == a) | (y == b)
            feats = _pair_meta_features(
                scores[mask], auxiliary[mask], pair_scores[mask],
                lengths[mask], j
            )
            target = (y[mask] == a).astype(np.int32)
            model = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=0.068,
                max_iter=125,
                max_leaf_nodes=11,
                max_depth=5,
                min_samples_leaf=95,
                l2_regularization=7.0,
                max_bins=192,
                early_stopping=False,
                random_state=seed + 1500 + j,
            )
            model.fit(feats, target)
            self.pair_meta.append(model)
            del feats, target

    def _predict_block(self, X):
        data = _prepare(X)
        n = len(X)

        scores = np.zeros((n, 4, 8), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 18), dtype=np.float32)
        pair_scores = np.zeros((n, 6), dtype=np.float32)

        for mode, index, key, vec, model in self.views:
            Z = _csr(vec.transform(data[key]))

            if mode == "standard":
                scores[:, :, index] = _linear_score(Z, model)
                if index == 0:
                    title = _csr(vec.transform(data["titles"]))
                    scores[:, :, 7] = _linear_score(title, model)
                    auxiliary[:, :, :8] = _knn_features(
                        Z, self.inverted, self.neighbor_labels
                    )
                    del title
            else:
                scores[:, :, index] = _weighted_score(Z, model, mode)
                if mode == "nb":
                    pair_scores[:] = _pair_scores(Z, self.pair_models)

            del Z

        Z = self._kernel_input(data, False)
        if self.kernel_gpu:
            scores[:, :, 6] = _kernel_score(
                Z, self.kernel_inverted, self.kernel_alpha, self.kernel_bias
            ) - 0.5
        else:
            scores[:, :, 6] = _linear_score(Z, self.kernel_linear)
        del Z

        Z = _csr(self.evidence_vectorizer.transform(data["words"]))
        title = _csr(self.evidence_vectorizer.transform(data["titles"]))
        auxiliary[:, :, 8:] = _evidence_features(Z, title, self.odds)
        del Z, title

        lengths = data["lengths"]
        meta_X = _meta_features(scores, auxiliary, pair_scores, lengths)
        logits = self.meta.decision_function(meta_X).reshape(n, 4)
        consensus = _consensus(scores)
        logits += 0.48 * (consensus - consensus.mean(axis=1, keepdims=True))

        pair_logits = np.zeros((n, 4, 4), dtype=np.float64)
        for j, (a, b) in enumerate(_PAIRS):
            features = _pair_meta_features(
                scores, auxiliary, pair_scores, lengths, j
            )
            margin = self.pair_meta[j].decision_function(features)
            pair_logits[:, a, b] = margin
            pair_logits[:, b, a] = -margin

        base_prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        base_prob /= base_prob.sum(axis=1, keepdims=True)

        relative = np.log(np.maximum(base_prob, 1e-12))
        differences = relative[:, :, None] - relative[:, None, :]
        combined = 0.68 * differences + 0.32 * pair_logits
        pair_prob = 1.0 / (1.0 + np.exp(-np.clip(combined, -30, 30)))

        weights = base_prob[:, None, :] + base_prob[:, :, None]
        correction = (
            weights * (
                pair_prob
                - 1.0 / (1.0 + np.exp(-np.clip(differences, -30, 30)))
            )
        ).sum(axis=2)

        final = base_prob + correction
        return np.argmax(final, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        result = np.empty(n, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            for start in range(0, n, 1024):
                stop = min(start + 1024, n)
                result[start:stop] = self._predict_block(X[start:stop])
        return result
