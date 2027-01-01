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
    "(financial times)", "(ft.com)", "(adweek.com)",
    "(dow jones)", "(ap online)", "(new york times)",
    "(washington post)", "(usatoday)", "(wired news)",
    "(ap business)", "(reuters uk)", "(reuters india)",
)

_MARKERS = (
    "reuters", "(ap)", "ap -", "afp", "associated press",
    "newsfactor", "pc world", "businessweek", "forbes",
    "cnet", "motley fool", "infoworld", "space.com",
    "washingtonpost", "usatoday", "new york times",
    "dow jones", "bloomberg", "cnn", "bbc",
    "http", "www.", ".com", "#39;", "&quot;", "\\",
    " - ", " -- ", "...", "  ", " (", "):", " #",
)

_PUNCT = (
    ".", ",", ":", ";", "!", "?", "-", "/", "\\", "(",
    ")", "'", '"', "&", "#", "$", "%", "+", "=", "[", "]",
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


def _shape(w):
    if w.isalpha():
        if w.isupper():
            return "U" if len(w) > 1 else "I"
        if w.istitle():
            return "T"
        if w.islower():
            return "l"
        return "M"
    if w.isdigit():
        return "D" + str(min(len(w), 5))
    if w[0].isalnum():
        return "X"
    return w


def _style_features(doc):
    shapes, markers, first, last = doc
    n = len(shapes)

    for marker in markers:
        yield "S" + str(marker)

    for i, w in enumerate(shapes):
        yield "u" + w
        if i:
            yield "b" + shapes[i - 1] + "|" + w
        if i >= 2:
            yield "t" + "|".join(shapes[i - 2:i + 1])
        if i >= 3:
            yield "q" + "|".join(shapes[i - 3:i + 1])
        if i < 14:
            yield "p" + str(i) + ":" + w
        if i >= n - 5:
            yield "e" + str(n - i) + ":" + w

    for i, w in enumerate(first):
        yield "f" + str(i) + ":" + w
    for i, w in enumerate(last):
        yield "z" + str(i) + ":" + w


def _stem_features(doc):
    stems, title_length = doc

    for i, w in enumerate(stems):
        yield w
        if i < title_length:
            yield "T:" + w
        if i:
            yield stems[i - 1] + " " + w
        if i >= 2:
            yield stems[i - 2] + "~" + w
        if i >= 3 and len(w) >= 4 and len(stems[i - 3]) >= 4:
            yield stems[i - 3] + "^" + w


def _kernel_features(doc):
    stems, title_length = doc
    for i, w in enumerate(stems):
        yield w
        if i:
            yield stems[i - 1] + " " + w
        if i < title_length:
            yield "T:" + w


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


def _unigram_features(words):
    return words


def _case_features(doc):
    tokens, title_length = doc
    for i, token in enumerate(tokens):
        low = token.lower()
        yield low
        if i:
            yield tokens[i - 1].lower() + " " + low
        if token != low:
            yield "C:" + token
            if token.isupper() and len(token) > 1:
                yield "A:" + low
        if i < title_length:
            yield "H:" + low
        elif i < title_length + 5:
            yield "B:" + low
        if i >= 2 and len(low) >= 3 and len(tokens[i - 2]) >= 3:
            yield tokens[i - 2].lower() + "~" + low


def _prepare(X):
    texts = []
    words = []
    titles = []
    stem_docs = []
    case_docs = []
    style_docs = []
    word_texts = []
    numeric = []

    for original in X:
        raw = str(original)
        lower = raw.lower()
        s = _clean(raw)
        toks = _TOKENIZE(s)
        raw_tokens = _RAW_TOKENIZE(raw)
        case_tokens = _TOKENIZE(raw)
        shapes = [_shape(w) for w in raw_tokens]

        end = -1
        source = -1
        for j, src in enumerate(_SOURCES):
            pos = s.find(src, 0, 180)
            if pos >= 0 and (end < 0 or pos < end):
                end = pos
                source = j

        nt = len(_TOKENIZE(s[:end])) if end >= 0 else 0
        if nt < 2 or nt > 24:
            nt = min(9, len(toks))

        markers = tuple(j for j, m in enumerate(_MARKERS) if m in lower)
        first = tuple(w.lower() for w in raw_tokens[:3])
        last = tuple(w.lower() for w in raw_tokens[-3:])

        texts.append(s)
        words.append(toks)
        titles.append(toks[:nt])
        stem_docs.append(([_stem(w) for w in toks], nt))
        case_docs.append((case_tokens, nt))
        style_docs.append((shapes, markers, first, last))
        word_texts.append(" ".join(toks))

        nw = len(toks)
        nc = len(raw)
        ncase = max(len(case_tokens), 1)
        nupper = sum(w.isupper() for w in case_tokens)
        ntitle = sum(w.istitle() for w in case_tokens)
        ndigit = sum(w[0].isdigit() for w in toks)
        nlong = sum(len(w) >= 9 for w in toks)
        nshort = sum(len(w) <= 3 for w in toks)
        unique = len(set(toks))

        values = [
            math.log1p(nw), math.log1p(nc), nt, ndigit,
            sum(w in ("$", "£", "€", "¥", "%") for w in toks),
            nc, nw, len(raw_tokens), len(s), len(raw) - len(s),
            nc / max(nw, 1), unique / max(nw, 1),
            nupper, ntitle, nupper / ncase, ntitle / ncase,
            nlong, nshort, ndigit / max(nw, 1),
            sum(w.isupper() for w in case_tokens[:10]),
            sum(w.istitle() for w in case_tokens[:10]),
            sum(w.isupper() for w in case_tokens[10:]),
            sum(w.istitle() for w in case_tokens[10:]),
            source + 1, end + 1,
            len(set(toks[:nt]).intersection(toks[nt:])),
            int(raw.endswith(".")), int(raw.endswith("...")),
            int(raw.endswith('"')), int(raw.endswith(")")),
            int(raw.endswith("?")), int(raw.endswith(" ")),
            int(raw.startswith('"')), int(raw.startswith("(")),
            int(raw.startswith(" ")),
            raw.find(".") + 1, raw.find(",") + 1,
            raw.find("-") + 1, raw.find("(") + 1,
            raw.find(":") + 1, raw.find("\\") + 1,
            raw.find("  ") + 1,
            sum(c.isupper() for c in raw) / max(nc, 1),
            sum(c.isdigit() for c in raw) / max(nc, 1),
        ]
        values.extend(raw.count(c) for c in _PUNCT)
        values.extend(int(m in lower) for m in _MARKERS)
        numeric.append(values)

    return {
        "text": texts,
        "words": words,
        "titles": titles,
        "stem": stem_docs,
        "case": case_docs,
        "style": style_docs,
        "word_text": word_texts,
        "numeric": np.asarray(numeric, dtype=np.float32),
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


def _linear_fit(X, y, C, seed):
    model = LinearSVC(
        C=C,
        dual=True,
        loss="squared_hinge",
        penalty="l2",
        tol=0.0007,
        max_iter=1500,
        random_state=seed,
    )
    model.fit(X, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        np.asarray(model.intercept_, dtype=np.float32),
    )


def _linear_score(X, model):
    return np.asarray(X @ model[0], dtype=np.float32) + model[1]


def _class_counts(X, y):
    return np.asarray(X.T @ np.eye(4, dtype=np.float32)[y], dtype=np.float32)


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
    return np.asarray((0.24 + magnitude) * idf ** 0.48, dtype=np.float32)


def _fit_weighted_model(X, y, idf, C, seed, mode):
    counts = _class_counts(X, y)
    if mode == "joint":
        weights = _joint_weights(counts, idf)
        return weights, _linear_fit(_scale(X, weights), y, C, seed)

    models = []
    for k in range(4):
        weights = _nb_weights(counts, idf, k)
        Z = _scale(X, weights)
        coef, intercept = _linear_fit(
            Z, (y == k).astype(np.int32), C, seed + k
        )
        models.append((weights, coef, intercept))
        del Z
    return models


def _weighted_score(X, model, mode):
    if mode == "joint":
        return _linear_score(_scale(X, model[0]), model[1])

    result = np.empty((X.shape[0], 4), dtype=np.float32)
    for k, (weights, coef, intercept) in enumerate(model):
        Z = _scale(X, weights)
        result[:, k] = _linear_score(Z, (coef, intercept)).ravel()
    return result


def _knn_features(query, inverted, labels):
    n = query.shape[0]
    output = np.zeros((n, 4, 8), dtype=np.float32)

    for start in range(0, n, 128):
        stop = min(start + 128, n)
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

            for j, weights in enumerate((v2, v4, v8)):
                votes = np.bincount(classes, weights=weights, minlength=4)
                dest[:, j] = votes / (votes.sum() + 1e-16)

            for k in range(4):
                v = values[classes == k]
                if len(v):
                    dest[k, 3] = v.max()
                    if len(v) > 10:
                        v = np.partition(v, len(v) - 10)[-10:]
                    dest[k, 6] = v.sum() / 10.0
                    if len(v) > 3:
                        v = np.partition(v, len(v) - 3)[-3:]
                    dest[k, 4] = v.sum() / 3.0

            vmax = values.max()
            dest[:, 5] = vmax
            close = values >= vmax * 0.90
            votes = np.bincount(
                classes[close], weights=v4[close], minlength=4
            )
            dest[:, 7] = votes / (votes.sum() + 1e-16)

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
    reliability = np.sqrt(total / (total + 3.0))
    odds = np.clip(odds * reliability, -4.0, 5.5)
    positive = np.maximum(odds, 0.0)
    return tuple(
        np.ascontiguousarray(v, dtype=np.float32)
        for v in (odds, positive, np.maximum(-odds, 0.0), positive * positive)
    )


def _evidence_features(X, title, model):
    odds, positive, negative, positive2 = model
    n = X.shape[0]
    out = np.zeros((n, 4, 8), dtype=np.float32)

    size = np.sqrt(np.maximum(X.getnnz(axis=1), 1)).astype(np.float32)
    tsize = np.sqrt(np.maximum(title.getnnz(axis=1), 1)).astype(np.float32)

    out[:, :, 0] = (X @ odds) / size[:, None]
    out[:, :, 1] = (X @ positive) / size[:, None]
    out[:, :, 2] = (X @ negative) / size[:, None]
    out[:, :, 3] = np.sqrt(X @ positive2)
    out[:, :, 4] = (title @ odds) / tsize[:, None]
    out[:, :, 5] = np.sqrt(title @ positive2)

    for start in range(0, n, 4096):
        stop = min(start + 4096, n)
        for j, matrix in enumerate((X, title)):
            block = matrix[start:stop]
            valid = np.flatnonzero(np.diff(block.indptr))
            if len(valid):
                vals = positive[block.indices]
                offsets = block.indptr[valid]
                out[start + valid, :, 6 + j] = np.maximum.reduceat(
                    vals, offsets, axis=0
                )
    return out


def _pair_features(margins, reference):
    n = len(margins)
    matrix = np.zeros((n, 4, 4), dtype=np.float32)
    for j, (a, b) in enumerate(_PAIRS):
        matrix[:, a, b] = margins[:, j]
        matrix[:, b, a] = -margins[:, j]

    out = np.empty((n, 4, 5), dtype=np.float32)
    out[:, :, 0] = matrix.sum(axis=2) / 3.0
    out[:, :, 1] = (matrix > 0).sum(axis=2)
    rows = np.arange(n)
    for k in range(4):
        other = [j for j in range(4) if j != k]
        rival = np.asarray(other)[np.argmax(reference[:, other], axis=1)]
        out[:, k, 2] = matrix[rows, k, rival]
        out[:, k, 3] = matrix[:, k, other].min(axis=1)
        out[:, k, 4] = matrix[:, k, other].max(axis=1)
    return out


def _fit_pairs(X, y, seed):
    result = []
    for j, (a, b) in enumerate(_PAIRS):
        idx = np.flatnonzero((y == a) | (y == b))
        target = (y[idx] == a).astype(np.int32)
        result.append(_linear_fit(X[idx], target, 1.65, seed + j))
    return (
        np.ascontiguousarray(
            np.concatenate([m[0] for m in result], axis=1),
            dtype=np.float32,
        ),
        np.concatenate([m[1] for m in result]).astype(np.float32),
    )


def _kernel_transform(X, idf):
    Z = X.copy()
    np.log(Z.data, out=Z.data)
    Z.data += 1.0
    inplace_csr_column_scale(Z, idf)
    normalize(Z, copy=False)
    return _csr(Z)


def _gpu_gram_add(G, matrix, order, weight, device):
    ntrain = G.shape[1]
    matrix = matrix[order].tocsc()
    for start in range(0, matrix.shape[1], 4096):
        stop = min(start + 4096, matrix.shape[1])
        host = matrix[:, start:stop].toarray(order="C")
        dense = torch.from_numpy(host).to(device=device)
        G.addmm_(dense, dense[:ntrain].T, beta=1.0, alpha=weight)
        del dense, host
    del matrix


def _kernelize_gpu(G, style, order, device):
    ntrain = G.shape[1]
    style_dense = torch.from_numpy(
        style[order].toarray(order="C")
    ).to(device=device)

    for start in range(0, G.shape[0], 1024):
        stop = min(start + 1024, G.shape[0])
        t = G[start:stop]
        s = style_dense[start:stop] @ style_dense[:ntrain].T
        z = t.square()
        z.mul_(0.42)
        z.addcmul_(t, t.square(), value=0.16)
        z.add_(t, alpha=0.55)
        z.addcmul_(t, s, value=0.46)
        z.add_(s, alpha=0.025)
        z.add_(0.035)
        t.copy_(z)
        del s, z

    del style_dense


def _blocked_solve(G, target, ridge):
    n = target.shape[0]
    A = G[:n]
    A.diagonal().add_(ridge)
    rhs = target.clone()
    block = 6144
    boundaries = list(range(0, n, block))

    for start in boundaries:
        stop = min(start + block, n)
        diagonal = A[start:stop, start:stop].contiguous()
        L = torch.linalg.cholesky(diagonal)
        del diagonal
        A[start:stop, start:stop].copy_(L)

        solved_rhs = torch.linalg.solve_triangular(
            L, rhs[start:stop], upper=False
        )
        rhs[start:stop].copy_(solved_rhs)
        del solved_rhs

        if stop < n:
            for p in range(stop, n, 8192):
                q = min(p + 8192, n)
                panel = A[p:q, start:stop]
                solved = torch.linalg.solve_triangular(
                    L, panel.T.contiguous(), upper=False
                )
                panel.copy_(solved.T)
                del solved

            B = A[stop:, start:stop]
            rhs[stop:].addmm_(B, rhs[start:stop], alpha=-1.0)
            for p in range(stop, n, 8192):
                q = min(p + 8192, n)
                A[p:q, stop:q].addmm_(
                    A[p:q, start:stop],
                    A[stop:q, start:stop].T,
                    alpha=-1.0,
                )
            del B
        del L

    for start in reversed(boundaries):
        stop = min(start + block, n)
        if stop < n:
            rhs[start:stop].addmm_(
                A[stop:, start:stop].T, rhs[stop:], alpha=-1.0
            )
        L = A[start:stop, start:stop].contiguous()
        solved = torch.linalg.solve_triangular(
            L.T, rhs[start:stop], upper=True
        )
        rhs[start:stop].copy_(solved)
        del L, solved

    return rhs


def _kernel_numpy(topic, style):
    result = topic * (0.55 + topic * (0.42 + 0.16 * topic))
    result += style * (0.025 + 0.46 * topic)
    result += 0.035
    return result


def _kernel_predict(matrices, inverted, coefficients):
    n = matrices[0].shape[0]
    result = np.empty((n, 4), dtype=np.float32)

    for start in range(0, n, 48):
        stop = min(start + 48, n)
        topic = (matrices[0][start:stop] @ inverted[0]).toarray()
        topic *= 0.63
        char = (matrices[1][start:stop] @ inverted[1]).toarray()
        topic += 0.37 * char
        del char
        style = (matrices[2][start:stop] @ inverted[2]).toarray()
        kernel = _kernel_numpy(topic, style)
        result[start:stop] = np.einsum(
            "ij,jk->ik", kernel, coefficients,
            dtype=np.float64, optimize=False,
        ).astype(np.float32)
        del topic, style, kernel

    return result


def _rival(scores):
    best_idx = np.argmax(scores, axis=1)
    best = np.max(scores, axis=1)
    second = np.partition(scores, 2, axis=1)[:, 2]
    result = np.broadcast_to(best[:, None], scores.shape).copy()
    result[np.arange(len(scores)), best_idx] = second
    return result


def _meta_features(scores, auxiliary, lengths, pair_margins):
    n = len(scores)
    parts = []

    for j in range(scores.shape[2]):
        s = scores[:, :, j]
        parts.append(s)
        parts.append(s - _rival(s))
        parts.append(s - s.mean(axis=1, keepdims=True))

    main = scores[:, :, :6]
    mean = main.mean(axis=2)
    centered = mean - mean.mean(axis=1, keepdims=True)
    parts.extend((
        mean, centered, mean - _rival(mean),
        main.std(axis=2), main.min(axis=2), main.max(axis=2),
        (main == main.max(axis=1, keepdims=True)).sum(axis=2).astype(np.float32),
    ))

    word_mean = main[:, :, [0, 2, 3, 5]].mean(axis=2)
    char_mean = main[:, :, [1, 4]].mean(axis=2)
    parts.extend((
        word_mean, char_mean, word_mean - char_mean,
        word_mean - _rival(word_mean), char_mean - _rival(char_mean),
    ))

    sorted_mean = np.sort(mean, axis=1)
    gap = sorted_mean[:, 3] - sorted_mean[:, 2]
    parts.append(np.broadcast_to(gap[:, None], (n, 4)))

    for j in range(4):
        parts.append(np.broadcast_to(mean[:, j, None], (n, 4)))

    pairs = _pair_features(pair_margins, mean)
    for j in range(pairs.shape[2]):
        parts.append(pairs[:, :, j])
    for j in (1, 2, 5):
        parts.append(np.broadcast_to(pair_margins[:, j, None], (n, 4)))

    for j in range(auxiliary.shape[2]):
        a = auxiliary[:, :, j]
        parts.append(a)
        if j != 5:
            parts.append(a - _rival(a))

    for j in (0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15,
              23, 24, 25, 26, 27, 28, 29, 35, 37, 38, 40):
        parts.append(np.broadcast_to(lengths[:, j, None], (n, 4)))

    for k in range(4):
        indicator = np.zeros((n, 4), dtype=np.float32)
        indicator[:, k] = 1.0
        parts.append(indicator)

    return np.ascontiguousarray(
        np.stack(parts, axis=2).reshape(n * 4, -1), dtype=np.float32
    )


def _multiclass_features(scores, auxiliary, numeric, margins):
    mean = scores[:, :, :6].mean(axis=2)
    parts = [
        scores.reshape(len(scores), -1),
        auxiliary[:, :, [0, 2, 3, 4, 7, 8, 11, 12, 14]].reshape(
            len(scores), -1
        ),
        mean, mean - _rival(mean),
        scores[:, :, :6].std(axis=2),
        margins,
        numeric[:, :44],
    ]
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)


class Classifier:
    def __init__(self):
        self.views = []

    def _fit_standard(self, data, y, folds, seed, scores, auxiliary,
                      index, key, vectorizer, C):
        X = _csr(vectorizer.fit_transform(data[key]))
        if index == 0:
            title = _csr(vectorizer.transform(data["titles"]))

        for fold, (train, valid) in enumerate(folds):
            Xtr = X[train]
            Xva = X[valid]
            model = _linear_fit(Xtr, y[train], C, seed + fold)
            scores[valid, :, index] = _linear_score(Xva, model)

            if index == 0:
                scores[valid, :, 6] = _linear_score(title[valid], model)
                inverted = _csr(Xtr.T)
                auxiliary[valid, :, :8] = _knn_features(
                    Xva, inverted, y[train]
                )
                del inverted

            del Xtr, Xva, model

        model = _linear_fit(X, y, C, seed + 101)
        self.views.append(("standard", index, key, vectorizer, model))

        if index == 0:
            self.inverted = _csr(X.T)
            self.neighbor_labels = y.copy()
            del title

        del X

    def _fit_weighted(self, data, y, folds, seed, scores, index, key,
                      vectorizer, C, mode):
        X = _csr(vectorizer.fit_transform(data[key]))
        df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float32)
        idf = (np.log((X.shape[0] + 1.0) / (df + 1.0)) + 1.0).astype(
            np.float32
        )

        for fold, (train, valid) in enumerate(folds):
            Xtr = X[train]
            model = _fit_weighted_model(
                Xtr, y[train], idf, C, seed + fold * 7, mode
            )
            scores[valid, :, index] = _weighted_score(X[valid], model, mode)
            del Xtr, model

        model = _fit_weighted_model(X, y, idf, C, seed + 101, mode)
        self.views.append((mode, index, key, vectorizer, model))
        del X

    def _fit_evidence_view(self, data, y, folds, auxiliary):
        vec = CountVectorizer(
            analyzer=_unigram_features,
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

    def _fit_case_pairs(self, data, y, folds, seed, scores, margins):
        vec = TfidfVectorizer(
            analyzer=_case_features,
            lowercase=False,
            min_df=3,
            max_df=0.35,
            max_features=510000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X = _csr(vec.fit_transform(data["case"]))

        for fold, (train, valid) in enumerate(folds):
            Xtr = X[train]
            Xva = X[valid]
            linear = _linear_fit(Xtr, y[train], 2.1, seed + fold)
            scores[valid, :, 5] = _linear_score(Xva, linear)
            pair = _fit_pairs(Xtr, y[train], seed + 20 * fold)
            margins[valid] = _linear_score(Xva, pair)
            del Xtr, Xva, linear, pair

        self.case_vec = vec
        self.case_linear = _linear_fit(X, y, 2.1, seed + 111)
        self.pair_model = _fit_pairs(X, y, seed + 211)
        del X

    def _fit_style(self, data, y, folds, seed, scores):
        vec = TfidfVectorizer(
            analyzer=_style_features,
            lowercase=False,
            min_df=5,
            max_df=0.95,
            max_features=65000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        X = _csr(vec.fit_transform(data["style"]))
        numeric = data["numeric"]

        for fold, (train, valid) in enumerate(folds):
            model = _linear_fit(X[train], y[train], 1.3, seed + fold)
            scores[valid, :, 7] = _linear_score(X[valid], model)

            tree = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=0.095,
                max_iter=110,
                max_leaf_nodes=19,
                max_depth=7,
                min_samples_leaf=65,
                l2_regularization=4.0,
                max_bins=127,
                early_stopping=False,
                random_state=seed + fold,
            )
            tree.fit(numeric[train], y[train])
            scores[valid, :, 8] = tree.decision_function(numeric[valid])
            del model, tree

        self.style_vec = vec
        self.style_linear = _linear_fit(X, y, 1.3, seed + 101)
        self.style_tree = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.095,
            max_iter=110,
            max_leaf_nodes=19,
            max_depth=7,
            min_samples_leaf=65,
            l2_regularization=4.0,
            max_bins=127,
            early_stopping=False,
            random_state=seed + 101,
        )
        self.style_tree.fit(numeric, y)
        del X

    def _fit_kernel(self, data, y, folds, scores):
        specs = (
            (
                "stem",
                CountVectorizer(
                    analyzer=_kernel_features,
                    lowercase=False,
                    min_df=3,
                    max_df=0.22,
                    max_features=65536,
                    dtype=np.float32,
                ),
                0.78,
            ),
            (
                "word_text",
                CountVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    lowercase=False,
                    min_df=8,
                    max_df=0.12,
                    max_features=24576,
                    dtype=np.float32,
                ),
                0. seventy if False else 0.70,
            ),
            (
                "style",
                CountVectorizer(
                    analyzer=_style_features,
                    lowercase=False,
                    min_df=12,
                    max_df=0.90,
                    max_features=2048,
                    dtype=np.float32,
                ),
                0.65,
            ),
        )

        self.kernel_views = []
        matrices = []
        for key, vec, power in specs:
            X = _csr(vec.fit_transform(data[key]))
            df = np.bincount(
                X.indices, minlength=X.shape[1]
            ).astype(np.float32)
            idf = (
                (np.log((len(y) + 1.0) / (df + 1.0)) + 1.0) ** power
            ).astype(np.float32)
            matrices.append(_kernel_transform(X, idf))
            self.kernel_views.append((key, vec, idf))
            del X, df

        n = len(y)
        coefficients = np.zeros((n, 4), dtype=np.float64)
        target = np.eye(4, dtype=np.float32)[y] - 0.25

        if torch.cuda.is_available() and n > 4096:
            device = torch.device("cuda")
            torch.cuda.empty_cache()

            for train, valid in folds:
                order = np.concatenate((train, valid))
                ntrain = len(train)
                G = torch.zeros(
                    (n, ntrain), device=device, dtype=torch.float32
                )
                _gpu_gram_add(G, matrices[0], order, 0.63, device)
                _gpu_gram_add(G, matrices[1], order, 0.37, device)
                _kernelize_gpu(G, matrices[2], order, device)

                rhs = torch.from_numpy(target[train]).to(device=device)
                alpha = _blocked_solve(G, rhs, 0.27)
                prediction = G[ntrain:] @ alpha
                scores[valid, :, 9] = prediction.cpu().numpy()
                coefficients[train] += alpha.cpu().numpy() / len(folds)

                del G, rhs, alpha, prediction
                torch.cuda.empty_cache()
        else:
            for train, valid in folds:
                topic = (matrices[0][train] @ matrices[0][train].T).toarray()
                topic *= 0.63
                topic += 0.37 * (
                    matrices[1][train] @ matrices[1][train].T
                ).toarray()
                style = (
                    matrices[2][train] @ matrices[2][train].T
                ).toarray()
                K = _kernel_numpy(topic, style)
                del topic, style
                K.flat[::len(train) + 1] += 0.27
                L = torch.linalg.cholesky(torch.from_numpy(K))
                alpha = torch.cholesky_solve(
                    torch.from_numpy(target[train]), L
                ).numpy()
                coefficients[train] += alpha / len(folds)
                inv = [_csr(m[train].T) for m in matrices]
                scores[valid, :, 9] = _kernel_predict(
                    [m[valid] for m in matrices], inv, alpha
                )
                del K, L, alpha, inv

        self.kernel_coefficients = coefficients
        self.kernel_inverted = [_csr(m.T) for m in matrices]
        del matrices

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        with _get_threadpool_controller().limit(limits=1):
            with torch.inference_mode():
                self._fit(X_train, y_train, int(seed))
        return self

    def _fit(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int32)
        data = _prepare(X_train)
        n = len(y)
        self.views = []

        folds = list(
            StratifiedKFold(
                n_splits=4, shuffle=True, random_state=seed
            ).split(np.zeros(n, dtype=np.int8), y)
        )

        scores = np.zeros((n, 4, 10), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 16), dtype=np.float32)
        margins = np.zeros((n, 6), dtype=np.float32)

        self._fit_kernel(data, y, folds, scores)

        self._fit_standard(
            data, y, folds, seed, scores, auxiliary,
            0, "words",
            TfidfVectorizer(
                analyzer=_word_features,
                lowercase=False,
                min_df=2,
                max_df=0.18,
                max_features=750000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
            2.5,
        )

        self._fit_standard(
            data, y, folds, seed + 200, scores, auxiliary,
            1, "text",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                lowercase=False,
                min_df=4,
                max_df=0.65,
                max_features=650000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
            4.0,
        )

        self._fit_standard(
            data, y, folds, seed + 400, scores, auxiliary,
            2, "stem",
            TfidfVectorizer(
                analyzer=_stem_features,
                lowercase=False,
                min_df=3,
                max_df=0.40,
                max_features=600000,
                sublinear_tf=True,
                dtype=np.float32,
            ),
            2.0,
        )

        self._fit_weighted(
            data, y, folds, seed + 600, scores,
            3, "words",
            CountVectorizer(
                analyzer=_bigram_features,
                lowercase=False,
                binary=True,
                min_df=2,
                max_df=0.50,
                max_features=550000,
                dtype=np.float32,
            ),
            1.5, "nb",
        )

        self._fit_weighted(
            data, y, folds, seed + 800, scores,
            4, "word_text",
            CountVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 6),
                lowercase=False,
                binary=True,
                min_df=4,
                max_df=0.60,
                max_features=500000,
                dtype=np.float32,
            ),
            2.0, "joint",
        )

        self._fit_case_pairs(data, y, folds, seed + 1000, scores, margins)
        self._fit_style(data, y, folds, seed + 1200, scores)
        self._fit_evidence_view(data, y, folds, auxiliary)

        numeric = data["numeric"]
        del data

        meta_X = _meta_features(scores, auxiliary, numeric, margins)
        meta_y = (y[:, None] == np.arange(4)[None, :]).astype(np.int32).ravel()

        self.meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.075,
            max_iter=180,
            max_leaf_nodes=19,
            max_depth=6,
            min_samples_leaf=110,
            l2_regularization=6.0,
            max_bins=255,
            early_stopping=False,
            random_state=seed,
        )
        self.meta.fit(meta_X, meta_y)
        del meta_X, meta_y

        multi_X = _multiclass_features(scores, auxiliary, numeric, margins)
        self.multi = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.068,
            max_iter=145,
            max_leaf_nodes=13,
            max_depth=5,
            min_samples_leaf=95,
            l2_regularization=7.0,
            max_bins=255,
            early_stopping=False,
            random_state=seed + 1700,
        )
        self.multi.fit(multi_X, y)

    def _predict_block(self, X):
        data = _prepare(X)
        n = len(X)
        scores = np.zeros((n, 4, 10), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 16), dtype=np.float32)

        for mode, index, key, vec, model in self.views:
            Z = _csr(vec.transform(data[key]))

            if mode == "standard":
                scores[:, :, index] = _linear_score(Z, model)
                if index == 0:
                    title = _csr(vec.transform(data["titles"]))
                    scores[:, :, 6] = _linear_score(title, model)
                    auxiliary[:, :, :8] = _knn_features(
                        Z, self.inverted, self.neighbor_labels
                    )
                    del title
            else:
                scores[:, :, index] = _weighted_score(Z, model, mode)
            del Z

        Z = _csr(self.case_vec.transform(data["case"]))
        scores[:, :, 5] = _linear_score(Z, self.case_linear)
        margins = _linear_score(Z, self.pair_model)
        del Z

        Z = _csr(self.style_vec.transform(data["style"]))
        scores[:, :, 7] = _linear_score(Z, self.style_linear)
        scores[:, :, 8] = self.style_tree.decision_function(data["numeric"])
        del Z

        Z = _csr(self.evidence_vectorizer.transform(data["words"]))
        title = _csr(self.evidence_vectorizer.transform(data["titles"]))
        auxiliary[:, :, 8:] = _evidence_features(Z, title, self.odds)
        del Z, title

        matrices = []
        for key, vec, idf in self.kernel_views:
            Z = _csr(vec.transform(data[key]))
            matrices.append(_kernel_transform(Z, idf))
            del Z

        scores[:, :, 9] = _kernel_predict(
            matrices, self.kernel_inverted, self.kernel_coefficients
        )
        del matrices

        meta_X = _meta_features(scores, auxiliary, data["numeric"], margins)
        logits = self.meta.decision_function(meta_X).reshape(n, 4)

        multi_X = _multiclass_features(
            scores, auxiliary, data["numeric"], margins
        )
        multi_logits = self.multi.decision_function(multi_X)

        consensus = scores[:, :, :6].mean(axis=2)
        consensus -= consensus.mean(axis=1, keepdims=True)
        kernel = scores[:, :, 9]
        kernel = kernel - kernel.mean(axis=1, keepdims=True)

        final = (
            0.76 * logits
            + 0.24 * multi_logits
            + 0.38 * consensus
            + 0.38 * kernel
        )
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
