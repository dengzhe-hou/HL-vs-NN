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
    "(associated press)", "(bbc news)", "(idg news service)",
    "(maccentral)", "(pc magazine)", "(cio)", "(eweek)",
    "(investor's business daily)", "(sportsnetwork)",
    "(the sports network)", "(new york times)",
    "(financial times)", "(healthday)", "(livescience.com)",
    "(usa today)", "(sports illustrated)", "(fox sports)",
)

_CURRENCY = frozenset(("$", "£", "€", "¥", "%"))

_STOP = frozenset(
    "a an the and of in to for on with from at by as is are was were "
    "be been being has have had that this it its he she they their "
    "his her will would could says said after over about into more "
    "than but not up out new first which who one or".split()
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


def _kernel_features(doc):
    stems, nt = doc
    previous = None
    for i, w in enumerate(stems):
        yield w
        if i < nt and w not in _STOP:
            yield w
        if i:
            yield stems[i - 1] + " " + w
        if w not in _STOP and len(w) > 2:
            if previous is not None and i - previous == 2:
                yield stems[previous] + "~" + w
            previous = i


def _shape(w):
    if w.isdigit():
        return "d" + str(min(len(w), 5))
    if w[0].isdigit():
        return "m"
    if w.isupper():
        return "A" if len(w) > 1 else "I"
    if w.istitle():
        return "T"
    if w.islower():
        return "l"
    if w in _CURRENCY:
        return "$"
    return "x"


def _style_features(doc):
    raw, original_words, nt, source = doc
    n = len(original_words)
    if source >= 0:
        yield "source" + str(source)
        yield "source" + str(source)
        yield "marked"

    if not raw:
        yield "empty"
        return

    yield "end" + raw[-1]
    yield "begin" + _shape(original_words[0]) if n else "blank"
    yield "length" + str(min(len(raw) // 40, 15))
    yield "tokens" + str(min(n // 6, 15))
    yield "title" + str(min(nt, 18))

    for symbol in (
        "\\", "#", "&", ";", "(", ")", "[", "]", "$", "%",
        ":", "-", "?", "!", '"', "'", "/", ",", ".", "  ",
        " - ", "--", "...", " #39;", "&quot;", "’", "–",
    ):
        count = raw.count(symbol)
        if count:
            yield "has:" + symbol
            yield "count:" + symbol + str(min(count, 4))

    if raw.endswith("..."):
        yield "ellipsis"
    if raw.endswith("."):
        yield "period"
    if raw[-1].isalnum():
        yield "unfinished"

    shapes = [_shape(w) for w in original_words]
    for i, shape in enumerate(shapes[:20]):
        yield "p" + str(i) + shape
        if i:
            yield "b" + str(i) + shapes[i - 1] + shape

    for i in range(1, len(shapes)):
        yield "s" + shapes[i - 1] + shapes[i]
        if i >= 2:
            yield "t" + shapes[i - 2] + shapes[i - 1] + shapes[i]

    for i in range(max(0, nt - 2), min(nt + 5, n)):
        yield "boundary" + str(i - nt) + shapes[i]

    for i, w in enumerate(original_words[:22]):
        if w.isupper() and len(w) > 1:
            yield "upper" + str(min(i, 14))
        if w.lower() in ("reuters", "ap", "afp", "cnn", "bbc"):
            yield "wire:" + w.lower()

    if n:
        yield "caps" + str(min(10, 10 * sum(
            s in ("A", "T") for s in shapes
        ) // n))
        yield "digits" + str(min(6, sum(w[0].isdigit() for w in original_words)))


def _prepare(X):
    n = len(X)
    texts = []
    words = []
    titles = []
    stems = []
    word_texts = []
    styles = []
    lengths = np.zeros((n, 20), dtype=np.float32)

    for i, original in enumerate(X):
        s = _clean(original)
        toks = _TOKENIZE(s)
        raw_words = _TOKENIZE(original)
        end = -1
        source = -1

        for j, src in enumerate(_SOURCES):
            pos = s.find(src, 0, 180)
            if pos >= 0 and (end < 0 or pos < end):
                end = pos
                source = j

        if end >= 0:
            nt = len(_TOKENIZE(s[:end]))
            if nt < 2 or nt > 24:
                nt = min(9, len(toks))
        else:
            nt = min(9, len(toks))

        stemmed = [_stem(w) for w in toks]
        texts.append(s)
        words.append(toks)
        titles.append(toks[:nt])
        stems.append((stemmed, nt))
        word_texts.append(" ".join(toks))
        styles.append((original, raw_words, nt, source))

        m = max(len(raw_words), 1)
        h = raw_words[:nt]
        lengths[i, 0] = np.log1p(len(toks))
        lengths[i, 1] = np.log1p(len(s))
        lengths[i, 2] = nt
        lengths[i, 3] = sum(w[0].isdigit() for w in toks)
        lengths[i, 4] = sum(w in _CURRENCY for w in toks)
        lengths[i, 5] = sum(w.isupper() and len(w) > 1 for w in raw_words)
        lengths[i, 6] = sum(w.istitle() for w in raw_words) / m
        lengths[i, 7] = sum(w.istitle() for w in h) / max(len(h), 1)
        lengths[i, 8] = original.count("\\")
        lengths[i, 9] = original.count("#")
        lengths[i, 10] = original.count("(")
        lengths[i, 11] = original.count(",")
        lengths[i, 12] = original.count(".")
        lengths[i, 13] = original.count("-")
        lengths[i, 14] = original.count(":")
        lengths[i, 15] = original.count('"') + original.count("&quot;")
        lengths[i, 16] = float(original.endswith("."))
        lengths[i, 17] = source + 1
        lengths[i, 18] = len(set(toks)) / max(len(toks), 1)
        lengths[i, 19] = len(s) / max(len(toks), 1)

    return {
        "text": texts,
        "words": words,
        "titles": titles,
        "stem": stems,
        "word_text": word_texts,
        "style": styles,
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


def _linear_fit(X, y, C, seed):
    model = LinearSVC(
        C=C,
        dual=True,
        loss="squared_hinge",
        penalty="l2",
        intercept_scaling=0.16,
        tol=0.0015,
        max_iter=1500,
        random_state=seed,
    )
    model.fit(X, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        np.asarray(model.intercept_, dtype=np.float32),
    )


def _linear_score(X, model):
    coef, intercept = model
    return np.asarray(X @ coef, dtype=np.float32) + intercept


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
    return np.asarray(
        (0.24 + np.minimum(np.abs(ratio), 3.8)) * idf ** 0.48,
        dtype=np.float32,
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
        coef, intercept = _linear_fit(
            Z, (y == k).astype(np.int32), C, seed + k
        )
        models.append((weights, coef, intercept))
        del Z
    return models


def _score_weighted_model(X, model, mode):
    if mode == "joint":
        weights, linear = model
        return _linear_score(_scale(X, weights), linear)

    out = np.empty((X.shape[0], 4), dtype=np.float32)
    for k, (weights, coef, intercept) in enumerate(model):
        Z = _scale(X, weights)
        out[:, k] = _linear_score(Z, (coef, intercept)).ravel()
    return out


def _vote_features(values, classes):
    values = np.asarray(values, dtype=np.float64)
    classes = np.asarray(classes)
    n = values.shape[0]
    out = np.zeros((n, 4, 6), dtype=np.float32)
    if values.shape[1] == 0:
        return out

    v2 = values * values
    v4 = v2 * v2
    v8 = v4 * v4

    for k in range(4):
        mask = classes == k
        out[:, k, 0] = np.sum(v2 * mask, axis=1)
        out[:, k, 1] = np.sum(v4 * mask, axis=1)
        out[:, k, 2] = np.sum(v8 * mask, axis=1)
        restricted = values * mask
        out[:, k, 3] = restricted.max(axis=1)
        if values.shape[1] > 3:
            restricted = np.partition(restricted, -3, axis=1)[:, -3:]
        out[:, k, 4] = restricted.sum(axis=1) / 3.0

    for j in range(3):
        denom = out[:, :, j].sum(axis=1, keepdims=True)
        out[:, :, j] /= np.maximum(denom, 1e-25)
    out[:, :, 5] = values.max(axis=1, keepdims=True)
    return out


def _knn_features(query, inverted, labels):
    n = query.shape[0]
    output = np.zeros((n, 4, 6), dtype=np.float32)

    for start in range(0, n, 96):
        stop = min(start + 96, n)
        sims = (query[start:stop] @ inverted).tocsr()
        values = np.zeros((stop - start, 160), dtype=np.float32)
        classes = np.zeros((stop - start, 160), dtype=np.int32)

        for row in range(stop - start):
            a, b = sims.indptr[row:row + 2]
            v = sims.data[a:b]
            ix = sims.indices[a:b]
            if len(v) > 160:
                take = np.argpartition(v, -160)[-160:]
                v = v[take]
                ix = ix[take]
            values[row, :len(v)] = v
            classes[row, :len(v)] = labels[ix]

        output[start:stop] = _vote_features(values, classes)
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
    odds = np.clip(odds, -4.0, 5.5).astype(np.float32)
    positive = np.maximum(odds, 0.0)
    return (
        np.ascontiguousarray(odds),
        np.ascontiguousarray(positive),
        np.ascontiguousarray(np.maximum(-odds, 0.0)),
        np.ascontiguousarray(positive * positive),
    )


def _evidence_features(X, title, model):
    odds, positive, negative, positive2 = model
    n = X.shape[0]
    out = np.zeros((n, 4, 8), dtype=np.float32)
    size = np.sqrt(np.maximum(np.diff(X.indptr), 1)).astype(np.float32)
    tsize = np.sqrt(np.maximum(np.diff(title.indptr), 1)).astype(np.float32)

    out[:, :, 0] = (X @ odds) / size[:, None]
    out[:, :, 1] = (X @ positive) / size[:, None]
    out[:, :, 2] = (X @ negative) / size[:, None]
    out[:, :, 3] = np.sqrt(X @ positive2)
    out[:, :, 4] = (title @ odds) / tsize[:, None]
    out[:, :, 5] = np.sqrt(title @ positive2)

    for base, col in ((X, 6), (title, 7)):
        for start in range(0, n, 4096):
            stop = min(start + 4096, n)
            block = base[start:stop]
            valid = np.flatnonzero(np.diff(block.indptr))
            if len(valid):
                vals = positive[block.indices]
                offsets = block.indptr[valid]
                out[start + valid, :, col] = np.maximum.reduceat(
                    vals, offsets, axis=0
                )

    return out


def _kernel_vectorizers():
    return (
        (
            "stem",
            CountVectorizer(
                analyzer=_kernel_features,
                lowercase=False,
                min_df=2,
                max_df=0.16,
                max_features=480000,
                dtype=np.float32,
            ),
            0.69,
        ),
        (
            "word_text",
            CountVectorizer(
                analyzer="char_wb",
                ngram_range=(4, 4),
                lowercase=False,
                min_df=3,
                max_df=0.20,
                max_features=175000,
                dtype=np.float32,
            ),
            0.76,
        ),
        (
            "style",
            CountVectorizer(
                analyzer=_style_features,
                lowercase=False,
                min_df=12,
                max_features=3000,
                dtype=np.float32,
            ),
            0.28,
        ),
    )


def _kernel_transform(X, weights):
    X = _csr(X)
    np.log(X.data, out=X.data)
    X.data += 1.0
    inplace_csr_column_scale(X, weights)
    normalize(X, norm="l2", copy=False)
    return X


def _kernel_fit_view(data, key, vec, power):
    X = _csr(vec.fit_transform(data[key]))
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float32)
    weights = (np.log((len(data[key]) + 1.0) / (df + 1.0)) + 1.0) ** power

    if key == "stem":
        for feature, j in vec.vocabulary_.items():
            if " " in feature:
                weights[j] *= 0.65
            elif "~" in feature:
                weights[j] *= 0.48

    weights = np.asarray(weights, dtype=np.float32)
    return _kernel_transform(X, weights), weights


def _block_ranges(fold_sizes):
    ranges = []
    fold_blocks = []
    start = 0
    for size in fold_sizes:
        count = max(1, (size + 5999) // 6000)
        boundaries = np.linspace(start, start + size, count + 1, dtype=np.int64)
        indices = []
        for j in range(count):
            indices.append(len(ranges))
            ranges.append((int(boundaries[j]), int(boundaries[j + 1])))
        fold_blocks.append(indices)
        start += size
    return ranges, fold_blocks


def _gpu_gram(X, ranges):
    n = X.shape[0]
    device = torch.device("cuda")
    blocks = {}
    for i, (a, b) in enumerate(ranges):
        for j in range(i + 1):
            c, d = ranges[j]
            blocks[i, j] = torch.zeros(
                (b - a, d - c), dtype=torch.float16, device=device
            )

    df = np.bincount(X.indices, minlength=X.shape[1])
    common = np.flatnonzero(df >= 125)
    rare = np.flatnonzero(df < 125)

    if len(common):
        compact = _csr(X[:, common])
        for start in range(0, len(common), 8192):
            stop = min(start + 8192, len(common))
            part = compact[:, start:stop].tocoo()
            width = stop - start
            dense = torch.zeros(
                (n, width), dtype=torch.float16, device=device
            )
            for p in range(0, len(part.data), 2000000):
                q = min(p + 2000000, len(part.data))
                rows = torch.from_numpy(
                    np.asarray(part.row[p:q], dtype=np.int64)
                ).to(device)
                cols = torch.from_numpy(
                    np.asarray(part.col[p:q], dtype=np.int64)
                ).to(device)
                vals = torch.from_numpy(part.data[p:q]).to(
                    device=device, dtype=torch.float16
                )
                dense[rows, cols] = vals
                del rows, cols, vals
            del part

            for i, (a, b) in enumerate(ranges):
                left = dense[a:b]
                for j in range(i + 1):
                    c, d = ranges[j]
                    product = torch.mm(left, dense[c:d].T)
                    blocks[i, j].add_(product)
                    del product
                del left
            del dense
        del compact

    if len(rare):
        tail = _csr(X[:, rare])
        inverted = _csr(tail.T)
        for i, (a, b) in enumerate(ranges):
            right = inverted[:, :b].tocsr()
            for left in range(a, b, 384):
                end = min(left + 384, b)
                product = (tail[left:end] @ right).toarray()
                for j in range(i + 1):
                    c, d = ranges[j]
                    panel = torch.from_numpy(
                        np.ascontiguousarray(product[:, c:d])
                    ).to(device=device, dtype=torch.float16)
                    blocks[i, j][left - a:end - a].add_(panel)
                    del panel
                del product
            del right
        del tail, inverted

    for i in range(len(ranges)):
        blocks[i, i].diagonal().fill_(1.0)

    return blocks


def _combine_gpu_grams(word, char, style):
    for key in list(word):
        w = word[key].float()
        c = char.pop(key).float()
        s = style.pop(key).float()
        w.mul_(0.65).add_(c, alpha=0.35)
        del c
        s.clamp_(0.0, 1.0)
        s.pow_(3)
        square = w * w
        result = w * 0.37
        result.add_(square, alpha=0.41)
        result.addcmul_(square, w, value=0.22)
        result.addcmul_(w, s, value=0.34)
        result.add_(s, alpha=0.035)
        word[key].copy_(result)
        del w, s, square, result

    for i, j in word:
        if i == j:
            word[i, j].diagonal().fill_(1.375)
    return word


def _combine_cpu_grams(word, char, style):
    word *= np.float32(0.65)
    word += np.float32(0.35) * char
    np.clip(style, 0.0, 1.0, out=style)
    np.power(style, 3, out=style)
    out = word * (
        np.float32(0.37) + word * (
            np.float32(0.41) + np.float32(0.22) * word
        ) + np.float32(0.34) * style
    )
    out += np.float32(0.035) * style
    return out


def _get_gram_block(gram, i, j):
    if i >= j:
        return gram[i, j]
    return gram[j, i].T


def _gpu_solve(gram, ranges, active, targets, ridge):
    work = {}
    rhs = {}
    for p, i in enumerate(active):
        a, b = ranges[i]
        rhs[p] = targets[a:b].clone()
        for q in range(p + 1):
            j = active[q]
            tile = _get_gram_block(gram, i, j).float().contiguous()
            if p == q:
                tile.diagonal().add_(ridge)
            work[p, q] = tile

    count = len(active)
    for k in range(count):
        diagonal, info = torch.linalg.cholesky_ex(work[k, k])
        if int(info.item()) != 0:
            del work, rhs, diagonal, info
            return None
        work[k, k] = diagonal
        rhs[k] = torch.linalg.solve_triangular(
            diagonal, rhs[k], upper=False
        )

        for i in range(k + 1, count):
            panel = torch.linalg.solve_triangular(
                diagonal, work[i, k].T, upper=False
            ).T.contiguous()
            work[i, k] = panel
            rhs[i].addmm_(panel, rhs[k], beta=1.0, alpha=-1.0)

        for i in range(k + 1, count):
            left = work[i, k]
            for j in range(k + 1, i + 1):
                work[i, j].addmm_(
                    left, work[j, k].T, beta=1.0, alpha=-1.0
                )

    result = {}
    for k in range(count - 1, -1, -1):
        for i in range(k + 1, count):
            rhs[k].addmm_(
                work[i, k].T, result[active[i]], beta=1.0, alpha=-1.0
            )
        result[active[k]] = torch.linalg.solve_triangular(
            work[k, k].T, rhs[k], upper=True
        )

    del work, rhs
    return result


def _solve_kernel(gram, ranges, active, targets):
    for ridge in (0.24, 0.55, 1.2):
        result = _gpu_solve(gram, ranges, active, targets, ridge)
        if result is not None:
            return result
        torch.cuda.empty_cache()
    raise RuntimeError("Kernel factorization failed")


def _kernel_oof(gram, ranges, fold_blocks, y):
    n = len(y)
    targets = torch.from_numpy(
        np.eye(4, dtype=np.float32)[y] - np.float32(0.25)
    ).to("cuda")
    labels = torch.from_numpy(y.astype(np.int64)).to("cuda")
    out = np.zeros((n, 4), dtype=np.float32)
    neighbor = np.zeros((n, 4, 6), dtype=np.float32)

    for held in fold_blocks:
        active = [j for j in range(len(ranges)) if j not in held]
        solution = _solve_kernel(gram, ranges, active, targets)
        train_labels = torch.cat([
            labels[ranges[j][0]:ranges[j][1]] for j in active
        ])
        k = min(160, len(train_labels))

        for i in held:
            a, b = ranges[i]
            for start in range(0, b - a, 512):
                stop = min(start + 512, b - a)
                pieces = [
                    _get_gram_block(gram, i, j)[start:stop]
                    for j in active
                ]
                similarities = torch.cat(pieces, dim=1)
                values, indices = torch.topk(
                    similarities, k, dim=1, largest=True, sorted=False
                )
                classes = train_labels[indices]
                neighbor[a + start:a + stop] = _vote_features(
                    values.float().cpu().numpy(),
                    classes.cpu().numpy(),
                )
                del similarities, values, indices, classes

                pred = torch.zeros(
                    (stop - start, 4), dtype=torch.float32, device="cuda"
                )
                for j, block in zip(active, pieces):
                    pred.addmm_(block.float(), solution[j])
                out[a + start:a + stop] = pred.cpu().numpy()
                del pred, pieces

        del solution, train_labels
        torch.cuda.empty_cache()

    active = list(range(len(ranges)))
    solution = _solve_kernel(gram, ranges, active, targets)
    alpha = torch.cat([solution[j] for j in active], dim=0).cpu().numpy()
    del solution, targets, labels
    return out, neighbor, np.ascontiguousarray(alpha, dtype=np.float64)


def _pair_fit(X, y, seed):
    coefs = []
    intercepts = []
    for p, (a, b) in enumerate(_PAIRS):
        indices = np.flatnonzero((y == a) | (y == b))
        target = (y[indices] == a).astype(np.int32)
        coef, intercept = _linear_fit(
            X[indices], target, 2.2, seed + p
        )
        coefs.append(coef[:, 0])
        intercepts.append(intercept[0])
    return (
        np.ascontiguousarray(np.stack(coefs, axis=1), dtype=np.float32),
        np.asarray(intercepts, dtype=np.float32),
    )


def _pair_matrix(margins):
    n = len(margins)
    result = np.zeros((n, 4, 4), dtype=np.float32)
    for j, (a, b) in enumerate(_PAIRS):
        result[:, a, b] = margins[:, j]
        result[:, b, a] = -margins[:, j]
    return result


def _rival(scores):
    best_idx = np.argmax(scores, axis=1)
    best = np.max(scores, axis=1)
    second = np.partition(scores, 2, axis=1)[:, 2]
    result = np.broadcast_to(best[:, None], scores.shape).copy()
    result[np.arange(len(scores)), best_idx] = second
    return result


def _meta_features(scores, auxiliary, lengths, pairs, extended):
    n = len(scores)
    parts = []

    for j in range(scores.shape[2]):
        s = scores[:, :, j]
        parts.append(s)
        parts.append(s - _rival(s))
        if extended or j in (0, 1, 3, 5):
            parts.append(s - s.mean(axis=1, keepdims=True))

    main = scores[:, :, :5]
    mean = main.mean(axis=2)
    centered = mean - mean.mean(axis=1, keepdims=True)
    parts.extend((
        mean,
        centered,
        mean - _rival(mean),
        main.std(axis=2),
        main.min(axis=2),
        main.max(axis=2),
        (main == main.max(axis=1, keepdims=True)).sum(axis=2).astype(np.float32),
    ))

    kernel = scores[:, :, 5]
    combined = centered + np.float32(1.65) * kernel
    parts.extend((
        combined,
        combined - _rival(combined),
        kernel - np.float32(0.48) * centered,
    ))

    sorted_mean = np.sort(mean, axis=1)
    gap = sorted_mean[:, 3] - sorted_mean[:, 2]
    parts.append(np.broadcast_to(gap[:, None], (n, 4)))

    if extended:
        for j in range(4):
            parts.append(np.broadcast_to(mean[:, j, None], (n, 4)))
            parts.append(np.broadcast_to(kernel[:, j, None], (n, 4)))

    matrix = _pair_matrix(pairs)
    rival_scores = np.broadcast_to(
        combined[:, None, :], (n, 4, 4)
    ).copy()
    diag = np.arange(4)
    rival_scores[:, diag, diag] = -1e8
    strongest = np.argmax(rival_scores, axis=2)
    pair_best = np.take_along_axis(
        matrix, strongest[:, :, None], axis=2
    )[:, :, 0]
    parts.append(pair_best)
    parts.append(pair_best - _rival(pair_best))
    parts.append(matrix.sum(axis=2) / 3.0)
    matrix[:, diag, diag] = 1e8
    parts.append(matrix.min(axis=2))
    matrix[:, diag, diag] = 0.0
    parts.append((matrix > 0).sum(axis=2).astype(np.float32))

    if extended:
        for j in range(4):
            parts.append(matrix[:, :, j])

    for j in range(auxiliary.shape[2]):
        a = auxiliary[:, :, j]
        parts.append(a)
        if j in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 15, 16, 17, 18, 19):
            parts.append(a - _rival(a))

    parts.append(auxiliary[:, :, 1] - auxiliary[:, :, 7])
    parts.append(auxiliary[:, :, 3] - auxiliary[:, :, 9])
    parts.append(scores[:, :, 6] - mean)

    length_indices = range(lengths.shape[1]) if extended else (0, 2, 3, 4, 5, 8, 17)
    for j in length_indices:
        parts.append(np.broadcast_to(lengths[:, j, None], (n, 4)))

    for k in range(4):
        indicator = np.zeros((n, 4), dtype=np.float32)
        indicator[:, k] = 1.0
        parts.append(indicator)

    return np.ascontiguousarray(
        np.stack(parts, axis=2).reshape(n * 4, -1),
        dtype=np.float32,
    )


class Classifier:
    def __init__(self):
        self.views = []
        self.kernel_views = []
        self.metas = []

    def _fit_kernel(self, data, y, folds, seed, scores, auxiliary, pairs):
        order = np.concatenate([valid for _, valid in folds])
        fold_sizes = [len(valid) for _, valid in folds]
        ranges, fold_blocks = _block_ranges(fold_sizes)
        grams = []
        pair_parts = []
        self.kernel_views = []

        for j, (key, vec, power) in enumerate(_kernel_vectorizers()):
            X, weights = _kernel_fit_view(data, key, vec, power)
            ordered = _csr(X[order])
            gram = _gpu_gram(ordered, ranges)
            grams.append(gram)
            inverted = _csr(ordered.T)
            self.kernel_views.append((key, vec, weights, inverted))
            del ordered

            if j == 0:
                X.data *= np.float32(0.82)
            elif j == 1:
                X.data *= np.float32(0.55)
            else:
                X.data *= np.float32(0.16)
            pair_parts.append(X)
            torch.cuda.empty_cache()

        gram = _combine_gpu_grams(grams[0], grams[1], grams[2])
        del grams
        torch.cuda.empty_cache()

        ordered_y = y[order].copy()
        oof, neighbors, self.alpha = _kernel_oof(
            gram, ranges, fold_blocks, ordered_y
        )
        scores[order, :, 5] = oof
        auxiliary[order, :, 6:12] = neighbors
        self.kernel_labels = ordered_y
        del gram, oof, neighbors
        torch.cuda.empty_cache()

        X = _csr(sparse.hstack(pair_parts, format="csr", dtype=np.float32))
        del pair_parts
        for fold, (train, valid) in enumerate(folds):
            model = _pair_fit(X[train], y[train], seed + 17 * fold)
            pairs[valid] = _linear_score(X[valid], model)
            del model
        self.pair_model = _pair_fit(X, y, seed + 701)
        del X

    def _fit_standard(self, data, y, folds, seed, scores, auxiliary,
                      index, key, vectorizer, C, use_title=False,
                      use_neighbors=False):
        X = _csr(vectorizer.fit_transform(data[key]))
        if use_title:
            title = _csr(vectorizer.transform(data["titles"]))

        for fold, (train, valid) in enumerate(folds):
            Xtr = X[train]
            Xva = X[valid]
            model = _linear_fit(Xtr, y[train], C, seed + fold)
            scores[valid, :, index] = _linear_score(Xva, model)

            if use_title:
                scores[valid, :, 6] = _linear_score(title[valid], model)

            if use_neighbors:
                inverted = _csr(Xtr.T)
                auxiliary[valid, :, :6] = _knn_features(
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

    def _fit_weighted(self, data, y, folds, seed, scores, index, key,
                      vectorizer, C, mode):
        X = _csr(vectorizer.fit_transform(data[key]))
        df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float32)
        idf = np.log((X.shape[0] + 1.0) / (df + 1.0)) + 1.0
        idf = idf.astype(np.float32, copy=False)

        for fold, (train, valid) in enumerate(folds):
            Xtr = X[train]
            Xva = X[valid]
            model = _fit_weighted_model(
                Xtr, y[train], idf, C, seed + fold * 7, mode
            )
            scores[valid, :, index] = _score_weighted_model(Xva, model, mode)
            del Xtr, Xva, model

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
            model = _fit_evidence(X[train], y[train])
            auxiliary[valid, :, 12:] = _evidence_features(
                X[valid], title[valid], model
            )

        self.evidence_vectorizer = vec
        self.odds = _fit_evidence(X, y)

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
            with torch.inference_mode():
                self._fit(X_train, y_train, int(seed))
        return self

    def _fit(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int32)
        data = _prepare(X_train)
        n = len(y)
        self.views = []
        self.kernel_views = []
        self.metas = []

        folds = list(
            StratifiedKFold(
                n_splits=4,
                shuffle=True,
                random_state=seed,
            ).split(np.zeros(n, dtype=np.int8), y)
        )

        scores = np.zeros((n, 4, 7), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 20), dtype=np.float32)
        pairs = np.zeros((n, 6), dtype=np.float32)

        self._fit_kernel(
            data, y, folds, seed + 1200, scores, auxiliary, pairs
        )

        word_vec = TfidfVectorizer(
            analyzer=_word_features,
            lowercase=False,
            min_df=2,
            max_df=0.18,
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
            3, "words", nb_vec, 1.5, "nb",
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

        self._fit_evidence_view(data, y, folds, auxiliary)
        meta_y = (y[:, None] == np.arange(4)[None, :]).astype(np.int32).ravel()

        for extended, iterations, leaves, rate, minimum, regularization in (
            (True, 195, 19, 0.073, 105, 6.0),
            (False, 175, 12, 0.081, 145, 8.0),
        ):
            meta_X = _meta_features(
                scores, auxiliary, data["lengths"], pairs, extended
            )
            model = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=rate,
                max_iter=iterations,
                max_leaf_nodes=leaves,
                max_depth=6,
                min_samples_leaf=minimum,
                l2_regularization=regularization,
                max_bins=255,
                early_stopping=False,
                random_state=seed + int(extended),
            )
            model.fit(meta_X, meta_y)
            self.metas.append((extended, model))
            del meta_X

    def _predict_kernel(self, data, scores, auxiliary):
        n = len(data["words"])
        matrices = []

        for key, vec, weights, inverted in self.kernel_views:
            X = _kernel_transform(vec.transform(data[key]), weights)
            matrices.append(X)

        for start in range(0, n, 48):
            stop = min(start + 48, n)
            grams = []
            for X, view in zip(matrices, self.kernel_views):
                inverted = view[3]
                grams.append((X[start:stop] @ inverted).toarray())

            kernel = _combine_cpu_grams(grams[0], grams[1], grams[2])
            del grams

            k = min(160, kernel.shape[1])
            values = np.empty((stop - start, k), dtype=np.float32)
            classes = np.empty((stop - start, k), dtype=np.int32)

            for row in range(stop - start):
                v = kernel[row]
                select = np.argpartition(v, -k)[-k:]
                values[row] = v[select]
                classes[row] = self.kernel_labels[select]
                scores[start + row, :, 5] = (
                    v.astype(np.float64) @ self.alpha
                )

            auxiliary[start:stop, :, 6:12] = _vote_features(values, classes)
            del kernel

        for X, factor in zip(matrices, (0.82, 0.55, 0.16)):
            X.data *= np.float32(factor)

        pair_X = _csr(sparse.hstack(
            matrices, format="csr", dtype=np.float32
        ))
        return _linear_score(pair_X, self.pair_model)

    def _predict_block(self, X):
        data = _prepare(X)
        n = len(X)
        scores = np.zeros((n, 4, 7), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 20), dtype=np.float32)

        pairs = self._predict_kernel(data, scores, auxiliary)

        for mode, index, key, vec, model in self.views:
            Z = _csr(vec.transform(data[key]))

            if mode == "standard":
                scores[:, :, index] = _linear_score(Z, model)

                if index == 0:
                    title = _csr(vec.transform(data["titles"]))
                    scores[:, :, 6] = _linear_score(title, model)
                    auxiliary[:, :, :6] = _knn_features(
                        Z, self.inverted, self.neighbor_labels
                    )
                    del title
            else:
                scores[:, :, index] = _score_weighted_model(Z, model, mode)
            del Z

        Z = _csr(self.evidence_vectorizer.transform(data["words"]))
        title = _csr(self.evidence_vectorizer.transform(data["titles"]))
        auxiliary[:, :, 12:] = _evidence_features(Z, title, self.odds)

        logits = np.zeros((n, 4), dtype=np.float64)
        for extended, model in self.metas:
            meta_X = _meta_features(
                scores, auxiliary, data["lengths"], pairs, extended
            )
            weight = 0.62 if extended else 0.38
            logits += weight * model.decision_function(meta_X).reshape(n, 4)

        consensus = scores[:, :, :5].mean(axis=2)
        consensus -= consensus.mean(axis=1, keepdims=True)
        final = logits + 0.40 * consensus + 0.58 * scores[:, :, 5]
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
