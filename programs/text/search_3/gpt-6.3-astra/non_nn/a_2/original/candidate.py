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
    token_pattern=r"(?u)[^\W_]+(?:['’][^\W_]+)?|[^\w\s]+|_+"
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
    "(internetnews.com)", "(maccentral)", "(eweek)",
    "(techweb)", "(financial times)", "(ft.com)",
    "(dow jones)", "(bloomberg)", "(associated press)",
    "(ap online)", "(ap financial)", "(new scientist)",
    "(healthday)", "(wired news)", "(cnet news.com)",
    "(usatoday)", "(canadian press)", "(pa sports ticker)",
    "(sports network)", "(the sports network)",
)

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_LEFT = np.array([p[0] for p in _PAIRS], dtype=np.int64)
_RIGHT = np.array([p[1] for p in _PAIRS], dtype=np.int64)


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


def _kernel_words(doc):
    stems, nt = doc
    for i, w in enumerate(stems):
        yield w
        if i < nt:
            yield w
        if i and len(w) > 1 and len(stems[i - 1]) > 1:
            yield stems[i - 1] + " " + w


def _shape(w):
    if w[0].isdigit():
        if w.isdigit():
            return "D" + str(min(len(w), 5))
        return "Dmix"
    if not w[0].isalpha():
        return w[:5]
    if w.isupper():
        return "UP" if len(w) > 1 else "I"
    if w.islower():
        return "lo"
    if w.istitle():
        return "Cap"
    return "Mix"


def _style_features(raw):
    tokens = _RAW_TOKENIZE(raw)
    shapes = [_shape(w) for w in tokens]
    lowercase = [w.lower() for w in tokens]
    n = len(tokens)

    for i, (w, low, sh) in enumerate(zip(tokens, lowercase, shapes)):
        if w[0].isalpha():
            yield "w:" + w
            if sh in ("UP", "Mix"):
                yield "a:" + low
            if i < 10:
                yield "h:" + low
        else:
            yield "p:" + sh
            if i:
                yield "l:" + lowercase[i - 1] + "|" + sh
            if i + 1 < n:
                yield "r:" + sh + "|" + lowercase[i + 1]

        if i:
            prev = shapes[i - 1]
            yield "s2:" + prev + "|" + sh
            if sh != "lo" or prev != "lo":
                yield "b:" + tokens[i - 1] + "|" + w
            if sh in ("Cap", "UP", "Mix") and prev in ("Cap", "UP", "Mix"):
                yield "e:" + lowercase[i - 1] + "|" + low

        if i >= 2:
            gram = "|".join(shapes[i - 2:i + 1])
            yield "s3:" + gram
            if i < 16:
                yield "f3:" + gram

        if i >= 3 and (i < 22 or not w[0].isalpha()):
            yield "s4:" + "|".join(shapes[i - 3:i + 1])

        if i < 4:
            yield "first:" + str(i) + ":" + low
        if i < 12 and sh == "UP":
            yield "dateline:" + low
        if i >= n - 3:
            yield "last:" + low

    for i in range(min(n, 32)):
        if tokens[i] == "(":
            for j in range(i + 1, min(i + 8, n)):
                if tokens[j].startswith(")"):
                    yield "source:" + "".join(lowercase[i + 1:j])
                    break


def _prepare(X):
    texts = []
    raw_texts = []
    words = []
    titles = []
    stem_docs = []
    word_texts = []
    lengths = np.empty((len(X), 12), dtype=np.float32)
    stem_cache = {}

    for i, original in enumerate(X):
        raw = " ".join(original.split())
        s = _clean(original)
        toks = _TOKENIZE(s)

        end = -1
        for src in _SOURCES:
            pos = s.find(src, 0, 180)
            if pos >= 0 and (end < 0 or pos < end):
                end = pos

        if end >= 0:
            nt = len(_TOKENIZE(s[:end]))
            if nt < 2 or nt > 24:
                nt = min(9, len(toks))
        else:
            nt = min(9, len(toks))

        stems = []
        for w in toks:
            st = stem_cache.get(w)
            if st is None:
                st = _stem(w)
                stem_cache[w] = st
            stems.append(st)

        texts.append(s)
        raw_texts.append(raw)
        words.append(toks)
        titles.append(toks[:nt])
        stem_docs.append((stems, nt))
        word_texts.append(" ".join(toks))

        lengths[i, 0] = np.log1p(len(toks))
        lengths[i, 1] = np.log1p(len(s))
        lengths[i, 2] = nt
        lengths[i, 3] = sum(w[0].isdigit() for w in toks)
        lengths[i, 4] = sum(w in ("$", "£", "€", "¥", "%") for w in toks)
        lengths[i, 5] = float(end >= 0)
        lengths[i, 6] = raw.count("(")
        lengths[i, 7] = raw.count("\\")
        lengths[i, 8] = raw.count("#")
        lengths[i, 9] = raw.count(":")
        lengths[i, 10] = sum(c.isupper() for c in raw) / max(len(raw), 1)
        lengths[i, 11] = len(set(toks)) / max(len(toks), 1)

    return {
        "text": texts,
        "raw": raw_texts,
        "words": words,
        "titles": titles,
        "stem": stem_docs,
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


def _linear_fit(X, y, C, seed):
    model = LinearSVC(
        C=C,
        dual=True,
        loss="squared_hinge",
        penalty="l2",
        tol=0.0008,
        max_iter=1500,
        intercept_scaling=0.35,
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
    indicators = np.eye(4, dtype=np.float32)[y]
    return np.asarray(X.T @ indicators, dtype=np.float32)


def _joint_weights(counts, idf):
    total = counts.sum(axis=1, keepdims=True)
    prior = counts.sum(axis=0, keepdims=True) + 1.0
    prior /= prior.sum()
    posterior = (counts + 5.0 * prior) / (total + 5.0)
    ratio = np.log(posterior / prior)
    separation = np.sqrt(np.sum(posterior * ratio * ratio, axis=1))
    weights = (0.28 + np.minimum(separation, 1.65)) * idf ** 0.60
    return np.asarray(weights, dtype=np.float32)


def _nb_weights(counts, idf, k):
    pos = counts[:, k]
    neg = counts.sum(axis=1) - pos
    scale = (float(pos.sum()) + 1.0) / (float(neg.sum()) + 1.0)
    ratio = np.log((pos + 0.75) / (neg * scale + 0.75))
    magnitude = np.minimum(np.abs(ratio), 3.8)
    return np.asarray((0.24 + magnitude) * idf ** 0.48, dtype=np.float32)


def _fit_nb_linear(X, y, idf, C, seed):
    counts = _class_counts(X, y)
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


def _score_nb_linear(X, models):
    result = np.empty((X.shape[0], 4), dtype=np.float32)
    for k, (weights, coef, intercept) in enumerate(models):
        Z = _scale(X, weights)
        result[:, k] = _linear_score(Z, (coef, intercept)).ravel()
        del Z
    return result


def _fit_joint_linear(X, y, idf, C, seed):
    weights = _joint_weights(_class_counts(X, y), idf)
    return weights, _linear_fit(_scale(X, weights), y, C, seed)


def _score_joint_linear(X, model):
    weights, linear = model
    return _linear_score(_scale(X, weights), linear)


def _neighbor_row(values, classes, dest):
    if not len(values):
        return

    values = values.astype(np.float64, copy=False)
    v2 = values * values
    v4 = v2 * v2
    v8 = v4 * v4

    for j, v in enumerate((v2, v4, v8)):
        votes = np.bincount(classes, weights=v, minlength=4)
        dest[:, j] = votes / (votes.sum() + 1e-20)

    for k in range(4):
        v = values[classes == k]
        if len(v):
            dest[k, 3] = v.max()
            if len(v) > 3:
                v = np.partition(v, len(v) - 3)[-3:]
            dest[k, 4] = v.sum() / 3.0

    dest[:, 5] = values.max()


def _knn_features(query, inverted, labels):
    n = query.shape[0]
    output = np.zeros((n, 4, 6), dtype=np.float32)

    for start in range(0, n, 96):
        stop = min(start + 96, n)
        sims = (query[start:stop] @ inverted).tocsr()

        for row in range(stop - start):
            a = sims.indptr[row]
            b = sims.indptr[row + 1]
            if a == b:
                continue

            values = sims.data[a:b]
            indices = sims.indices[a:b]

            if len(values) > 160:
                cut = np.partition(values, len(values) - 160)[-160]
                keep = values >= cut
                values = values[keep]
                indices = indices[keep]

            _neighbor_row(values, labels[indices], output[start + row])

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
    return np.ascontiguousarray(odds, dtype=np.float32)


def _evidence_features(X, title, odds):
    n = X.shape[0]
    out = np.zeros((n, 4, 8), dtype=np.float32)
    positive = np.maximum(odds, 0.0)
    negative = np.maximum(-odds, 0.0)
    positive2 = positive * positive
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
        for matrix, col in ((X, 6), (title, 7)):
            block = matrix[start:stop]
            valid = np.flatnonzero(np.diff(block.indptr))
            if len(valid):
                vals = positive[block.indices]
                offsets = block.indptr[valid]
                out[start + valid, :, col] = np.maximum.reduceat(
                    vals, offsets, axis=0
                )
    return out


def _rival(scores):
    best_idx = np.argmax(scores, axis=1)
    best = np.max(scores, axis=1)
    second = np.partition(scores, 2, axis=1)[:, 2]
    result = np.broadcast_to(best[:, None], scores.shape).copy()
    result[np.arange(len(scores)), best_idx] = second
    return result


def _pair_fit(X, y, seed):
    coefs = np.empty((X.shape[1], 6), dtype=np.float32)
    intercepts = np.empty(6, dtype=np.float32)
    for j, (a, b) in enumerate(_PAIRS):
        keep = np.flatnonzero((y == a) | (y == b))
        target = (y[keep] == a).astype(np.int32)
        coef, bias = _linear_fit(X[keep], target, 2.3, seed + j)
        coefs[:, j] = coef[:, 0]
        intercepts[j] = bias[0]
    return coefs, intercepts


def _pair_summary(pair):
    result = np.zeros((len(pair), 4), dtype=np.float32)
    for j, (a, b) in enumerate(_PAIRS):
        result[:, a] += pair[:, j]
        result[:, b] -= pair[:, j]
    return result / 3.0


def _kernel_transform_gpu(x, mode):
    if mode == 0:
        return x.mul(0.72).addcmul_(x, x, value=0.28)
    z = x.square()
    z.mul_(0.68).add_(x, alpha=0.22)
    z.addcmul_(x.square(), x, value=0.20)
    return z


def _build_gram(X, boundaries):
    device = torch.device("cuda")
    df = np.bincount(X.indices, minlength=X.shape[1])
    common = np.flatnonzero(df >= 340)
    if len(common) > 8192:
        common = common[np.argsort(df[common])[-8192:]]
        common.sort()

    mask = np.ones(X.shape[1], dtype=bool)
    mask[common] = False
    rare = _csr(X[:, mask])
    frequent = _csr(X[:, common])
    del mask, df

    m = len(boundaries) - 1
    dense = []
    for i in range(m):
        a, b = boundaries[i:i + 2]
        block = frequent[a:b].toarray()
        dense.append(torch.from_numpy(block).to(device))
        del block
    del frequent

    gram = {}
    for j in range(m):
        ja, jb = boundaries[j:j + 2]
        inverted = _csr(rare[ja:jb].T)

        for i in range(j, m):
            ia, ib = boundaries[i:i + 2]
            target = torch.empty(
                (ib - ia, jb - ja), device=device, dtype=torch.float16
            )
            for start in range(ia, ib, 768):
                stop = min(start + 768, ib)
                cpu = (rare[start:stop] @ inverted).toarray()
                chunk = torch.from_numpy(cpu).to(device)
                if len(common):
                    chunk.addmm_(
                        dense[i][start - ia:stop - ia],
                        dense[j].T,
                    )
                chunk.clamp_(0.0, 1.0001)
                target[start - ia:stop - ia].copy_(chunk)
                del chunk, cpu

            if i == j:
                target.diagonal().fill_(1.0)
            gram[i, j] = target
            del target
        del inverted

    del dense, rare
    torch.cuda.empty_cache()
    return gram


def _gram_block(gram, i, j):
    if i >= j:
        return gram[i, j]
    return gram[j, i].T


def _kernel_solve(gram, groups, targets, mode, release=False):
    factor = {}
    rhs = {}
    ridge = 0.165 if mode == 0 else 0.105

    for ii, i in enumerate(groups):
        for jj in range(ii + 1):
            j = groups[jj]
            raw = _gram_block(gram, i, j)
            block = raw.float()
            del raw
            if release:
                del gram[max(i, j), min(i, j)]

            if mode == 0:
                block.mul_(0.28).add_(0.72)
                block.mul_(_gram_block_value(gram, i, j, block, release))
            else:
                source = block
                block = _kernel_transform_gpu(source, mode)
                del source

            for kk in range(jj):
                k = groups[kk]
                block.addmm_(factor[i, k], factor[j, k].T, alpha=-1.0)

            if i == j:
                block.diagonal().add_(ridge)
                chol, info = torch.linalg.cholesky_ex(
                    block, upper=False, check_errors=False
                )
                del block
                if int(info.item()) != 0:
                    raise ArithmeticError("Kernel factorization failed")
                factor[i, i] = chol
                del chol, info
            else:
                solved = torch.linalg.solve_triangular(
                    factor[j, j], block.T, upper=False
                )
                del block
                factor[i, j] = solved.T
                del solved

        v = targets[i].clone()
        for k in groups[:ii]:
            v.addmm_(factor[i, k], rhs[k], alpha=-1.0)
        rhs[i] = torch.linalg.solve_triangular(
            factor[i, i], v, upper=False
        )
        del v

    alpha = {}
    for ii in range(len(groups) - 1, -1, -1):
        i = groups[ii]
        v = rhs.pop(i)
        for k in groups[ii + 1:]:
            v.addmm_(factor[k, i].T, alpha[k], alpha=-1.0)
            del factor[k, i]
        alpha[i] = torch.linalg.solve_triangular(
            factor[i, i].T, v, upper=True
        )
        del v, factor[i, i]

    return alpha


def _gram_block_value(gram, i, j, transformed, release):
    if release:
        return transformed.sub(0.72).div_(0.28)
    return _gram_block(gram, i, j)


def _kernel_oof_score(gram, valid, groups, alpha, mode):
    n = _gram_block(gram, valid, valid).shape[0]
    result = np.empty((n, 4), dtype=np.float32)
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        out = torch.zeros((stop - start, 4), device="cuda")
        for j in groups:
            raw = _gram_block(gram, valid, j)[start:stop].float()
            block = _kernel_transform_gpu(raw, mode)
            out.addmm_(block, alpha[j])
            del raw, block
        result[start:stop] = out.cpu().numpy()
        del out
    return result


def _kernel_oof_neighbors(gram, valid, groups, labels):
    n = _gram_block(gram, valid, valid).shape[0]
    result = np.zeros((n, 4, 6), dtype=np.float32)
    train_y = np.concatenate([labels[j] for j in groups])
    count = min(160, len(train_y))

    for start in range(0, n, 768):
        stop = min(start + 768, n)
        sims = torch.cat(
            [_gram_block(gram, valid, j)[start:stop] for j in groups],
            dim=1,
        )
        values, indices = torch.topk(sims, count, dim=1, sorted=False)
        v = values.float().cpu().numpy()
        c = train_y[indices.cpu().numpy()]
        del sims, values, indices
        for r in range(stop - start):
            _neighbor_row(v[r], c[r], result[start + r])

    return result


def _kernel_fit(X, y, folds, scores, auxiliary):
    order = np.concatenate([valid for _, valid in folds])
    sizes = [len(valid) for _, valid in folds]
    boundaries = np.cumsum([0] + sizes).tolist()
    m = len(sizes)
    ordered = _csr(X[order])
    gram = _build_gram(ordered, boundaries)
    del ordered

    labels = [y[valid] for _, valid in folds]
    targets = [
        torch.from_numpy(
            np.eye(4, dtype=np.float32)[v] - np.float32(0.25)
        ).to("cuda")
        for v in labels
    ]

    for valid in range(m):
        train_groups = [j for j in range(m) if j != valid]
        indices = folds[valid][1]
        auxiliary[indices, :, 14:20] = _kernel_oof_neighbors(
            gram, valid, train_groups, labels
        )

    alphas = []
    for mode in range(2):
        for valid in range(m):
            groups = [j for j in range(m) if j != valid]
            alpha = _kernel_solve(gram, groups, targets, mode)
            result = _kernel_oof_score(gram, valid, groups, alpha, mode)
            scores[folds[valid][1], :, 6 + mode] = 2.0 * result
            del alpha, result
            torch.cuda.empty_cache()

        groups = list(range(m))
        alpha = _kernel_solve(
            gram, groups, targets, mode, release=(mode == 1)
        )
        full = np.empty((len(y), 4), dtype=np.float32)
        for j, (_, valid) in enumerate(folds):
            full[valid] = alpha[j].cpu().numpy()
        alphas.append(np.ascontiguousarray(full))
        del alpha, full
        torch.cuda.empty_cache()

    del gram, targets
    torch.cuda.empty_cache()
    return alphas


def _kernel_predict(query, inverted, labels, alphas):
    n = query.shape[0]
    scores = np.empty((n, 4, 2), dtype=np.float32)
    neighbors = np.zeros((n, 4, 6), dtype=np.float32)

    for start in range(0, n, 96):
        stop = min(start + 96, n)
        sims = (query[start:stop] @ inverted).tocsr()

        for r in range(stop - start):
            a, b = sims.indptr[r:r + 2]
            vals = sims.data[a:b]
            ids = sims.indices[a:b]

            if len(vals) > 160:
                top = np.argpartition(vals, -160)[-160:]
                _neighbor_row(
                    vals[top], labels[ids[top]], neighbors[start + r]
                )
            else:
                _neighbor_row(vals, labels[ids], neighbors[start + r])

            v2 = vals * vals
            k0 = vals * np.float32(0.72) + v2 * np.float32(0.28)
            k1 = (
                vals * np.float32(0.22)
                + v2 * np.float32(0.68)
                + v2 * vals * np.float32(0.20)
            )

            scores[start + r, :, 0] = 2.0 * np.dot(k0, alphas[0][ids])
            scores[start + r, :, 1] = 2.0 * np.dot(k1, alphas[1][ids])

        del sims

    return scores, neighbors


def _meta_features(scores, auxiliary, lengths, pair):
    n = len(scores)
    parts = []

    for j in range(scores.shape[2]):
        s = scores[:, :, j]
        parts.append(s)
        parts.append(s - _rival(s))
        parts.append(s - s.mean(axis=1, keepdims=True))

    main = scores[:, :, :8]
    mean = main.mean(axis=2)
    centered = mean - mean.mean(axis=1, keepdims=True)

    parts.append(mean)
    parts.append(centered)
    parts.append(mean - _rival(mean))
    parts.append(main.std(axis=2))
    parts.append(main.min(axis=2))
    parts.append(main.max(axis=2))
    parts.append(
        (main == main.max(axis=1, keepdims=True)).sum(axis=2).astype(np.float32)
    )

    kernel_mean = scores[:, :, 6:8].mean(axis=2)
    linear_mean = scores[:, :, :5].mean(axis=2)
    parts.append(kernel_mean - linear_mean)
    parts.append(kernel_mean - _rival(kernel_mean))
    parts.append(linear_mean - _rival(linear_mean))

    sorted_mean = np.sort(mean, axis=1)
    gap = sorted_mean[:, 3] - sorted_mean[:, 2]
    parts.append(np.broadcast_to(gap[:, None], (n, 4)))

    for j in range(4):
        parts.append(np.broadcast_to(mean[:, j, None], (n, 4)))

    duel = np.zeros((n, 4, 4), dtype=np.float32)
    for j, (a, b) in enumerate(_PAIRS):
        duel[:, a, b] = pair[:, j]
        duel[:, b, a] = -pair[:, j]

    rival_id = np.argsort(mean, axis=1)[:, ::-1]
    row = np.arange(n)
    for rank in range(2):
        parts.append(duel[row, :, rival_id[:, rank]])

    parts.append(duel.min(axis=2))
    parts.append(duel.max(axis=2))
    parts.append((duel > 0).sum(axis=2).astype(np.float32))

    for j in range(auxiliary.shape[2]):
        a = auxiliary[:, :, j]
        parts.append(a)
        if j not in (5, 8, 19):
            parts.append(a - _rival(a))

    for j in range(lengths.shape[1]):
        parts.append(np.broadcast_to(lengths[:, j, None], (n, 4)))

    for k in range(4):
        indicator = np.zeros((n, 4), dtype=np.float32)
        indicator[:, k] = 1.0
        parts.append(indicator)

    return np.ascontiguousarray(
        np.stack(parts, axis=2).reshape(n * 4, -1),
        dtype=np.float32,
    )


def _pair_meta_features(scores, auxiliary, lengths, pair, row, p):
    a = _LEFT[p]
    b = _RIGHT[p]
    parts = []
    sa = scores[row, a]
    sb = scores[row, b]
    parts.extend((sa - sb, sa, sb))

    aa = auxiliary[row, a]
    ab = auxiliary[row, b]
    parts.append(aa - ab)
    retain = (0, 2, 3, 4, 6, 9, 10, 12, 14, 16, 17, 18)
    parts.append(aa[:, retain])
    parts.append(ab[:, retain])

    mean = scores[:, :, :8].mean(axis=2)
    ma = mean[row, a]
    mb = mean[row, b]
    other = mean[row].copy()
    idx = np.arange(len(row))
    other[idx, a] = -100.0
    other[idx, b] = -100.0
    outside = other.max(axis=1)

    extra = np.column_stack((
        pair[row, p],
        ma,
        mb,
        ma - mb,
        ma - outside,
        mb - outside,
        outside,
        (sa[:, :8] - sb[:, :8]).std(axis=1),
        (sa[:, :8] > sb[:, :8]).sum(axis=1),
        a,
        b,
        p,
    )).astype(np.float32)

    parts.extend((extra, lengths[row]))
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float32)


class Classifier:
    def __init__(self):
        self.views = []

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
                scores[valid, :, 9] = _linear_score(title[valid], model)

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

        if mode == "nb":
            fit_function = _fit_nb_linear
            score_function = _score_nb_linear
        else:
            fit_function = _fit_joint_linear
            score_function = _score_joint_linear

        for fold, (train, valid) in enumerate(folds):
            Xtr, Xva = X[train], X[valid]
            model = fit_function(Xtr, y[train], idf, C, seed + fold * 7)
            scores[valid, :, index] = score_function(Xva, model)
            del Xtr, Xva, model

        model = fit_function(X, y, idf, C, seed + 101)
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
            auxiliary[valid, :, 6:14] = _evidence_features(
                X[valid], title[valid], odds
            )

        self.evidence_vectorizer = vec
        self.odds = _fit_evidence(X, y)

    def _kernel_matrix(self, data, fitting):
        if fitting:
            self.kernel_views = [
                (
                    "stem", 0.51,
                    TfidfVectorizer(
                        analyzer=_kernel_words,
                        min_df=2,
                        max_df=0.13,
                        max_features=380000,
                        lowercase=False,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
                (
                    "word_text", 0.30,
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(4, 5),
                        min_df=5,
                        max_df=0.055,
                        max_features=270000,
                        lowercase=False,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
                (
                    "raw", 0.19,
                    TfidfVectorizer(
                        analyzer=_style_features,
                        min_df=3,
                        max_df=0.14,
                        max_features=175000,
                        lowercase=False,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                ),
            ]

        parts = []
        for key, weight, vec in self.kernel_views:
            if fitting:
                Z = _csr(vec.fit_transform(data[key]))
            else:
                Z = _csr(vec.transform(data[key]))
            Z.data *= np.float32(np.sqrt(weight))
            parts.append(Z)

        X = _csr(sparse.hstack(parts, format="csr", dtype=np.float32))
        del parts
        normalize(X, norm="l2", copy=False)
        return X

    def _fit_kernel_views(self, data, y, folds, seed, scores, auxiliary, pair):
        X = self._kernel_matrix(data, True)

        for f, (train, valid) in enumerate(folds):
            model = _pair_fit(X[train], y[train], seed + 11 * f)
            pair[valid] = _linear_score(X[valid], model)
            del model

        self.pair_model = _pair_fit(X, y, seed + 100)
        scores[:, :, 8] = _pair_summary(pair)

        with torch.inference_mode():
            self.alphas = _kernel_fit(X, y, folds, scores, auxiliary)

        self.kernel_inverted = _csr(X.T)
        del X

    def fit(self, X_train, y_train, seed):
        with _get_threadpool_controller().limit(limits=1):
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
        auxiliary = np.zeros((n, 4, 20), dtype=np.float32)
        pair = np.zeros((n, 6), dtype=np.float32)

        char_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            lowercase=False,
            min_df=4,
            max_df=0.65,
            max_features=680000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self._fit_standard(
            data, y, folds, seed + 200, scores, auxiliary,
            1, "text", char_vec, 4.0,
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

        style_vec = TfidfVectorizer(
            analyzer=_style_features,
            lowercase=False,
            min_df=3,
            max_df=0.48,
            max_features=340000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self._fit_standard(
            data, y, folds, seed + 1000, scores, auxiliary,
            5, "raw", style_vec, 2.8,
        )

        self._fit_evidence_view(data, y, folds, auxiliary)
        self._fit_kernel_views(
            data, y, folds, seed + 1200, scores, auxiliary, pair
        )

        lengths = data["lengths"]
        del data

        meta_X = _meta_features(scores, auxiliary, lengths, pair)
        meta_y = (y[:, None] == np.arange(4)[None, :]).astype(np.int32).ravel()

        self.meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.075,
            max_iter=175,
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

        row, p = np.nonzero(
            (y[:, None] == _LEFT[None, :])
            | (y[:, None] == _RIGHT[None, :])
        )
        pair_X = _pair_meta_features(
            scores, auxiliary, lengths, pair, row, p
        )
        pair_y = (y[row] == _LEFT[p]).astype(np.int32)

        self.pair_meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.065,
            max_iter=175,
            max_leaf_nodes=15,
            max_depth=5,
            min_samples_leaf=105,
            l2_regularization=7.0,
            max_bins=255,
            early_stopping=False,
            random_state=seed + 17,
        )
        self.pair_meta.fit(pair_X, pair_y)

    def _predict_block(self, X):
        data = _prepare(X)
        n = len(X)
        scores = np.zeros((n, 4, 10), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 20), dtype=np.float32)

        for mode, index, key, vec, model in self.views:
            Z = _csr(vec.transform(data[key]))

            if mode == "standard":
                scores[:, :, index] = _linear_score(Z, model)
                if index == 0:
                    title = _csr(vec.transform(data["titles"]))
                    scores[:, :, 9] = _linear_score(title, model)
                    auxiliary[:, :, :6] = _knn_features(
                        Z, self.inverted, self.neighbor_labels
                    )
                    del title
            elif mode == "nb":
                scores[:, :, index] = _score_nb_linear(Z, model)
            else:
                scores[:, :, index] = _score_joint_linear(Z, model)
            del Z

        Z = _csr(self.evidence_vectorizer.transform(data["words"]))
        title = _csr(self.evidence_vectorizer.transform(data["titles"]))
        auxiliary[:, :, 6:14] = _evidence_features(Z, title, self.odds)
        del Z, title

        K = self._kernel_matrix(data, False)
        pair = _linear_score(K, self.pair_model)
        scores[:, :, 8] = _pair_summary(pair)
        kernel_scores, kernel_neighbors = _kernel_predict(
            K, self.kernel_inverted, self.neighbor_labels, self.alphas
        )
        scores[:, :, 6:8] = kernel_scores
        auxiliary[:, :, 14:20] = kernel_neighbors
        del K, kernel_scores, kernel_neighbors

        lengths = data["lengths"]
        meta_X = _meta_features(scores, auxiliary, lengths, pair)
        logits = self.meta.decision_function(meta_X).reshape(n, 4)
        del meta_X

        row = np.repeat(np.arange(n), 6)
        p = np.tile(np.arange(6), n)
        pair_X = _pair_meta_features(
            scores, auxiliary, lengths, pair, row, p
        )
        duel = self.pair_meta.decision_function(pair_X).reshape(n, 6)
        duel = np.clip(duel, -12.0, 12.0)

        coupled = np.zeros((n, 4), dtype=np.float64)
        for j, (a, b) in enumerate(_PAIRS):
            coupled[:, a] -= np.logaddexp(0.0, -duel[:, j])
            coupled[:, b] -= np.logaddexp(0.0, duel[:, j])

        consensus = scores[:, :, :8].mean(axis=2)
        consensus -= consensus.mean(axis=1, keepdims=True)

        final = 0.58 * logits + 0.84 * coupled + 0.38 * consensus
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
