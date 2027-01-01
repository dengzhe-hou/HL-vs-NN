import numpy as np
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
)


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
    words, title_length = doc
    stems = [_stem(w) for w in words]
    n = len(stems)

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


def _prepare(X):
    texts = []
    words = []
    titles = []
    stem_docs = []
    word_texts = []
    lengths = np.empty((len(X), 5), dtype=np.float32)

    for i, original in enumerate(X):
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

        texts.append(s)
        words.append(toks)
        titles.append(toks[:nt])
        stem_docs.append((toks, nt))
        word_texts.append(" ".join(toks))

        lengths[i, 0] = np.log1p(len(toks))
        lengths[i, 1] = np.log1p(len(s))
        lengths[i, 2] = nt
        lengths[i, 3] = sum(w[0].isdigit() for w in toks)
        lengths[i, 4] = sum(w in ("$", "£", "€", "¥", "%") for w in toks)

    return {
        "text": texts,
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
        tol=0.0007,
        max_iter=1800,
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
    prior = (counts.sum(axis=0, keepdims=True) + 1.0)
    prior /= prior.sum()

    posterior = (counts + 5.0 * prior) / (total + 5.0)
    ratio = np.log(posterior / prior)
    separation = np.sqrt(
        np.sum(posterior * ratio * ratio, axis=1)
    )
    weights = (0.28 + np.minimum(separation, 1.65)) * idf ** 0.60
    return np.asarray(weights, dtype=np.float32)


def _nb_weights(counts, idf, k):
    pos = counts[:, k]
    neg = counts.sum(axis=1) - pos

    pos_mass = float(pos.sum())
    neg_mass = float(neg.sum())
    scale = (pos_mass + 1.0) / (neg_mass + 1.0)

    ratio = np.log((pos + 0.75) / (neg * scale + 0.75))
    magnitude = np.minimum(np.abs(ratio), 3.8)
    weights = (0.24 + magnitude) * idf ** 0.48
    return np.asarray(weights, dtype=np.float32)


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
    counts = _class_counts(X, y)
    weights = _joint_weights(counts, idf)
    Z = _scale(X, weights)
    model = _linear_fit(Z, y, C, seed)
    return weights, model


def _score_joint_linear(X, model):
    weights, linear = model
    Z = _scale(X, weights)
    return _linear_score(Z, linear)


def _knn_features(query, inverted, labels):
    n = query.shape[0]
    output = np.zeros((n, 4, 6), dtype=np.float32)

    for start in range(0, n, 128):
        stop = min(start + 128, n)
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

            classes = labels[indices]
            values = values.astype(np.float64, copy=False)
            v2 = values * values
            v4 = v2 * v2
            v8 = v4 * v4

            votes2 = np.bincount(classes, weights=v2, minlength=4)
            votes4 = np.bincount(classes, weights=v4, minlength=4)
            votes8 = np.bincount(classes, weights=v8, minlength=4)

            dest = output[start + row]
            dest[:, 0] = votes2 / (votes2.sum() + 1e-12)
            dest[:, 1] = votes4 / (votes4.sum() + 1e-12)
            dest[:, 2] = votes8 / (votes8.sum() + 1e-16)

            for k in range(4):
                v = values[classes == k]
                if len(v):
                    dest[k, 3] = v.max()
                    if len(v) > 3:
                        v = np.partition(v, len(v) - 3)[-3:]
                    dest[k, 4] = v.sum() / 3.0

            dest[:, 5] = values.max()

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
        block = X[start:stop]
        lens = np.diff(block.indptr)
        valid = np.flatnonzero(lens)

        if len(valid):
            vals = positive[block.indices]
            offsets = block.indptr[valid]
            out[start + valid, :, 6] = np.maximum.reduceat(
                vals, offsets, axis=0
            )

        block = title[start:stop]
        lens = np.diff(block.indptr)
        valid = np.flatnonzero(lens)

        if len(valid):
            vals = positive[block.indices]
            offsets = block.indptr[valid]
            out[start + valid, :, 7] = np.maximum.reduceat(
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


def _meta_features(scores, auxiliary, lengths):
    n = len(scores)
    parts = []

    for j in range(scores.shape[2]):
        s = scores[:, :, j]
        parts.append(s)
        parts.append(s - _rival(s))
        parts.append(s - s.mean(axis=1, keepdims=True))

    main = scores[:, :, :5]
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

    sorted_mean = np.sort(mean, axis=1)
    gap = sorted_mean[:, 3] - sorted_mean[:, 2]
    parts.append(np.broadcast_to(gap[:, None], (n, 4)))

    for j in range(4):
        parts.append(np.broadcast_to(mean[:, j, None], (n, 4)))

    for j in range(auxiliary.shape[2]):
        a = auxiliary[:, :, j]
        parts.append(a)
        if j in (0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 12, 13):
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
                scores[valid, :, 5] = _linear_score(title[valid], model)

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
            Xtr = X[train]
            Xva = X[valid]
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
            auxiliary[valid, :, 6:] = _evidence_features(
                X[valid], title[valid], odds
            )

        self.evidence_vectorizer = vec
        self.odds = _fit_evidence(X, y)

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
                n_splits=4,
                shuffle=True,
                random_state=seed,
            ).split(np.zeros(n, dtype=np.int8), y)
        )

        scores = np.zeros((n, 4, 6), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 14), dtype=np.float32)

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

        meta_X = _meta_features(scores, auxiliary, data["lengths"])
        meta_y = (y[:, None] == np.arange(4)[None, :]).astype(np.int32).ravel()

        self.meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.085,
            max_iter=155,
            max_leaf_nodes=19,
            max_depth=6,
            min_samples_leaf=105,
            l2_regularization=5.0,
            max_bins=255,
            early_stopping=False,
            random_state=seed,
        )
        self.meta.fit(meta_X, meta_y)

    def _predict_block(self, X):
        data = _prepare(X)
        n = len(X)

        scores = np.zeros((n, 4, 6), dtype=np.float32)
        auxiliary = np.zeros((n, 4, 14), dtype=np.float32)

        for mode, index, key, vec, model in self.views:
            Z = _csr(vec.transform(data[key]))

            if mode == "standard":
                scores[:, :, index] = _linear_score(Z, model)

                if index == 0:
                    title = _csr(vec.transform(data["titles"]))
                    scores[:, :, 5] = _linear_score(title, model)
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
        auxiliary[:, :, 6:] = _evidence_features(Z, title, self.odds)

        meta_X = _meta_features(scores, auxiliary, data["lengths"])
        logits = self.meta.decision_function(meta_X).reshape(n, 4)

        consensus = scores[:, :, :5].mean(axis=2)
        consensus -= consensus.mean(axis=1, keepdims=True)

        final = logits + 0.48 * consensus
        return np.argmax(final, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        result = np.empty(n, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            for start in range(0, n, 2048):
                stop = min(start + 2048, n)
                result[start:stop] = self._predict_block(X[start:stop])
        return result
