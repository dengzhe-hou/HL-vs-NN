import math
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier


_STOP = frozenset(
    "a an the and or but if then than so as at by for from in into of on to "
    "with without over under after before between through about against across "
    "is am are was were be been being has have had do does did will would "
    "could should can may might must that this these those it its he she his "
    "her they their them we our you your who what when where why how which "
    "not no more most some all other new also first last one two three said "
    "says say told up out off again there here only just now very time day "
    "days year years week monday tuesday wednesday thursday friday saturday "
    "sunday reuters associated press ap afp us".split()
)

_PUNCT = str.maketrans({
    c: " " for c in
    ".,;:!?()[]{}<>/\\|\"'`~^*=+_-&#@\t\n\r"
})

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", " "),
    ("&apos;", "'"),
    ("&#39;", "'"),
    ("#39;", "'"),
    ("&#146;", "'"),
    ("#146;", "'"),
    ("&lt;", " "),
    ("&gt;", " "),
    ("&nbsp;", " "),
    ("\\", " "),
    ("\u2019", "'"),
    ("\u2018", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2013", "-"),
    ("\u2014", "-"),
    ("\xa0", " "),
)


def _clean(s):
    for a, b in _REPLACEMENTS:
        if a in s:
            s = s.replace(a, b)
    return " ".join(s.split())


def _stem(w):
    n = len(w)
    if n > 6 and w.endswith("ies"):
        return w[:-3] + "y"
    if n > 6 and w.endswith("ing"):
        t = w[:-3]
        if len(t) > 3 and t[-1] == t[-2]:
            t = t[:-1]
        return t
    if n > 5 and w.endswith("ed"):
        t = w[:-2]
        if len(t) > 3 and t[-1] == t[-2]:
            t = t[:-1]
        return t
    if n > 5 and w.endswith(("ches", "shes", "xes", "zes")):
        return w[:-2]
    if n > 4 and w.endswith("s") and not w.endswith(
        ("ss", "us", "is", "ous")
    ):
        return w[:-1]
    return w


def _context_analyzer(s):
    raw = s.translate(_PUNCT).split()
    words = []
    positions = []
    names = []

    for i, token in enumerate(raw):
        if not token:
            continue

        if "$" in token:
            yield "currency"
            token = token.replace("$", "")
        if "%" in token:
            yield "percentage"
            token = token.replace("%", "")

        if not token:
            continue

        w = token.lower()

        if w.isdigit():
            if len(w) == 4 and w.startswith(("19", "20")):
                w = "yearnumber"
            elif len(w) <= 2:
                w = "smallnumber"
            else:
                w = "bignumber"
            yield "n:" + w
        elif len(w) < 2 or w in _STOP:
            continue
        else:
            if token[0].isupper():
                yield "p:" + w
                names.append((i, w))
                if token.isupper() and len(token) >= 2:
                    yield "a:" + w
            if any(c.isdigit() for c in w):
                yield "mixednumber"
            w = _stem(w)

        yield "w:" + w
        if i < 10:
            yield "w:" + w
            yield "t:" + w
            if i < 5:
                yield "w:" + w
        if i < 2:
            yield "lead:" + w

        words.append(w)
        positions.append(i)

    for j, w in enumerate(words):
        for k in range(max(0, j - 4), j):
            if positions[j] - positions[k] > 7:
                continue
            v = words[k]
            if v == w:
                continue
            if k == j - 1:
                yield "b:" + v + "_" + w
            if v < w:
                yield "s:" + v + "_" + w
            else:
                yield "s:" + w + "_" + v

    for j in range(1, len(names)):
        i, w = names[j]
        p, v = names[j - 1]
        if i - p <= 2:
            yield "e:" + v + "_" + w

    if "$" in s:
        yield "hasdollar"
    if "%" in s:
        yield "haspercent"
    if "://" in s or "www." in s.lower():
        yield "hasurl"
    if ":" in s[:45]:
        yield "titlecolon"
    if "?" in s[:80]:
        yield "titlequestion"


def _svm_fit(x, y, c, seed):
    model = LinearSVC(
        C=c,
        dual=True,
        loss="squared_hinge",
        tol=0.002,
        max_iter=1500,
        random_state=seed,
    )
    model.fit(x, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        np.asarray(model.intercept_, dtype=np.float32),
    )


def _linear_scores(x, model):
    coef, bias = model
    return np.asarray(x @ coef, dtype=np.float32) + bias


def _binary_counts(x, y):
    b = x.copy()
    b.data.fill(1.0)
    rows = np.arange(len(y), dtype=np.int32)
    targets = sparse.csr_matrix(
        (np.ones(len(y), dtype=np.float32), (rows, y)),
        shape=(len(y), 4),
    )
    counts = (b.T @ targets).toarray().astype(np.float32, copy=False)
    return counts


def _nb_parameters(counts, class_sizes):
    total = counts.sum(axis=1, keepdims=True)
    sizes = np.asarray(class_sizes, dtype=np.float32).reshape(1, 4)
    rest_sizes = sizes.sum() - sizes

    a = 1.0
    pos = (counts + a) / (sizes + 2.0 * a)
    neg = (total - counts + 3.0 * a) / (rest_sizes + 6.0 * a)
    ratio = np.log(pos / neg).astype(np.float32)

    reliability = np.sqrt(total / (total + 3.0))
    ratio *= reliability
    np.clip(ratio, -5.5, 5.5, out=ratio)

    weights = 0.25 + np.abs(ratio)
    return ratio, weights.astype(np.float32, copy=False)


def _weighted_matrix(x, weights):
    z = x.copy()
    z.data *= weights[z.indices]
    normalize(z, norm="l2", copy=False)
    return z


def _fit_nb_svm(x, y, weights, seed):
    models = []
    for c in range(4):
        z = _weighted_matrix(x, weights[:, c])
        models.append(
            _svm_fit(z, (y == c).astype(np.int32), 1.35, seed + c)
        )
        del z
    return models


def _nb_svm_scores(x, weights, models):
    result = np.empty((x.shape[0], 4), dtype=np.float32)
    for c in range(4):
        z = _weighted_matrix(x, weights[:, c])
        result[:, c] = _linear_scores(z, models[c]).ravel()
        del z
    return result


def _nb_scores(x, ratio):
    scores = np.asarray(x @ ratio, dtype=np.float32)
    b = x.copy()
    b.data.fill(1.0)
    raw = np.asarray(b @ ratio, dtype=np.float32)
    lengths = np.maximum(np.diff(b.indptr), 1).astype(np.float32)
    raw /= np.sqrt(lengths[:, None])
    return scores, raw


def _fit_pairs(x, y, seed):
    models = []
    for a in range(4):
        for b in range(a + 1, 4):
            idx = np.flatnonzero((y == a) | (y == b))
            model = _svm_fit(
                x[idx], (y[idx] == a).astype(np.int32),
                1.8, seed + 4 * a + b,
            )
            models.append((a, b, model))
    return models


def _pair_scores(x, models):
    out = np.zeros((x.shape[0], 4, 4), dtype=np.float32)
    for a, b, model in models:
        v = _linear_scores(x, model).ravel()
        out[:, a, b] = v
        out[:, b, a] = -v
    return out


def _neighbor_matrix(x, scale):
    z = x.copy()
    z.data *= scale[z.indices]
    z.eliminate_zeros()
    normalize(z, norm="l2", copy=False)
    z.sort_indices()
    return z


def _neighbor_scores(query, reference_t, labels, k=64):
    n = query.shape[0]
    output = np.zeros((n, 6, 4), dtype=np.float32)
    block_size = 128

    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        sim = (query[start:stop] @ reference_t).tocsr()
        for local in range(stop - start):
            left = sim.indptr[local]
            right = sim.indptr[local + 1]
            values = sim.data[left:right]
            indices = sim.indices[left:right]
            if values.size == 0:
                continue

            if values.size > k:
                threshold = np.partition(values, values.size - k)[-k]
                selected = np.flatnonzero(values >= threshold)
                v = values[selected]
                ids = indices[selected]
            else:
                v = values
                ids = indices

            order = np.lexsort((ids, -v))[:k]
            v = v[order].astype(np.float64)
            neighbor_labels = labels[ids[order]]
            row = output[start + local]

            for c in range(4):
                cv = v[neighbor_labels == c]
                if cv.size:
                    row[0, c] = cv[0]
                    row[1, c] = cv[:5].sum() / 5.0

            p = v ** 3
            row[2] = np.bincount(
                neighbor_labels, weights=p, minlength=4
            ) / max(p.sum(), 1e-12)

            p = np.exp(16.0 * (v - v[0]))
            row[3] = np.bincount(
                neighbor_labels, weights=p, minlength=4
            ) / p.sum()

            m = min(10, v.size)
            row[4] = np.bincount(
                neighbor_labels[:m], minlength=4
            ) / float(m)

            p = v / np.sqrt(np.arange(1, v.size + 1, dtype=np.float64))
            row[5] = np.bincount(
                neighbor_labels, weights=p, minlength=4
            ) / max(p.sum(), 1e-12)

        del sim
    return output


def _text_stats(texts):
    result = np.empty((len(texts), 8), dtype=np.float32)
    for i, s in enumerate(texts):
        words = s.split()
        n = max(len(words), 1)
        result[i, 0] = math.log1p(len(s))
        result[i, 1] = math.log1p(len(words))
        result[i, 2] = sum(w[0].isupper() for w in words) / n
        result[i, 3] = sum(w.isupper() for w in words) / n
        result[i, 4] = sum(c.isdigit() for c in s) / max(len(s), 1)
        result[i, 5] = float("$" in s)
        result[i, 6] = float("%" in s)
        result[i, 7] = float("(" in s[:90] and ")" in s[:100])
    return result


def _max_other(a):
    return np.maximum(
        np.maximum(np.roll(a, 1, axis=1), np.roll(a, 2, axis=1)),
        np.roll(a, 3, axis=1),
    )


def _meta_features(scores, pair, neighbors, stats):
    n = stats.shape[0]
    features = []

    def add(a):
        features.append(np.asarray(a, dtype=np.float32).reshape(-1))

    def add_global(a):
        add(np.broadcast_to(a[:, None], (n, 4)))

    def add_scores(a, full=True):
        rival = _max_other(a)
        add(a)
        add(a - rival)
        if full:
            add(rival)

    word, char, context, nbsvm, nb, raw_nb, title, body = scores

    committee = np.stack((word, char, context, nbsvm), axis=0)
    mean = committee.mean(axis=0)
    add_scores(mean)
    add(committee.std(axis=0))
    add(committee.min(axis=0))
    add(committee.max(axis=0))
    add((committee == committee.max(axis=2, keepdims=True)).sum(axis=0))

    for a in (word, char, context, nbsvm):
        add_scores(a)

    for a in (nb, raw_nb, title, body):
        add_scores(a, False)

    add(word - char)
    add(context - word)
    add(nbsvm - word)
    add(title - body)

    rival_scores = np.broadcast_to(mean[:, None, :], (n, 4, 4)).copy()
    diag = np.arange(4)
    rival_scores[:, diag, diag] = -np.inf
    rival_id = rival_scores.argmax(axis=2)
    matching = np.take_along_axis(pair, rival_id[:, :, None], axis=2)[:, :, 0]
    add(matching)
    add(pair.sum(axis=2) / 3.0)

    pair_min = pair.copy()
    pair_min[:, diag, diag] = np.inf
    add(pair_min.min(axis=2))
    add((pair > 0).sum(axis=2))

    for j in range(neighbors.shape[1]):
        a = neighbors[:, j, :]
        add_scores(a, j < 3)

    add_global(neighbors[:, 0, :].max(axis=1))
    add_global(neighbors[:, 1, :].sum(axis=1))
    add_global(np.sort(mean, axis=1)[:, -1] - np.sort(mean, axis=1)[:, -2])

    for c in range(4):
        add(np.broadcast_to((diag == c)[None, :], (n, 4)))
        add(rival_id == c)

    for j in range(stats.shape[1]):
        add_global(stats[:, j])

    return np.ascontiguousarray(np.column_stack(features), dtype=np.float32)


class Classifier:
    def fit(self, X_train, y_train, seed):
        y = np.asarray(y_train, dtype=np.int32).reshape(-1)
        texts = [_clean(s) for s in X_train]
        n = len(texts)
        seed = int(seed)

        folds = list(
            StratifiedKFold(
                n_splits=5, shuffle=True, random_state=seed
            ).split(np.zeros(n, dtype=np.int8), y)
        )

        scores = [np.empty((n, 4), dtype=np.float32) for _ in range(8)]
        pair = np.empty((n, 4, 4), dtype=np.float32)
        neighbors = np.empty((n, 6, 4), dtype=np.float32)
        stats = _text_stats(texts)

        self.word_vec = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.65,
            max_features=650000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        x = self.word_vec.fit_transform(texts).tocsr()
        x.sort_indices()

        title = self.word_vec.transform(
            " ".join(s.split()[:10]) for s in texts
        ).tocsr()
        body = self.word_vec.transform(
            " ".join(s.split()[10:]) for s in texts
        ).tocsr()
        title.sort_indices()
        body.sort_indices()

        counts = _binary_counts(x, y)
        totals = counts.sum(axis=1)
        idf = self.word_vec.idf_.astype(np.float32, copy=False)
        self.neighbor_scale = np.where(
            (totals >= 2) & (totals <= max(100, int(0.035 * n))),
            np.power(idf, -0.22),
            0.0,
        ).astype(np.float32)

        nx = _neighbor_matrix(x, self.neighbor_scale)

        for fold, (tr, va) in enumerate(folds):
            fs = seed + 97 * fold
            xt = x[tr]
            xv = x[va]
            yt = y[tr]

            word_model = _svm_fit(xt, yt, 2.0, fs)
            scores[0][va] = _linear_scores(xv, word_model)
            scores[6][va] = _linear_scores(title[va], word_model)
            scores[7][va] = _linear_scores(body[va], word_model)
            del word_model

            pair_models = _fit_pairs(xt, yt, fs + 11)
            pair[va] = _pair_scores(xv, pair_models)
            del pair_models

            fold_counts = counts - _binary_counts(xv, y[va])
            ratio, weights = _nb_parameters(
                fold_counts, np.bincount(yt, minlength=4)
            )
            del fold_counts

            scores[4][va], scores[5][va] = _nb_scores(xv, ratio)
            nb_models = _fit_nb_svm(xt, yt, weights, fs + 29)
            scores[3][va] = _nb_svm_scores(xv, weights, nb_models)
            del nb_models, ratio, weights, xt, xv

            ref = nx[tr].T.tocsr()
            neighbors[va] = _neighbor_scores(nx[va], ref, yt)
            del ref

        del title, body

        self.word_model = _svm_fit(x, y, 2.0, seed)
        self.pair_models = _fit_pairs(x, y, seed + 11)
        self.nb_ratio, self.nb_weights = _nb_parameters(
            counts, np.bincount(y, minlength=4)
        )
        del counts, totals
        self.nb_models = _fit_nb_svm(
            x, y, self.nb_weights, seed + 29
        )
        self.reference_t = nx.T.tocsr()
        self.reference_labels = y.copy()
        del nx, x

        self.context_vec = TfidfVectorizer(
            analyzer=_context_analyzer,
            lowercase=False,
            min_df=3,
            max_df=0.60,
            max_features=600000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        x = self.context_vec.fit_transform(texts).tocsr()
        x.sort_indices()
        for fold, (tr, va) in enumerate(folds):
            model = _svm_fit(x[tr], y[tr], 1.9, seed + 97 * fold + 43)
            scores[2][va] = _linear_scores(x[va], model)
            del model
        self.context_model = _svm_fit(x, y, 1.9, seed + 43)
        del x

        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=4,
            max_df=0.75,
            max_features=450000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        x = self.char_vec.fit_transform(texts).tocsr()
        x.sort_indices()
        for fold, (tr, va) in enumerate(folds):
            model = _svm_fit(x[tr], y[tr], 2.8, seed + 97 * fold + 59)
            scores[1][va] = _linear_scores(x[va], model)
            del model
        self.char_model = _svm_fit(x, y, 2.8, seed + 59)
        del x, texts

        meta_x = _meta_features(scores, pair, neighbors, stats)
        meta_y = (y[:, None] == np.arange(4)[None, :]).reshape(-1)
        del scores, pair, neighbors, stats

        self.stacker = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.065,
            max_iter=180,
            max_leaf_nodes=15,
            max_depth=6,
            min_samples_leaf=110,
            l2_regularization=3.0,
            max_bins=255,
            early_stopping=False,
            random_state=seed,
        )
        self.stacker.fit(meta_x, meta_y)
        return self

    def _predict_block(self, texts):
        x = self.word_vec.transform(texts).tocsr()
        x.sort_indices()
        word = _linear_scores(x, self.word_model)
        pair = _pair_scores(x, self.pair_models)

        nb, raw_nb = _nb_scores(x, self.nb_ratio)
        nbsvm = _nb_svm_scores(x, self.nb_weights, self.nb_models)

        nx = _neighbor_matrix(x, self.neighbor_scale)
        neighbors = _neighbor_scores(
            nx, self.reference_t, self.reference_labels
        )

        tx = self.word_vec.transform(
            " ".join(s.split()[:10]) for s in texts
        ).tocsr()
        tx.sort_indices()
        title = _linear_scores(tx, self.word_model)

        bx = self.word_vec.transform(
            " ".join(s.split()[10:]) for s in texts
        ).tocsr()
        bx.sort_indices()
        body = _linear_scores(bx, self.word_model)

        cx = self.context_vec.transform(texts).tocsr()
        cx.sort_indices()
        context = _linear_scores(cx, self.context_model)

        hx = self.char_vec.transform(texts).tocsr()
        hx.sort_indices()
        char = _linear_scores(hx, self.char_model)

        scores = (word, char, context, nbsvm, nb, raw_nb, title, body)
        features = _meta_features(
            scores, pair, neighbors, _text_stats(texts)
        )
        logits = self.stacker.decision_function(features).reshape(-1, 4)
        return np.argmax(logits, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        output = np.empty(n, dtype=np.int64)
        for start in range(0, n, 512):
            stop = min(start + 512, n)
            texts = [_clean(s) for s in X[start:stop]]
            output[start:stop] = self._predict_block(texts)
        return output
