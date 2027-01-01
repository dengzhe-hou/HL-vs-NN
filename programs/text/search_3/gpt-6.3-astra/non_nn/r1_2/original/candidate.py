import math
import time
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_TOKENIZE = TfidfVectorizer(
    token_pattern=r"(?u)\b[^\W_]+\b"
).build_tokenizer()

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", " "),
    ("&apos;", "'"),
    ("&lt;", " "),
    ("&gt;", " "),
    ("&nbsp;", " "),
    ("#39;", "'"),
    ("#146;", "'"),
    ("#145;", "'"),
    ("#147;", " "),
    ("#148;", " "),
    ("#36;", " dollar "),
    ("#163;", " pound "),
    ("#151;", " "),
    ("#150;", " "),
    ("#160;", " "),
    ("#38;", " and "),
    ("#34;", " "),
    ("u.s.a.", " usa "),
    ("u.s.", " usa "),
    ("u.n.", " unitednations "),
    ("u.k.", " uk "),
    ("e.u.", " eu "),
    ("s&p", " spindex "),
    ("at&t", " att "),
    ("9/11", " september11 "),
    ("wi-fi", " wifi "),
    ("e-mail", " email "),
    ("'s ", " "),
    ("’s ", " "),
    ("%", " percent "),
    ("$", " dollar "),
    ("£", " pound "),
    ("€", " euro "),
)


def _clean(text):
    text = text.lower()
    for a, b in _REPLACEMENTS:
        if a in text:
            text = text.replace(a, b)
    return " ".join(_TOKENIZE(text))


def _stem(w):
    n = len(w)
    if w.isdigit():
        if n == 4 and (w.startswith("19") or w.startswith("20")):
            return w
        if n >= 3:
            return "number" + str(min(n, 6))
        return w
    if n <= 3:
        return w
    if n > 5 and w.endswith("ies") and not w.endswith(("eries", "ovies")):
        return w[:-3] + "y"
    if n > 5 and w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if n > 4 and w.endswith("s") and not w.endswith(
        ("ss", "us", "is", "ous", "ics", "news", "ens")
    ):
        w = w[:-1]
        n -= 1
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
    return w


def _stem_text(text):
    return " ".join(_stem(w) for w in text.split())


def _word_vectorizer(ngram_range, min_df, max_df, **kwargs):
    return TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        dtype=np.float32,
        sublinear_tf=True,
        **kwargs
    )


def _linear_model(x, y, seed, c):
    model = LinearSVC(
        C=c,
        dual=True,
        loss="squared_hinge",
        tol=0.003,
        max_iter=250,
        intercept_scaling=0.12,
        random_state=seed,
    )
    model.fit(x, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        np.asarray(model.intercept_, dtype=np.float32),
    )


def _class_counts(x, y):
    d = x.shape[1]
    counts = np.empty((d, 4), dtype=np.float32)
    for k in range(4):
        counts[:, k] = np.bincount(x[y == k].indices, minlength=d)
    return counts


def _scale_rows(x, weights):
    x.data *= weights[x.indices]
    return normalize(x, norm="l2", copy=False)


def _sparse_scores(x, coef, intercept):
    return x.data @ coef[x.indices] + intercept


class _WordModels:
    def fit(self, texts, y, seed):
        self.vec = _word_vectorizer(
            (1, 3), 2, 0.75, norm=None, use_idf=False
        )
        x = self.vec.fit_transform(texts).tocsr()
        x.sort_indices()
        n, d = x.shape
        counts = _class_counts(x, y)
        df = counts.sum(axis=1)
        self.idf = (
            np.log((n + 1.0) / (df + 1.0)) + 1.0
        ).astype(np.float32)

        base = _scale_rows(x.copy(), self.idf)
        self.coef, self.intercept = _linear_model(base, y, seed, 2.1)
        del base

        self.nb_weights = np.empty((d, 4), dtype=np.float32)
        self.nb_coef = np.empty((d, 4), dtype=np.float32)
        self.nb_intercept = np.empty(4, dtype=np.float32)
        idf_part = self.idf ** np.float32(0.55)
        sizes = np.bincount(y, minlength=4).astype(np.float64)
        for k in range(4):
            pos = counts[:, k]
            neg = df - pos
            ratio = (n - sizes[k]) / sizes[k]
            log_ratio = np.log(
                (pos + 1.5) / (neg / ratio + 1.5)
            )
            weight = idf_part * (
                0.38 + np.minimum(np.abs(log_ratio), 4.0) ** 0.86
            )
            weight = weight.astype(np.float32)
            self.nb_weights[:, k] = weight
            current = _scale_rows(x.copy(), weight)
            coef, intercept = _linear_model(
                current, (y == k).astype(np.int32), seed + k + 1, 1.25
            )
            self.nb_coef[:, k] = coef[:, 0]
            self.nb_intercept[k] = intercept[0]
            del current
        return self

    def scores(self, text):
        row = self.vec.transform([text]).tocsr()
        idx = row.indices
        values = row.data
        base_values = values * self.idf[idx]
        base_values /= max(float(np.linalg.norm(base_values)), 1e-12)
        base = base_values @ self.coef[idx] + self.intercept
        nb_values = values[:, None] * self.nb_weights[idx]
        norms = np.sqrt(np.sum(nb_values * nb_values, axis=0))
        nb_values /= np.maximum(norms, 1e-12)
        nb = np.sum(nb_values * self.nb_coef[idx], axis=0)
        nb += self.nb_intercept
        return base, nb


class _CharModel:
    def fit(self, texts, y, seed):
        self.vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            lowercase=False,
            min_df=4,
            max_df=0.16,
            sublinear_tf=True,
            dtype=np.float32,
        )
        x = self.vec.fit_transform(texts).tocsr()
        self.coef, self.intercept = _linear_model(x, y, seed, 2.5)
        return self

    def scores(self, text):
        row = self.vec.transform([text]).tocsr()
        return _sparse_scores(row, self.coef, self.intercept)


class _KernelFeatures:
    def __init__(self, supervised):
        self.supervised = supervised

    def _channels(self):
        if self.supervised:
            return [
                (
                    _word_vectorizer(
                        (1, 1), 2, 0.14, use_idf=False, norm=None
                    ),
                    0.48,
                    True,
                ),
                (
                    _word_vectorizer(
                        (2, 2), 2, 0.065, use_idf=False, norm=None
                    ),
                    0.20,
                    True,
                ),
                (
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 4),
                        min_df=4,
                        max_df=0.035,
                        lowercase=False,
                        use_idf=False,
                        norm=None,
                        sublinear_tf=True,
                        dtype=np.float32,
                    ),
                    0.32,
                    False,
                ),
            ]
        return [
            (
                _word_vectorizer(
                    (1, 1), 2, 0.12, use_idf=False, norm=None
                ),
                0.44,
                False,
            ),
            (
                _word_vectorizer(
                    (2, 2), 2, 0.08, use_idf=False, norm=None
                ),
                0.22,
                False,
            ),
            (
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(4, 5),
                    min_df=3,
                    max_df=0.045,
                    lowercase=False,
                    use_idf=False,
                    norm=None,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
                0.34,
                False,
            ),
        ]

    def fit_transform(self, texts, stemmed, y):
        self.channels = []
        parts = []
        n = len(texts)
        for vec, mixture, use_stems in self._channels():
            x = vec.fit_transform(stemmed if use_stems else texts).tocsr()
            x.sort_indices()
            if self.supervised:
                counts = _class_counts(x, y)
                df = counts.sum(axis=1)
                prior = np.bincount(y, minlength=4).astype(np.float32) / n
                posterior = (counts + 10.0 * prior) / (df[:, None] + 10.0)
                separation = np.sqrt(
                    np.sum((posterior - prior) ** 2, axis=1)
                )
                idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
                weights = (
                    idf ** 0.66 * (0.24 + separation)
                ).astype(np.float32)
                del counts, posterior, separation
            else:
                df = np.bincount(
                    x.indices, minlength=x.shape[1]
                ).astype(np.float32)
                weights = (
                    (np.log((n + 1.0) / (df + 1.0)) + 1.0) ** 0.86
                ).astype(np.float32)

            x = _scale_rows(x, weights)
            scale = np.float32(math.sqrt(mixture))
            x.data *= scale
            parts.append(x)
            self.channels.append((vec, weights, scale, use_stems))

        result = sp.hstack(parts, format="csr", dtype=np.float32)
        result.sort_indices()
        return result

    def transform_one(self, text, stemmed):
        parts = []
        for vec, weights, scale, use_stems in self.channels:
            row = vec.transform([stemmed if use_stems else text]).tocsr()
            row = _scale_rows(row, weights)
            row.data *= scale
            parts.append(row)
        return sp.hstack(parts, format="csr", dtype=np.float32)


def _make_gram(x, postings, device, polynomial, regularizer, bias):
    n = x.shape[0]
    gram = torch.empty((n, n), device=device, dtype=torch.float16)
    a, b, c = polynomial
    block = min(768, max(64, 48000000 // max(n, 1)))
    for start in range(0, n, block):
        end = min(n, start + block)
        sparse_block = x[start:end] @ postings
        dense = sparse_block.toarray()
        del sparse_block
        z = torch.from_numpy(dense).to(device)
        transformed = z.mul(c).add_(b).mul_(z).add_(a).mul_(z)
        transformed.add_(bias)
        transformed[:, start:end].diagonal().add_(regularizer)
        gram[start:end].copy_(transformed)
        del transformed, z, dense
    return gram


def _dual_svm(gram, y, seed, max_epochs, deadline):
    device = gram.device
    n = len(y)
    labels = torch.as_tensor(y, device=device, dtype=torch.long)
    targets = torch.full((n, 4), -1.0, dtype=torch.float32, device=device)
    targets.scatter_(1, labels[:, None], 1.0)
    lower = torch.where(targets > 0, 0.0, -1.0e6)
    upper = torch.where(targets > 0, 1.0e6, 0.0)
    alpha = torch.zeros_like(targets)
    residual = targets + 0.55
    inv_diag = gram.diagonal().float().reciprocal().reshape(-1, 1)
    rng = np.random.RandomState(seed)
    active = np.arange(n, dtype=np.int64)

    for epoch in range(max_epochs):
        rng.shuffle(active)
        for i in active.tolist():
            old = alpha[i]
            updated = torch.addcmul(old, residual[i], inv_diag[i])
            updated.clamp_(min=lower[i], max=upper[i])
            delta = updated.sub(old)
            old.copy_(updated)
            residual.addcmul_(
                gram[i].float().view(-1, 1), delta.view(1, 4), value=-1.0
            )

        candidate = torch.addcmul(alpha, residual, inv_diag)
        candidate.clamp_(min=lower, max=upper)
        violations = (candidate - alpha).abs().amax(dim=1)
        largest = float(violations.max().item())

        if epoch >= 4 and largest < 0.0025:
            break
        if time.monotonic() >= deadline:
            break

        if epoch < 2 or (epoch + 1) % 5 == 0:
            active = np.arange(n, dtype=np.int64)
        else:
            threshold = min(0.001, max(0.0001, largest * 0.002))
            active = torch.nonzero(
                violations > threshold, as_tuple=False
            ).flatten().cpu().numpy()

    return alpha.cpu().numpy().copy()


class _KernelModel:
    def __init__(self, supervised):
        self.features = _KernelFeatures(supervised)
        self.supervised = supervised
        self.bias = 0.004
        if supervised:
            self.polynomial = (0.62, 0.30, 0.08)
            self.regularizer = 0.22
        else:
            self.polynomial = (0.55, 0.34, 0.11)
            self.regularizer = 0.18

    def fit(self, texts, stemmed, y, seed, device, deadline):
        x = self.features.fit_transform(texts, stemmed, y)
        self.postings = x.T.tocsr()
        self.postings.sort_indices()

        gram = _make_gram(
            x,
            self.postings,
            device,
            self.polynomial,
            self.regularizer,
            self.bias,
        )
        del x
        self.alpha = _dual_svm(gram, y, seed, 30, deadline)
        del gram
        if device.type == "cuda":
            torch.cuda.empty_cache()

        self.intercept = (
            self.bias * self.alpha.sum(axis=0, dtype=np.float64) - 0.55
        ).astype(np.float32)
        return self

    def scores(self, text, stemmed):
        row = self.features.transform_one(text, stemmed)
        similarities = row @ self.postings
        values = similarities.data
        a, b, c = self.polynomial
        kernel = ((c * values + b) * values + a) * values
        return kernel @ self.alpha[similarities.indices] + self.intercept


class Classifier:
    def __init__(self):
        self.word = None
        self.char = None
        self.kernels = []

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int32)
        texts = [_clean(text) for text in X_train]
        stemmed = [_stem_text(text) for text in texts]

        self.word = _WordModels().fit(texts, y, seed)
        self.char = _CharModel().fit(texts, y, seed + 11)
        self.kernels = []

        if torch.cuda.is_available():
            device = torch.device("cuda")
            required = 2 * len(y) * len(y) + 2 * 1024 ** 3
            available, total = torch.cuda.mem_get_info(device)
            if required + 4 * 1024 ** 3 <= available:
                first_start = time.monotonic()
                first = _KernelModel(False).fit(
                    texts,
                    stemmed,
                    y,
                    seed + 23,
                    device,
                    started + 3000.0,
                )
                self.kernels.append(first)
                first_duration = time.monotonic() - first_start
                remaining = started + 4070.0 - time.monotonic()
                if remaining > max(350.0, first_duration * 1.25):
                    second = _KernelModel(True).fit(
                        texts,
                        stemmed,
                        y,
                        seed + 37,
                        device,
                        started + 4070.0,
                    )
                    self.kernels.append(second)
        elif len(y) <= 6000:
            first = _KernelModel(False).fit(
                texts,
                stemmed,
                y,
                seed + 23,
                torch.device("cpu"),
                started + 3900.0,
            )
            self.kernels.append(first)

        return self

    def _predict_one(self, raw):
        text = _clean(raw)
        base, nb = self.word.scores(text)
        char = self.char.scores(text)

        if not self.kernels:
            scores = 0.40 * base + 0.30 * nb + 0.30 * char
        else:
            stemmed = _stem_text(text)
            first = self.kernels[0].scores(text, stemmed)
            if len(self.kernels) == 1:
                scores = (
                    0.23 * base
                    + 0.20 * nb
                    + 0.19 * char
                    + 0.38 * first
                )
            else:
                second = self.kernels[1].scores(text, stemmed)
                scores = (
                    0.19 * base
                    + 0.16 * nb
                    + 0.16 * char
                    + 0.28 * first
                    + 0.21 * second
                )
        return int(np.argmax(scores))

    def predict(self, X):
        return np.fromiter(
            (self._predict_one(text) for text in X),
            dtype=np.int64,
            count=len(X),
        )
