import math
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_TOKENIZE = CountVectorizer(
    token_pattern=r"(?u)\b\w+\b"
).build_tokenizer()

_STOP = frozenset(
    "a an the and or but if of to in on at for from with by as is are was "
    "were be been being has have had having do does did that this these "
    "those it its their they them he she his her we our you your who whom "
    "which what when where how why will would could should can may might "
    "than then there here into out up down over about after before between "
    "through during under such so not no also only more most some any all "
    "other new said says say first last one two just now".split()
)

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", " "),
    ("&apos;", "'"),
    ("&lt;", " "),
    ("&gt;", " "),
    ("&nbsp;", " "),
    ("&#39;", "'"),
    ("#39;", "'"),
    ("&#34;", " "),
    ("#34;", " "),
    ("&#36;", " $ "),
    ("#36;", " $ "),
    ("#151;", " "),
    ("#150;", " "),
    ("#133;", " "),
    ("#145;", "'"),
    ("#146;", "'"),
    ("#147;", " "),
    ("#148;", " "),
    ("’", "'"),
    ("‘", "'"),
    ("u.s.a.", " usa "),
    ("u.s.", " usa "),
    ("u.n.", " unitednations "),
    ("u.k.", " uk "),
    ("e.u.", " europeanunion "),
    ("'s ", " "),
    ("n't ", " not "),
    ("'re ", " are "),
    ("'ve ", " have "),
    ("'ll ", " will "),
    ("$", " dollar "),
    ("%", " percent "),
    ("€", " euro "),
    ("£", " pound "),
    ("&", " and "),
)


def _clean(document):
    s = document.lower() + " "
    for old, new in _REPLACEMENTS:
        if old in s:
            s = s.replace(old, new)
    tokens = _TOKENIZE(s)
    result = []
    for t in tokens:
        if t.isdigit() and len(t) >= 3:
            if len(t) == 4 and "1900" <= t <= "2099":
                result.append(t)
            else:
                result.append("number")
        elif len(t) > 1 or t.isdigit() or t in ("a", "i"):
            result.append(t)
    return " ".join(result)


def _content_words(s):
    return [w for w in s.split() if w not in _STOP and len(w) > 1]


def _context_features(s):
    words = s.split()
    content = [w for w in words if w not in _STOP and len(w) > 1]
    for w in content:
        yield w
    for w in content[:8]:
        yield "h:" + w
    for i in range(len(words) - 1):
        a = words[i]
        b = words[i + 1]
        if a not in _STOP or b not in _STOP:
            yield "b:" + a + " " + b
    for i, a in enumerate(content):
        for b in content[i + 1:i + 5]:
            if a < b:
                yield "p:" + a + " " + b
            elif b < a:
                yield "p:" + b + " " + a


def _document_frequency(x):
    return np.bincount(
        x.indices, minlength=x.shape[1]
    ).astype(np.float32)


def _tf_transform(x):
    x = x.tocsr()
    x.sort_indices()
    np.log(x.data, out=x.data)
    x.data += np.float32(1.0)
    return x


def _apply_idf(x, idf):
    x = _tf_transform(x)
    x.data *= idf[x.indices]
    return normalize(x, norm="l2", copy=False)


class _TextView:
    def __init__(self, power, **kwargs):
        self.vectorizer = CountVectorizer(dtype=np.float32, **kwargs)
        self.power = power

    def fit_transform(self, texts):
        x = self.vectorizer.fit_transform(texts).tocsr()
        df = _document_frequency(x)
        self.idf = np.log(
            np.float32(x.shape[0] + 1) / (df + np.float32(1.0))
        )
        self.idf += np.float32(1.0)
        if self.power != 1.0:
            np.power(self.idf, self.power, out=self.idf)
        return _apply_idf(x, self.idf), df

    def transform(self, texts):
        return _apply_idf(self.vectorizer.transform(texts), self.idf)


def _linear_fit(x, y, c, seed):
    model = LinearSVC(
        C=c,
        dual=True,
        tol=0.0015,
        max_iter=1000,
        random_state=seed,
        intercept_scaling=0.7,
    )
    model.fit(x, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        np.asarray(model.intercept_, dtype=np.float32),
    )


def _linear_ensemble(views, weights, y, split, c, seed):
    parts = []
    widths = []
    for x, w in zip(views, weights):
        widths.append(x.shape[1])
        parts.append(x * np.float32(math.sqrt(w)))
    joint = sp.hstack(parts, format="csr", dtype=np.float32)
    del parts
    joint.sort_indices()

    coef, bias = _linear_fit(joint[:split], y[:split], c, seed)
    validation = joint[split:] @ coef + bias
    del coef, bias

    coef, bias = _linear_fit(joint, y, c, seed)
    del joint

    result = []
    start = 0
    for width, w in zip(widths, weights):
        end = start + width
        result.append(
            np.ascontiguousarray(
                coef[start:end] * np.float32(math.sqrt(w))
            )
        )
        start = end
    return validation, result, bias


def _class_counts(x, y):
    counts = np.empty((x.shape[1], 4), dtype=np.float32)
    for k in range(4):
        subset = x[y == k]
        counts[:, k] = _document_frequency(subset)
        del subset
    return counts


def _ratio_models(x, y, seed, validation=None):
    counts = _class_counts(x, y)
    total = counts.sum(axis=1)
    sizes = np.bincount(y, minlength=4).astype(np.float32)
    n = np.float32(len(y))
    d = x.shape[1]
    coef = np.empty((d, 4), dtype=np.float32)
    norm_coef = np.empty((d, 4), dtype=np.float32)
    ratios = np.empty((d, 4), dtype=np.float32)
    bias = np.empty(4, dtype=np.float32)

    for k in range(4):
        pos = counts[:, k]
        neg = total - pos
        rate = sizes[k] / (n - sizes[k])
        ratio = np.log(
            (pos + np.float32(1.2)) /
            (neg * rate + np.float32(1.2))
        )
        np.clip(ratio, -3.8, 3.8, out=ratio)
        ratios[:, k] = ratio
        weight = np.sqrt(
            np.float32(0.12) + ratio * ratio
        ).astype(np.float32)

        weighted = x.copy()
        weighted.data *= weight[weighted.indices]
        normalize(weighted, norm="l2", copy=False)
        binary_y = (y == k).astype(np.int32)
        w, b = _linear_fit(weighted, binary_y, 2.5, seed + k)
        del weighted
        coef[:, k] = w[:, 0] * weight
        norm_coef[:, k] = weight * weight
        bias[k] = b[0]

    params = (coef, norm_coef, bias, ratios)
    if validation is not None:
        return _ratio_predict(validation, params)
    return params


def _ratio_predict(x, params):
    coef, norm_coef, bias, ratios = params
    scores = x @ coef
    squared = x.copy()
    np.square(squared.data, out=squared.data)
    norms = squared @ norm_coef
    np.maximum(norms, np.float32(1e-12), out=norms)
    np.sqrt(norms, out=norms)
    scores /= norms
    scores += bias
    evidence = x @ ratios
    lengths = np.asarray(x.sum(axis=1)).ravel()
    evidence /= np.sqrt(np.maximum(lengths, 1.0))[:, None]
    return scores, evidence


class _KernelSystem:
    def __init__(self, n):
        self.n = n
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.gpu = self.device.type == "cuda"
        self.bounds = np.linspace(0, n, 5, dtype=np.int64).tolist()
        self.blocks = {}
        for i in range(4):
            rows = self.bounds[i + 1] - self.bounds[i]
            for j in range(i + 1):
                cols = self.bounds[j + 1] - self.bounds[j]
                self.blocks[i, j] = torch.zeros(
                    (rows, cols), device=self.device, dtype=torch.float32
                )

    def add_view(self, x, df, weight, head_limit):
        n, d = x.shape
        if self.gpu:
            head_size = min(
                head_limit, int(np.count_nonzero(df >= 35)), d
            )
        else:
            head_size = 0

        if head_size:
            head_ids = np.argpartition(
                df, d - head_size
            )[d - head_size:]
            head_ids = head_ids[np.argsort(-df[head_ids])]
            mask = np.ones(d, dtype=bool)
            mask[head_ids] = False
            head_sparse = x[:, head_ids].tocsr()
            tail = x[:, mask].tocsr()
            dense = torch.empty(
                (n, head_size),
                device=self.device,
                dtype=torch.float16,
            )
            for a in range(0, n, 768):
                b = min(n, a + 768)
                buf = head_sparse[a:b].toarray()
                dense[a:b].copy_(torch.from_numpy(buf))
            del head_sparse, buf, mask, head_ids
        else:
            dense = None
            tail = x

        tail.sort_indices()
        step = 1536 if self.gpu else 512
        for j in range(4):
            j0, j1 = self.bounds[j:j + 2]
            right = tail[j0:j1].T.tocsr()
            right.sort_indices()
            for i in range(j, 4):
                i0, i1 = self.bounds[i:i + 2]
                target = self.blocks[i, j]
                for a in range(i0, i1, step):
                    b = min(i1, a + step)
                    dst = target[a - i0:b - i0]
                    if dense is not None:
                        common = torch.mm(
                            dense[a:b], dense[j0:j1].T
                        )
                        dst.add_(common, alpha=weight)
                        del common
                    if tail.shape[1]:
                        rare = (tail[a:b] @ right).toarray()
                        rare_tensor = torch.from_numpy(rare).to(
                            self.device
                        )
                        dst.add_(rare_tensor, alpha=weight)
                        del rare_tensor, rare
            del right

        del dense, tail
        if self.gpu:
            torch.cuda.empty_cache()

    def solve(self, y):
        targets = np.eye(4, dtype=np.float32)[y]
        targets -= np.float32(0.25)
        rhs = []
        for i in range(4):
            a, b = self.bounds[i:i + 2]
            rhs.append(
                torch.from_numpy(targets[a:b].copy()).to(self.device)
            )

        for (i, j), block in self.blocks.items():
            block.mul_(0.66)
            block.addcmul_(
                block, block, value=0.34 / (0.66 * 0.66)
            )
            block.add_(0.018)
            if i == j:
                block.diagonal().add_(0.18)

        validation = None
        for k in range(4):
            if k == 3:
                validation = (
                    targets[self.bounds[3]:] -
                    rhs[3].cpu().numpy()
                ).copy()

            diag = self.blocks.pop((k, k))
            factor = torch.linalg.cholesky(diag)
            del diag
            self.blocks[k, k] = factor

            rhs[k] = torch.linalg.solve_triangular(
                factor, rhs[k], upper=False
            )
            for i in range(k + 1, 4):
                cross = self.blocks[i, k]
                torch.linalg.solve_triangular(
                    factor, cross.T, upper=False, out=cross.T
                )
                rhs[i].addmm_(cross, rhs[k], alpha=-1.0)

            for i in range(k + 1, 4):
                left = self.blocks[i, k]
                for j in range(k + 1, i + 1):
                    self.blocks[i, j].addmm_(
                        left, self.blocks[j, k].T, alpha=-1.0
                    )

        for k in range(3, -1, -1):
            factor = self.blocks.pop((k, k))
            rhs[k] = torch.linalg.solve_triangular(
                factor.T, rhs[k], upper=True
            )
            del factor
            for i in range(k):
                cross = self.blocks.pop((k, i))
                rhs[i].addmm_(cross.T, rhs[k], alpha=-1.0)
                del cross

        alpha = torch.cat(rhs, dim=0).cpu().numpy().copy()
        del rhs
        if self.gpu:
            torch.cuda.empty_cache()
        return validation, alpha


def _center(x):
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=1, keepdims=True)


def _stack_features(predictions, scales):
    values = []
    for p, scale in zip(predictions, scales):
        z = _center(p) / scale
        values.append(z)
        for temperature in (1.4, 3.2):
            q = z * temperature
            q -= q.max(axis=1, keepdims=True)
            np.exp(q, out=q)
            q /= q.sum(axis=1, keepdims=True)
            values.append(q - 0.25)
    return np.concatenate(values, axis=1)


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(y_train))
        y = np.asarray(y_train, dtype=np.int32)[order]
        texts = [_clean(X_train[i]) for i in order]
        n = len(texts)

        kernel = _KernelSystem(n)
        split = kernel.bounds[3]
        self.kernel_weights = (0.43, 0.30, 0.27)

        self.views = [
            _TextView(
                0.80,
                analyzer=_content_words,
                min_df=2,
                lowercase=False,
            ),
            _TextView(
                1.0,
                analyzer="word",
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.80,
            ),
            _TextView(
                0.90,
                analyzer="char",
                lowercase=False,
                ngram_range=(3, 5),
                min_df=4,
                max_df=0.25,
            ),
        ]

        matrices = []
        for view, weight, head_limit in zip(
            self.views, self.kernel_weights, (8192, 16384, 24576)
        ):
            x, df = view.fit_transform(texts)
            kernel.add_view(x, df, weight, head_limit)
            matrices.append(x)
            del x, df

        kernel_val, self.alpha = kernel.solve(y)
        del kernel
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        word_val, word_coefs, self.word_bias = _linear_ensemble(
            matrices[:2], (0.36, 0.64), y, split, 2.0, seed
        )
        mixed_val, mixed_coefs, self.mixed_bias = _linear_ensemble(
            matrices, (0.17, 0.48, 0.35), y, split, 2.4, seed
        )

        self.linear_coefs = []
        for i, coef in enumerate(mixed_coefs):
            if i < 2:
                word_coef = word_coefs[i]
            else:
                word_coef = np.zeros_like(coef)
            self.linear_coefs.append(
                np.ascontiguousarray(
                    np.concatenate((word_coef, coef), axis=1)
                )
            )
        del mixed_coefs, word_coefs, word_coef, coef

        self.references = []
        for i in range(len(matrices)):
            x = matrices[i]
            reference = x.T.tocsr()
            reference.sort_indices()
            self.references.append(reference)
            matrices[i] = None
            del x, reference
        del matrices

        self.context = CountVectorizer(
            analyzer=_context_features,
            lowercase=False,
            dtype=np.float32,
            min_df=3,
        )
        context_x = _tf_transform(
            self.context.fit_transform(texts)
        )
        del texts

        ratio_val, evidence_val = _ratio_models(
            context_x[:split],
            y[:split],
            seed,
            validation=context_x[split:],
        )
        self.ratio_params = _ratio_models(context_x, y, seed)
        del context_x

        validation = [
            kernel_val,
            word_val,
            mixed_val,
            ratio_val,
            evidence_val,
        ]
        self.scales = [
            max(float(np.sqrt(np.mean(_center(p) ** 2))), 1e-6)
            for p in validation
        ]

        features = _stack_features(validation, self.scales)
        targets = np.eye(4, dtype=np.float64)[y[split:]] - 0.25
        self.stack_mean = features.mean(axis=0)
        self.stack_bias = targets.mean(axis=0)
        features -= self.stack_mean
        targets -= self.stack_bias
        gram = features.T @ features
        gram.flat[::gram.shape[0] + 1] += 12.0
        self.stack_coef = np.linalg.solve(
            gram, features.T @ targets
        )
        return self

    def _predict_chunk(self, texts):
        m = len(texts)
        linear = np.zeros((m, 8), dtype=np.float32)
        similarities = np.zeros(
            (m, self.alpha.shape[0]), dtype=np.float32
        )

        for view, reference, coef, weight in zip(
            self.views,
            self.references,
            self.linear_coefs,
            self.kernel_weights,
        ):
            x = view.transform(texts)
            linear += x @ coef
            dot = (x @ reference).toarray()
            dot *= np.float32(weight)
            similarities += dot
            del dot, x

        similarities *= (
            np.float32(0.66) +
            np.float32(0.34) * similarities
        )
        similarities += np.float32(0.018)
        kernel_scores = np.einsum(
            "ij,jk->ik",
            similarities,
            self.alpha,
            dtype=np.float64,
            optimize=False,
        )
        del similarities

        word_scores = linear[:, :4] + self.word_bias
        mixed_scores = linear[:, 4:] + self.mixed_bias

        context_x = _tf_transform(self.context.transform(texts))
        ratio_scores, evidence = _ratio_predict(
            context_x, self.ratio_params
        )

        features = _stack_features(
            [
                kernel_scores,
                word_scores,
                mixed_scores,
                ratio_scores,
                evidence,
            ],
            self.scales,
        )
        features -= self.stack_mean
        final = np.einsum(
            "ij,jk->ik",
            features,
            self.stack_coef,
            optimize=False,
        )
        final += self.stack_bias
        return np.argmax(final, axis=1).astype(np.int64)

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for a in range(0, len(X), 64):
            b = min(a + 64, len(X))
            texts = [_clean(s) for s in X[a:b]]
            result[a:b] = self._predict_chunk(texts)
        return result
