import math
import time
import numpy as np
import scipy.sparse as sp
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.parallel import _get_threadpool_controller


_PUNCT = ".,:;!?()[]{}\"'/-\\&$%#@+=|<>*"
_TRANSLATION = str.maketrans({c: " " + c + " " for c in _PUNCT})
_DIGITS = str.maketrans("0123456789", "0000000000")


def _context_features(text):
    tokens = text.translate(_TRANSLATION).split()
    words = []
    features = []
    previous = ""
    previous_lower = ""

    for i, token in enumerate(tokens):
        if len(token) == 1 and token in _PUNCT:
            if previous:
                features.append("p=" + previous_lower + token)
            continue

        lower = token.lower().translate(_DIGITS)
        position = len(words)
        words.append(lower)

        if position < 9:
            features.append("h=" + lower)
            if position < 4:
                features.append("f=" + lower)
            if previous_lower:
                features.append("b=" + previous_lower + " " + lower)

        if token[0].isupper():
            features.append("c=" + token.translate(_DIGITS))
            if previous and previous[0].isupper():
                features.append("e=" + previous_lower + " " + lower)
        elif token[0].isdigit():
            features.append("n=" + lower)

        if i and tokens[i - 1] in ("(", "-", ":", "/", "$"):
            features.append("l=" + tokens[i - 1] + lower)

        if i + 1 < len(tokens) and tokens[i + 1] in (")", ":", "%", "-"):
            features.append("r=" + lower + tokens[i + 1])

        if len(lower) >= 5:
            features.append("s=" + lower[-4:])

        previous = token
        previous_lower = lower

    for word in words[-6:]:
        features.append("t=" + word)

    for i in range(2, len(words)):
        a = words[i - 2]
        b = words[i]
        if len(a) > 2 and len(b) > 2:
            features.append("g=" + a + " " + b)

    return features


def _style_features(text):
    tokens = text.translate(_TRANSLATION).split()
    shapes = []
    features = []
    words = 0
    caps = 0
    upper = 0
    digits = 0

    for i, token in enumerate(tokens):
        if len(token) == 1 and token in _PUNCT:
            shape = token
            features.append("pun=" + token)
            if words < 12:
                features.append("hp=" + token + str(min(words, 10)))
        else:
            words += 1
            if token[0].isdigit():
                shape = "D"
                digits += 1
            elif token.isupper():
                shape = "U" if len(token) > 1 else "I"
                upper += 1
                caps += 1
            elif token[0].isupper():
                shape = "C"
                caps += 1
            elif token.islower():
                shape = "w"
            else:
                shape = "M"

            if words <= 6:
                features.append("pos=" + str(words) + shape)
            if token.isupper() and 1 < len(token) <= 8:
                features.append("ac=" + token)

            if i and tokens[i - 1] == "(" and len(token) <= 18:
                features.append("par=" + token.lower())

            if i + 1 < len(tokens) and tokens[i + 1] == "-":
                features.append("dash=" + token.lower())

        shapes.append(shape)

    for k in (2, 3, 4):
        for i in range(len(shapes) - k + 1):
            gram = "".join(shapes[i:i + k])
            features.append(str(k) + gram)
            if i < 12:
                features.append("h" + str(k) + gram)

    if shapes:
        features.append("start=" + "".join(shapes[:5]))
        features.append("end=" + "".join(shapes[-4:]))

    features.append("len=" + str(min(15, words // 5)))
    features.append("caps=" + str(min(10, 10 * caps // max(words, 1))))
    features.append("upper=" + str(min(6, upper)))
    features.append("digits=" + str(min(6, digits)))

    for marker in (
        "  ", "\\", " - ", " -- ", "(", ")", "#39;", "&quot;",
        "&amp;", ":", "...", "http", "www.", "$", "%", "Reuters",
        "(AP)", "(AFP)", "(Reuters)", "AP -", "AFP -", "Reuters -",
        "PRNewswire", "Business Wire", "NewsFactor", "PC World",
        "USA TODAY", "Associated Press", "CNN", "BBC", "New York",
    ):
        if marker in text:
            features.append("mark=" + marker)

    return features


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")
        self.views = []
        self.linear_models = None
        self.kernel_models = []
        self.meta_models = []
        self.pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]

    @staticmethod
    def _clean(X):
        return [
            s.replace("&quot;", '"')
             .replace("&amp;", " and ")
             .replace("&lt;", " ")
             .replace("&gt;", " ")
             .replace("&#39;", "'")
             .replace("#39;", "'")
             .replace("&#36;", "$")
             .replace("#36;", "$")
             .replace("\\", " ")
             .replace("<br>", " ")
             .replace("<br />", " ")
            for s in X
        ]

    @staticmethod
    def _vectorizer(kind):
        common = dict(dtype=np.float32, sublinear_tf=True, norm="l2")
        if kind == 0:
            return TfidfVectorizer(
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w\w+\b",
                min_df=2,
                max_df=0.65,
                **common,
            )
        if kind == 1:
            return TfidfVectorizer(
                strip_accents="unicode",
                token_pattern=r"(?u)\b\w\w+\b",
                ngram_range=(2, 3),
                min_df=2,
                max_features=750000,
                **common,
            )
        if kind == 2:
            return TfidfVectorizer(
                analyzer="char_wb",
                strip_accents="unicode",
                ngram_range=(3, 5),
                min_df=5,
                max_features=420000,
                **common,
            )
        if kind == 3:
            return TfidfVectorizer(
                analyzer=_context_features,
                min_df=3,
                max_features=350000,
                **common,
            )
        return TfidfVectorizer(
            analyzer=_style_features,
            min_df=8,
            max_features=3072,
            **common,
        )

    @staticmethod
    def _reweight(x, factors):
        x = x.tocsr()
        x.sort_indices()
        if factors is not None:
            x.data *= factors[x.indices]
            normalize(x, norm="l2", copy=False)
        return x

    @staticmethod
    def _linear_features(word, phrase):
        x = sp.hstack(
            (word * np.float32(0.83), phrase * np.float32(0.55776)),
            format="csr",
            dtype=np.float32,
        )
        normalize(x, copy=False)
        x.sort_indices()
        return x

    @staticmethod
    def _fit_linear(x, y, seed):
        model = LinearSVC(
            C=1.5,
            dual=True,
            intercept_scaling=0.12,
            tol=0.0006,
            max_iter=1200,
            random_state=seed,
        )
        model.fit(x, y)
        w = model.coef_.astype(np.float32)
        b = model.intercept_.astype(np.float32)
        del model

        totals = np.bincount(
            x.indices, minlength=x.shape[1]
        ).astype(np.float32)

        nb_models = []
        for c in range(4):
            positive = y == c
            npos = int(positive.sum())
            nneg = len(y) - npos
            sub = x[positive]
            counts = np.bincount(
                sub.indices, minlength=x.shape[1]
            ).astype(np.float32)
            del sub

            ratio = np.log(
                (counts + np.float32(1.0))
                / (
                    (totals - counts) * np.float32(npos / nneg)
                    + np.float32(1.0)
                )
            )
            factor = np.float32(0.19) + np.minimum(
                np.abs(ratio), np.float32(4.5)
            )
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, copy=False)

            model = LinearSVC(
                C=0.9,
                dual=True,
                intercept_scaling=0.12,
                tol=0.0007,
                max_iter=1100,
                random_state=seed + 11 + c,
            )
            model.fit(z, positive.astype(np.int32))
            nb_models.append((
                factor,
                model.coef_[0].astype(np.float32),
                np.float32(model.intercept_[0]),
            ))
            del z, model, ratio, counts

        return w, b, nb_models

    @staticmethod
    def _linear_scores(x, models):
        w, b, nb_models = models
        ordinary = np.asarray(x @ w.T, dtype=np.float32)
        ordinary += b
        nb = np.empty((x.shape[0], 4), dtype=np.float32)

        for c, (factor, coef, intercept) in enumerate(nb_models):
            z = x.copy()
            z.data *= factor[z.indices]
            normalize(z, copy=False)
            nb[:, c] = np.asarray(z @ coef).ravel() + intercept

        return ordinary, nb

    @staticmethod
    def _fit_context_linear(x, y, seed):
        model = LinearSVC(
            C=1.15,
            dual=True,
            intercept_scaling=0.12,
            tol=0.0008,
            max_iter=1000,
            random_state=seed,
        )
        model.fit(x, y)
        return (
            model.coef_.astype(np.float32),
            model.intercept_.astype(np.float32),
        )

    @staticmethod
    def _context_scores(x, model):
        return np.asarray(x @ model[0].T, dtype=np.float32) + model[1]

    def _dense_head(self, x, ids):
        n = x.shape[0]
        head = torch.empty(
            (len(ids), n), dtype=torch.float16, device=self.device
        )
        xt = x.T.tocsr()
        for start in range(0, len(ids), 384):
            end = min(start + 384, len(ids))
            block = xt[ids[start:end]].toarray()
            head[start:end].copy_(torch.from_numpy(block))
            del block
        return head

    def _fit_latent(self, head):
        h, n = head.shape
        d = min(8192, h)
        rank = min(896, d)
        covariance = torch.zeros(
            (d, d), dtype=torch.float32, device=self.device
        )

        for start in range(0, n, 4096):
            a = head[:d, start:start + 4096].float()
            covariance.addmm_(a, a.T)
            del a

        values, vectors = torch.linalg.eigh(covariance)
        del covariance
        values = values[-rank:].clamp_min(1.0e-5)
        projection = vectors[:, -rank:].contiguous()
        projection.mul_(values.pow(-0.17).unsqueeze(0))
        del vectors, values

        latent = torch.empty(
            (n, rank), dtype=torch.float32, device=self.device
        )
        for start in range(0, n, 4096):
            end = min(start + 4096, n)
            a = head[:d, start:end].T.float()
            z = a @ projection
            z.div_(torch.linalg.vector_norm(
                z, dim=1, keepdim=True
            ).clamp_min_(1.0e-8))
            latent[start:end].copy_(z)
            del a, z

        self.projection = projection
        self.latent = latent
        self.latent_dim = d

    def _register_view(self, x, kind, vectorizer, factors):
        n, p = x.shape
        df = np.bincount(x.indices, minlength=p)
        limits = (10500, 4500, 17500, 5000, 3072)
        thresholds = (46, 85, 135, 55, 1)

        ids = np.flatnonzero(df >= thresholds[kind])
        ids = ids[np.argsort(-df[ids], kind="stable")]
        ids = ids[:limits[kind]].astype(np.int32)

        if kind == 0 and len(ids) < min(8192, p):
            ids = np.argsort(-df, kind="stable")[:min(10500, p)]
            ids = ids.astype(np.int32)

        lookup = np.full(p, -1, dtype=np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)

        head = self._dense_head(x, ids)
        if kind == 0:
            self._fit_latent(head)

        if len(ids) == p:
            postings = None
            tail = None
        else:
            tail = x.copy()
            tail.data[lookup[tail.indices] >= 0] = 0.0
            tail.eliminate_zeros()
            postings = tail.T.tocsr()
            postings.sort_indices()

        self.views.append(
            (vectorizer, factors, lookup, head, postings)
        )
        return head, tail, postings

    def _add_similarity(self, gram, head, tail, postings, weight):
        n = gram.shape[0]
        for start in range(0, n, 512):
            end = min(start + 512, n)
            if tail is not None:
                product = tail[start:end] @ postings
                host = product.toarray()
                del product
                block = torch.from_numpy(host).to(self.device)
                del host
                if head.shape[0]:
                    common = head[:, start:end].T @ head
                    block.add_(common)
                    del common
            else:
                block = (head[:, start:end].T @ head).float()

            block.mul_(weight)
            gram[start:end].add_(block)
            del block

    @staticmethod
    def _kernel_a(s):
        return s * (0.65 + 0.35 * s)

    @staticmethod
    def _kernel_style(s, style):
        return s * (0.49 + 0.23 * s + 0.23 * style) + 0.05 * style

    @staticmethod
    def _kernel_latent(s, latent):
        return (
            s * (0.29 + 0.10 * s)
            + latent * (0.17 + latent * (0.32 + 0.12 * latent))
        )

    def _convert_style(self, gram, style_head):
        n = gram.shape[0]
        for start in range(0, n, 512):
            end = min(start + 512, n)
            s = gram[start:end].float()
            t = (style_head[:, start:end].T @ style_head).float()
            k = self._kernel_style(s, t)
            gram[start:end].copy_(k)
            del s, t, k

    def _convert_latent(self, gram):
        n = gram.shape[0]
        for start in range(0, n, 640):
            end = min(start + 640, n)
            s = gram[start:end].float()
            t = self.latent[start:end] @ self.latent.T
            t.clamp_(-1.0, 1.0)
            k = self._kernel_latent(s, t)
            gram[start:end].copy_(k)
            del s, t, k

    @staticmethod
    def _local_coordinates(kernel, prediction, beta, target, cost, rng):
        diagonal = np.maximum(kernel.diagonal(), 1.0e-7)
        lower = np.where(target > 0.0, 0.0, -cost)
        upper = np.where(target > 0.0, cost, 0.0)

        for sweep in range(3):
            order = rng.permutation(len(beta))
            largest = 0.0
            for j in order:
                old = beta[j]
                value = old + (target[j] - prediction[j]) / diagonal[j]
                if value < lower[j]:
                    value = lower[j]
                elif value > upper[j]:
                    value = upper[j]
                change = value - old
                if abs(change) > 1.0e-8:
                    beta[j] = value
                    prediction += change * kernel[j]
                    if abs(change) > largest:
                        largest = abs(change)
            if largest < 0.0006:
                break
        return beta

    def _solve_binary(
        self, gram, y, positive_class, negative_class,
        excluded, kind, cost, rng, initial=None,
    ):
        n = len(y)
        pairwise = negative_class is not None
        target_np = np.where(
            y == positive_class, 1.0, -1.0
        ).astype(np.float32)

        eligible = np.ones(n, dtype=bool)
        if pairwise:
            eligible = (y == positive_class) | (y == negative_class)
        if excluded is not None:
            eligible[excluded] = False

        target = torch.from_numpy(target_np).to(self.device)
        allowed = torch.from_numpy(eligible).to(self.device)
        lo = torch.where((target < 0) & allowed, -cost, 0.0)
        hi = torch.where((target > 0) & allowed, cost, 0.0)

        bias_kernel = 0.006
        base = 0.0 if pairwise else -0.5

        if initial is None:
            beta = torch.zeros(n, dtype=torch.float32, device=self.device)
            scores = torch.full_like(beta, base)
        else:
            beta = initial[0].clone()
            scores = initial[1].clone()

        block_size = 384 if pairwise else 512
        tolerance = 0.005 if excluded is not None else 0.0035
        max_blocks = 1750 if pairwise else 3200
        if initial is not None:
            max_blocks = 1600

        for iteration in range(max_blocks):
            trial = beta + target - scores
            trial = torch.minimum(torch.maximum(trial, lo), hi)
            violation = (trial - beta).abs()
            values, indices = torch.topk(
                violation, min(block_size, n), sorted=True
            )

            if values[0].item() < tolerance:
                break

            if values[-1].item() < tolerance * 0.2:
                active = int((values > tolerance * 0.2).sum().item())
                indices = indices[:max(1, active)]

            rows = torch.index_select(gram, 0, indices).float()
            if kind == 0:
                rows.mul_(0.65 + 0.35 * rows)
            rows.add_(bias_kernel)

            local = torch.index_select(rows, 1, indices)
            local_np = local.cpu().numpy().astype(np.float64)
            small = torch.stack((
                scores[indices], beta[indices], target[indices]
            )).cpu().numpy().astype(np.float64)

            updated = self._local_coordinates(
                local_np, small[0], small[1], small[2], cost, rng
            )
            updated_t = torch.from_numpy(
                updated.astype(np.float32)
            ).to(self.device)
            delta = updated_t - beta[indices]
            beta[indices] = updated_t
            scores.addmv_(rows.T, delta)

            del rows, local, local_np, small, updated_t, delta

        bias = base + float(beta.sum().item()) * bias_kernel
        return beta, scores, bias

    def _fit_kernel(self, gram, y, kind, seed, with_pairs):
        rng = np.random.RandomState(seed + 791 + 109 * kind)
        cost = (2.65, 2.45, 2.25)[kind]
        tasks = [(c, None) for c in range(4)]
        if with_pairs:
            tasks.extend(self.pairs)

        validation = np.empty(
            (self.n_validation, len(tasks)), dtype=np.float32
        )
        coefficients = []
        intercepts = []

        for column, (positive, negative) in enumerate(tasks):
            initial = None
            current_cost = cost if negative is None else 2.15

            for fold, excluded in enumerate(self.folds):
                beta, scores, bias = self._solve_binary(
                    gram, y, positive, negative,
                    excluded, kind, current_cost, rng,
                )
                destination = self.fold_destinations[fold]
                validation[destination, column] = (
                    scores[self.fold_gpu[fold]].cpu().numpy()
                )
                if fold == len(self.folds) - 1:
                    initial = (beta, scores)
                else:
                    del beta, scores

            beta, scores, bias = self._solve_binary(
                gram, y, positive, negative,
                None, kind, current_cost, rng, initial,
            )
            coefficients.append(beta)
            intercepts.append(bias)
            del initial, scores

        coef = torch.stack(coefficients).contiguous()
        intercept = torch.tensor(
            intercepts, dtype=torch.float32, device=self.device
        )
        self.kernel_models.append((coef, intercept))
        return validation

    def _neighbor_validation(self, gram, y):
        result = np.empty(
            (self.n_validation, 4, 3), dtype=np.float32
        )
        n = len(y)

        for fold, excluded in enumerate(self.folds):
            allowed = np.ones(n, dtype=bool)
            allowed[excluded] = False
            destination = self.fold_destinations[fold]
            for c in range(4):
                ids = np.flatnonzero(allowed & (y == c)).astype(np.int64)
                ids = torch.from_numpy(ids).to(self.device)
                k = min(32, ids.numel())
                parts = []

                for start in range(0, len(excluded), 512):
                    end = min(start + 512, len(excluded))
                    first = int(excluded[start])
                    last = int(excluded[end - 1]) + 1
                    rows = gram[first:last].index_select(1, ids)
                    top = torch.topk(
                        rows, k, dim=1, sorted=True
                    ).values.float()
                    parts.append(torch.stack((
                        top[:, 0],
                        top[:, 1:min(6, k)].mean(dim=1)
                        if k > 1 else top[:, 0],
                        top[:, min(6, k - 1):].mean(dim=1),
                    ), dim=1))
                    del rows, top

                result[destination, c] = torch.cat(parts).cpu().numpy()
                del parts, ids

        return result

    def _fit_linear_folds(self, x, y, seed):
        ordinary = np.empty((self.n_validation, 4), dtype=np.float32)
        nb = np.empty_like(ordinary)
        for fold, excluded in enumerate(self.folds):
            allowed = np.ones(len(y), dtype=bool)
            allowed[excluded] = False
            model = self._fit_linear(x[allowed], y[allowed], seed + 31 * fold)
            a, b = self._linear_scores(x[excluded], model)
            dest = self.fold_destinations[fold]
            ordinary[dest] = a
            nb[dest] = b
            del model

        self.linear_models = self._fit_linear(x, y, seed + 101)
        return ordinary, nb

    def _fit_context_folds(self, x, y, seed):
        result = np.empty((self.n_validation, 4), dtype=np.float32)
        for fold, excluded in enumerate(self.folds):
            allowed = np.ones(len(y), dtype=bool)
            allowed[excluded] = False
            model = self._fit_context_linear(
                x[allowed], y[allowed], seed + 17 * fold
            )
            result[self.fold_destinations[fold]] = self._context_scores(
                x[excluded], model
            )
            del model
        self.context_model = self._fit_context_linear(x, y, seed + 103)
        return result

    @staticmethod
    def _document_features(raw):
        result = np.zeros((len(raw), 24), dtype=np.float32)
        for i, text in enumerate(raw):
            words = text.split()
            n = max(len(words), 1)
            head = words[:10]
            result[i] = (
                math.log1p(len(text)),
                math.log1p(len(words)),
                sum(w[0].isupper() for w in words) / n,
                sum(w.isupper() for w in words) / n,
                sum(w[0].isdigit() for w in words) / n,
                sum(w[0].isupper() for w in head) / max(len(head), 1),
                text.count("$"),
                text.count("%"),
                text.count("("),
                text.count(":"),
                text.count(","),
                text.count("\""),
                text.count("\\"),
                text.count("#39;"),
                float("  " in text),
                float(" - " in text),
                float(" -- " in text),
                float("Reuters" in text),
                float("(AP)" in text or "AP -" in text),
                float("AFP" in text),
                float("http" in text or "www." in text),
                float("&quot;" in text),
                float("..." in text),
                float(text[:1].isupper()),
            )
        return result

    def _pair_matrix(self, pair_scores):
        n = len(pair_scores)
        matrix = np.zeros((n, 4, 4), dtype=np.float32)
        for j, (a, b) in enumerate(self.pairs):
            matrix[:, a, b] = pair_scores[:, j]
            matrix[:, b, a] = -pair_scores[:, j]
        return matrix

    @staticmethod
    def _fit_blend(features, y):
        f = np.stack(features, axis=2).astype(np.float64)
        n, classes, count = f.shape
        correct = f[np.arange(n), y]
        difference = correct[:, None, :] - f
        mask = np.arange(classes)[None, :] != y[:, None]
        difference = difference[mask]

        scale = np.sqrt(np.mean(difference * difference, axis=0))
        scale = np.maximum(scale, 1.0e-6)
        z = difference / scale
        central = z[:, :5].mean(axis=1)
        weights = 1.0 / (0.29 + central * central)
        weights /= weights.mean()

        prior = np.array(
            [0.22, 0.24, 0.22, 0.135, 0.10, 0.035,
             0.015, 0.015, 0.010, 0.010],
            dtype=np.float64,
        )
        regularization = 0.012 * len(z)
        a = z.T @ (z * weights[:, None])
        a += regularization * np.eye(count)
        b = z.T @ weights + regularization * prior
        coefficients = np.linalg.solve(a, b)
        return (coefficients / scale).astype(np.float32)

    def _base_features(self, scores, neighbors, pair_scores):
        pair = self._pair_matrix(pair_scores)
        pair_mean = pair.sum(axis=2) / np.float32(3.0)
        return [
            scores[0], scores[1], scores[2],
            scores[3], scores[4], scores[5],
            neighbors[0][:, :, 0],
            neighbors[1][:, :, 0],
            neighbors[2][:, :, 0],
            pair_mean,
        ]

    def _blend_scores(self, scores, neighbors, pair_scores):
        features = self._base_features(scores, neighbors, pair_scores)
        result = np.zeros_like(scores[0], dtype=np.float32)
        for coef, feature in zip(self.blend, features):
            result += np.float32(coef) * feature
        return result

    @staticmethod
    def _other_max(x):
        n = x.shape[0]
        best = np.argmax(x, axis=1)
        first = x[np.arange(n), best]
        copy = x.copy()
        copy[np.arange(n), best] = -np.inf
        second = np.max(copy, axis=1)
        result = np.broadcast_to(first[:, None], x.shape).copy()
        result[np.arange(n), best] = second
        return result

    def _meta_features(self, scores, neighbors, pair_scores, document):
        n = len(document)
        blend = self._blend_scores(scores, neighbors, pair_scores)
        pair = self._pair_matrix(pair_scores)
        classes = np.broadcast_to(
            np.arange(4, dtype=np.float32)[None, :], (n, 4)
        )
        rows = np.arange(n)[:, None]
        cls = np.arange(4)[None, :]

        rivals = np.broadcast_to(blend[:, None, :], (n, 4, 4)).copy()
        rivals[:, np.arange(4), np.arange(4)] = -np.inf
        opponent = rivals.argmax(axis=2)
        best_other = blend[rows, opponent]

        columns = [
            blend,
            blend - best_other,
            blend - blend.mean(axis=1, keepdims=True),
            best_other,
            classes,
            opponent.astype(np.float32),
            pair[rows, cls, opponent],
            pair.sum(axis=2) / np.float32(3.0),
        ]

        masked_pair = pair.copy()
        masked_pair[:, np.arange(4), np.arange(4)] = np.inf
        columns.append(masked_pair.min(axis=2))
        columns.append((pair > 0).sum(axis=2).astype(np.float32))

        for c in range(4):
            columns.append((classes == c).astype(np.float32))
            columns.append((opponent == c).astype(np.float32))

        raw = np.stack(scores, axis=2)
        margins = []
        for score in scores:
            rival = score[rows, opponent]
            margin = score - rival
            margins.append(margin)
            columns.extend((
                score,
                margin,
                score - self._other_max(score),
            ))

        margin_stack = np.stack(margins, axis=2)
        columns.extend((
            raw.std(axis=2),
            margin_stack.std(axis=2),
            margin_stack.min(axis=2),
            margin_stack.max(axis=2),
            (margin_stack > 0).sum(axis=2).astype(np.float32),
            scores[1] - scores[0],
            scores[2] - scores[0],
            scores[4] - scores[3],
        ))

        for near in neighbors:
            for j in range(3):
                value = near[:, :, j]
                columns.extend((
                    value,
                    value - value[rows, opponent],
                    value - self._other_max(value),
                ))
            columns.extend((
                near[:, :, 0] - near[:, :, 1],
                near[:, :, 1] - near[:, :, 2],
                near[:, :, 0] / (near[:, :, 2] + np.float32(0.015)),
            ))

        for j in range(document.shape[1]):
            columns.append(np.broadcast_to(document[:, j, None], (n, 4)))

        return np.stack(columns, axis=2).reshape(
            n * 4, -1
        ).astype(np.float32, copy=False)

    def _fit_meta(self, scores, neighbors, pair_scores, document, y, seed):
        base = self._base_features(scores, neighbors, pair_scores)
        self.blend = self._fit_blend(base, y)
        blend = self._blend_scores(scores, neighbors, pair_scores)

        centered = blend - blend.mean(axis=1, keepdims=True)
        self.blend_scale = float(
            max(np.sqrt(np.mean(centered.astype(np.float64) ** 2)), 1.0e-6)
        )

        x = self._meta_features(scores, neighbors, pair_scores, document)
        target = (y[:, None] == np.arange(4)[None, :]).reshape(-1)
        target = target.astype(np.int32)

        self.meta_models = []
        for j, (leaves, iterations, learning_rate, leaf_size, l2) in enumerate((
            (9, 155, 0.065, 90, 4.0),
            (15, 125, 0.055, 135, 8.0),
        )):
            model = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=learning_rate,
                max_iter=iterations,
                max_leaf_nodes=leaves,
                min_samples_leaf=leaf_size,
                l2_regularization=l2,
                max_bins=192,
                early_stopping=False,
                random_state=seed + 905 + j,
            )
            model.fit(x, target)
            self.meta_models.append(model)

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self._thread_limit = _get_threadpool_controller().limit(limits=1)
        self.device = torch.device("cuda")
        self.views = []
        self.kernel_models = []
        self.meta_models = []
        self.linear_models = None

        rng = np.random.RandomState(seed)
        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        permutation = rng.permutation(n)
        y = labels[permutation]
        raw = np.asarray(X_train, dtype=object)[permutation]
        texts = self._clean(raw)
        self.n_train = n

        fold_size = min(14000, max(1, n // 7))
        fold_count = 3
        self.n_validation = fold_size * fold_count
        start_validation = n - self.n_validation

        self.folds = [
            np.arange(
                start_validation + j * fold_size,
                start_validation + (j + 1) * fold_size,
                dtype=np.int64,
            )
            for j in range(fold_count)
        ]
        self.fold_destinations = [
            slice(j * fold_size, (j + 1) * fold_size)
            for j in range(fold_count)
        ]
        self.fold_gpu = [
            torch.from_numpy(ids).to(self.device) for ids in self.folds
        ]
        validation_y = y[start_validation:]
        document = self._document_features(raw[start_validation:])

        gram = torch.zeros(
            (n, n), dtype=torch.float16, device=self.device
        )
        self.view_weights = (0.535, 0.205, 0.260)
        word = None
        phrase = None

        for kind in range(3):
            vectorizer = self._vectorizer(kind)
            x = vectorizer.fit_transform(texts).tocsr()

            if kind == 0:
                factors = np.power(
                    vectorizer.idf_.astype(np.float32), -0.18
                ).astype(np.float32)
            elif kind == 2:
                factors = np.power(
                    vectorizer.idf_.astype(np.float32), -0.12
                ).astype(np.float32)
            else:
                factors = None

            x = self._reweight(x, factors)
            head, tail, postings = self._register_view(
                x, kind, vectorizer, factors
            )
            self._add_similarity(
                gram, head, tail, postings, self.view_weights[kind]
            )
            del head, tail, postings

            if kind == 0:
                word = x
            elif kind == 1:
                phrase = x
            del x

        linear_x = self._linear_features(word, phrase)
        del word, phrase
        ordinary, nb = self._fit_linear_folds(linear_x, y, seed)
        del linear_x

        near_a = self._neighbor_validation(gram, y)
        val_a = self._fit_kernel(gram, y, 0, seed, False)

        context_vectorizer = self._vectorizer(3)
        context = context_vectorizer.fit_transform(texts).tocsr()
        context_factors = np.power(
            context_vectorizer.idf_.astype(np.float32), -0.10
        ).astype(np.float32)
        context = self._reweight(context, context_factors)
        context_scores = self._fit_context_folds(context, y, seed + 201)

        context_head, context_tail, context_postings = self._register_view(
            context, 3, context_vectorizer, context_factors
        )
        gram.mul_(0.80)
        self._add_similarity(
            gram, context_head, context_tail, context_postings, 0.20
        )
        del context, context_head, context_tail, context_postings, texts

        style_vectorizer = self._vectorizer(4)
        style = style_vectorizer.fit_transform(raw).tocsr()
        style_factors = np.power(
            style_vectorizer.idf_.astype(np.float32), -0.28
        ).astype(np.float32)
        style = self._reweight(style, style_factors)

        style_head, style_tail, style_postings = self._register_view(
            style, 4, style_vectorizer, style_factors
        )
        del style, style_tail, style_postings, raw

        self._convert_style(gram, style_head)
        del style_head

        near_style = self._neighbor_validation(gram, y)
        val_style_all = self._fit_kernel(gram, y, 1, seed, True)
        val_style = val_style_all[:, :4].copy()
        pair_scores = val_style_all[:, 4:].copy()
        del val_style_all

        self._convert_latent(gram)
        near_latent = self._neighbor_validation(gram, y)
        val_latent = self._fit_kernel(gram, y, 2, seed, False)

        self.class_indices = [
            torch.from_numpy(
                np.flatnonzero(y == c).astype(np.int64)
            ).to(self.device)
            for c in range(4)
        ]
        del gram
        torch.cuda.empty_cache()

        self._fit_meta(
            [val_a, val_style, val_latent, ordinary, nb, context_scores],
            [near_a, near_style, near_latent],
            pair_scores,
            document,
            validation_y,
            seed,
        )

        self.fold_gpu = []
        self.folds = []
        self.fold_destinations = []
        return self

    def _query_head(self, x, row, lookup, head):
        start = x.indptr[row]
        end = x.indptr[row + 1]
        indices = x.indices[start:end]
        values = x.data[start:end]
        mapped = lookup[indices]
        keep = mapped >= 0

        host_ids = mapped[keep].astype(np.int64)
        host_weights = values[keep].astype(np.float32, copy=False)

        ids = torch.from_numpy(host_ids).to(self.device)
        weights = torch.from_numpy(host_weights).to(self.device)

        if len(host_ids):
            selected = head.index_select(0, ids)
            similarity = torch.mv(
                selected.T, weights.half()
            ).float()
        else:
            similarity = torch.zeros(
                self.n_train, dtype=torch.float32, device=self.device
            )
        return similarity, host_ids, host_weights

    def _query_latent(self, host_ids, host_weights):
        valid = host_ids < self.latent_dim
        latent_ids = host_ids[valid]
        latent_weights = host_weights[valid]
        if len(latent_ids):
            ids = torch.from_numpy(latent_ids).to(self.device)
            weights = torch.from_numpy(latent_weights).to(self.device)
            selected = self.projection.index_select(0, ids)
            q = torch.mv(selected.T, weights.half().float())
            q.div_(torch.linalg.vector_norm(q).clamp_min_(1.0e-8))
            return torch.mv(self.latent, q).clamp_(-1.0, 1.0)

        return torch.zeros(
            self.n_train, dtype=torch.float32, device=self.device
        )

    def _neighbor_features(self, values):
        parts = []
        for ids in self.class_indices:
            k = min(32, ids.numel())
            top = torch.topk(
                values.index_select(0, ids), k, sorted=True
            ).values
            parts.append(torch.stack((
                top[0],
                top[1:min(6, k)].mean() if k > 1 else top[0],
                top[min(6, k - 1):].mean(),
            )))
        return torch.stack(parts)

    def _predict_chunk(self, raw):
        m = len(raw)
        texts = self._clean(raw)
        matrices = []
        tails = []

        for kind, view in enumerate(self.views):
            vectorizer, factors, lookup, head, postings = view
            x = vectorizer.transform(raw if kind == 4 else texts).tocsr()
            x = self._reweight(x, factors)
            matrices.append(x)
            if postings is None:
                tails.append(None)
            else:
                sparse_product = x @ postings
                host = sparse_product.toarray()
                tails.append(torch.from_numpy(host).to(self.device))
                del sparse_product, host

        linear_x = self._linear_features(matrices[0], matrices[1])
        ordinary, nb = self._linear_scores(linear_x, self.linear_models)
        context_scores = self._context_scores(
            matrices[3], self.context_model
        )
        del linear_x

        gpu_scores = []
        gpu_neighbors = []
        gpu_pairs = []

        for row in range(m):
            similarities = []
            latent_similarity = None
            for kind, view in enumerate(self.views):
                _, _, lookup, head, _ = view
                common, ids, values = self._query_head(
                    matrices[kind], row, lookup, head
                )
                if tails[kind] is not None:
                    common.add_(tails[kind][row])
                if kind == 0:
                    latent_similarity = self._query_latent(ids, values)
                similarities.append(common)

            s = torch.zeros(
                self.n_train, dtype=torch.float32, device=self.device
            )
            for kind, weight in enumerate(self.view_weights):
                s.add_(similarities[kind], alpha=weight)

            k_a = self._kernel_a(s)
            mixed = s * 0.80 + similarities[3] * 0.20
            k_style = self._kernel_style(mixed, similarities[4])
            k_latent = self._kernel_latent(k_style, latent_similarity)

            coef, bias = self.kernel_models[0]
            a = torch.mv(coef, k_a) + bias
            coef, bias = self.kernel_models[1]
            b = torch.mv(coef, k_style) + bias
            coef, bias = self.kernel_models[2]
            c = torch.mv(coef, k_latent) + bias

            gpu_scores.append(torch.stack((a, b[:4], c)))
            gpu_pairs.append(b[4:])
            gpu_neighbors.append(torch.stack((
                self._neighbor_features(s),
                self._neighbor_features(k_style),
                self._neighbor_features(k_latent),
            )))

            del similarities, s, mixed, k_a, k_style, k_latent
            del latent_similarity

        kernels = torch.stack(gpu_scores).cpu().numpy()
        near = torch.stack(gpu_neighbors).cpu().numpy()
        pair_scores = torch.stack(gpu_pairs).cpu().numpy()

        scores = [
            kernels[:, 0], kernels[:, 1], kernels[:, 2],
            ordinary, nb, context_scores,
        ]
        neighbors = [near[:, 0], near[:, 1], near[:, 2]]
        document = self._document_features(raw)
        meta_x = self._meta_features(
            scores, neighbors, pair_scores, document
        )

        meta = np.zeros((m, 4), dtype=np.float64)
        for model in self.meta_models:
            meta += model.decision_function(meta_x).reshape(m, 4)
        meta /= len(self.meta_models)

        blend = self._blend_scores(scores, neighbors, pair_scores)
        centered = blend - blend.mean(axis=1, keepdims=True)
        final = meta + 0.52 * centered.astype(np.float64) / self.blend_scale

        return final.argmax(axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 32):
            end = min(start + 32, n)
            result[start:end] = self._predict_chunk(X[start:end])
        return result
