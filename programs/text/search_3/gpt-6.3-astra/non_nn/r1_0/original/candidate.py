import math
import numpy as np
import scipy.sparse as sp
import torch

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.ensemble import HistGradientBoostingClassifier


_tokenize = CountVectorizer(
    token_pattern=r"(?u)\b(?:[a-zA-Z]\.){2,}|\b\w+\b"
).build_tokenizer()

_digits = str.maketrans("0123456789", "0000000000")


def _clean(text):
    return " ".join(
        text.replace("&amp;", " and ")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("#39;", "'")
        .replace("#146;", "'")
        .replace("#36;", "$")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("\\", " ")
        .split()
    )


def _char_text(text):
    return text.lower().translate(_digits)


def _unigrams(text):
    return _tokenize(text.lower())


def _phrases(text):
    words = _tokenize(text.lower().translate(_digits))
    for i in range(1, len(words)):
        yield words[i - 1] + " " + words[i]
    for i in range(2, len(words)):
        yield words[i - 2] + " " + words[i - 1] + " " + words[i]


def _stem(word):
    n = len(word)
    if n > 6:
        if word.endswith("ies"):
            return word[:-3] + "y"
        if word.endswith("ing"):
            return word[:-3]
        if word.endswith("ers"):
            return word[:-1]
        if word.endswith("ied"):
            return word[:-3] + "y"
    if n > 5:
        if word.endswith("ed"):
            return word[:-2]
        if word.endswith("es") and word[-3] in "sxz":
            return word[:-2]
    if n > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _shapes(text):
    words = _tokenize(text)
    previous = None
    for i, word in enumerate(words):
        lower = word.lower().translate(_digits)
        stem = _stem(lower)
        yield "w:" + stem
        if word[0].isupper():
            yield "c:" + word
            if word.isupper() and len(word) > 1:
                yield "a:" + word
            if previous is not None:
                yield "n:" + previous + "_" + word
            previous = word
        else:
            previous = None
        if i < 10:
            yield "h:" + stem


class _Pairs:
    def __init__(self, stop):
        self.stop = stop

    def __call__(self, text):
        words = [
            _stem(w)
            for w in _tokenize(text.lower().translate(_digits))
            if len(w) > 1 and w not in self.stop
        ]
        for i, word in enumerate(words):
            for j in range(max(0, i - 3), i):
                other = words[j]
                if other < word:
                    yield other + "_" + word
                elif other > word:
                    yield word + "_" + other


class _View:
    def __init__(self, analyzer, min_df, max_df, power, weight):
        if analyzer == "char":
            self.vectorizer = CountVectorizer(
                analyzer="char",
                preprocessor=_char_text,
                ngram_range=(3, 5),
                min_df=min_df,
                max_df=max_df,
                dtype=np.float32,
            )
        else:
            self.vectorizer = CountVectorizer(
                analyzer=analyzer,
                min_df=min_df,
                max_df=max_df,
                lowercase=False,
                dtype=np.float32,
            )
        self.power = power
        self.weight = np.float32(math.sqrt(weight))

    def _weight(self, x):
        x = x.tocsr()
        x.sort_indices()
        np.log(x.data, out=x.data)
        x.data += np.float32(1.0)
        x.data *= self.idf[x.indices]
        normalize(x, norm="l2", copy=False)
        x.data *= self.weight
        return x

    def fit_transform(self, texts):
        x = self.vectorizer.fit_transform(texts)
        df = np.bincount(x.indices, minlength=x.shape[1]).astype(np.float32)
        self.idf = (
            np.log((np.float32(x.shape[0]) + 1.0) / (df + 1.0)) + 1.0
        ).astype(np.float32)
        np.power(self.idf, self.power, out=self.idf)
        return self._weight(x)

    def transform(self, texts):
        return self._weight(self.vectorizer.transform(texts))


def _blocks(n):
    size = (n + 11) // 12
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def _gram(x, blocks):
    n, p = x.shape
    device = torch.device("cuda")
    gram = [
        [
            torch.zeros((b - a, d - c), device=device, dtype=torch.float32)
            for c, d in blocks[:i + 1]
        ]
        for i, (a, b) in enumerate(blocks)
    ]

    df = np.bincount(x.indices, minlength=p)
    frequent = np.flatnonzero(df >= 220)
    rare = np.flatnonzero(df < 220)
    del df

    if frequent.size:
        high = x[:, frequent].tocsc()
        high.sort_indices()
        del frequent
        width = 4608
        for start in range(0, high.shape[1], width):
            stop = min(start + width, high.shape[1])
            part = high[:, start:stop].tocoo()
            dense = torch.zeros(
                (n, stop - start), dtype=torch.float32, device=device
            )
            rows = torch.as_tensor(part.row, dtype=torch.long, device=device)
            cols = torch.as_tensor(part.col, dtype=torch.long, device=device)
            values = torch.as_tensor(part.data, dtype=torch.float32, device=device)
            dense[rows, cols] = values
            del rows, cols, values, part
            for i, (a, b) in enumerate(blocks):
                left = dense[a:b]
                for j, (c, d) in enumerate(blocks[:i + 1]):
                    gram[i][j].addmm_(left, dense[c:d].T)
            del left, dense
        del high
        torch.cuda.empty_cache()

    if rare.size:
        low = x[:, rare].tocsr()
        del rare
        low.sort_indices()
        for j, (c, d) in enumerate(blocks):
            right = low[c:d].T.tocsr()
            for i in range(j, len(blocks)):
                a, b = blocks[i]
                target = gram[i][j]
                for s in range(a, b, 1024):
                    e = min(s + 1024, b)
                    product = (low[s:e] @ right).toarray()
                    target[s - a:e - a].add_(
                        torch.from_numpy(product).to(device)
                    )
                    del product
            del right
        del low

    return gram


def _ridge(gram, blocks, y, split, quadratic, fourth, regularization):
    device = torch.device("cuda")
    count = len(blocks)
    targets = np.eye(4, dtype=np.float32)[y] - np.float32(0.25)
    targets = torch.from_numpy(targets).to(device)

    for i in range(count):
        for j in range(i + 1):
            g = gram[i][j]
            squared = g.square()
            g.add_(squared, alpha=quadratic)
            if fourth:
                squared.square_()
                g.add_(squared, alpha=fourth)
            g.add_(0.025)
            if i == j:
                g.diagonal().add_(regularization)
            del squared, g

    for j in range(count):
        diagonal = gram[j][j]
        factor, info = torch.linalg.cholesky_ex(
            diagonal, upper=False, check_errors=False
        )
        if int(info.item()) != 0:
            raise RuntimeError("Kernel Cholesky factorization failed")
        diagonal.copy_(factor)
        del factor, info

        for i in range(j + 1, count):
            block = gram[i][j]
            solved = torch.linalg.solve_triangular(
                diagonal.T, block, upper=True, left=False
            )
            block.copy_(solved)
            del solved, block

        for i in range(j + 1, count):
            left = gram[i][j]
            for k in range(j + 1, i + 1):
                gram[i][k].addmm_(left, gram[k][j].T, alpha=-1.0)
            del left

    forward = []
    validation = []
    for i, (a, b) in enumerate(blocks):
        rhs = targets[a:b].clone()
        for j in range(i):
            rhs.addmm_(gram[i][j], forward[j], alpha=-1.0)
        if i >= split:
            pred = torch.zeros_like(rhs)
            for j in range(split):
                pred.addmm_(gram[i][j], forward[j])
            validation.append(pred)
        forward.append(
            torch.linalg.solve_triangular(gram[i][i], rhs, upper=False)
        )

    coefficients = [None] * count
    for i in range(count - 1, -1, -1):
        rhs = forward[i].clone()
        for j in range(i + 1, count):
            rhs.addmm_(gram[j][i].T, coefficients[j], alpha=-1.0)
        coefficients[i] = torch.linalg.solve_triangular(
            gram[i][i].T, rhs, upper=True
        )

    alpha = torch.cat(coefficients).cpu().numpy()
    valid = torch.cat(validation).cpu().numpy()
    return np.ascontiguousarray(alpha), valid


def _kernel_predict(similarity, alpha, quadratic, fourth):
    square = similarity * similarity
    kernel = similarity + np.float32(quadratic) * square
    if fourth:
        kernel += np.float32(fourth) * (square * square)
    kernel += np.float32(0.025)
    return kernel @ alpha


def _fit_svm(x, y, seed, c):
    model = LinearSVC(
        C=c,
        dual=True,
        tol=0.008,
        max_iter=250,
        intercept_scaling=0.25,
        random_state=seed,
    )
    model.fit(x, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float32),
        np.asarray(model.intercept_, dtype=np.float32),
    )


def _fit_nb_svm(x, y, idf, seed):
    n, p = x.shape
    df = np.bincount(x.indices, minlength=p).astype(np.float32)
    weights = np.empty((p, 4), dtype=np.float32)
    intercepts = np.empty(4, dtype=np.float32)
    adjustment = np.power(
        np.float32(5.0) / np.maximum(idf, np.float32(1.0)),
        np.float32(0.85),
    )
    for cls in range(4):
        positive = y == cls
        npos = int(positive.sum())
        sub = x[positive]
        pos = np.bincount(sub.indices, minlength=p).astype(np.float32)
        del sub
        ratio = (pos + np.float32(0.7)) / (
            df - pos + np.float32(2.1)
        )
        ratio *= np.float32((n - npos) / npos)
        np.log(ratio, out=ratio)
        np.abs(ratio, out=ratio)
        ratio += np.float32(0.16)
        ratio *= adjustment
        np.minimum(ratio, np.float32(4.0), out=ratio)
        weighted = x.copy()
        weighted.data *= ratio[weighted.indices]
        coef, intercept = _fit_svm(
            weighted, positive.astype(np.int32), seed + cls, 1.4
        )
        weights[:, cls] = coef[:, 0] * ratio
        intercepts[cls] = intercept[0]
        del weighted, pos, ratio, coef
    return weights, intercepts


def _linear_predict(x, model):
    weights, intercepts = model
    return np.asarray(x @ weights, dtype=np.float32) + intercepts


def _neighbor_features(values, labels):
    n, k = values.shape
    rows = np.repeat(np.arange(n), k)
    classes = labels.reshape(-1)
    v = np.maximum(values, np.float32(0.0))
    best = np.zeros((n, 4), dtype=np.float32)
    np.maximum.at(best, (rows, classes), v.reshape(-1))
    result = [best]

    for exponent in (3, 10):
        scaled = v / np.maximum(v[:, :1], np.float32(1e-6))
        np.power(scaled, exponent, out=scaled)
        votes = np.zeros((n, 4), dtype=np.float32)
        np.add.at(votes, (rows, classes), scaled.reshape(-1))
        votes /= np.maximum(
            votes.sum(axis=1, keepdims=True), np.float32(1e-6)
        )
        result.append(votes)

    first = np.zeros((n, 4), dtype=np.float32)
    first[np.arange(n), labels[:, 0]] = v[:, 0]
    result.append(first)
    return result


def _validation_neighbors(gram, blocks, split, y):
    all_values = []
    all_labels = []
    cut = blocks[split][0]
    k = min(40, cut)
    for i in range(split, len(blocks)):
        height = blocks[i][1] - blocks[i][0]
        for start in range(0, height, 512):
            end = min(start + 512, height)
            sims = torch.cat(
                [gram[i][j][start:end] for j in range(split)], dim=1
            )
            values, indices = torch.topk(
                sims, k, dim=1, largest=True, sorted=True
            )
            all_values.append(values.float().cpu().numpy())
            all_labels.append(y[indices.cpu().numpy()])
            del sims, values, indices
    return _neighbor_features(
        np.concatenate(all_values), np.concatenate(all_labels)
    )


def _single_neighbors(similarity, y):
    k = min(40, len(similarity))
    idx = np.argpartition(similarity, -k)[-k:]
    idx = idx[np.argsort(-similarity[idx], kind="stable")]
    return _neighbor_features(
        similarity[idx][None, :], y[idx][None, :]
    )


def _center(scores):
    return scores - scores.mean(axis=1, keepdims=True)


def _meta_features(scores, neighbors, scales):
    standardized = [
        _center(s) / scale for s, scale in zip(scores, scales)
    ]
    combined = (
        np.float32(0.17) * standardized[0]
        + np.float32(0.21) * standardized[1]
        + np.float32(0.25) * standardized[2]
        + np.float32(0.20) * standardized[3]
        + np.float32(0.17) * standardized[4]
    )
    n = combined.shape[0]
    columns = []

    def add_relative(x):
        ordered = np.sort(x, axis=1)
        top = ordered[:, -1:]
        second = ordered[:, -2:-1]
        rival = np.where(x == top, second, top)
        columns.append(x)
        columns.append(x - rival)

    add_relative(combined)
    for s in standardized:
        add_relative(s)

    stack = np.stack(standardized, axis=2)
    columns.append(stack.std(axis=2))
    columns.append(stack.min(axis=2))
    columns.append(stack.max(axis=2))
    columns.append(
        (stack == stack.max(axis=1, keepdims=True))
        .sum(axis=2)
        .astype(np.float32)
    )

    for neighbor in neighbors:
        add_relative(neighbor)

    columns.append(
        np.broadcast_to(neighbors[0].max(axis=1, keepdims=True), (n, 4))
    )
    columns.append(
        np.broadcast_to(
            np.sort(combined, axis=1)[:, -1:]
            - np.sort(combined, axis=1)[:, -2:-1],
            (n, 4),
        )
    )
    columns.append(
        np.broadcast_to(np.arange(4, dtype=np.float32)[None, :], (n, 4))
    )

    features = np.stack(columns, axis=2).reshape(n * 4, -1)
    return np.ascontiguousarray(features, dtype=np.float32), combined


class Classifier:
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        rng = np.random.RandomState(seed)
        permutation = rng.permutation(len(y_train))
        texts = [_clean(X_train[i]) for i in permutation]
        y = np.asarray(y_train, dtype=np.int32)[permutation]
        self.y = y
        n = len(y)
        blocks = _blocks(n)
        split = len(blocks) - 2
        cut = blocks[split][0]

        self.char_view = _View("char", 4, 0.23, 0.82, 1.0)
        char_x = self.char_view.fit_transform(texts)
        char_gram = _gram(char_x, blocks)
        self.char_postings = char_x.T.tocsr()
        self.char_postings.sort_indices()
        del char_x

        saved = [
            [block.half() for block in row]
            for row in char_gram
        ]

        self.char_params = (0.42, 0.14, 0.25)
        self.char_alpha, char_valid = _ridge(
            char_gram, blocks, y, split, *self.char_params
        )
        del char_gram
        torch.cuda.empty_cache()

        unigram_view = _View(_unigrams, 1, 0.82, 0.87, 0.46)
        unigram_x = unigram_view.fit_transform(texts)
        df = np.bincount(
            unigram_x.indices, minlength=unigram_x.shape[1]
        )
        stop = frozenset(
            word
            for word, index in unigram_view.vectorizer.vocabulary_.items()
            if df[index] > 0.075 * n
        )
        del df

        self.word_views = [
            unigram_view,
            _View(_phrases, 2, 0.65, 0.78, 0.235),
            _View(_shapes, 2, 0.65, 0.83, 0.185),
            _View(_Pairs(stop), 3, 0.50, 0.72, 0.12),
        ]
        parts = [unigram_x]
        for view in self.word_views[1:]:
            parts.append(view.fit_transform(texts))
        word_x = sp.hstack(parts, format="csr", dtype=np.float32)
        word_x.sort_indices()
        del parts, unigram_x, texts
        idf = np.concatenate([v.idf for v in self.word_views])

        word_gram = _gram(word_x, blocks)

        for i, row in enumerate(word_gram):
            for j, block in enumerate(row):
                mixed = saved[i][j].float()
                mixed.mul_(0.37).add_(block, alpha=0.63)
                saved[i][j].copy_(mixed)
                del mixed
        del row, block

        neighbor_valid = _validation_neighbors(saved, blocks, split, y)

        self.word_params = (0.32, 0.12, 0.22)
        self.word_alpha, word_valid = _ridge(
            word_gram, blocks, y, split, *self.word_params
        )
        del word_gram
        torch.cuda.empty_cache()

        mixed_gram = []
        for i in range(len(saved)):
            mixed_gram.append([block.float() for block in saved[i]])
            saved[i] = None
        del saved
        torch.cuda.empty_cache()

        self.mix_params = (1.65, 1.45, 0.21)
        self.mix_alpha, mix_valid = _ridge(
            mixed_gram, blocks, y, split, *self.mix_params
        )
        del mixed_gram
        torch.cuda.empty_cache()

        train_word = word_x[:cut]
        valid_word = word_x[cut:]
        linear = _fit_svm(train_word, y[:cut], seed, 2.5)
        linear_valid = _linear_predict(valid_word, linear)
        del linear
        nb = _fit_nb_svm(train_word, y[:cut], idf, seed + 17)
        nb_valid = _linear_predict(valid_word, nb)
        del nb, train_word, valid_word

        valid_scores = [
            char_valid,
            word_valid,
            mix_valid,
            linear_valid,
            nb_valid,
        ]
        self.scales = [
            np.float32(max(float(_center(s).std()), 1e-5))
            for s in valid_scores
        ]
        meta_x, _ = _meta_features(
            valid_scores, neighbor_valid, self.scales
        )
        meta_y = (
            y[cut:, None] == np.arange(4)[None, :]
        ).astype(np.int32).reshape(-1)

        self.meta = HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.075,
            max_iter=135,
            max_leaf_nodes=10,
            max_depth=5,
            min_samples_leaf=90,
            l2_regularization=3.0,
            max_bins=192,
            early_stopping=False,
            random_state=seed,
        )
        self.meta.fit(meta_x, meta_y)
        del meta_x, meta_y, valid_scores, neighbor_valid

        self.linear = _fit_svm(word_x, y, seed, 2.5)
        self.nb = _fit_nb_svm(word_x, y, idf, seed + 17)
        self.word_postings = word_x.T.tocsr()
        self.word_postings.sort_indices()
        return self

    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        output = np.empty(n, dtype=np.int64)
        for start in range(0, n, 128):
            end = min(start + 128, n)
            texts = [_clean(text) for text in X[start:end]]
            char_x = self.char_view.transform(texts)
            word_x = sp.hstack(
                [view.transform(texts) for view in self.word_views],
                format="csr",
                dtype=np.float32,
            )
            word_x.sort_indices()

            batch_size = end - start
            char_scores = np.empty((batch_size, 4), dtype=np.float32)
            word_scores = np.empty_like(char_scores)
            mix_scores = np.empty_like(char_scores)
            neighbor_scores = [
                np.empty_like(char_scores) for _ in range(4)
            ]

            for i in range(batch_size):
                char_sim = (
                    char_x[i:i + 1] @ self.char_postings
                ).toarray().ravel()
                word_sim = (
                    word_x[i:i + 1] @ self.word_postings
                ).toarray().ravel()

                char_scores[i] = _kernel_predict(
                    char_sim, self.char_alpha, *self.char_params[:2]
                )
                word_scores[i] = _kernel_predict(
                    word_sim, self.word_alpha, *self.word_params[:2]
                )
                mixed = (
                    np.float32(0.37) * char_sim
                    + np.float32(0.63) * word_sim
                )
                mix_scores[i] = _kernel_predict(
                    mixed, self.mix_alpha, *self.mix_params[:2]
                )
                local = _single_neighbors(mixed, self.y)
                for j in range(4):
                    neighbor_scores[j][i] = local[j][0]

            scores = [
                char_scores,
                word_scores,
                mix_scores,
                _linear_predict(word_x, self.linear),
                _linear_predict(word_x, self.nb),
            ]
            features, consensus = _meta_features(
                scores, neighbor_scores, self.scales
            )
            ranking = self.meta.decision_function(features).reshape(-1, 4)
            ranking += 0.18 * consensus
            output[start:end] = np.argmax(ranking, axis=1)

        return output
