import numpy as np
import scipy.sparse as sp
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def _clean_text(text):
    text = text.lower()
    text = text.replace("&amp;", " and ")
    text = text.replace("&quot;", " ")
    text = text.replace("&lt;", " ")
    text = text.replace("&gt;", " ")
    text = text.replace("&#39;", "'")
    text = text.replace("#39;", "'")
    text = text.replace("&apos;", "'")
    text = text.replace("\\", " ")
    text = text.replace("http://", " ")
    text = text.replace("https://", " ")
    text = text.replace("www.", " ")
    return " ".join(text.split())


class _PairAnalyzer:
    def __init__(self):
        self.tokenize = TfidfVectorizer(
            token_pattern=r"(?u)\b\w\w+\b"
        ).build_tokenizer()
        self.stop = frozenset(
            "the of to and in for on with at by from that is was are were "
            "as an be has have had its it this which will would could should "
            "can may been their they them his her he she who what when where "
            "how why about into over after before more than up out but not "
            "said says say new one two also first last all or if other most "
            "some there here just now while so no do did does being under "
            "through against between during both each such only our we you "
            "your their these those Reuters reuters ap afp".split()
        )

    def __call__(self, text):
        words = [
            w for w in self.tokenize(text)
            if w not in self.stop and not w.isdigit()
        ]
        for i, a in enumerate(words):
            for b in words[i + 1:i + 6]:
                if a < b:
                    yield a + " " + b
                elif b < a:
                    yield b + " " + a


def _multiply_columns(x, weights):
    x = x.copy()
    x.data *= weights[x.indices]
    return x


def _fit_svm(x, y, c, seed):
    model = LinearSVC(
        C=c,
        dual=True,
        loss="squared_hinge",
        tol=0.0005,
        max_iter=300,
        random_state=seed,
    )
    model.fit(x, y)
    return (
        np.ascontiguousarray(model.coef_.T, dtype=np.float64),
        np.asarray(model.intercept_, dtype=np.float64),
    )


def _fit_nb_svm(x, y, seed):
    n, d = x.shape
    total = np.bincount(x.indices, minlength=d).astype(np.float64)
    coef = np.empty((d, 4), dtype=np.float64)
    scale2 = np.empty((d, 4), dtype=np.float64)
    bias = np.empty(4, dtype=np.float64)

    for k in range(4):
        positive = y == k
        np_count = int(positive.sum())
        pos = np.bincount(
            x[positive].indices, minlength=d
        ).astype(np.float64)
        neg = total - pos
        ratio = np.log(
            (pos + 1.0) /
            (neg * (np_count / (n - np_count)) + 1.0)
        )
        scale = np.sqrt(0.16 + np.minimum(ratio * ratio, 16.0))
        scale = scale.astype(np.float32)
        z = _multiply_columns(x, scale)
        normalize(z, norm="l2", copy=False)

        model = LinearSVC(
            C=1.65,
            dual=True,
            loss="squared_hinge",
            tol=0.0005,
            max_iter=300,
            random_state=seed + k,
        )
        model.fit(z, positive.astype(np.int32))
        coef[:, k] = model.coef_[0] * scale
        scale2[:, k] = scale.astype(np.float64) ** 2
        bias[k] = model.intercept_[0]
        del z, model

    return coef, scale2, bias


def _nb_scores(x, model):
    coef, scale2, bias = model
    numerator = x @ coef
    squared = x.copy()
    squared.data **= 2
    denominator = np.sqrt(squared @ scale2)
    denominator[denominator == 0] = 1.0
    return numerator / denominator + bias


class _KernelSystem:
    def __init__(self, n):
        self.n = n
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.block = 6000 if self.device.type == "cuda" else 1024
        self.starts = list(range(0, n, self.block))
        self.sizes = [min(self.block, n - s) for s in self.starts]
        self.blocks = [
            [
                torch.zeros(
                    (self.sizes[i], self.sizes[j]),
                    dtype=torch.float32,
                    device=self.device,
                )
                for j in range(i + 1)
            ]
            for i in range(len(self.starts))
        ]

    def _add_frequent(self, xt, feature_ids, weight):
        if len(feature_ids) == 0:
            return

        use_cuda = self.device.type == "cuda"
        width = 4096 if use_cuda else 1024
        dtype = torch.float16 if use_cuda else torch.float32

        for offset in range(0, len(feature_ids), width):
            ids = feature_ids[offset:offset + width]
            part = xt[ids]
            padded = ((len(ids) + 15) // 16) * 16
            dense = torch.zeros(
                (self.n, padded),
                dtype=dtype,
                device=self.device,
            )
            row = torch.from_numpy(
                part.indices.astype(np.int64, copy=False)
            ).to(self.device)
            col = torch.from_numpy(
                np.repeat(
                    np.arange(len(ids), dtype=np.int64),
                    np.diff(part.indptr),
                )
            ).to(self.device)
            val = torch.from_numpy(part.data).to(
                device=self.device, dtype=dtype
            )
            dense[row, col] = val
            del row, col, val, part

            for i, a in enumerate(self.starts):
                left = dense[a:a + self.sizes[i]]
                for j in range(i + 1):
                    b = self.starts[j]
                    right = dense[b:b + self.sizes[j]]
                    if use_cuda:
                        gram = torch.mm(
                            left, right.T, out_dtype=torch.float32
                        )
                        self.blocks[i][j].add_(gram, alpha=weight)
                        del gram
                    else:
                        self.blocks[i][j].addmm_(
                            left, right.T, alpha=weight
                        )
            del left, right, dense

    def _add_rare(self, xt, feature_ids, weight):
        if len(feature_ids) == 0:
            return

        right = xt[feature_ids].tocsr()
        left = right.T.tocsr()
        chunk = 384

        for i, a in enumerate(self.starts):
            end = a + self.sizes[i]
            for p in range(a, end, chunk):
                q = min(p + chunk, end)
                values = (left[p:q] @ right).toarray()
                values = torch.from_numpy(values[:, :end].copy()).to(
                    self.device
                )
                for j in range(i + 1):
                    b = self.starts[j]
                    self.blocks[i][j][p - a:q - a].add_(
                        values[:, b:b + self.sizes[j]], alpha=weight
                    )
                del values
        del left, right

    def add_view(self, x, weight):
        x.sort_indices()
        xt = x.T.tocsr()
        xt.sort_indices()
        df = np.diff(xt.indptr)
        cutoff = 192 if self.device.type == "cuda" else 1024
        frequent = np.flatnonzero(df >= cutoff)
        rare = np.flatnonzero(df < cutoff)
        self._add_frequent(xt, frequent, weight)
        self._add_rare(xt, rare, weight)
        return xt

    def solve(self, y, regularization):
        count = len(self.starts)

        for i in range(count):
            for j in range(i + 1):
                g = self.blocks[i][j]
                polynomial = g.square()
                polynomial.mul_(0.12).add_(0.36)
                polynomial.mul_(g).add_(0.52)
                g.mul_(polynomial)
                del polynomial
            self.blocks[i][i].diagonal().add_(regularization)

        rhs = torch.from_numpy(
            np.ascontiguousarray(y, dtype=np.float32)
        ).to(self.device)
        parts = [
            rhs[a:a + size].clone()
            for a, size in zip(self.starts, self.sizes)
        ]

        for k in range(count):
            diagonal = torch.linalg.cholesky(self.blocks[k][k])
            self.blocks[k][k] = diagonal
            parts[k] = torch.linalg.solve_triangular(
                diagonal, parts[k], upper=False
            )

            for i in range(k + 1, count):
                current = self.blocks[i][k]
                factor = torch.linalg.solve_triangular(
                    diagonal, current.T, upper=False
                ).T.contiguous()
                self.blocks[i][k] = factor
                parts[i].addmm_(factor, parts[k], alpha=-1.0)
                del current, factor

            for i in range(k + 1, count):
                left = self.blocks[i][k]
                for j in range(k + 1, i + 1):
                    self.blocks[i][j].addmm_(
                        left, self.blocks[j][k].T, alpha=-1.0
                    )

        for k in range(count - 1, -1, -1):
            for i in range(k + 1, count):
                parts[k].addmm_(
                    self.blocks[i][k].T, parts[i], alpha=-1.0
                )
            parts[k] = torch.linalg.solve_triangular(
                self.blocks[k][k].T, parts[k], upper=True
            )

        result = torch.cat(parts, dim=0).cpu().numpy().astype(np.float64)
        self.blocks.clear()
        return result


class Classifier:
    def __init__(self):
        self.word_weight = 0.52
        self.char_weight = 0.36
        self.pair_weight = 0.12

    def _word_kernel_features(self, x):
        z = _multiply_columns(x, self.word_scale)
        normalize(z, norm="l2", copy=False)
        return z

    def _char_kernel_features(self, x):
        z = _multiply_columns(x, self.char_scale)
        normalize(z, norm="l2", copy=False)
        return z

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        texts = [_clean_text(t) for t in X_train]
        y = np.asarray(y_train, dtype=np.int32)
        n = len(y)

        system = _KernelSystem(n)
        self.prior = np.bincount(y, minlength=4).astype(np.float64) / n
        targets = np.eye(4, dtype=np.float32)[y]
        targets -= self.prior.astype(np.float32)

        self.word_vec = TfidfVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_features=950000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        word = self.word_vec.fit_transform(texts).tocsr()
        word.sort_indices()

        self.word_svm = _fit_svm(word, y, 2.4, seed)
        self.nb_svm = _fit_nb_svm(word, y, seed + 11)

        self.word_scale = np.empty(word.shape[1], dtype=np.float32)
        for term, index in self.word_vec.vocabulary_.items():
            spaces = term.count(" ")
            if spaces == 0:
                self.word_scale[index] = 1.0
            elif spaces == 1:
                self.word_scale[index] = 0.62
            else:
                self.word_scale[index] = 0.38
        self.word_scale *= np.power(
            self.word_vec.idf_, -0.16
        ).astype(np.float32)

        word_kernel = self._word_kernel_features(word)
        self.word_reference = system.add_view(
            word_kernel, self.word_weight
        )
        del word, word_kernel

        self.char_vec = TfidfVectorizer(
            analyzer="char",
            lowercase=False,
            ngram_range=(3, 5),
            min_df=4,
            max_features=600000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        char = self.char_vec.fit_transform(texts).tocsr()
        char.sort_indices()
        self.char_svm = _fit_svm(char, y, 3.0, seed + 29)

        self.char_scale = np.power(
            self.char_vec.idf_, -0.10
        ).astype(np.float32)
        char_kernel = self._char_kernel_features(char)
        self.char_reference = system.add_view(
            char_kernel, self.char_weight
        )
        del char, char_kernel

        self.pair_vec = TfidfVectorizer(
            analyzer=_PairAnalyzer(),
            lowercase=False,
            min_df=3,
            max_features=550000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        pairs = self.pair_vec.fit_transform(texts).tocsr()
        pairs.sort_indices()
        self.pair_reference = system.add_view(
            pairs, self.pair_weight
        )
        del pairs, texts

        self.alpha = system.solve(targets, regularization=0.22)
        del system
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def _predict_chunk(self, texts):
        word = self.word_vec.transform(texts).tocsr()
        word.sort_indices()
        word_coef, word_bias = self.word_svm
        word_scores = word @ word_coef + word_bias
        nb_scores = _nb_scores(word, self.nb_svm)

        word_kernel = self._word_kernel_features(word)
        gram = (word_kernel @ self.word_reference).toarray()
        gram *= np.float32(self.word_weight)
        del word_kernel, word

        char = self.char_vec.transform(texts).tocsr()
        char.sort_indices()
        char_coef, char_bias = self.char_svm
        char_scores = char @ char_coef + char_bias

        char_kernel = self._char_kernel_features(char)
        char_gram = (char_kernel @ self.char_reference).toarray()
        char_gram *= np.float32(self.char_weight)
        gram += char_gram
        del char_kernel, char_gram, char

        pairs = self.pair_vec.transform(texts).tocsr()
        pairs.sort_indices()
        pair_gram = (pairs @ self.pair_reference).toarray()
        pair_gram *= np.float32(self.pair_weight)
        gram += pair_gram
        del pairs, pair_gram

        polynomial = np.square(gram)
        polynomial *= np.float32(0.12)
        polynomial += np.float32(0.36)
        polynomial *= gram
        polynomial += np.float32(0.52)
        gram *= polynomial
        del polynomial

        kernel_scores = np.empty((len(texts), 4), dtype=np.float64)
        for i in range(len(texts)):
            kernel_scores[i] = np.einsum(
                "i,ij->j",
                gram[i],
                self.alpha,
                dtype=np.float64,
                optimize=False,
            )
        kernel_scores += self.prior

        scores = (
            0.90 * kernel_scores
            + 0.22 * word_scores
            + 0.16 * nb_scores
            + 0.17 * char_scores
        )
        return np.argmax(scores, axis=1).astype(np.int64)

    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, 96):
            end = min(start + 96, n)
            texts = [_clean_text(t) for t in X[start:end]]
            result[start:end] = self._predict_chunk(texts)
        return result
