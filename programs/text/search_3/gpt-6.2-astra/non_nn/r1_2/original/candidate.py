import math
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_csr_column_scale


def _clean(text):
    return (text.lower().replace("&amp;", " and ").replace("&quot;", " ")
            .replace("&#39;", "'").replace("\\", " ").replace("<br />", " "))


_tokenize = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()


def _word_features(text):
    words = _tokenize(_clean(text))
    for i, word in enumerate(words):
        yield word
        if i < 9:
            yield "^" + word
        if i:
            yield words[i - 1] + " " + word
        if i >= 2:
            yield words[i - 2] + " " + words[i - 1] + " " + word
            yield words[i - 2] + "~" + word


def _hashed(vectorizer, texts):
    pieces = [vectorizer.transform(texts[i:i + 1536])
              for i in range(0, len(texts), 1536)]
    if len(pieces) == 1:
        return pieces[0]
    return sp.vstack(pieces, format="csr")


class _Margins:
    def __init__(self, char):
        self.char = char
        options = dict(n_features=2 ** (20 if char else 22),
                       alternate_sign=False, norm=None, dtype=np.float32)
        if char:
            self.vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                         preprocessor=_clean, **options)
        else:
            self.vec = HashingVectorizer(analyzer=_word_features, **options)

    def fit(self, texts, y, seed):
        x = _hashed(self.vec, texts)
        n, d = x.shape
        counts = np.zeros((4, d), dtype=np.float32)
        for start in range(0, n, 2048):
            block = x[start:start + 2048]
            labels = y[start:start + 2048]
            for c in range(4):
                idx = block[labels == c].indices
                np.add.at(counts[c], idx, 1)
        df = counts.sum(axis=0)
        self.idf = np.log((n + 1) / (df + 1)).astype(np.float32)
        self.idf += 1
        np.log(x.data, out=x.data)
        x.data += 1
        inplace_csr_column_scale(x, self.idf)
        normalize(x, copy=False)
        self.coef = np.empty((d, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        for c in range(4):
            nc = np.count_nonzero(y == c)
            ratio = np.log((counts[c] + 1) /
                           ((df - counts[c]) * (nc / max(1, n - nc)) + 1))
            scale = (0.65 + np.minimum(np.abs(ratio), 5.0) ** 0.8
                     ).astype(np.float32)
            for start in range(0, n, 4096):
                lo, hi = x.indptr[start], x.indptr[min(start + 4096, n)]
                x.data[lo:hi] *= scale[x.indices[lo:hi]]
            model = LinearSVC(C=1.25, dual=True, tol=0.003, max_iter=300,
                              random_state=seed)
            model.fit(x, y == c)
            self.coef[:, c] = model.coef_[0] * scale
            self.bias[c] = model.intercept_[0]
            if c != 3:
                for start in range(0, n, 4096):
                    lo, hi = x.indptr[start], x.indptr[min(start + 4096, n)]
                    x.data[lo:hi] /= scale[x.indices[lo:hi]]

    def scores(self, texts):
        x = self.vec.transform(texts)
        np.log(x.data, out=x.data)
        x.data += 1
        inplace_csr_column_scale(x, self.idf)
        normalize(x, copy=False)
        return x @ self.coef + self.bias


def _gpu_csr(x):
    x = x.tocsr()
    return torch.sparse_csr_tensor(torch.as_tensor(x.indptr, device="cuda"),
                                   torch.as_tensor(x.indices, device="cuda"),
                                   torch.as_tensor(x.data, device="cuda"),
                                   size=x.shape, device="cuda")


class _Semantic:
    def _weight(self, x):
        np.log(x.data, out=x.data)
        x.data += 1
        inplace_csr_column_scale(x, self.idf)
        return normalize(x, copy=False)

    def _features(self, z):
        z = z * self.whiten
        z = z / torch.linalg.vector_norm(z, dim=1, keepdim=True).clamp_min(1e-8)
        waves = torch.cos(z @ self.freq + self.phase)
        return torch.cat((z, waves * math.sqrt(2 / self.phase.numel()),
                          torch.ones_like(z[:, :1])), dim=1)

    def fit(self, texts, y, seed):
        self.vec = CountVectorizer(preprocessor=_clean, min_df=3,
                                   max_features=65000, dtype=np.float32,
                                   token_pattern=r"(?u)\b\w+\b")
        x = self.vec.fit_transform(texts)
        n, d = x.shape
        df = np.bincount(x.indices, minlength=d)
        self.idf = (1 + np.log((n + 1) / (df + 1))).astype(np.float32)
        x = self._weight(x)
        a = _gpu_csr(x)
        at = _gpu_csr(x.T)
        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        rank = min(384, n, d)
        basis = torch.randn((d, rank), device="cuda", generator=gen)
        for _ in range(4):
            q = torch.linalg.qr(a @ basis, mode="reduced").Q
            basis = torch.linalg.qr(at @ q, mode="reduced").Q
        projected = a @ basis
        eig, rot = torch.linalg.eigh(projected.T @ projected)
        basis = (basis @ rot).contiguous()
        self.whiten = eig.clamp_min(1e-4).pow(-0.22)
        self.projection = basis.cpu().numpy()
        z = projected @ rot
        del a, at, q, projected, x
        width = 4096
        self.freq = torch.randn((rank, width), device="cuda", generator=gen)
        self.freq[:, :width // 2] *= 1.15
        self.freq[:, width // 2:] *= 2.15
        self.phase = torch.rand(width, device="cuda", generator=gen) * (2 * math.pi)
        dim = width + rank + 1
        gram = torch.eye(dim, device="cuda") * 0.23
        rhs = torch.zeros((dim, 4), device="cuda")
        targets = torch.as_tensor(np.eye(4, dtype=np.float32)[y], device="cuda")
        for start in range(0, n, 2048):
            f = self._features(z[start:start + 2048])
            gram.addmm_(f.T, f)
            rhs.addmm_(f.T, targets[start:start + 2048])
        self.solution = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))

    def scores(self, texts):
        x = self._weight(self.vec.transform(texts))
        z = x @ self.projection
        result = np.empty((len(texts), 4), dtype=np.float32)
        block = torch.zeros((128, z.shape[1]), device="cuda")
        for start in range(0, len(z), 128):
            rows = z[start:start + 128]
            block[:len(rows)].copy_(torch.from_numpy(rows))
            scores = self._features(block) @ self.solution
            result[start:start + len(rows)] = scores[:len(rows)].cpu().numpy()
        return result


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        y = np.asarray(y_train, dtype=np.int64)
        self.words = _Margins(False)
        self.words.fit(X_train, y, seed)
        self.chars = _Margins(True)
        self.chars.fit(X_train, y, seed)
        self.semantic = _Semantic()
        self.semantic.fit(X_train, y, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 1024):
            texts = X[start:start + 1024]
            scores = (0.56 * self.words.scores(texts)
                      + 0.32 * self.chars.scores(texts)
                      + 0.68 * self.semantic.scores(texts))
            labels[start:start + len(texts)] = scores.argmax(axis=1)
        return labels
