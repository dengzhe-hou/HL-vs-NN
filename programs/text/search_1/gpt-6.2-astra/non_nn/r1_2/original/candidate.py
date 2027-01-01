import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_csr_column_scale


_tokenize = HashingVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()


def _clean(text):
    return (text.lower().replace("&#39;", "'").replace("&quot;", '"')
            .replace("&amp;", "&").replace("#39;", "'")
            .replace("#36;", "$").replace("\\", " "))


def _word_features(text):
    words = _tokenize(_clean(text))
    yield from words
    for i, word in enumerate(words):
        if i < 10:
            yield "H " + word
        if i:
            yield words[i - 1] + " " + word
        if i >= 2:
            yield words[i - 2] + " * " + word
            yield words[i - 2] + " " + words[i - 1] + " " + word


def _hash_vectorizer(size, **kwargs):
    return HashingVectorizer(
        n_features=size, alternate_sign=False, norm=None,
        dtype=np.float32, **kwargs
    )


def _matrix(vec, texts, idf=None):
    matrix = vec.transform(texts).tocsr()
    if idf is None:
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        idf = (np.log((matrix.shape[0] + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1
    inplace_csr_column_scale(matrix, idf)
    normalize(matrix, copy=False)
    return matrix, idf


class _Lexical:
    def __init__(self, vec, smoothing, strength):
        self.vec = vec
        self.smoothing = smoothing
        self.strength = strength

    def fit(self, texts, labels, seed):
        matrix, self.idf = _matrix(self.vec, texts)
        rows, cols = matrix.shape
        totals = np.bincount(matrix.indices, minlength=cols)
        self.weights = np.zeros((cols, 4), dtype=np.float32)
        self.bias = np.zeros(4, dtype=np.float32)
        for c in range(4):
            mask = labels == c
            n = int(mask.sum())
            positive = np.zeros(cols, dtype=np.int64)
            for start in range(0, rows, 4096):
                selected = matrix[start:start + 4096][mask[start:start + 4096]]
                np.add.at(positive, selected.indices, 1)
            prior = n / rows
            ratio = np.log(
                ((positive + self.smoothing * prior) /
                 (totals - positive + self.smoothing * (1 - prior))) *
                ((1 - prior) / prior)
            )
            scale = (0.55 + np.minimum(np.abs(ratio), 5.0)).astype(np.float32)
            scaled = matrix.copy()
            inplace_csr_column_scale(scaled, scale)
            model = LinearSVC(C=self.strength, dual=True, tol=0.001,
                              max_iter=500, random_state=seed)
            model.fit(scaled, mask)
            self.weights[:, c] = model.coef_[0] * scale
            self.bias[c] = model.intercept_[0]
            del scaled

    def scores(self, texts):
        matrix, _ = _matrix(self.vec, texts, self.idf)
        return matrix @ self.weights + self.bias


def _gpu_csr(matrix):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device="cuda"),
        torch.as_tensor(matrix.indices, device="cuda"),
        torch.as_tensor(matrix.data, device="cuda"),
        size=matrix.shape, device="cuda"
    )


class _Semantic:
    def __init__(self):
        self.vec = _hash_vectorizer(
            1 << 17, preprocessor=_clean, ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b"
        )

    def kernel(self, vectors):
        distance = (1.0 - vectors @ self.centers.T).clamp_min_(0)
        broad = torch.exp(-1.5 * distance)
        return broad * 0.45 + broad.pow(4) * 0.55

    def fit(self, texts, labels, seed):
        matrix, self.idf = _matrix(self.vec, texts)
        forward = _gpu_csr(matrix)
        transpose = _gpu_csr(matrix.T.tocsr())
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        width = min(256, len(texts), matrix.shape[1])
        basis = torch.randn(matrix.shape[1], width, device="cuda", generator=generator)
        for _ in range(5):
            documents = torch.sparse.mm(forward, basis)
            documents = torch.linalg.qr(documents, mode="reduced").Q.contiguous()
            basis = torch.sparse.mm(transpose, documents)
            basis = torch.linalg.qr(basis, mode="reduced").Q.contiguous()
        documents = torch.sparse.mm(forward, basis)
        values, rotation = torch.linalg.eigh(documents.T @ documents)
        rotation = rotation * values.clamp_min(1e-4).pow(-0.24)
        projection = (basis @ rotation).contiguous()
        self.projection = projection.cpu().numpy()
        documents = torch.sparse.mm(forward, projection)
        documents /= torch.linalg.vector_norm(documents, dim=1, keepdim=True).clamp_min_(1e-8)
        del matrix, forward, transpose, projection, basis

        count = min(6144, len(texts))
        indices = torch.randperm(len(texts), generator=generator, device="cuda")[:count]
        self.centers = documents[indices].contiguous()
        targets = torch.eye(4, device="cuda")[torch.as_tensor(labels, device="cuda").long()]
        targets -= 0.25
        gram = self.kernel(self.centers).double() * 0.65
        gram.diagonal().add_(0.01)
        rhs = torch.zeros(count, 4, dtype=torch.float64, device="cuda")
        for start in range(0, len(texts), 1536):
            features = self.kernel(documents[start:start + 1536]).double()
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets[start:start + 1536].double())
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()

    def scores(self, texts):
        matrix, _ = _matrix(self.vec, texts, self.idf)
        projected = matrix @ self.projection
        result = np.empty((len(texts), 4), dtype=np.float32)
        block = 64
        buffer = torch.zeros(block, projected.shape[1], device="cuda")
        for start in range(0, len(texts), block):
            part = torch.from_numpy(projected[start:start + block])
            n = len(part)
            buffer[:n].copy_(part)
            vectors = buffer / torch.linalg.vector_norm(
                buffer, dim=1, keepdim=True
            ).clamp_min_(1e-8)
            result[start:start + n] = (self.kernel(vectors) @ self.coef)[:n].cpu().numpy()
        return result


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.words = _Lexical(_hash_vectorizer(1 << 21, analyzer=_word_features), 3.0, 2.0)
        self.chars = _Lexical(_hash_vectorizer(
            1 << 20, analyzer="char_wb", ngram_range=(3, 5), preprocessor=_clean
        ), 6.0, 2.5)
        self.words.fit(X_train, y_train, seed)
        self.chars.fit(X_train, y_train, seed)
        self.semantic = _Semantic()
        self.semantic.fit(X_train, y_train, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 512):
            part = X[start:start + 512]
            scores = (0.55 * self.words.scores(part) +
                      0.45 * self.chars.scores(part) +
                      1.15 * self.semantic.scores(part))
            labels[start:start + len(part)] = scores.argmax(axis=1)
        return labels
