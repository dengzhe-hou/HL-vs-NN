import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.parallel import _get_threadpool_controller
from sklearn.utils.sparsefuncs import inplace_csr_column_scale


def _counts(vectorizer, texts):
    matrix = vectorizer.transform(texts).tocsr()
    matrix.sort_indices()
    return matrix


def _document_frequency(matrix):
    return np.bincount(matrix.indices, minlength=matrix.shape[1])


def _weight_counts(matrix, idf):
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1.0
    inplace_csr_column_scale(matrix, idf)
    return normalize(matrix, norm="l2", copy=False)


class _LinearTextModel:
    def __init__(self, vectorizer, cost, smoothing):
        self.vectorizer = vectorizer
        self.cost = cost
        self.smoothing = smoothing

    def fit(self, texts, labels, seed):
        matrix = _counts(self.vectorizer, texts)
        n, width = matrix.shape
        df = _document_frequency(matrix)
        self.idf = (1.0 + np.log((n + 1.0) / (df + 1.0))).astype(np.float32)
        matrix = _weight_counts(matrix, self.idf)
        self.weights = np.empty((width, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)

        for label in range(4):
            positive = labels == label
            n_pos = int(positive.sum())
            pos_df = _document_frequency(matrix[positive])
            prior = n_pos / n
            pos_rate = (pos_df + self.smoothing * prior) / n_pos
            neg_rate = (df - pos_df + self.smoothing * (1.0 - prior)) / (n - n_pos)
            ratio = np.abs(np.log(pos_rate / neg_rate))
            scale = (0.40 + np.minimum(ratio, 5.0) ** 0.8).astype(np.float32)

            scaled = matrix.copy()
            inplace_csr_column_scale(scaled, scale)
            svm = LinearSVC(
                C=self.cost,
                dual=True,
                tol=0.001,
                max_iter=1000,
                random_state=seed,
            )
            svm.fit(scaled, positive)
            self.weights[:, label] = svm.coef_[0] * scale
            self.bias[label] = svm.intercept_[0]
            del scaled

    def scores(self, texts):
        matrix = _weight_counts(_counts(self.vectorizer, texts), self.idf)
        return matrix @ self.weights + self.bias


def _gpu_csr(matrix):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=torch.int32, device="cuda"),
        torch.as_tensor(matrix.indices, dtype=torch.int32, device="cuda"),
        torch.as_tensor(matrix.data, dtype=torch.float32, device="cuda"),
        size=matrix.shape,
        device="cuda",
    )


def _unit_rows(tensor):
    return tensor / torch.linalg.vector_norm(tensor, dim=1, keepdim=True).clamp_min(1e-8)


def _kernel(similarity):
    return (3.0 * (similarity - 1.0)).exp() + 0.25 * similarity


class _SemanticModel:
    def fit(self, texts, labels, seed):
        self.vectorizer = CountVectorizer(
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            min_df=2,
            max_features=100000,
            dtype=np.float32,
        )
        matrix = self.vectorizer.fit_transform(texts).tocsr()
        matrix.sort_indices()
        n, width = matrix.shape
        df = _document_frequency(matrix)
        self.idf = np.log1p(n / (1.0 + df)).astype(np.float32)
        matrix = _weight_counts(matrix, self.idf)

        forward = _gpu_csr(matrix)
        transpose = _gpu_csr(matrix.T.tocsr())
        generator = torch.Generator(device="cuda").manual_seed(seed)
        rank = min(320, width, n)
        basis = torch.randn(width, rank, device="cuda", generator=generator)
        for _ in range(4):
            docs = torch.linalg.qr(torch.sparse.mm(forward, basis), mode="reduced").Q
            basis = torch.linalg.qr(torch.sparse.mm(transpose, docs), mode="reduced").Q

        projected = torch.sparse.mm(forward, basis)
        eigenvalues, rotation = torch.linalg.eigh(projected.T @ projected)
        transform = rotation * eigenvalues.clamp_min(1e-5).pow(-0.18)
        projection = (basis @ transform).contiguous()
        self.projection = projection.cpu().numpy()
        features = _unit_rows(torch.sparse.mm(forward, projection))
        del projected, docs, basis, forward, transpose, matrix

        count = min(4096, n)
        indices = torch.randperm(n, generator=generator, device="cuda")[:count]
        centers = features[indices].contiguous()
        gram = _kernel(centers @ centers.T).double()
        gram *= 0.8
        gram.diagonal().add_(0.02)
        rhs = torch.zeros(count, 4, dtype=torch.float64, device="cuda")
        targets = torch.full((n, 4), -1.0, device="cuda")
        targets.scatter_(1, torch.as_tensor(labels, device="cuda").long()[:, None], 1.0)
        for start in range(0, n, 2048):
            block = _kernel(features[start:start + 2048] @ centers.T).double()
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, targets[start:start + 2048].double())

        coefficients = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
        self.centers = centers.cpu()
        self.coefficients = coefficients.float().T.contiguous().cpu()

    def scores(self, texts):
        matrix = _weight_counts(_counts(self.vectorizer, texts), self.idf)
        features = _unit_rows(torch.from_numpy(matrix @ self.projection))
        result = np.empty((len(texts), 4), dtype=np.float32)
        for i, feature in enumerate(features):
            response = _kernel(torch.mv(self.centers, feature))
            result[i] = torch.mv(self.coefficients, response).numpy()
        return result


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        labels = np.asarray(y_train, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            self.semantic = _SemanticModel()
            self.semantic.fit(X_train, labels, int(seed))
            word = HashingVectorizer(
                n_features=2 ** 21,
                ngram_range=(1, 3),
                token_pattern=r"(?u)\b\w+\b",
                strip_accents="unicode",
                alternate_sign=False,
                norm=None,
                dtype=np.float32,
            )
            char = HashingVectorizer(
                n_features=2 ** 20,
                analyzer="char_wb",
                ngram_range=(3, 5),
                strip_accents="unicode",
                alternate_sign=False,
                norm=None,
                dtype=np.float32,
            )
            self.word = _LinearTextModel(word, 3.0, 6.0)
            self.char = _LinearTextModel(char, 4.0, 10.0)
            self.word.fit(X_train, labels, seed)
            self.char.fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        predictions = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            texts = X[start:start + 256]
            scores = 0.46 * self.word.scores(texts)
            scores += 0.32 * self.char.scores(texts)
            scores += 0.22 * self.semantic.scores(texts)
            predictions[start:start + len(texts)] = scores.argmax(axis=1)
        return predictions
