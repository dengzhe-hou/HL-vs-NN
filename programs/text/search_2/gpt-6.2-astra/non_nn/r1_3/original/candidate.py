import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word = CountVectorizer(
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            dtype=np.float32,
        )
        self.char = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2**20,
            alternate_sign=False,
            norm=None,
            dtype=np.float32,
        )

    @staticmethod
    def _weight(matrix, idf):
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1.0
        for start in range(0, matrix.nnz, 1000000):
            part = slice(start, start + 1000000)
            matrix.data[part] *= idf[matrix.indices[part]]
        return normalize(matrix, copy=False)

    def _fit_view(self, matrix, labels, seed, smoothing):
        matrix.sum_duplicates()
        n, size = matrix.shape
        df = np.bincount(matrix.indices, minlength=size)
        idf = (np.log((n + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)
        matrix = self._weight(matrix, idf)
        weights = np.empty((size, 4), dtype=np.float32)
        biases = np.empty(4, dtype=np.float32)
        for label in range(4):
            positive = labels == label
            pos_df = np.bincount(matrix[positive].indices, minlength=size)
            n_pos = int(positive.sum())
            ratio = np.log(
                ((pos_df + smoothing) / (n_pos + smoothing))
                * ((n - n_pos + smoothing) / (df - pos_df + smoothing))
            )
            scale = (0.40 + np.minimum(np.abs(ratio), 6.0) ** 0.75).astype(
                np.float32
            )
            scaled = matrix.copy()
            for start in range(0, scaled.nnz, 1000000):
                part = slice(start, start + 1000000)
                scaled.data[part] *= scale[scaled.indices[part]]
            svm = LinearSVC(C=2.0, dual=True, tol=0.001, random_state=seed)
            svm.fit(scaled, positive)
            weights[:, label] = svm.coef_[0] * scale
            biases[label] = svm.intercept_[0]
            del scaled
        return matrix, (idf, weights, biases)

    @staticmethod
    def _gpu_sparse(matrix):
        matrix.sort_indices()
        return torch.sparse_csr_tensor(
            torch.as_tensor(matrix.indptr, device="cuda"),
            torch.as_tensor(matrix.indices, device="cuda"),
            torch.as_tensor(matrix.data, device="cuda"),
            size=matrix.shape,
            device="cuda",
        )

    @staticmethod
    def _kernel(similarity):
        return torch.exp(3.0 * (similarity - 1.0))

    @torch.inference_mode()
    def _fit_semantic(self, matrix, labels, seed):
        rng = np.random.default_rng(seed)
        device = "cuda"
        rank = min(320, matrix.shape[0] - 1, matrix.shape[1] - 1)
        width = min(rank + 32, *matrix.shape)
        forward = self._gpu_sparse(matrix)
        transposed = self._gpu_sparse(matrix.T.tocsr())
        generator = torch.Generator(device=device).manual_seed(int(seed))
        sample = torch.randn(
            (matrix.shape[0], width), device=device, generator=generator
        )

        def orthogonalize(x):
            return torch.linalg.qr(x, mode="reduced")[0].contiguous()

        for _ in range(4):
            basis = orthogonalize(torch.sparse.mm(transposed, sample))
            sample = orthogonalize(torch.sparse.mm(forward, basis))
            del basis
        reduced = torch.sparse.mm(transposed, sample)
        del sample, transposed
        gram = reduced.T @ reduced
        values, axes = torch.linalg.eigh(gram)
        singular = values[-rank:].clamp_min(1e-8).sqrt()
        projection = (reduced @ axes[:, -rank:]) / singular.pow(1.35)
        del reduced
        self.projection = np.ascontiguousarray(projection.cpu().numpy())
        latent = torch.sparse.mm(forward, projection)
        del forward, projection
        latent /= latent.norm(dim=1, keepdim=True).clamp_min(1e-10)

        count = min(6144, len(labels))
        chosen = rng.choice(len(labels), size=count, replace=False)
        centers = latent[torch.as_tensor(chosen, device=device)].contiguous()
        targets = torch.as_tensor(np.eye(4, dtype=np.float32)[labels], device=device)
        gram = self._kernel(centers @ centers.T).double()
        gram *= 1.5
        gram.diagonal().add_(0.005)
        rhs = torch.zeros((count, 4), dtype=torch.float64, device=device)
        for start in range(0, len(labels), 2048):
            part = slice(start, start + 2048)
            features = self._kernel(latent[part] @ centers.T).double()
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets[part].double())
        coefficients = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
        self.centers = centers.cpu().numpy()
        self.kernel_weights = coefficients.float().cpu().numpy()

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        words, self.word_model = self._fit_view(
            self.word.fit_transform(X_train), labels, seed, 0.5
        )
        self._fit_semantic(words, labels, seed)
        del words
        chars, self.char_model = self._fit_view(
            self.char.transform(X_train), labels, seed, 2.0
        )
        del chars
        return self

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            part = slice(start, start + 256)
            words = self._weight(self.word.transform(X[part]), self.word_model[0])
            chars = self._weight(self.char.transform(X[part]), self.char_model[0])
            word_scores = words @ self.word_model[1] + self.word_model[2]
            char_scores = chars @ self.char_model[1] + self.char_model[2]
            scores = 0.56 * word_scores + 0.44 * char_scores
            for i, row in enumerate(words @ self.projection):
                row /= max(float(np.linalg.norm(row)), 1e-10)
                similarity = np.einsum("ij,j->i", self.centers, row, optimize=False)
                kernel = np.exp(3.0 * (similarity - 1.0))
                semantic = np.einsum(
                    "i,ij->j", kernel, self.kernel_weights, optimize=False
                )
                result[start + i] = np.argmax(scores[i] + 0.95 * semantic)
        return result
