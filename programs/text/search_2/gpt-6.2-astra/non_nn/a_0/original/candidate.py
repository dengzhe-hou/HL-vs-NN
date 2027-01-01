import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word = CountVectorizer(
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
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
    def _multiply_columns(matrix, scale):
        for start in range(0, matrix.nnz, 1000000):
            part = slice(start, start + 1000000)
            matrix.data[part] *= scale[matrix.indices[part]]
        return matrix

    @classmethod
    def _weight(cls, matrix, idf):
        matrix.sum_duplicates()
        np.log1p(matrix.data - 1.0, out=matrix.data)
        matrix.data += 1.0
        cls._multiply_columns(matrix, idf)
        return normalize(matrix, copy=False)

    @staticmethod
    def _scale(pos_df, neg_df, n_pos, n_neg, smoothing):
        log_ratio = (
            np.log(pos_df + smoothing)
            - np.log(neg_df + smoothing)
            + np.log((n_neg + smoothing) / (n_pos + smoothing))
        )
        return (0.4 + np.minimum(np.abs(log_ratio), 6.0) ** 0.75).astype(
            np.float32
        )

    @classmethod
    def _linear_fit(cls, matrix, targets, scale, seed, cost):
        cls._multiply_columns(matrix, scale)
        model = LinearSVC(C=cost, dual=True, tol=0.001, random_state=seed)
        model.fit(matrix, targets)
        weights = (model.coef_[0] * scale).astype(np.float32)
        return weights, np.float32(model.intercept_[0])

    def _fit_view(self, matrix, labels, seed, smoothing, pairwise):
        matrix.sum_duplicates()
        size = matrix.shape[1]
        counts = np.bincount(labels, minlength=4)
        df = np.bincount(matrix.indices, minlength=size)
        idf = (1.0 + np.log((len(labels) + 1.0) / (df + 1.0))).astype(np.float32)
        matrix = self._weight(matrix, idf)
        class_df = [
            np.bincount(matrix[labels == k].indices, minlength=size)
            for k in range(4)
        ]
        pairs = [(0, 2), (0, 3), (2, 3)] if pairwise else []
        weights = np.empty((size, 4 + len(pairs)), np.float32)
        biases = np.empty(weights.shape[1], np.float32)
        for k in range(4):
            scale = self._scale(
                class_df[k], df - class_df[k], counts[k],
                len(labels) - counts[k], smoothing,
            )
            weights[:, k], biases[k] = self._linear_fit(
                matrix.copy(), labels == k, scale, seed, 2.0
            )
        for col, (a, b) in enumerate(pairs, 4):
            keep = (labels == a) | (labels == b)
            scale = self._scale(class_df[a], class_df[b], counts[a], counts[b], smoothing)
            weights[:, col], biases[col] = self._linear_fit(
                matrix[keep], labels[keep] == a, scale, seed, 1.5
            )
        return matrix, (idf, weights, biases), df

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
    def _kernel(sim):
        return torch.exp(3.0 * (sim - 1.0))

    @torch.inference_mode()
    def _fit_semantic(self, words, df, labels, seed):
        self.semantic_columns = np.flatnonzero(df >= 5)
        matrix = words[:, self.semantic_columns].tocsr()
        rank = min(448, min(matrix.shape) - 1)
        width = min(rank + 32, *matrix.shape)
        forward = self._gpu_sparse(matrix)
        transposed = self._gpu_sparse(matrix.T.tocsr())
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        sample = torch.randn((len(labels), width), generator=generator, device="cuda")
        for _ in range(4):
            basis = torch.linalg.qr(torch.sparse.mm(transposed, sample))[0].contiguous()
            sample = torch.linalg.qr(torch.sparse.mm(forward, basis))[0].contiguous()
            del basis
        reduced = torch.sparse.mm(transposed, sample)
        del sample, transposed
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        projection = (reduced @ axes[:, -rank:]) / values[-rank:].clamp_min(1e-8).pow(0.675)
        del reduced
        latent = torch.sparse.mm(forward, projection)
        latent /= latent.norm(dim=1, keepdim=True).clamp_min(1e-10)
        self.projection = np.zeros((words.shape[1], rank), dtype=np.float32)
        self.projection[self.semantic_columns] = projection.cpu().numpy()
        del forward, projection

        rng = np.random.default_rng(seed)
        count = min(8192, len(labels))
        chosen = rng.choice(len(labels), size=count, replace=False)
        centers = latent[torch.as_tensor(chosen, device="cuda")].contiguous()
        targets = torch.as_tensor(np.eye(4, dtype=np.float32)[labels], device="cuda")
        gram = self._kernel(centers @ centers.T).double()
        gram *= 1.5
        gram.diagonal().add_(0.01)
        rhs = torch.zeros((count, 4), dtype=torch.float64, device="cuda")
        for start in range(0, len(labels), 1536):
            part = slice(start, start + 1536)
            features = self._kernel(latent[part] @ centers.T).double()
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets[part].double())
        coefficients = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
        self.centers = centers.cpu().numpy()
        self.kernel_weights = coefficients.float().cpu().numpy()

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.labels = np.array(y_train, dtype=np.int64, copy=True)
        words, self.word_model, df = self._fit_view(
            self.word.fit_transform(X_train), self.labels, seed, 0.5, True
        )
        self._fit_semantic(words, df, self.labels, seed)
        self.postings = words.T.tocsr()
        del words, df
        char_counts = sparse.vstack(
            [
                self.char.transform(X_train[start:start + 1024])
                for start in range(0, len(X_train), 1024)
            ],
            format="csr",
        )
        _, self.char_model, _ = self._fit_view(
            char_counts, self.labels, seed, 2.0, False
        )
        return self

    def _neighbor_vote(self, indices, similarities):
        if not similarities.size:
            return np.zeros(4, dtype=np.float64)
        threshold = max(0.12, 0.65 * float(similarities.max()))
        if similarities.size > 24:
            threshold = max(threshold, np.partition(similarities, -24)[-24])
        keep = similarities >= threshold
        strength = similarities[keep].astype(np.float64) ** 5
        votes = np.bincount(
            self.labels[indices[keep]], weights=strength, minlength=4
        )
        return votes / (0.035 + strength.sum())

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 32):
            part = slice(start, start + 32)
            words = self._weight(self.word.transform(X[part]), self.word_model[0])
            chars = self._weight(self.char.transform(X[part]), self.char_model[0])
            word_scores = words @ self.word_model[1] + self.word_model[2]
            char_scores = chars @ self.char_model[1] + self.char_model[2]
            scores = 0.56 * word_scores[:, :4] + 0.44 * char_scores
            neighbors = words @ self.postings
            for i, row in enumerate(words @ self.projection):
                row /= max(float(np.linalg.norm(row)), 1e-10)
                similarity = np.einsum("ij,j->i", self.centers, row, optimize=False)
                semantic = np.einsum(
                    "i,ij->j", np.exp(3.0 * (similarity - 1.0)),
                    self.kernel_weights, optimize=False,
                )
                edges = slice(neighbors.indptr[i], neighbors.indptr[i + 1])
                vote = self._neighbor_vote(neighbors.indices[edges], neighbors.data[edges])
                combined = scores[i] + 0.95 * semantic + 0.95 * vote
                leaders = np.argsort(combined)[-2:]
                a, b = sorted(leaders.tolist())
                col = {(0, 2): 4, (0, 3): 5, (2, 3): 6}.get((a, b))
                if col is not None:
                    correction = 0.32 * (
                        word_scores[i, col]
                        - 0.5 * (word_scores[i, a] - word_scores[i, b])
                    )
                    result[start + i] = a if combined[a] + correction >= combined[b] else b
                else:
                    result[start + i] = leaders[-1]
        return result
