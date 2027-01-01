import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        word_options = dict(
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            min_df=2,
            dtype=np.float32,
        )
        self.word = CountVectorizer(ngram_range=(1, 2), **word_options)
        self.lead = CountVectorizer(ngram_range=(1, 2), **word_options)
        self.char = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=2**20,
            alternate_sign=False,
            norm=None,
            dtype=np.float32,
        )
        self.pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]

    @staticmethod
    def _leads(texts):
        for text in texts:
            yield " ".join(text.split(None, 9)[:9])

    @staticmethod
    def _multiply_columns(matrix, factors):
        for start in range(0, matrix.nnz, 1000000):
            part = slice(start, start + 1000000)
            matrix.data[part] *= factors[matrix.indices[part]]

    @classmethod
    def _weight(cls, matrix, idf):
        matrix.sum_duplicates()
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1
        cls._multiply_columns(matrix, idf)
        return normalize(matrix, copy=False)

    @classmethod
    def _fit_weight(cls, matrix):
        matrix.sum_duplicates()
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        idf = (1 + np.log((matrix.shape[0] + 1) / (df + 1))).astype(np.float32)
        return cls._weight(matrix, idf), idf

    @staticmethod
    def _join(words, leads):
        leads.data *= np.float32(0.48)
        return sparse.hstack((words, leads), format="csr", dtype=np.float32)

    def _fit_linear(self, matrix, labels, seed, smoothing, pairwise):
        size = matrix.shape[1]
        counts = np.bincount(labels, minlength=4)
        dfs = np.empty((4, size), dtype=np.int32)
        for k in range(4):
            dfs[k] = np.bincount(matrix[labels == k].indices, minlength=size)
        total = dfs.sum(axis=0)
        tasks = [(k, None) for k in range(4)]
        if pairwise:
            tasks.extend(self.pairs)
        weights = np.empty((size, len(tasks)), dtype=np.float32)
        biases = np.empty(len(tasks), dtype=np.float32)
        for t, (i, j) in enumerate(tasks):
            if j is None:
                sub = matrix.copy()
                target = labels == i
                other = total - dfs[i]
                n_other = len(labels) - counts[i]
            else:
                mask = (labels == i) | (labels == j)
                sub = matrix[mask]
                target = labels[mask] == i
                other = dfs[j]
                n_other = counts[j]
            ratio = np.log(
                ((dfs[i] + smoothing) / (other + smoothing))
                * ((n_other + smoothing) / (counts[i] + smoothing))
            )
            scale = (0.4 + np.minimum(np.abs(ratio), 6) ** 0.75).astype(np.float32)
            self._multiply_columns(sub, scale)
            svm = LinearSVC(C=2.0, dual=True, tol=0.001, random_state=seed)
            svm.fit(sub, target)
            weights[:, t] = svm.coef_[0] * scale
            biases[t] = svm.intercept_[0]
            del sub
        return weights, biases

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
        rank = min(384, min(matrix.shape) - 1)
        width = min(rank + 32, *matrix.shape)
        forward = self._gpu_sparse(matrix)
        transposed = self._gpu_sparse(matrix.T.tocsr())
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        sample = torch.randn(
            (matrix.shape[0], width), device="cuda", generator=generator
        )
        for _ in range(4):
            basis = torch.linalg.qr(
                torch.sparse.mm(transposed, sample), mode="reduced"
            )[0].contiguous()
            sample = torch.linalg.qr(
                torch.sparse.mm(forward, basis), mode="reduced"
            )[0].contiguous()
            del basis
        reduced = torch.sparse.mm(transposed, sample)
        del sample, transposed
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        projection = (reduced @ axes[:, -rank:]) / values[-rank:].clamp_min(
            1e-8
        ).pow(0.675)
        del reduced
        self.projection = np.ascontiguousarray(projection.cpu().numpy())
        latent = torch.sparse.mm(forward, projection)
        del forward, projection
        latent /= latent.norm(dim=1, keepdim=True).clamp_min(1e-10)
        count = min(8192, len(labels))
        chosen = np.random.default_rng(seed).choice(len(labels), count, replace=False)
        centers = latent[torch.as_tensor(chosen, device="cuda")].contiguous()
        targets = torch.as_tensor(np.eye(4)[labels], device="cuda")
        gram = self._kernel(centers @ centers.T).double()
        gram *= 1.5
        gram.diagonal().add_(0.01)
        rhs = torch.zeros((count, 4), dtype=torch.float64, device="cuda")
        for start in range(0, len(labels), 2048):
            part = slice(start, start + 2048)
            features = self._kernel(latent[part] @ centers.T).double()
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets[part])
        coefficients = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
        self.centers = centers.cpu().numpy()
        self.kernel_weights = coefficients.float().cpu().numpy()

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        words, self.word_idf = self._fit_weight(self.word.fit_transform(X_train))
        self._fit_semantic(words, labels, seed)
        leads, self.lead_idf = self._fit_weight(
            self.lead.fit_transform(self._leads(X_train))
        )
        combined = self._join(words, leads)
        self.word_weights, self.word_bias = self._fit_linear(
            combined, labels, seed, 0.6, True
        )
        del combined, leads
        order = np.argsort(labels, kind="stable")
        self.boundaries = np.searchsorted(labels[order], np.arange(5))
        self.neighbors = words[order].T.tocsr()
        del words
        chars, self.char_idf = self._fit_weight(self.char.transform(X_train))
        self.char_weights, self.char_bias = self._fit_linear(
            chars, labels, seed, 2.0, False
        )
        return self

    def _local_scores(self, words):
        similarity = (words @ self.neighbors).toarray()
        evidence = np.empty((words.shape[0], 4), dtype=np.float32)
        for k in range(4):
            group = similarity[:, self.boundaries[k]:self.boundaries[k + 1]]
            count = min(6, group.shape[1])
            top = np.partition(group, group.shape[1] - count, axis=1)[:, -count:]
            evidence[:, k] = (
                0.65 * top.max(axis=1) + 0.35 * top.mean(axis=1)
            )
        return evidence

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 48):
            part = X[start:start + 48]
            words = self._weight(self.word.transform(part), self.word_idf)
            leads = self._weight(self.lead.transform(self._leads(part)), self.lead_idf)
            chars = self._weight(self.char.transform(part), self.char_idf)
            word_scores = self._join(words, leads) @ self.word_weights + self.word_bias
            char_scores = chars @ self.char_weights + self.char_bias
            scores = 0.55 * word_scores[:, :4] + 0.45 * char_scores
            for t, (i, j) in enumerate(self.pairs):
                margin = np.clip(word_scores[:, 4 + t], -1.75, 1.75)
                scores[:, i] += 0.11 * margin
                scores[:, j] -= 0.11 * margin
            local = self._local_scores(words)
            scores += (0.75 + 2.0 * local) * local
            for i, row in enumerate(words @ self.projection):
                row /= max(float(np.linalg.norm(row)), 1e-10)
                similarity = np.einsum("ij,j->i", self.centers, row, optimize=False)
                kernel = np.exp(3.0 * (similarity - 1.0))
                semantic = np.einsum(
                    "i,ij->j", kernel, self.kernel_weights, optimize=False
                )
                result[start + i] = np.argmax(scores[i] + 1.15 * semantic)
        return result
