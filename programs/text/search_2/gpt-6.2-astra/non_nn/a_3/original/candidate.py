import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.utils.parallel import _get_threadpool_controller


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
        matrix.sum_duplicates()
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1.0
        for start in range(0, matrix.nnz, 1000000):
            part = slice(start, start + 1000000)
            matrix.data[part] *= idf[matrix.indices[part]]
        return normalize(matrix, copy=False)

    def _fit_linear(self, matrix, labels, seed, smoothing):
        matrix.sum_duplicates()
        n, size = matrix.shape
        df = np.bincount(matrix.indices, minlength=size)
        idf = (1.0 + np.log((n + 1.0) / (df + 1.0))).astype(np.float32)
        matrix = self._weight(matrix, idf)
        weights = np.empty((size, 4), dtype=np.float32)
        bias = np.empty(4, dtype=np.float32)
        for label in range(4):
            positive = labels == label
            pos_df = np.bincount(matrix[positive].indices, minlength=size)
            n_pos = int(positive.sum())
            ratio = np.log(
                (pos_df + smoothing) / (df - pos_df + smoothing)
                * ((n - n_pos + smoothing) / (n_pos + smoothing))
            )
            scale = (0.4 + np.minimum(np.abs(ratio), 6.0) ** 0.75).astype(
                np.float32
            )
            scaled = matrix.copy()
            for start in range(0, scaled.nnz, 1000000):
                part = slice(start, start + 1000000)
                scaled.data[part] *= scale[scaled.indices[part]]
            svm = LinearSVC(C=2.0, dual=True, tol=0.001, random_state=seed)
            svm.fit(scaled, positive)
            weights[:, label] = svm.coef_[0] * scale
            bias[label] = svm.intercept_[0]
            del scaled
        return matrix, (idf, weights, bias), df

    @staticmethod
    def _cuda_csr(matrix):
        matrix.sort_indices()
        return torch.sparse_csr_tensor(
            torch.as_tensor(matrix.indptr, device="cuda"),
            torch.as_tensor(matrix.indices, device="cuda"),
            torch.as_tensor(matrix.data, device="cuda"),
            size=matrix.shape,
            device="cuda",
        )

    def _fit_projection(self, words, df, seed):
        count = min(100000, words.shape[1])
        self.columns = np.sort(np.argsort(-df, kind="stable")[:count])
        selected = words[:, self.columns].tocsr()
        forward = self._cuda_csr(selected)
        reverse = self._cuda_csr(selected.T.tocsr())
        width = min(544, *selected.shape)
        rank = min(512, width)
        rng = torch.Generator(device="cuda").manual_seed(int(seed))
        samples = torch.randn(
            (words.shape[0], width), generator=rng, device="cuda"
        )
        for _ in range(4):
            basis = torch.linalg.qr(
                torch.sparse.mm(reverse, samples), mode="reduced"
            )[0].contiguous()
            samples = torch.linalg.qr(
                torch.sparse.mm(forward, basis), mode="reduced"
            )[0].contiguous()
            del basis
        reduced = torch.sparse.mm(reverse, samples)
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        projection = (reduced @ axes[:, -rank:]) / values[-rank:].clamp_min(
            1e-8
        ).pow(0.68)
        self.projection = projection.contiguous().cpu().numpy()
        # Use the same sparse accumulation and normalization at fit and prediction.
        return self._embed(selected)

    def _embed(self, selected):
        rows = np.ascontiguousarray(selected @ self.projection)
        norms = np.sqrt(np.einsum("ij,ij->i", rows, rows, optimize=False))
        rows /= np.maximum(norms[:, None], 1e-10)
        return torch.from_numpy(rows).to("cuda")

    @staticmethod
    def _kernel(semantic, lexical):
        semantic.sub_(1.0).mul_(3.2).exp_()
        semantic.add_(lexical, alpha=0.75)
        lexical.square_()
        semantic.add_(lexical, alpha=2.0)
        return semantic

    def _fit_kernel(self, words, labels):
        n = len(labels)
        block_size = 12000
        slices = [
            slice(start, min(start + block_size, n))
            for start in range(0, n, block_size)
        ]
        inverted = [words[part].T.tocsr() for part in slices]
        factors = []
        rhs = torch.as_tensor(
            np.eye(4, dtype=np.float32)[labels], device="cuda"
        )
        for i, rows in enumerate(slices):
            row_factors = []
            for j in range(i + 1):
                cols = slices[j]
                block = torch.empty(
                    (rows.stop - rows.start, cols.stop - cols.start),
                    dtype=torch.float32,
                    device="cuda",
                )
                for start in range(rows.start, rows.stop, 512):
                    end = min(start + 512, rows.stop)
                    lexical = torch.from_numpy(
                        (words[start:end] @ inverted[j]).toarray()
                    ).to("cuda")
                    semantic = self.latent[start:end] @ self.latent[cols].T
                    block[start - rows.start:end - rows.start].copy_(
                        self._kernel(semantic, lexical)
                    )

                if i == j:
                    block.diagonal().add_(0.75)
                    for earlier in row_factors:
                        block.addmm_(earlier, earlier.T, alpha=-1.0)
                    factor = torch.linalg.cholesky(block)
                    rhs[rows] = torch.linalg.solve_triangular(
                        factor, rhs[rows], upper=False
                    )
                else:
                    for k, earlier in enumerate(row_factors):
                        block.addmm_(earlier, factors[j][k].T, alpha=-1.0)
                    factor = torch.linalg.solve_triangular(
                        factors[j][j], block.T, upper=False
                    ).T.contiguous()
                    rhs[rows].addmm_(factor, rhs[cols], alpha=-1.0)
                row_factors.append(factor)
                del block
            factors.append(row_factors)

        for i in reversed(range(len(slices))):
            rows = slices[i]
            rhs[rows] = torch.linalg.solve_triangular(
                factors[i][i].T, rhs[rows], upper=True
            )
            for j in range(i):
                rhs[slices[j]].addmm_(factors[i][j].T, rhs[rows], alpha=-1.0)
        self.dual = rhs.T.contiguous()
        self.inverted = words.T.tocsr()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        with _get_threadpool_controller().limit(limits=1):
            words, self.word_model, df = self._fit_linear(
                self.word.fit_transform(X_train), labels, seed, 0.5
            )
            self.latent = self._fit_projection(words, df, seed)
            self._fit_kernel(words, labels)
            del words, df
            chars, self.char_model, char_df = self._fit_linear(
                self.char.transform(X_train), labels, seed, 2.0
            )
            del chars, char_df
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 64):
            part = slice(start, start + 64)
            words = self._weight(self.word.transform(X[part]), self.word_model[0])
            chars = self._weight(self.char.transform(X[part]), self.char_model[0])
            word_scores = words @ self.word_model[1] + self.word_model[2]
            char_scores = chars @ self.char_model[1] + self.char_model[2]
            linear = torch.from_numpy(0.57 * word_scores + 0.43 * char_scores).to(
                "cuda"
            )
            latent = self._embed(words[:, self.columns].tocsr())
            overlaps = torch.from_numpy((words @ self.inverted).toarray()).to(
                "cuda"
            )
            scores = torch.empty_like(linear)
            for i in range(words.shape[0]):
                semantic = torch.mv(self.latent, latent[i])
                kernel = self._kernel(semantic, overlaps[i])
                scores[i] = linear[i] + 2.4 * torch.mv(self.dual, kernel)
            result[part] = scores.argmax(dim=1).cpu().numpy()
        return result
