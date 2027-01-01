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
        self.topic = CountVectorizer(
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )

    @staticmethod
    def _scale_columns(matrix, scale):
        for start in range(0, matrix.nnz, 1000000):
            part = slice(start, start + 1000000)
            matrix.data[part] *= scale[matrix.indices[part]]

    @classmethod
    def _weight(cls, matrix, idf):
        matrix.sum_duplicates()
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1.0
        cls._scale_columns(matrix, idf)
        return normalize(matrix, copy=False)

    @staticmethod
    def _idf(df, n):
        return (1.0 + np.log((1.0 + n) / (1.0 + df))).astype(np.float32)

    def _fit_linear(self, matrix, labels, seed, smoothing, pairwise):
        matrix.sum_duplicates()
        n, width = matrix.shape
        df = np.bincount(matrix.indices, minlength=width)
        idf = self._idf(df, n)
        matrix = self._weight(matrix, idf)
        frequencies = [
            np.bincount(matrix[labels == k].indices, minlength=width)
            for k in range(4)
        ]
        counts = np.bincount(labels, minlength=4)
        weights = np.zeros((width, 4), dtype=np.float32)
        bias = np.zeros(4, dtype=np.float32)

        def fit_binary(data, target, left, right, n_left, n_right):
            ratio = np.log(
                ((left + smoothing) / (right + smoothing))
                * ((n_right + smoothing) / (n_left + smoothing))
            )
            scale = (0.40 + np.minimum(np.abs(ratio), 6.0) ** 0.75).astype(
                np.float32
            )
            self._scale_columns(data, scale)
            svm = LinearSVC(C=2.0, dual=True, tol=0.001, random_state=seed)
            svm.fit(data, target)
            return (svm.coef_[0] * scale).astype(np.float32), svm.intercept_[0]

        for k in range(4):
            weights[:, k], bias[k] = fit_binary(
                matrix.copy(), labels == k, frequencies[k], df - frequencies[k],
                counts[k], n - counts[k],
            )

        if pairwise:
            pair_weights = np.zeros_like(weights)
            pair_bias = np.zeros_like(bias)
            for k in range(4):
                for j in range(k):
                    selected = (labels == k) | (labels == j)
                    coef, intercept = fit_binary(
                        matrix[selected], labels[selected] == k,
                        frequencies[k], frequencies[j], counts[k], counts[j],
                    )
                    pair_weights[:, k] += coef
                    pair_weights[:, j] -= coef
                    pair_bias[k] += intercept
                    pair_bias[j] -= intercept
            weights = 0.72 * weights + 0.14 * pair_weights
            bias = 0.72 * bias + 0.14 * pair_bias
        return idf, weights, bias

    @staticmethod
    def _headline_text(texts):
        for text in texts:
            yield text + " " + " ".join(text.split(None, 9)[:9])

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

    def _latent_space(self, matrix, seed):
        rank = min(512, min(matrix.shape) - 1)
        width = min(rank + 48, *matrix.shape)
        forward = self._gpu_sparse(matrix)
        backward = self._gpu_sparse(matrix.T.tocsr())
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        sample = torch.randn(
            (matrix.shape[0], width), generator=generator, device="cuda"
        )
        for _ in range(5):
            basis = torch.linalg.qr(torch.sparse.mm(backward, sample))[0].contiguous()
            sample = torch.linalg.qr(torch.sparse.mm(forward, basis))[0].contiguous()
            del basis
        reduced = torch.sparse.mm(backward, sample)
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        projection = (reduced @ axes[:, -rank:]) / values[-rank:].clamp_min(
            1e-8
        ).pow(0.69)
        self.projection = np.ascontiguousarray(projection.cpu().numpy())
        latent = torch.sparse.mm(forward, projection)
        return (latent / latent.norm(dim=1, keepdim=True).clamp_min(1e-10)).contiguous()

    @staticmethod
    def _kernel(lexical, semantic):
        joint = 0.50 * lexical + 0.50 * semantic
        return (
            0.30 * lexical
            + 0.24 * lexical.square()
            + 0.50 * torch.exp(3.2 * (semantic - 1.0))
            + 0.48 * joint.square()
        )

    def _fit_kernel(self, matrix, labels, seed):
        n = matrix.shape[0]
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        self.topic_idf = self._idf(df, n)
        order = np.random.default_rng(seed).permutation(n)
        matrix = self._weight(matrix[order], self.topic_idf)
        self.latent = self._latent_space(matrix, seed)
        targets = np.eye(4, dtype=np.float32)[labels[order]] - 0.25
        self.alpha = torch.empty((n, 4), device="cuda", dtype=torch.float32)
        groups = np.array_split(np.arange(n), max(1, (n + 23999) // 24000))
        for group in groups:
            begin, end = int(group[0]), int(group[-1]) + 1
            documents = matrix[begin:end]
            index = documents.T.tocsr()
            centers = self.latent[begin:end]
            size = end - begin
            gram = torch.empty((size, size), device="cuda", dtype=torch.float32)
            for start in range(0, size, 256):
                part = slice(start, min(size, start + 256))
                lexical = torch.from_numpy(
                    (documents[part] @ index).toarray()
                ).to(device="cuda")
                gram[part] = self._kernel(lexical, centers[part] @ centers.T)
            gram.diagonal().add_(0.28)
            factor = torch.linalg.cholesky(gram)
            rhs = torch.from_numpy(targets[begin:end]).to(device="cuda")
            self.alpha[begin:end] = torch.cholesky_solve(rhs, factor) / len(groups)
            del factor, gram
        self.topic_index = matrix.T.tocsr()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        self.word_model = self._fit_linear(
            self.word.fit_transform(X_train), labels, seed, 0.5, True
        )
        self.char_model = self._fit_linear(
            self.char.transform(X_train), labels, seed, 2.0, False
        )
        topics = self.topic.fit_transform(self._headline_text(X_train))
        topics.sum_duplicates()
        self._fit_kernel(topics, labels, seed)
        return self

    def _linear_scores(self, vectorizer, model, texts):
        idf, weights, bias = model
        return self._weight(vectorizer.transform(texts), idf) @ weights + bias

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 64):
            part = slice(start, start + 64)
            texts = X[part]
            scores = 0.57 * self._linear_scores(self.word, self.word_model, texts)
            scores += 0.43 * self._linear_scores(self.char, self.char_model, texts)
            topics = self._weight(
                self.topic.transform(self._headline_text(texts)), self.topic_idf
            )
            rows = torch.from_numpy(topics @ self.projection).to(device="cuda")
            lexical = torch.from_numpy(
                (topics @ self.topic_index).toarray()
            ).to(device="cuda")
            kernel_scores = torch.empty((len(texts), 4), device="cuda")
            for i in range(len(texts)):
                row = rows[i] / rows[i].norm().clamp_min(1e-10)
                similarity = torch.mv(self.latent, row)
                kernel = self._kernel(lexical[i], similarity)
                kernel_scores[i] = torch.mv(self.alpha.T, kernel)
            result[part] = np.argmax(scores + 1.6 * kernel_scores.cpu().numpy(), axis=1)
        return result
