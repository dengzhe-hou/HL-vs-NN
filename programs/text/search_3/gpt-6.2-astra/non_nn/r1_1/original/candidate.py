import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_csr_row_scale


def _clean(document):
    return (
        document.lower()
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&quot;", '"')
        .replace("&amp;", "&")
        .replace("&lt;", " ")
        .replace("&gt;", " ")
        .replace("\\", " ")
    )


def _sublinear(matrix):
    matrix.eliminate_zeros()
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1.0
    return matrix


def _normalize_rows(matrix):
    squared_norm = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    inplace_csr_row_scale(matrix, 1.0 / np.sqrt(np.maximum(squared_norm, 1e-20)))
    return matrix


def _gpu_csr(matrix, device):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device=device, dtype=torch.int32),
        torch.as_tensor(matrix.indices, device=device, dtype=torch.int32),
        torch.as_tensor(matrix.data, device=device, dtype=torch.float32),
        size=matrix.shape,
        device=device,
    )


class _LexicalModel:
    def __init__(self, character):
        self.character = character
        options = dict(
            n_features=2**20 if character else 2**21,
            alternate_sign=False,
            norm=None,
            dtype=np.float32,
            preprocessor=_clean,
        )
        if character:
            self.vectorizer = HashingVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), **options
            )
        else:
            self.vectorizer = HashingVectorizer(
                ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b", **options
            )

    def fit(self, texts, labels, seed):
        counts = self.vectorizer.transform(texts)
        counts.sort_indices()
        width = counts.shape[1]
        frequencies = np.empty((4, width), dtype=np.float32)
        for category in range(4):
            subset = counts[labels == category]
            frequencies[category] = np.bincount(subset.indices, minlength=width)
            del subset
        total = frequencies.sum(axis=0)
        idf = np.log((len(texts) + 1.0) / (total + 1.0)).astype(np.float32)
        idf = np.sqrt(1.0 + idf)
        _sublinear(counts)
        counts.data *= idf[counts.indices]
        _normalize_rows(counts)

        self.weights = np.empty((width, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        for category in range(4):
            positive = labels == category
            size = int(positive.sum())
            pos = frequencies[category]
            neg = total - pos
            prior_odds = size / (labels.size - size)
            ratio = np.abs(np.log((pos + 1.0) / (neg * prior_odds + 1.0)))
            scale = 0.45 + np.minimum(ratio, 4.0)
            scaled = counts.copy()
            scaled.data *= scale[scaled.indices]
            model = LinearSVC(
                C=2.0 if self.character else 1.5,
                dual=True,
                tol=0.002,
                max_iter=350,
                random_state=seed,
            )
            model.fit(scaled, positive)
            self.weights[:, category] = model.coef_[0] * scale
            self.bias[category] = model.intercept_[0]
            del scaled, model
        self.idf = idf

    def scores(self, texts):
        counts = _sublinear(self.vectorizer.transform(texts))
        counts.sort_indices()
        counts.data *= self.idf[counts.indices]
        _normalize_rows(counts)
        return counts @ self.weights + self.bias


class _SemanticModel:
    @torch.inference_mode()
    def fit(self, texts, labels, seed):
        device = torch.device("cuda")
        generator = torch.Generator(device=device).manual_seed(int(seed))
        self.vectorizer = TfidfVectorizer(
            preprocessor=_clean,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=3,
            max_features=150000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        documents = self.vectorizer.fit_transform(texts)
        documents.sort_indices()
        forward = _gpu_csr(documents, device)
        transpose = _gpu_csr(documents.T.tocsr(), device)
        rank = min(512, *documents.shape)
        width = min(rank + 32, *documents.shape)
        sketch = torch.randn(
            documents.shape[1], width, generator=generator, device=device
        )
        for _ in range(4):
            left = torch.linalg.qr(forward @ sketch, mode="reduced").Q
            sketch = torch.linalg.qr(transpose @ left, mode="reduced").Q
        del left, transpose
        reduced = forward @ sketch
        covariance = reduced.double().T @ reduced.double()
        values, axes = torch.linalg.eigh(covariance)
        values = values[-rank:].clamp_min(1e-10)
        axes = axes[:, -rank:].float()
        projection = (sketch @ axes) * values.pow(-0.20).float()
        self.projection = projection.cpu().numpy()
        embedded = forward @ projection
        embedded /= embedded.norm(dim=1, keepdim=True).clamp_min(1e-10)
        del documents, forward, reduced, sketch, projection

        count = min(4096, len(texts))
        indices = torch.randperm(len(texts), generator=generator, device=device)[:count]
        anchors = embedded[indices].contiguous()
        targets = torch.eye(4, device=device)[
            torch.as_tensor(labels, device=device, dtype=torch.long)
        ]
        gram = torch.zeros((count, count), dtype=torch.float64, device=device)
        rhs = torch.zeros((count, 4), dtype=torch.float64, device=device)
        for start in range(0, len(texts), 2048):
            dots = embedded[start : start + 2048] @ anchors.T
            features = self._kernel(dots)
            gram.add_((features.T @ features).double())
            rhs.add_((features.T @ targets[start : start + 2048]).double())
        gram += 0.65 * self._kernel(anchors @ anchors.T).double()
        gram.diagonal().add_(0.025)
        self.coefficients = torch.linalg.solve(gram, rhs).float().cpu().contiguous()
        self.anchors = anchors.cpu().contiguous()

    @staticmethod
    def _kernel(dots):
        return dots + 2.0 * dots.square() + torch.exp(4.0 * (dots - 1.0))

    @torch.inference_mode()
    def scores(self, texts):
        documents = self.vectorizer.transform(texts)
        documents.sort_indices()
        embedded = torch.from_numpy(documents @ self.projection)
        result = torch.empty((len(texts), 4), dtype=torch.float32)
        for index, row in enumerate(embedded):
            row = row / row.norm().clamp_min(1e-10)
            features = self._kernel(torch.mv(self.anchors, row))
            result[index] = torch.mv(self.coefficients.T, features)
        return result.numpy()


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        self.word = _LexicalModel(character=False)
        self.word.fit(X_train, labels, seed)
        self.character = _LexicalModel(character=True)
        self.character.fit(X_train, labels, seed)
        self.semantic = _SemanticModel()
        self.semantic.fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        predictions = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            texts = X[start : start + 256]
            scores = 0.49 * self.word.scores(texts)
            scores += 0.31 * self.character.scores(texts)
            scores += 0.80 * self.semantic.scores(texts)
            predictions[start : start + len(texts)] = np.argmax(scores, axis=1)
        return predictions
