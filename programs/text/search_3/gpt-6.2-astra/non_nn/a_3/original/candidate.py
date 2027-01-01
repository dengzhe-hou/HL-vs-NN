import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def _clean(document):
    return (
        document.lower()
        .replace("&amp;", "&")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&quot;", '"')
        .replace("&lt;", " ")
        .replace("&gt;", " ")
        .replace("\\", " ")
    )


def _weight_rows(matrix, idf):
    matrix.sort_indices()
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1.0
    matrix.data *= idf[matrix.indices]
    return normalize(matrix, copy=False)


def _gpu_csr(matrix):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.indices, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.data, device="cuda", dtype=torch.float32),
        size=matrix.shape,
        device="cuda",
    )


class _LexicalModel:
    def __init__(self, character):
        self.character = character
        options = dict(
            n_features=2**20 if character else 2**22,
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
        sizes = np.bincount(labels, minlength=4)
        for category in range(4):
            subset = counts[labels == category]
            frequencies[category] = np.bincount(subset.indices, minlength=width)
            del subset
        total = frequencies.sum(axis=0)
        self.idf = np.sqrt(1.0 + np.log((len(texts) + 1.0) / (total + 1.0)))
        counts = _weight_rows(counts, self.idf)
        self.weights = np.empty((width, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)

        for category in range(4):
            pos = frequencies[category]
            neg = total - pos
            odds = sizes[category] / (len(texts) - sizes[category])
            scale = 0.45 + np.minimum(
                np.abs(np.log((pos + 1.0) / (neg * odds + 1.0))), 4.0
            )
            scaled = counts.copy()
            scaled.data *= scale[scaled.indices]
            model = LinearSVC(
                C=2.0 if self.character else 1.5,
                dual=True,
                tol=0.002,
                max_iter=350,
                random_state=seed,
            )
            model.fit(scaled, labels == category)
            self.weights[:, category] = model.coef_[0] * scale
            self.bias[category] = model.intercept_[0]
            del scaled, model

        if not self.character:
            mask = (labels == 2) | (labels == 3)
            odds = sizes[3] / sizes[2]
            scale = 0.55 + np.minimum(
                np.abs(np.log((frequencies[3] + 1) / (frequencies[2] * odds + 1))),
                4.0,
            )
            pair = counts[mask]
            pair.data *= scale[pair.indices]
            model = LinearSVC(C=1.6, dual=True, tol=0.002, random_state=seed)
            model.fit(pair, labels[mask] == 3)
            self.pair_weights = (model.coef_[0] * scale).astype(np.float32)
            self.pair_bias = float(model.intercept_[0])

    def scores(self, texts):
        counts = _weight_rows(self.vectorizer.transform(texts), self.idf)
        scores = counts @ self.weights + self.bias
        if not self.character:
            margin = counts @ self.pair_weights + self.pair_bias
            correction = 0.28 * (margin - 0.5 * (scores[:, 3] - scores[:, 2]))
            scores[:, 3] += correction
            scores[:, 2] -= correction
        return scores


class _SemanticModel:
    @staticmethod
    def _kernel(dots):
        return dots + 2.0 * dots.square() + torch.exp(4.0 * (dots - 1.0))

    @torch.inference_mode()
    def fit(self, texts, labels, seed):
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        self.vectorizer = TfidfVectorizer(
            preprocessor=_clean,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=2,
            max_features=180000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        documents = self.vectorizer.fit_transform(texts)
        documents.sort_indices()
        self.postings = documents.T.tocsr()
        self.labels = labels.copy()
        forward = _gpu_csr(documents)
        transpose = _gpu_csr(self.postings)
        rank = min(640, *documents.shape)
        width = min(rank + 32, *documents.shape)
        sketch = torch.randn(
            documents.shape[1], width, generator=generator, device="cuda"
        )
        for _ in range(4):
            left = torch.linalg.qr(forward @ sketch, mode="reduced").Q
            sketch = torch.linalg.qr(transpose @ left, mode="reduced").Q
        del left, transpose, documents
        reduced = (forward @ sketch).double()
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        projection = (sketch @ axes[:, -rank:].float()) * (
            values[-rank:].clamp_min(1e-10).pow(-0.20).float()
        )
        self.projection = projection.cpu().numpy()
        embedded = forward @ projection
        embedded /= embedded.norm(dim=1, keepdim=True).clamp_min(1e-10)
        del forward, reduced, sketch, projection

        count = min(6144, len(texts))
        indices = torch.randperm(len(texts), generator=generator, device="cuda")[:count]
        anchors = embedded[indices].contiguous()
        targets = torch.eye(4, device="cuda")[torch.as_tensor(labels, device="cuda")]
        gram = torch.zeros((count, count), dtype=torch.float64, device="cuda")
        rhs = torch.zeros((count, 4), dtype=torch.float64, device="cuda")
        for start in range(0, len(texts), 2048):
            features = self._kernel(embedded[start : start + 2048] @ anchors.T)
            gram.add_((features.T @ features).double())
            rhs.add_((features.T @ targets[start : start + 2048]).double())
        gram += 0.65 * self._kernel(anchors @ anchors.T).double()
        gram.diagonal().add_(0.025)
        self.coefficients = torch.linalg.solve(gram, rhs).float().cpu().T.contiguous()
        self.anchors = anchors.cpu().contiguous()

    def _neighbor_scores(self, documents):
        similarities = documents @ self.postings
        scores = np.zeros((documents.shape[0], 4), dtype=np.float32)
        for i in range(documents.shape[0]):
            begin, end = similarities.indptr[i : i + 2]
            values = similarities.data[begin:end]
            if not values.size:
                continue
            indices = similarities.indices[begin:end]
            # Include all ties at the cutoff, including duplicate training stories.
            if values.size > 16:
                threshold = np.partition(values, -16)[-16]
                selected = values >= threshold
                indices = indices[selected]
                values = values[selected]
            weights = values.astype(np.float64) ** 6
            votes = np.bincount(self.labels[indices], weights=weights, minlength=4)
            peak = float(values.max())
            strength = 0.25 * peak + 2.4 * peak**3
            scores[i] = votes * (strength / max(votes.sum(), 1e-30))
        return scores

    @torch.inference_mode()
    def scores(self, texts):
        documents = self.vectorizer.transform(texts)
        documents.sort_indices()
        embedded = torch.from_numpy(documents @ self.projection)
        result = torch.empty((len(texts), 4), dtype=torch.float32)
        for index, row in enumerate(embedded):
            row = row / row.norm().clamp_min(1e-10)
            features = self._kernel(torch.mv(self.anchors, row))
            result[index] = torch.mv(self.coefficients, features)
        return result.numpy(), self._neighbor_scores(documents)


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
        for start in range(0, len(X), 32):
            texts = X[start : start + 32]
            scores = 0.49 * self.word.scores(texts)
            scores += 0.31 * self.character.scores(texts)
            semantic, neighbors = self.semantic.scores(texts)
            scores += 0.80 * semantic
            scores += neighbors
            predictions[start : start + len(texts)] = scores.argmax(axis=1)
        return predictions
