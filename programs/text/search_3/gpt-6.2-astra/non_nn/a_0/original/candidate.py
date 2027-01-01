import numpy as np
import torch
from scipy import sparse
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


_tokenize = HashingVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()


def _word_features(document):
    words = _tokenize(_clean(document))
    yield from words
    for i in range(len(words) - 1):
        yield words[i] + " " + words[i + 1]
    for i in range(len(words) - 2):
        yield words[i] + " " + words[i + 1] + " " + words[i + 2]
        yield words[i] + "~" + words[i + 2]
    for word in words[:8]:
        yield "^" + word


def _weight_rows(matrix, idf):
    for start in range(0, matrix.nnz, 1000000):
        sl = slice(start, start + 1000000)
        values = matrix.data[sl]
        np.log(values, out=values)
        values += 1.0
        values *= idf[matrix.indices[sl]]
    return normalize(matrix, copy=False)


class _LexicalModel:
    def __init__(self, character):
        self.character = character
        if character:
            self.vectorizer = HashingVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), preprocessor=_clean,
                n_features=2**20, alternate_sign=False, norm=None, dtype=np.float32,
            )
        else:
            self.vectorizer = HashingVectorizer(
                analyzer=_word_features, n_features=2**22, alternate_sign=False,
                norm=None, dtype=np.float32,
            )

    def fit(self, texts, labels, seed):
        blocks = [
            self.vectorizer.transform(texts[i:i + 1024])
            for i in range(0, len(texts), 1024)
        ]
        counts = sparse.vstack(blocks, format="csr")
        del blocks
        counts.sort_indices()
        width = counts.shape[1]
        frequencies = np.zeros((4, width), dtype=np.float32)
        for i in range(0, len(texts), 1024):
            block = counts[i:i + 1024]
            for k in range(4):
                indices = block[labels[i:i + 1024] == k].indices
                np.add.at(frequencies[k], indices, 1)
        total = frequencies.sum(axis=0)
        self.idf = np.sqrt(1 + np.log((len(texts) + 1.0) / (total + 1.0)))
        counts = _weight_rows(counts, self.idf)
        self.weights = np.empty((width, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        scaled = counts.copy()
        for k in range(4):
            positive = labels == k
            odds = positive.sum() / (len(labels) - positive.sum())
            pos = frequencies[k]
            ratio = np.abs(np.log((pos + 1) / ((total - pos) * odds + 1)))
            scale = 0.45 + np.minimum(ratio, 4)
            for start in range(0, counts.nnz, 1000000):
                sl = slice(start, start + 1000000)
                scaled.data[sl] = counts.data[sl] * scale[counts.indices[sl]]
            model = LinearSVC(
                C=2.0 if self.character else 1.5, dual=True, tol=0.002,
                max_iter=350, random_state=int(seed),
            )
            model.fit(scaled, positive)
            self.weights[:, k] = model.coef_[0] * scale
            self.bias[k] = model.intercept_[0]

    def scores(self, texts):
        counts = self.vectorizer.transform(texts)
        counts.sort_indices()
        return _weight_rows(counts, self.idf) @ self.weights + self.bias


def _gpu_csr(matrix):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=torch.int32, device="cuda"),
        torch.as_tensor(matrix.indices, dtype=torch.int32, device="cuda"),
        torch.as_tensor(matrix.data, dtype=torch.float32, device="cuda"),
        size=matrix.shape, device="cuda",
    )


class _DocumentModel:
    @staticmethod
    def _kernel(dots):
        return dots + 2 * dots.square() + torch.exp(4 * (dots - 1))

    @torch.inference_mode()
    def fit(self, texts, labels, seed):
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        self.vectorizer = TfidfVectorizer(
            preprocessor=_clean, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2),
            min_df=2, max_features=180000, sublinear_tf=True, dtype=np.float32,
        )
        documents = self.vectorizer.fit_transform(texts)
        documents.sort_indices()
        self.postings = documents.T.tocsr()
        self.labels = labels.copy()
        forward = _gpu_csr(documents)
        transpose = _gpu_csr(self.postings)
        rank = min(640, *documents.shape)
        width = min(rank + 32, *documents.shape)
        basis = torch.randn(
            documents.shape[1], width, generator=generator, device="cuda"
        )
        del documents
        for _ in range(4):
            left = torch.linalg.qr(forward @ basis, mode="reduced").Q
            basis = torch.linalg.qr(transpose @ left, mode="reduced").Q
        del left, transpose
        reduced = (forward @ basis).double()
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        del reduced
        projection = (
            (basis @ axes[:, -rank:].float())
            * values[-rank:].clamp_min(1e-10).pow(-0.20).float()
        ).contiguous()
        embedded = forward @ projection
        embedded /= embedded.norm(dim=1, keepdim=True).clamp_min(1e-10)
        self.projection = projection.cpu().numpy()
        del forward, basis, projection

        count = min(8192, len(texts))
        selected = torch.randperm(len(texts), generator=generator, device="cuda")[:count]
        anchors = embedded[selected].contiguous()
        targets = torch.eye(4, device="cuda")[
            torch.as_tensor(labels, dtype=torch.long, device="cuda")
        ]
        gram = torch.zeros((count, count), dtype=torch.float64, device="cuda")
        rhs = torch.zeros((count, 4), dtype=torch.float64, device="cuda")
        for i in range(0, len(texts), 1536):
            features = self._kernel(embedded[i:i + 1536] @ anchors.T).double()
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets[i:i + 1536].double())
        gram += 0.85 * self._kernel(anchors @ anchors.T).double()
        gram.diagonal().add_(0.04)
        self.coef = torch.linalg.solve(gram, rhs).T.float().cpu().contiguous()
        self.anchors = anchors.cpu().contiguous()

    def _neighbor_vote(self, row):
        similarities = row.data
        if similarities.size == 0:
            return np.zeros(4, np.float32)
        if similarities.size > 32:
            threshold = np.partition(similarities, -32)[-32]
        else:
            threshold = 0.0
        keep = similarities >= max(threshold, 0.12)
        values = similarities[keep].astype(np.float64)
        evidence = np.bincount(
            self.labels[row.indices[keep]], weights=values ** 5, minlength=4
        )
        return evidence / (0.033 + evidence.sum())

    @torch.inference_mode()
    def scores(self, texts):
        documents = self.vectorizer.transform(texts)
        documents.sort_indices()
        matches = documents @ self.postings
        embedded = torch.from_numpy(documents @ self.projection)
        scores = np.empty((len(texts), 4), np.float32)
        for i, row in enumerate(embedded):
            unit = row / row.norm().clamp_min(1e-10)
            features = self._kernel(torch.mv(self.anchors, unit))
            scores[i] = torch.mv(self.coef, features).numpy()
            scores[i] += 0.95 * self._neighbor_vote(matches.getrow(i))
        return scores


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        self.word = _LexicalModel(False)
        self.word.fit(X_train, labels, seed)
        self.character = _LexicalModel(True)
        self.character.fit(X_train, labels, seed)
        self.documents = _DocumentModel()
        self.documents.fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        predictions = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 32):
            texts = X[i:i + 32]
            scores = 0.48 * self.word.scores(texts)
            scores += 0.30 * self.character.scores(texts)
            scores += 0.84 * self.documents.scores(texts)
            predictions[i:i + len(texts)] = scores.argmax(axis=1)
        return predictions
