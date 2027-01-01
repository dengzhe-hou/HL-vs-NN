import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def _clean(text):
    return (
        text.lower()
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
    for first, second in zip(words, words[1:]):
        yield first + " " + second
    for first, second, third in zip(words, words[1:], words[2:]):
        yield first + " " + second + " " + third
        yield first + " ~ " + third
    for word in words[:10]:
        yield "^ " + word
    for first, second in zip(words[:9], words[1:10]):
        yield "^ " + first + " " + second


def _weight_rows(matrix, idf):
    matrix.sort_indices()
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1.0
    for start in range(0, matrix.nnz, 1000000):
        section = slice(start, start + 1000000)
        matrix.data[section] *= idf[matrix.indices[section]]
    return normalize(matrix, copy=False)


class _LexicalModel:
    def __init__(self, character):
        self.character = character
        options = dict(alternate_sign=False, norm=None, dtype=np.float32)
        if character:
            self.vectorizer = HashingVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                preprocessor=_clean,
                n_features=2**20,
                **options,
            )
        else:
            self.vectorizer = HashingVectorizer(
                analyzer=_word_features, n_features=2**22, **options
            )

    def fit(self, texts, labels, seed):
        counts = self.vectorizer.transform(texts)
        width = counts.shape[1]
        frequencies = np.zeros((4, width), dtype=np.float32)
        for start in range(0, len(texts), 4096):
            stop = min(start + 4096, len(texts))
            chunk = counts[start:stop]
            for category in range(4):
                indices = chunk[labels[start:stop] == category].indices
                np.add.at(frequencies[category], indices, 1)
        total = frequencies.sum(axis=0)
        self.idf = np.sqrt(1 + np.log((len(texts) + 1) / (total + 1)))
        counts = _weight_rows(counts, self.idf)
        self.weights = np.empty((width, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        scaled = counts.copy()
        for category in range(4):
            positive = labels == category
            size = int(positive.sum())
            prior_odds = size / (len(texts) - size)
            pos = frequencies[category]
            ratio = np.abs(np.log((pos + 1) / ((total - pos) * prior_odds + 1)))
            scale = 0.45 + np.minimum(ratio, 4)
            for start in range(0, counts.nnz, 1000000):
                section = slice(start, start + 1000000)
                scaled.data[section] = counts.data[section] * scale[counts.indices[section]]
            model = LinearSVC(
                C=2.0 if self.character else 1.5,
                dual=True,
                tol=0.002,
                max_iter=400,
                random_state=seed,
            )
            model.fit(scaled, positive)
            self.weights[:, category] = model.coef_[0] * scale
            self.bias[category] = model.intercept_[0]

    def scores(self, texts):
        matrix = _weight_rows(self.vectorizer.transform(texts), self.idf)
        return matrix @ self.weights + self.bias


def _gpu_csr(matrix):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.indices, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.data, device="cuda", dtype=torch.float32),
        size=matrix.shape,
        device="cuda",
    )


def _kernel(dots):
    square = dots.square()
    local = dots.sub(1).mul_(5).exp_()
    return local.add_(square, alpha=1.6).add_(dots).add_(0.04)


class _SemanticModel:
    def fit(self, texts, labels, seed):
        self.vectorizer = TfidfVectorizer(
            preprocessor=_clean,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            min_df=3,
            max_features=180000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        documents = self.vectorizer.fit_transform(texts)
        documents.sort_indices()
        forward = _gpu_csr(documents)
        transpose = _gpu_csr(documents.T.tocsr())
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        rank = min(768, *documents.shape)
        width = min(rank + 48, *documents.shape)
        sketch = torch.randn(documents.shape[1], width, generator=generator, device="cuda")
        for _ in range(4):
            left = torch.linalg.qr(forward @ sketch, mode="reduced").Q
            sketch = torch.linalg.qr(transpose @ left, mode="reduced").Q
        del transpose, left
        reduced = (forward @ sketch).double()
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        del reduced
        axes = axes[:, -rank:].float()
        scaling = values[-rank:].clamp_min(1e-10).pow(-0.18).float()
        projection = (sketch @ axes) * scaling
        self.projection = projection.cpu().numpy()
        embedded = forward @ projection
        embedded /= embedded.norm(dim=1, keepdim=True).clamp_min(1e-10)
        del forward, documents, sketch, projection

        order = torch.randperm(len(texts), generator=generator, device="cuda")
        self.anchors = embedded[order].contiguous()
        targets = torch.eye(4, device="cuda")[
            torch.as_tensor(labels, device="cuda", dtype=torch.long)[order]
        ]
        del embedded
        groups = (len(texts) + 23999) // 24000
        coefficients = []
        for group in range(groups):
            start = group * len(texts) // groups
            stop = (group + 1) * len(texts) // groups
            anchors = self.anchors[start:stop]
            size = stop - start
            gram = torch.empty((size, size), dtype=torch.float64, device="cuda")
            for row in range(0, size, 1024):
                block = anchors[row:row + 1024]
                gram[row:row + len(block)] = _kernel(block @ anchors.T)
            gram.diagonal().add_(0.55)
            factor = torch.linalg.cholesky(gram)
            del gram
            solution = torch.cholesky_solve(targets[start:stop].double(), factor)
            coefficients.append(solution.float() / groups)
            del factor
        self.coefficients = torch.cat(coefficients).T.contiguous()

    def scores(self, texts):
        documents = self.vectorizer.transform(texts)
        documents.sort_indices()
        embedded = torch.from_numpy(documents @ self.projection).to("cuda")
        result = torch.empty((len(texts), 4), dtype=torch.float32, device="cuda")
        for index, row in enumerate(embedded):
            row = row / row.norm().clamp_min(1e-10)
            similarities = torch.mv(self.anchors, row)
            result[index] = torch.mv(self.coefficients, _kernel(similarities))
        return result.cpu().numpy()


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
        self.semantic = _SemanticModel()
        self.semantic.fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        predictions = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            texts = X[start:start + 256]
            scores = 0.46 * self.word.scores(texts)
            scores += 0.29 * self.character.scores(texts)
            scores += 0.98 * self.semantic.scores(texts)
            predictions[start:start + len(texts)] = scores.argmax(axis=1)
        return predictions
