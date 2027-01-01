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


def _word_features(text):
    words = _tokenize(_clean(text))
    yield from words
    for i in range(1, len(words)):
        yield words[i - 1] + " " + words[i]
    for i in range(2, len(words)):
        yield words[i - 2] + " " + words[i - 1] + " " + words[i]
        yield words[i - 2] + "~" + words[i]
    for i, word in enumerate(words[:9]):
        yield "^" + word
        if i:
            yield "^" + words[i - 1] + " " + word


class _Lexical:
    def __init__(self, character):
        self.character = character
        common = dict(alternate_sign=False, norm=None, dtype=np.float32)
        if character:
            self.vectorizer = HashingVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                preprocessor=_clean,
                n_features=2**20,
                **common,
            )
        else:
            self.vectorizer = HashingVectorizer(
                analyzer=_word_features, n_features=2**22, **common
            )

    def _weight(self, matrix):
        matrix.sort_indices()
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1.0
        matrix.data *= self.idf[matrix.indices]
        return normalize(matrix, copy=False)

    def fit(self, texts, labels, seed):
        counts = self.vectorizer.transform(texts)
        width = counts.shape[1]
        freq = np.zeros((4, width), np.float32)
        for start in range(0, len(labels), 2048):
            chunk = counts[start : start + 2048]
            chunk_labels = labels[start : start + 2048]
            for category in range(4):
                indices = chunk[chunk_labels == category].indices
                unique, occurrences = np.unique(indices, return_counts=True)
                freq[category, unique] += occurrences
        total = freq.sum(axis=0)
        self.idf = np.sqrt(1 + np.log((len(labels) + 1) / (total + 1)))
        counts = self._weight(counts)
        self.weights = np.empty((width, 4), np.float32)
        self.bias = np.empty(4, np.float32)

        for category in range(4):
            target = labels == category
            odds = target.sum() / (~target).sum()
            positive = freq[category]
            ratio = np.log((positive + 1.5) / ((total - positive) * odds + 1.5))
            scale = 0.52 + np.minimum(np.abs(ratio), 4)
            scaled = counts.copy()
            scaled.data *= scale[scaled.indices]
            svm = LinearSVC(
                C=2.0 if self.character else 1.6,
                dual=True,
                tol=0.002,
                max_iter=400,
                random_state=seed,
            )
            svm.fit(scaled, target)
            self.weights[:, category] = svm.coef_[0] * scale
            self.bias[category] = svm.intercept_[0]
            del scaled, svm

    def scores(self, texts):
        counts = self._weight(self.vectorizer.transform(texts))
        return counts @ self.weights + self.bias


def _gpu_sparse(matrix):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.indices, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.data, device="cuda", dtype=torch.float32),
        size=matrix.shape,
        device="cuda",
    )


def _unit_rows(matrix):
    return matrix / matrix.norm(dim=1, keepdim=True).clamp_min_(1e-10)


class _CorpusKernel:
    def _semantic_basis(self, docs, generator):
        forward = _gpu_sparse(docs)
        backward = _gpu_sparse(docs.T.tocsr())
        rank = min(768, *docs.shape)
        width = min(rank + 32, *docs.shape)
        basis = torch.randn(
            docs.shape[1], width, generator=generator, device="cuda"
        )
        for _ in range(3):
            left = torch.linalg.qr(forward @ basis, mode="reduced").Q
            basis = torch.linalg.qr(backward @ left, mode="reduced").Q
        del backward, left
        reduced = (forward @ basis).double()
        values, axes = torch.linalg.eigh(reduced.T @ reduced)
        del reduced
        factors = values[-rank:].clamp_min(1e-10).pow(-0.19).float()
        projection = (basis @ axes[:, -rank:].float()) * factors
        self.projection = projection.cpu().numpy()
        return _unit_rows(forward @ projection).half()

    def _surface_rows(self, docs):
        subset = docs[:, self.columns].tocsr()
        subset = normalize(subset, copy=False)
        rows = torch.empty(
            (docs.shape[0], len(self.columns)), device="cuda", dtype=torch.float16
        )
        for start in range(0, docs.shape[0], 512):
            dense = subset[start : start + 512].toarray()
            rows[start : start + len(dense)].copy_(torch.from_numpy(dense))
        return rows

    @staticmethod
    def _kernel(semantic, surface):
        semantic = semantic.float()
        surface = surface.float()
        mixed = 0.65 * semantic + 0.35 * surface
        return (
            0.65 * semantic
            + 0.55 * surface
            + 1.25 * mixed.square()
            + 0.60 * torch.exp(4.0 * (mixed - 1.0))
        )

    def fit(self, texts, labels, seed):
        generator = torch.Generator(device="cuda").manual_seed(int(seed))
        self.vectorizer = TfidfVectorizer(
            preprocessor=_clean,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_features=180000,
            dtype=np.float32,
        )
        docs = self.vectorizer.fit_transform(texts)
        docs.sort_indices()
        df = np.bincount(docs.indices, minlength=docs.shape[1])
        eligible = np.flatnonzero(df <= 0.30 * len(texts))
        order = np.argsort(-df[eligible], kind="stable")
        self.columns = np.sort(eligible[order[:8192]])
        semantic = self._semantic_basis(docs, generator)
        surface = self._surface_rows(docs)
        del docs

        permutation = torch.randperm(len(texts), device="cuda", generator=generator)
        self.semantic = semantic[permutation].contiguous()
        self.surface = surface[permutation].contiguous()
        del semantic, surface
        targets = torch.eye(4, device="cuda")[
            torch.as_tensor(labels, device="cuda")[permutation]
        ]
        self.prior = targets.mean(dim=0)
        targets -= self.prior
        self.alpha = torch.empty_like(targets)
        parts = (len(texts) + 31999) // 32000
        for indices in torch.tensor_split(torch.arange(len(texts)), parts):
            start = int(indices[0])
            stop = int(indices[-1]) + 1
            s = self.semantic[start:stop]
            w = self.surface[start:stop]
            gram = torch.empty((len(s), len(s)), device="cuda")
            for i in range(0, len(s), 384):
                gram[i : i + 384] = self._kernel(
                    s[i : i + 384] @ s.T,
                    w[i : i + 384] @ w.T,
                )
            gram.diagonal().add_(0.55)
            factor = torch.linalg.cholesky(gram)
            del gram
            coefficients = torch.cholesky_solve(targets[start:stop], factor)
            self.alpha[start:stop] = coefficients / parts
            del factor, coefficients

    def scores(self, texts):
        docs = self.vectorizer.transform(texts)
        docs.sort_indices()
        semantic = _unit_rows(
            torch.from_numpy(docs @ self.projection).to("cuda")
        ).half()
        surface = self._surface_rows(docs)
        result = torch.empty((len(texts), 4), device="cuda")
        for i in range(len(texts)):
            similarities = self._kernel(
                torch.mv(self.semantic, semantic[i]),
                torch.mv(self.surface, surface[i]),
            )
            result[i] = similarities @ self.alpha + self.prior
        return result.cpu().numpy()


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        self.word = _Lexical(False)
        self.word.fit(X_train, labels, seed)
        self.character = _Lexical(True)
        self.character.fit(X_train, labels, seed)
        self.corpus = _CorpusKernel()
        self.corpus.fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            texts = X[start : start + 256]
            scores = 0.44 * self.word.scores(texts)
            scores += 0.27 * self.character.scores(texts)
            scores += 1.10 * self.corpus.scores(texts)
            labels[start : start + len(texts)] = scores.argmax(axis=1)
        return labels
