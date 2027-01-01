import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


def _clean(text):
    return (text.lower()
            .replace("&amp;", "&")
            .replace("&#39;", "'")
            .replace("&apos;", "'")
            .replace("&quot;", '"')
            .replace("&lt;", " ")
            .replace("&gt;", " ")
            .replace("\\", " "))


def _words(text):
    tokens = "".join(c if c.isalnum() else " " for c in _clean(text)).split()
    for i, word in enumerate(tokens):
        yield word
        if i:
            yield tokens[i - 1] + ":" + word
        if i >= 2:
            yield tokens[i - 2] + "::" + word
            yield ":".join(tokens[i - 2:i + 1])
        if i >= 3:
            yield ":".join(tokens[i - 3:i + 1])
        if i < 9:
            yield "^" + word
            if i:
                yield "^" + tokens[i - 1] + ":" + word
        if word.isdigit():
            yield "#" + str(min(len(word), 5))


class _Lexical:
    def __init__(self, vectorizer, strength):
        self.vectorizer = vectorizer
        self.strength = strength

    def fit(self, texts, labels, seed):
        x = self.vectorizer.transform(texts)
        x.sum_duplicates()
        width = x.shape[1]
        counts = np.bincount(x.indices, minlength=width).astype(np.float32)
        self.idf = (1 + np.log((len(labels) + 1) / (counts + 1))).astype(np.float32)
        np.log(x.data, out=x.data)
        x.data += 1
        x.data *= self.idf[x.indices]
        normalize(x, copy=False)
        self.weights = np.empty((width, 4), dtype=np.float32)
        self.bias = np.empty(4, dtype=np.float32)
        for k in range(4):
            target = labels == k
            selected = x[target]
            inside = np.bincount(selected.indices, minlength=width).astype(np.float32)
            del selected
            relative_size = target.sum() / (len(target) - target.sum())
            ratio = np.log((2 + inside) / (2 + relative_size * (counts - inside)))
            scale = (0.65 + np.minimum(4, np.abs(ratio))).astype(np.float32)
            weighted = x.copy()
            weighted.data *= scale[weighted.indices]
            svm = LinearSVC(C=self.strength, dual=True, tol=0.001,
                            max_iter=350, random_state=int(seed))
            svm.fit(weighted, target)
            self.weights[:, k] = svm.coef_[0] * scale
            self.bias[k] = svm.intercept_[0]
            del weighted, svm
        return self

    def scores(self, texts):
        x = self.vectorizer.transform(texts)
        x.sum_duplicates()
        x.data[:] = (1 + np.log(x.data)) * self.idf[x.indices]
        normalize(x, copy=False)
        return x @ self.weights + self.bias


def _gpu_sparse(matrix):
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.indices, device="cuda", dtype=torch.int32),
        torch.as_tensor(matrix.data, device="cuda", dtype=torch.float32),
        size=matrix.shape, device="cuda")


def _unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min_(1e-9)


class _Context:
    def _prepare(self, texts):
        x = self.vectorizer.transform(texts)
        x.sort_indices()
        x.data.fill(1)
        return x

    def _lsa(self, matrix, rank):
        x = matrix.copy()
        x.data *= self.lsa_idf[x.indices]
        normalize(x, copy=False)
        xt = _gpu_sparse(x.T.tocsr())
        xg = _gpu_sparse(x)
        basis = torch.randn((x.shape[1], rank + 32), device="cuda")
        for _ in range(4):
            samples = torch.linalg.qr(torch.sparse.mm(xg, basis), mode="reduced").Q
            basis = torch.linalg.qr(torch.sparse.mm(xt, samples), mode="reduced").Q
        projected = torch.sparse.mm(xg, basis)
        eigvals, rotation = torch.linalg.eigh(projected.T @ projected)
        indices = torch.arange(len(eigvals) - 1, len(eigvals) - rank - 1,
                               -1, device="cuda")
        transform = basis @ rotation[:, indices]
        transform *= eigvals[indices].clamp_min(1e-6).pow(-0.23)
        return transform.contiguous().cpu().numpy() * self.lsa_idf[:, None]

    def _associations(self, matrix, freq, terms):
        unigram = np.fromiter((" " not in t for t in terms), dtype=bool)
        ids = np.flatnonzero(unigram)
        contexts = ids[np.argsort(freq[ids])[::-1][:6144]]
        documents = matrix.T.tocsr()
        selected = matrix[:, contexts]
        base_rate = freq[contexts] / len(self.labels)
        assoc = torch.empty((matrix.shape[1], len(contexts)), device="cuda")
        for i in range(0, matrix.shape[1], 768):
            end = min(i + 768, matrix.shape[1])
            seen = (documents[i:end] @ selected).toarray()
            expected = freq[i:end, None] * base_rate
            values = np.maximum(np.log((seen + 1) / (expected + 1)), 0)
            values *= seen / (seen + 4)
            assoc[i:end].copy_(torch.from_numpy(values))
        rank = min(288, min(assoc.shape))
        u, s, _ = torch.svd_lowrank(assoc, q=min(rank + 24, min(assoc.shape)),
                                    niter=3)
        emb = _unit((u[:, :rank] * s[:rank].sqrt()).contiguous())
        importance = np.log1p(len(self.labels) / (freq + 1))
        importance *= np.where(unigram, 1, 0.65).astype(np.float32)
        return emb.cpu().numpy() * importance[:, None]

    def _vectors(self, matrix):
        dense = matrix @ self.transform
        first = normalize(np.ascontiguousarray(dense[:, :self.split]), copy=False)
        second = normalize(np.ascontiguousarray(dense[:, self.split:]), copy=False)
        return (torch.from_numpy(first).to("cuda"),
                torch.from_numpy(second).to("cuda"))

    def _kernel(self, a, b):
        first = (a @ self.anchor_a.T).clamp_(-1, 1)
        second = (b @ self.anchor_b.T).clamp_(-1, 1)
        combined = first.mul(0.70).add_(second, alpha=0.30)
        result = (combined - 1).mul_(3.4).exp_()
        result.add_(combined, alpha=0.12)
        result.add_((second - 1).mul_(4).exp_(), alpha=0.20)
        return result

    def fit(self, texts, labels, seed):
        self.labels = labels.copy()
        self.vectorizer = CountVectorizer(
            preprocessor=_clean, ngram_range=(1, 2), min_df=3,
            max_features=110000, dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b")
        x = self.vectorizer.fit_transform(texts).tocsr()
        x.sort_indices()
        x.data.fill(1)
        freq = np.bincount(x.indices, minlength=x.shape[1]).astype(np.float32)
        terms = self.vectorizer.get_feature_names_out()
        self.lsa_idf = (np.log((len(labels) + 1) / (freq + 1)) + 1).astype(np.float32)
        ppmi = self._associations(x, freq, terms)
        self.split = ppmi.shape[1]
        lsa = self._lsa(x, min(224, min(x.shape) - 32))
        self.transform = np.ascontiguousarray(np.concatenate((ppmi, lsa), axis=1))
        del ppmi, lsa
        a, b = self._vectors(x)
        self.search_idf = np.where(freq <= 0.08 * len(labels),
                                   self.lsa_idf, 0).astype(np.float32)
        x.data *= self.search_idf[x.indices]
        x.eliminate_zeros()
        normalize(x, copy=False)
        self.postings = x.T.tocsr()
        del x

        rng = np.random.RandomState(seed)
        indices = np.concatenate([
            rng.choice(np.flatnonzero(labels == k), min(4096, (labels == k).sum()),
                       replace=False) for k in range(4)])
        ids = torch.as_tensor(indices, device="cuda")
        self.anchor_a = a[ids].contiguous()
        self.anchor_b = b[ids].contiguous()
        n = len(indices)
        gram = torch.zeros((n, n), dtype=torch.float64, device="cuda")
        rhs = gram.new_zeros((n, 4))
        targets = torch.from_numpy(np.eye(4)[labels]).to("cuda")
        for start in range(0, len(labels), 1536):
            end = start + 1536
            kernel = self._kernel(a[start:end], b[start:end]).double()
            gram.addmm_(kernel.T, kernel)
            rhs.addmm_(kernel.T, targets[start:end])
        for start in range(0, n, 768):
            end = start + 768
            gram[start:end].add_(self._kernel(self.anchor_a[start:end],
                                               self.anchor_b[start:end]), alpha=0.85)
        gram.diagonal().add_(0.04)
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()
        return self

    def scores(self, texts):
        x = self._prepare(texts)
        a, b = self._vectors(x)
        result = torch.cat([
            self._kernel(a[i:i + 1], b[i:i + 1]) @ self.coef
            for i in range(len(texts))
        ]).cpu().numpy()
        x.data *= self.search_idf[x.indices]
        x.eliminate_zeros()
        normalize(x, copy=False)
        similarities = (x @ self.postings).tocsr()
        for i in range(len(texts)):
            start, end = similarities.indptr[i:i + 2]
            values = similarities.data[start:end]
            if not len(values):
                continue
            near = np.flatnonzero(values >= max(0.20, float(values.max()) * 0.65))
            if len(near) > 32:
                near = near[np.argpartition(values[near], -32)[-32:]]
            if len(near):
                strength = values[near].astype(np.float64)
                votes = np.bincount(self.labels[similarities.indices[start:end][near]],
                                    weights=strength ** 6, minlength=4)
                confidence = np.clip((strength.max() - 0.20) / 0.58, 0, 1)
                result[i] += (0.95 * confidence ** 1.4) * votes / votes.sum()
        return result


class Classifier:
    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        labels = np.asarray(y_train, dtype=np.int64)
        self.words = _Lexical(HashingVectorizer(
            analyzer=_words, n_features=2**22, norm=None, alternate_sign=False,
            dtype=np.float32), 1.0).fit(X_train, labels, seed)
        self.chars = _Lexical(HashingVectorizer(
            analyzer="char_wb", preprocessor=_clean, ngram_range=(3, 5),
            n_features=2**20, norm=None, alternate_sign=False,
            dtype=np.float32), 0.7).fit(X_train, labels, seed)
        self.context = _Context().fit(X_train, labels, seed)
        return self

    @torch.inference_mode()
    def predict(self, X):
        out = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 48):
            texts = X[i:i + 48]
            scores = (0.46 * self.words.scores(texts)
                      + 0.22 * self.chars.scores(texts)
                      + 0.68 * self.context.scores(texts))
            out[i:i + len(texts)] = np.argmax(scores, axis=1)
        return out
