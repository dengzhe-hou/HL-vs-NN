import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC


_tokenize = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()
_translate = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u2013": "-", "\u2014": "-",
    "\u00a0": " ", "\\": " ",
})


def _clean(text):
    return (text.lower().translate(_translate)
            .replace("&amp;", "&").replace("&quot;", '"')
            .replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">"))


def _word_features(text):
    words = _tokenize(text)
    for i, word in enumerate(words):
        yield "w " + word
        if i:
            yield "b " + words[i - 1] + " " + word
        if i >= 2:
            yield "t " + words[i - 2] + " " + words[i - 1] + " " + word
            yield "s " + words[i - 2] + " " + word
        if i < 10:
            yield "h " + word
            if i:
                yield "hb " + words[i - 1] + " " + word


class Classifier:
    def _blocks(self, texts):
        for start in range(0, len(texts), 384):
            batch = [_clean(s) for s in texts[start:start + 384]]
            word = self.word.transform(batch)
            char = self.char.transform(batch)
            yield sparse.hstack((word, char), format="csr", dtype=np.float32)

    def _scale(self, matrix):
        np.log(matrix.data, out=matrix.data)
        matrix.data += 1.0
        matrix.data *= self.idf[matrix.indices]
        return normalize(matrix, norm="l2", copy=False)

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        nw = 1 << 21
        nc = 1 << 20
        self.word = HashingVectorizer(
            analyzer=_word_features, n_features=nw, alternate_sign=False,
            norm=None, dtype=np.float32,
        )
        self.char = HashingVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), n_features=nc,
            lowercase=False, alternate_sign=False, norm=None, dtype=np.float32,
        )
        labels = np.asarray(y_train)
        rows = []
        counts = np.zeros((4, nw + nc), dtype=np.float32)
        offset = 0
        for block in self._blocks(X_train):
            batch_labels = labels[offset:offset + block.shape[0]]
            for k in range(4):
                indices = block[batch_labels == k].indices
                np.add.at(counts[k], indices, 1.0)
            rows.append(block)
            offset += block.shape[0]

        train = sparse.vstack(rows, format="csr")
        del rows, block
        total = counts.sum(axis=0)
        self.idf = np.sqrt(1.0 + np.log((len(labels) + 1.0) / (total + 1.0)))
        self.idf[:nw] *= 1.45
        train = self._scale(train)
        self.weights = np.empty((nw + nc, 4), dtype=np.float64)
        self.bias = np.empty(4, dtype=np.float64)
        for k in range(4):
            target = labels == k
            npos = int(target.sum())
            prior = npos / len(labels)
            pos = counts[k]
            neg = total - pos
            ratio = np.log((pos + 3.0) / (neg + 3.0 * (1.0 - prior) / prior))
            ratio -= np.log(prior / (1.0 - prior))
            scale = 0.65 + np.minimum(np.abs(ratio), 5.0)
            scaled = train.copy()
            scaled.data *= scale[scaled.indices]
            model = LinearSVC(
                C=2.0, dual=True, tol=2e-4, max_iter=1200,
                random_state=seed, intercept_scaling=1.0,
            )
            model.fit(scaled, target)
            self.weights[:, k] = model.coef_[0] * scale
            self.bias[k] = model.intercept_[0]
            del scaled, model
        return self

    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        offset = 0
        for block in self._blocks(X):
            scores = self._scale(block) @ self.weights
            scores += self.bias
            end = offset + block.shape[0]
            result[offset:end] = np.argmax(scores, axis=1)
            offset = end
        return result
