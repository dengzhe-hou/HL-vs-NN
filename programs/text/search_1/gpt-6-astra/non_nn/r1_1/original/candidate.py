import numpy as np
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


def _clean_text(text):
    return (
        str(text)
        .lower()
        .replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("\\", " ")
    )


class Classifier:
    def __init__(self):
        self.word_vec = None
        self.char_vec = None

    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        y = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(y)

        self.word_vec = TfidfVectorizer(
            preprocessor=_clean_text,
            strip_accents=None,
            token_pattern=r"(?u)\b\w[\w'-]*\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.995,
            max_features=500000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        words = self.word_vec.fit_transform(X_train).tocsr()
        words.sort_indices()

        standard = LinearSVC(
            C=1.5,
            dual=True,
            tol=1e-4,
            max_iter=1800,
            random_state=seed,
        )
        standard.fit(words, y)
        self.word_weights_ = (
            0.40 * np.asarray(standard.coef_, dtype=np.float64).T
        )
        self.word_bias_ = (
            0.40 * np.asarray(standard.intercept_, dtype=np.float64)
        )
        del standard

        total = np.asarray(
            words.sum(axis=0, dtype=np.float64)
        ).ravel()

        for column, label in enumerate(self.classes_):
            positive_mask = y == label
            positive = np.asarray(
                words[positive_mask].sum(axis=0, dtype=np.float64)
            ).ravel()
            negative = np.maximum(total - positive, 0.0)

            positive += 1.0
            negative += 1.0
            positive /= positive.sum()
            negative /= negative.sum()

            ratio = np.log(positive / negative).astype(np.float32)
            del positive, negative

            weighted = words.copy()
            # Limit temporary storage while scaling sparse columns.
            for start in range(0, weighted.nnz, 2000000):
                stop = min(start + 2000000, weighted.nnz)
                weighted.data[start:stop] *= ratio[
                    weighted.indices[start:stop]
                ]

            binary = LinearSVC(
                C=2.0,
                dual=True,
                tol=1e-4,
                max_iter=1800,
                random_state=seed + column,
            )
            binary.fit(weighted, positive_mask.astype(np.int32))
            self.word_weights_[:, column] += (
                0.60 * binary.coef_[0] * ratio
            )
            self.word_bias_[column] += 0.60 * binary.intercept_[0]
            del weighted, binary, ratio, positive_mask

        del words, total

        self.char_vec = TfidfVectorizer(
            preprocessor=_clean_text,
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.995,
            max_features=250000,
            sublinear_tf=True,
            smooth_idf=True,
            norm="l2",
            dtype=np.float32,
        )
        chars = self.char_vec.fit_transform(X_train).tocsr()
        chars.sort_indices()

        character_model = LinearSVC(
            C=2.0,
            dual=True,
            tol=1e-4,
            max_iter=1800,
            random_state=seed,
        )
        character_model.fit(chars, y)
        self.char_weights_ = np.asarray(
            character_model.coef_, dtype=np.float64
        ).T.copy()
        self.char_bias_ = np.asarray(
            character_model.intercept_, dtype=np.float64
        ).copy()

        # Fold ensemble weights into the inference parameters.
        self.word_weights_ *= 0.78
        self.word_bias_ *= 0.78
        self.char_weights_ *= 0.22
        self.char_bias_ *= 0.22

        self.word_weights_ = np.ascontiguousarray(self.word_weights_)
        self.char_weights_ = np.ascontiguousarray(self.char_weights_)
        del chars, character_model
        return self

    def predict(self, X):
        count = len(X)
        result = np.empty(count, dtype=np.int64)

        for start in range(0, count, 1024):
            stop = min(start + 1024, count)
            batch = X[start:stop]

            words = self.word_vec.transform(batch).tocsr()
            words.sort_indices()
            scores = words @ self.word_weights_
            scores += self.word_bias_

            chars = self.char_vec.transform(batch).tocsr()
            chars.sort_indices()
            scores += chars @ self.char_weights_
            scores += self.char_bias_

            result[start:stop] = self.classes_[np.argmax(scores, axis=1)]

        return result
