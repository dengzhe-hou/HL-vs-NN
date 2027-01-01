import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


class Classifier:
    def __init__(self):
        self.word_vectorizer = None
        self.char_vectorizer = None
        self.classes_ = None
        self.word_weights = None
        self.char_weights = None
        self.intercept = None

    def fit(self, X_train, y_train, seed=0):
        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(labels)
        n_classes = len(self.classes_)

        self.word_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.99,
            max_features=450000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        words = self.word_vectorizer.fit_transform(texts).tocsr()
        words.sort_indices()

        plain = LinearSVC(
            C=1.5,
            dual=True,
            tol=1e-4,
            max_iter=3000,
            random_state=seed,
        )
        plain.fit(words, labels)

        self.word_weights = np.asarray(
            0.28 * plain.coef_.T, dtype=np.float32, order="C"
        )
        self.intercept = np.asarray(
            0.28 * plain.intercept_, dtype=np.float64
        )
        del plain

        total_mass = np.asarray(
            words.sum(axis=0), dtype=np.float64
        ).ravel()
        feature_count = words.shape[1]

        for column, label in enumerate(self.classes_):
            positive_mask = labels == label
            positive_mass = np.asarray(
                words[positive_mask].sum(axis=0), dtype=np.float64
            ).ravel()
            negative_mass = np.maximum(total_mass - positive_mass, 0.0)

            positive_probability = (positive_mass + 1.0) / (
                positive_mass.sum() + feature_count
            )
            negative_probability = (negative_mass + 1.0) / (
                negative_mass.sum() + feature_count
            )
            ratio = np.log(
                positive_probability / negative_probability
            ).astype(np.float32)
            np.clip(ratio, -5.0, 5.0, out=ratio)

            del positive_mass, negative_mass
            del positive_probability, negative_probability

            weighted_words = words.copy()
            weighted_words.data *= ratio[weighted_words.indices]

            binary = LinearSVC(
                C=1.0,
                dual=True,
                tol=1e-4,
                max_iter=3000,
                random_state=int(seed) + column + 1,
            )
            binary.fit(weighted_words, positive_mask.astype(np.int32))

            self.word_weights[:, column] += (
                0.52 * binary.coef_.ravel() * ratio
            ).astype(np.float32)
            self.intercept[column] += 0.52 * binary.intercept_[0]

            del weighted_words, binary, ratio

        del words, total_mass

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.99,
            max_features=200000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        characters = self.char_vectorizer.fit_transform(texts).tocsr()
        characters.sort_indices()

        character_model = LinearSVC(
            C=1.5,
            dual=True,
            tol=1e-4,
            max_iter=3000,
            random_state=int(seed) + n_classes + 1,
        )
        character_model.fit(characters, labels)

        self.char_weights = np.asarray(
            0.20 * character_model.coef_.T,
            dtype=np.float32,
            order="C",
        )
        self.intercept += 0.20 * character_model.intercept_
        del characters, character_model
        return self

    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        predictions = np.empty(len(texts), dtype=np.int64)

        for start in range(0, len(texts), 1024):
            stop = min(start + 1024, len(texts))
            batch = texts[start:stop]

            words = self.word_vectorizer.transform(batch)
            scores = np.asarray(
                words @ self.word_weights, dtype=np.float64
            )
            del words

            characters = self.char_vectorizer.transform(batch)
            scores += characters @ self.char_weights
            scores += self.intercept
            predictions[start:stop] = self.classes_[
                np.argmax(scores, axis=1)
            ]

        return predictions
