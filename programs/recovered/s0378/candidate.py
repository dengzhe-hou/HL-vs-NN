import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


def patches(images):
    rgb = images.astype(np.float32) / 255
    dy, dx = np.gradient(rgb.mean(axis=3), axis=(1, 2))
    bins = np.floor(np.arctan2(dy, dx) * (8 / np.pi)).astype(int) % 8
    hog = np.eye(8, dtype=np.float32)[bins] * np.hypot(dx, dy)[..., None]
    # 4x4 pixel cells, then sliding 2x2 cell blocks.
    cells = np.concatenate([hog, rgb], axis=3).reshape(-1, 8, 4, 8, 4, 11).mean((2, 4))
    blocks = np.lib.stride_tricks.sliding_window_view(cells, (2, 2), axis=(1, 2))
    return blocks.reshape(len(images), 49, 44)


class Classifier:
    def __init__(self, components=16, dims=32, ridge=10.0):
        self.components = components
        self.dims = dims
        self.ridge = ridge

    def encode(self, images):
        x = self.pca.transform(patches(images).reshape(-1, 44))
        g = self.gmm
        q = g.predict_proba(x)[:, :, None]
        z = (x[:, None, :] - g.means_) / np.sqrt(g.covariances_)
        first = q * z / np.sqrt(g.weights_[:, None])
        second = q * (z**2 - 1) / np.sqrt(2 * g.weights_[:, None])
        fv = np.concatenate([first, second], axis=2).reshape(len(images), 49, -1).mean(1)
        fv = np.sign(fv) * np.sqrt(np.abs(fv))
        return fv / np.maximum(np.linalg.norm(fv, axis=1, keepdims=True), 1e-12)

    def fit(self, X_train, y_train, seed):
        self.classes = np.unique(y_train)
        sample = np.random.default_rng(seed).permutation(len(y_train))[:1024]
        local = patches(X_train[sample]).reshape(-1, 44)
        self.pca = PCA(self.dims, svd_solver="full").fit(local)
        self.gmm = GaussianMixture(self.components, covariance_type="diag",
                                   random_state=seed).fit(self.pca.transform(local))
        d = 2 * self.components * self.dims
        gram = self.ridge * np.eye(d)
        rhs = np.zeros((d, len(self.classes)))
        for start in range(0, len(y_train), 128):
            sl = slice(start, start + 128)
            features = self.encode(X_train[sl]).astype(np.float64)
            gram += features.T @ features
            rhs += features.T @ (y_train[sl, None] == self.classes)
        self.weights = cho_solve(cho_factor(gram), rhs)
        return self

    def predict(self, X):
        scores = [self.encode(X[i:i + 128]) @ self.weights for i in range(0, len(X), 128)]
        return self.classes[np.vstack(scores).argmax(1)]
