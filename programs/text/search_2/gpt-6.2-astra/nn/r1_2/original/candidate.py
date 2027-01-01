import math
import time
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
from torch.nn import functional as F


def _identity(words):
    return words


_PUNCT = str.maketrans({
    c: " " for c in
    ".,!?;:/\\|()[]{}<>\"'`~@#$%^&*+=_-“”‘’…—–\t\r\n"
})


def _words(text):
    text = text.lower()
    for old, new in (
        ("&amp;", " and "), ("&quot;", " "), ("&#39;", "'"),
        ("&lt;", " "), ("&gt;", " "), ("<br />", " "),
    ):
        text = text.replace(old, new)
    words = text.translate(_PUNCT).split()
    return words[:160] or ["<empty>"]


class _NewsEncoder(nn.Module):
    def __init__(self, vocab_size, classes, width=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.12)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.position = nn.Parameter(torch.zeros(96, width))
        self.input_norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, width, 3, padding=1)
        self.context = nn.Conv1d(width, width, 5, padding=2)
        self.attention = nn.Linear(width, 1)
        self.dropout = nn.Dropout(0.30)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * width),
            nn.Linear(4 * width, 192),
            nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(192, classes),
        )

    def forward(self, ids):
        valid = ids.ne(0)
        h = self.embedding(ids)
        if self.training:
            keep = torch.rand_like(ids, dtype=h.dtype).ge(0.10)
            h = h * keep.unsqueeze(-1)
        h = self.input_norm(h + self.position[:ids.size(1)])
        mask = valid.unsqueeze(-1)
        h = h * mask
        channels = self.dropout(h).transpose(1, 2)
        local = F.gelu(self.local(channels)).transpose(1, 2)
        local = local * mask
        context = self.context(local.transpose(1, 2)).transpose(1, 2)
        h = h + local + F.gelu(context)
        weights = self.attention(h).masked_fill(~mask, -1e4).softmax(1)
        title_mask = mask[:, :10]
        title = (h[:, :10] * title_mask).sum(1) / title_mask.sum(1).clamp_min(1)
        features = torch.cat((
            (weights * h).sum(1),
            h.masked_fill(~mask, -1e4).amax(1),
            (h * mask).sum(1) / mask.sum(1).clamp_min(1),
            title,
        ), dim=1)
        return self.head(features)


class _SparseNet(nn.Module):
    def __init__(self, size, classes):
        super().__init__()
        self.bag = nn.EmbeddingBag(
            size, 80, mode="sum", include_last_offset=True
        )
        nn.init.normal_(self.bag.weight, std=0.025)
        self.readout = nn.Sequential(
            nn.LayerNorm(80),
            nn.Dropout(0.45),
            nn.Linear(80, classes),
        )

    def forward(self, ids, offsets, weights):
        if self.training:
            weights = F.dropout(weights, p=0.20)
        return self.readout(self.bag(ids, offsets, per_sample_weights=weights))


class Classifier:
    def _sequence(self, documents):
        out = np.zeros((len(documents), 96), dtype=np.int32)
        lookup = self.vocab.get
        for i, words in enumerate(documents):
            ids = [lookup(w, 1) for w in words[:96]]
            out[i, :len(ids)] = ids
        return torch.from_numpy(out).to(self.device)

    def _pretrain(self, seq, counts, deadline):
        emb = self.encoder.embedding
        width = emb.embedding_dim
        target = nn.Embedding(emb.num_embeddings, width, device=self.device)
        nn.init.normal_(target.weight, std=0.03)
        opt = torch.optim.AdamW(
            [emb.weight, target.weight], lr=0.003, weight_decay=0.001
        )
        distribution = torch.as_tensor(
            counts, device=self.device, dtype=torch.float32
        ).pow(0.75)
        distribution[0] = 0
        for epoch in range(12):
            order = torch.randperm(len(seq), device=self.device)
            for step, rows in enumerate(order.split(256)):
                if step % 16 == 0 and time.monotonic() >= deadline:
                    return
                ids = seq[rows].long()
                length = ids.ne(0).sum(1, keepdim=True)
                n = len(rows)
                positions = (
                    torch.rand(n, 16, device=self.device) * length
                ).long()
                batch = torch.arange(n, device=self.device)[:, None]
                centers = ids[batch, positions]
                vectors = emb(ids)
                prefix = F.pad(vectors.cumsum(1), (0, 0, 1, 0))
                radius = 3 + epoch % 5
                left = (positions - radius).clamp_min(0)
                right = torch.minimum(positions + radius + 1, length)
                center_vec = vectors[batch, positions]
                near = prefix[batch, right] - prefix[batch, left] - center_vec
                near = near / (right - left - 1).clamp_min(1).unsqueeze(-1)
                doc = (prefix[:, -1:] - center_vec) / (
                    length - 1
                ).clamp_min(1).unsqueeze(-1)
                query = (0.65 * near + 0.35 * doc).reshape(-1, width)
                positive = centers.reshape(-1)
                negatives = torch.multinomial(distribution, 128, replacement=True)
                pos_score = (query * target(positive)).sum(1)
                neg_score = query @ target(negatives).T
                loss = (
                    F.softplus(-pos_score).mean()
                    + 5.0 * F.softplus(neg_score).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    def _train_sparse(self, matrix, labels, deadline):
        opt = torch.optim.AdamW(self.sparse.parameters(), lr=0.0018)
        rng = self.rng
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.0018 * (
                0.18 + 0.82 * (1 + math.cos(math.pi * epoch / 8)) / 2
            )
            order = rng.permutation(len(labels))
            for start in range(0, len(order), 384):
                if start % (384 * 16) == 0 and time.monotonic() >= deadline:
                    return
                rows = order[start:start + 384]
                part = matrix[rows]
                scores = self.sparse(*self._sparse_inputs(part))
                loss = F.cross_entropy(
                    scores, labels[torch.from_numpy(rows).to(self.device)],
                    label_smoothing=0.045,
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    def _sparse_inputs(self, matrix):
        return (
            torch.from_numpy(matrix.indices).to(self.device, dtype=torch.long),
            torch.from_numpy(matrix.indptr).to(self.device, dtype=torch.long),
            torch.from_numpy(matrix.data).to(self.device),
        )

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.89)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        documents = [_words(text) for text in X_train]
        counter = Counter(word for words in documents for word in words)
        entries = [(w, c) for w, c in counter.most_common(95000) if c >= 2]
        self.vocab = {w: i + 2 for i, (w, _) in enumerate(entries)}
        counts = [0, max(1, sum(counter.values()) - sum(c for _, c in entries))]
        counts.extend(c for _, c in entries)
        seq = self._sequence(documents)
        self.vectorizer = TfidfVectorizer(
            tokenizer=_identity, preprocessor=None, lowercase=False,
            token_pattern=None, ngram_range=(1, 2), min_df=2,
            max_features=240000, sublinear_tf=True, dtype=np.float32,
        )
        matrix = self.vectorizer.fit_transform(documents).tocsr()
        matrix.sort_indices()
        del documents, counter, entries
        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        classes = int(np.max(y_train)) + 1
        self.sparse = _SparseNet(matrix.shape[1], classes).to(self.device)
        self._train_sparse(matrix, labels, started + 1150)
        self.sparse.eval()
        del matrix
        self.encoder = _NewsEncoder(len(counts), classes).to(self.device)
        self._pretrain(seq, counts, started + 2350)
        opt = torch.optim.AdamW([
            {"params": [self.encoder.embedding.weight], "lr": 0.0015},
            {"params": [p for name, p in self.encoder.named_parameters()
                        if name != "embedding.weight"], "lr": 0.0008},
        ], weight_decay=0.01)
        stop = False
        for epoch in range(15):
            scale = 0.09 + 0.91 * (1 + math.cos(math.pi * epoch / 15)) / 2
            for group, rate in zip(opt.param_groups, (0.0015, 0.0008)):
                group["lr"] = rate * scale
            order = torch.randperm(len(seq), device=self.device)
            for step, rows in enumerate(order.split(192)):
                if step % 12 == 0 and time.monotonic() >= started + 4160:
                    stop = True
                    break
                logits = self.encoder(seq[rows])
                loss = F.cross_entropy(logits, labels[rows], label_smoothing=0.065)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.encoder.parameters(), 4.0)
                opt.step()
            if stop:
                break
        self.encoder.eval()
        self.sparse.cpu()
        self.encoder.cpu()
        self.device = torch.device("cpu")
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            documents = [_words(t) for t in X[start:start + 256]]
            seq = self._sequence(documents)
            matrix = self.vectorizer.transform(documents).tocsr()
            matrix.sort_indices()
            ids, offsets, weights = self._sparse_inputs(matrix)
            for j in range(len(documents)):
                lo, hi = int(offsets[j]), int(offsets[j + 1])
                sparse = self.sparse(
                    ids[lo:hi], offsets[j:j + 2] - lo, weights[lo:hi]
                )
                dense = self.encoder(seq[j:j + 1])
                result[start + j] = (0.53 * dense + 0.47 * sparse).argmax().item()
        return result
