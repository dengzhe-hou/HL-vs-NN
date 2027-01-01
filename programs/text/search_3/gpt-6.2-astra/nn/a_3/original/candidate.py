import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer
from torch import nn
from torch.nn import functional as F


_PATTERN = r"(?u)[^\W_]+(?:'[^\W_]+)?|[$%]"
_LENGTH = 96


def _clean(text):
    return (text.lower().replace("&amp;", "&").replace("&quot;", '"')
            .replace("&#39;", "'").replace("&#36;", "$")
            .replace("&lt;", "<").replace("&gt;", ">").replace("\\", " "))


def _matrix(vectorizer, texts):
    pieces = []
    for start in range(0, len(texts), 1024):
        block = vectorizer.transform(texts[start:start + 1024])
        block.sort_indices()
        pieces.append(block)
    return sp.vstack(pieces, format="csr")


def _torch_sparse(matrix, device):
    matrix.sort_indices()
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr).to(device),
        torch.from_numpy(matrix.indices).to(device),
        torch.from_numpy(matrix.data).to(device),
        size=matrix.shape, device=device,
    )


def _distributional_vectors(encoded, vocab_size, device, width):
    words = encoded[:, :, 0]
    rows, positions = np.nonzero(words > 1)
    ids = words[rows, positions]
    # Whole articles capture topic, while short overlapping regions capture usage.
    region = positions // 12
    shifted = (positions + 6) // 12
    n = len(words)
    row_ids = np.concatenate((rows, n + rows * 8 + region,
                              9 * n + rows * 9 + shifted))
    term_ids = np.tile(ids, 3)
    counts = sp.csr_matrix(
        (np.ones(len(term_ids), dtype=np.float32), (row_ids, term_ids)),
        shape=(18 * n, vocab_size),
    )
    del rows, positions, ids, region, shifted, row_ids, term_ids
    counts = counts[np.flatnonzero(np.diff(counts.indptr))]
    df = np.bincount(counts.indices, minlength=vocab_size)
    idf = np.log1p(len(counts.indptr) / (1.0 + df)).astype(np.float32)
    counts.data = np.sqrt(counts.data) * np.sqrt(idf[counts.indices])
    norms = np.asarray(counts.multiply(counts).sum(axis=1)).ravel()
    counts.data *= np.repeat(1 / np.sqrt(norms.clip(1)), np.diff(counts.indptr))
    a = _torch_sparse(counts, device)
    at = _torch_sparse(counts.T.tocsr(), device)
    del counts
    rank = min(width + 24, vocab_size, a.shape[0])
    q = torch.randn(vocab_size, rank, device=device)
    for _ in range(5):
        z = torch.sparse.mm(a, q)
        q = torch.linalg.qr(torch.sparse.mm(at, z), mode="reduced").Q
    z = torch.sparse.mm(a, q)
    eigenvalues, rotation = torch.linalg.eigh(z.T @ z)
    take = min(width, rank)
    vectors = (q @ rotation[:, -take:]) * eigenvalues[-take:].clamp_min(1e-8).pow(0.25)
    vectors = F.normalize(vectors, dim=1) * math.sqrt(width)
    vectors[:2].zero_()
    return F.pad(vectors, (0, width - take))


class _ArticleNet(nn.Module):
    def __init__(self, sizes, initial, wide):
        super().__init__()
        width = initial.shape[1]
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], width, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], width, padding_idx=0)
        self.register_buffer("topic", initial)
        self.topic_map = nn.Linear(width, width, bias=False)
        self.position = nn.Parameter(torch.randn(_LENGTH, width) * 0.025)
        self.norm = nn.LayerNorm(width)
        kernels = (1, 3, 5) if wide else (1, 3)
        self.filters = nn.ModuleList(
            nn.Conv1d(width, 80, k, padding=k // 2) for k in kernels
        )
        channels = 80 * len(kernels)
        self.attention = nn.Linear(channels, 4)
        self.readout = nn.Sequential(
            nn.LayerNorm(channels * 7), nn.Dropout(0.35),
            nn.Linear(channels * 7, 192), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(192, 4),
        )
        with torch.no_grad():
            self.word.weight.copy_(initial * 0.25)
            for table in (self.prefix, self.suffix):
                nn.init.normal_(table.weight, std=0.12)
                table.weight[0].zero_()

    def forward(self, x):
        w, p, s = x.unbind(-1)
        mask = w.ne(0)
        if self.training:
            w = w.masked_fill(mask & (torch.rand(w.shape, device=w.device) < 0.07), 1)
        h = (self.word(w) + self.topic_map(self.topic[w.long()]) * 0.4
             + self.prefix(p) + self.suffix(s) + self.position)
        h = F.dropout(self.norm(h), 0.18, self.training) * mask.unsqueeze(-1)
        h = h.transpose(1, 2).contiguous()
        h = F.gelu(torch.cat([conv(h) for conv in self.filters], dim=1)).transpose(1, 2)
        valid = mask.unsqueeze(-1)
        masked = h.masked_fill(~valid, -10000)
        att = self.attention(h).masked_fill(~valid, -10000).softmax(1)
        pooled = torch.cat((
            masked.amax(1), masked[:, :12].amax(1),
            (h * valid).sum(1) / valid.sum(1).clamp_min(1),
            torch.bmm(att.transpose(1, 2), h).flatten(1),
        ), dim=1)
        return self.readout(pooled)


class Classifier:
    def _tokens(self, text):
        tokens = self.tokenize(text)
        if len(tokens) > _LENGTH:
            tokens = tokens[:80] + tokens[-16:]
        return tokens or ["<empty>"]

    def _vocab(self, texts):
        words = Counter()
        for text in texts:
            words.update(self._tokens(text))
        prefixes, suffixes = Counter(), Counter()
        for word, count in words.items():
            prefixes[word[:4]] += count
            suffixes[word[-4:]] += count
        self.vocabs = [
            {word: i + 2 for i, word in enumerate(w for w, c in table.items() if c >= 2)}
            for table in (words, prefixes, suffixes)
        ]

    def _encode(self, texts):
        data = np.zeros((len(texts), _LENGTH, 3), dtype=np.int32)
        word, prefix, suffix = self.vocabs
        for row, text in enumerate(texts):
            tokens = self._tokens(text)
            data[row, :len(tokens)] = [
                (word.get(t, 1), prefix.get(t[:4], 1), suffix.get(t[-4:], 1))
                for t in tokens
            ]
        return data

    def _bag(self, matrix):
        return (torch.from_numpy(matrix.indices).to(self.device),
                torch.from_numpy(matrix.indptr).to(self.device))

    def _lexical_fit(self, vectorizer, texts, labels, rng, limit):
        matrix = _matrix(vectorizer, texts)
        size = matrix.shape[1]
        counts = np.empty((size, 4), dtype=np.float32)
        for c in range(4):
            counts[:, c] = np.bincount(matrix[labels == c].indices, minlength=size)
        sizes = np.bincount(labels, minlength=4).astype(np.float32)
        df = counts.sum(1, keepdims=True)
        ratios = np.log((counts + 1.5) /
                        ((df - counts) * ((sizes + 1) / (len(labels) - sizes + 1)) + 1.5))
        ratios *= np.minimum(1, df / 4)
        ratio = torch.from_numpy(ratios).to(self.device)
        # Parameterize the NB-scaled linear layer by its effective weights.
        # A feature-specific update scale retains the supervised NB prior.
        weight = nn.Parameter(ratio * 0.32)
        scale = ratio.abs().clamp(0.10, 4.0)
        bias = nn.Parameter(torch.zeros(4, device=self.device))
        optimizer = torch.optim.AdamW([weight, bias], lr=0.016, weight_decay=0.02)
        labels_t = torch.from_numpy(labels).to(self.device)
        epochs = 10
        for epoch in range(epochs):
            if time.monotonic() >= limit:
                break
            order = rng.permutation(len(labels))
            lr = 0.016 * (0.24 + 0.76 * (1 + math.cos(math.pi * epoch / epochs)) / 2)
            optimizer.param_groups[0]["lr"] = lr
            for start in range(0, len(order), 384):
                if start % (384 * 16) == 0 and time.monotonic() >= limit:
                    break
                rows = order[start:start + 384]
                ids, offsets = self._bag(matrix[rows])
                effective = weight * scale
                scores = F.embedding_bag(ids, effective, offsets, mode="sum",
                                         include_last_offset=True)
                norm = offsets.diff().clamp_min(1).float().rsqrt().unsqueeze(1)
                loss = F.cross_entropy(scores * norm + bias,
                                       labels_t[torch.from_numpy(rows).to(self.device)],
                                       label_smoothing=0.035)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return vectorizer, (weight * scale).detach().cpu(), bias.detach().cpu()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(35 * 1024**3, total - 5 * 1024**3) / total, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.allow_tf32 = True
        texts = [_clean(t) for t in X_train]
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        self.tokenize = CountVectorizer(token_pattern=_PATTERN).build_tokenizer()
        self._vocab(texts)
        encoded = self._encode(texts)
        sizes = [len(v) + 2 for v in self.vocabs]
        initial = _distributional_vectors(encoded, sizes[0], self.device, 96)
        x = torch.from_numpy(encoded).to(self.device)
        del encoded
        y = torch.from_numpy(labels).to(self.device)
        common = dict(binary=True, norm=None, alternate_sign=False,
                      lowercase=False, dtype=np.float32)
        word = HashingVectorizer(n_features=2**20, token_pattern=_PATTERN,
                                 ngram_range=(1, 2), **common)
        char = HashingVectorizer(n_features=2**19, analyzer="char_wb",
                                 ngram_range=(3, 5), **common)
        self.lexical = []
        for vec, seconds in ((word, 630), (char, 1340)):
            self.lexical.append(self._lexical_fit(vec, texts, labels, rng, started + seconds))
        del texts
        self.context = []
        finish = started + 4120
        for run in range(2):
            now = time.monotonic()
            if now >= finish - 5:
                break
            limit = now + (finish - now) / (2 - run)
            net = _ArticleNet(sizes, initial, run == 0).to(self.device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.02)
            batch = 192
            steps = math.ceil(len(y) / batch)
            epochs = 13
            updates = 0
            average = None
            samples = 0
            for epoch in range(epochs):
                if time.monotonic() >= limit:
                    break
                net.train()
                for rows in torch.randperm(len(y), device=self.device).split(batch):
                    if updates % 12 == 0 and time.monotonic() >= limit:
                        break
                    elapsed = (time.monotonic() - now) / max(1, limit - now)
                    progress = min(1, max(updates / (epochs * steps), elapsed))
                    lr = 0.0014 * (0.08 + 0.92 * (1 + math.cos(math.pi * progress)) / 2)
                    optimizer.param_groups[0]["lr"] = lr * min(1, (updates + 1) / 80)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                        enabled=self.device.type == "cuda"):
                        logits = net(x[rows])
                    loss = F.cross_entropy(logits.float(), y[rows], label_smoothing=0.045)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 4.0)
                    optimizer.step()
                    updates += 1
                if updates and (epoch >= 6 or time.monotonic() >= now + 0.55 * (limit - now)):
                    with torch.no_grad():
                        samples += 1
                        if average is None:
                            average = [p.detach().clone() for p in net.parameters()]
                        else:
                            for a, p in zip(average, net.parameters()):
                                a.lerp_(p, 1 / samples)
            if updates:
                if average is not None:
                    with torch.no_grad():
                        for p, a in zip(net.parameters(), average):
                            p.copy_(a)
                self.context.append(net.eval())
            del average, optimizer
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        batch = 16
        for start in range(0, len(X), batch):
            texts = [_clean(t) for t in X[start:start + batch]]
            n = len(texts)
            combined = torch.zeros(n, 4)
            for mix, (vec, weight, bias) in zip((0.59, 0.41), self.lexical):
                matrix = vec.transform(texts)
                matrix.sort_indices()
                ids = torch.from_numpy(matrix.indices)
                offsets = torch.from_numpy(matrix.indptr)
                scores = F.embedding_bag(ids, weight, offsets, mode="sum",
                                         include_last_offset=True)
                norm = offsets.diff().float().clamp_min(1).rsqrt().unsqueeze(1)
                combined.add_(scores * norm + bias, alpha=mix)
            if self.context:
                encoded = self._encode(texts)
                padded = np.zeros((batch, _LENGTH, 3), dtype=np.int32)
                padded[:, 0, :] = 1
                padded[:n] = encoded
                x = torch.from_numpy(padded).to(self.device)
                context = sum(net(x)[:n] for net in self.context) / len(self.context)
                combined = 0.43 * combined + 0.57 * context.cpu()
            result[start:start + n] = combined.argmax(dim=1).numpy()
        return result
