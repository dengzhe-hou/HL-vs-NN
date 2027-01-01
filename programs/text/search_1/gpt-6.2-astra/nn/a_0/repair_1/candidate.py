import math
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F


_PUNCT = str.maketrans(
    {c: " " for c in ".,!?;:/\\|()[]{}<>\"`~@#$%^&*=+_\t\r\n-–—…"}
)


def _clean(text):
    text = text.lower().replace("\\n", " ").replace("&amp;", " and ")
    text = text.replace("&quot;", " ").replace("&#39;", "'").replace("’", "'")
    text = text.replace("quot;", " ").replace("nbsp;", " ")
    return " ".join(text.translate(_PUNCT).split()) or "emptydocument"


def _sequences(texts, vocab):
    rows = np.zeros((len(texts), 88), dtype=np.int32)
    for i, text in enumerate(texts):
        words = text.split()
        if len(words) > rows.shape[1]:
            words = words[:72] + words[-16:]
        rows[i, :len(words)] = [vocab.get(w, 1) for w in words]
    return rows


def _gpu_csr(matrix, device):
    matrix = matrix.tocsr()
    matrix.sort_indices()
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr).to(device),
        torch.from_numpy(matrix.indices).to(device),
        torch.from_numpy(matrix.data).to(device),
        size=matrix.shape,
        device=device,
    )


@torch.no_grad()
def _right_basis(matrix, width, device, seed):
    # Orthogonal iteration on the corpus matrix uses only thin dense factors.
    rank = min(width + 24, *matrix.shape)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    a = _gpu_csr(matrix, device)
    at = _gpu_csr(matrix.T, device)
    q = torch.randn(matrix.shape[0], rank, device=device, generator=generator)
    for _ in range(5):
        v = torch.linalg.qr(torch.sparse.mm(at, q), mode="reduced").Q
        q = torch.linalg.qr(torch.sparse.mm(a, v), mode="reduced").Q
    b = torch.sparse.mm(at, q)
    eigenvalues, rotation = torch.linalg.eigh(b.T @ b)
    keep = min(width, rank)
    singular = eigenvalues[-keep:].flip(0).clamp_min(1e-8).sqrt()
    basis = (b @ rotation[:, -keep:].flip(1)) / singular
    return basis.cpu().numpy(), singular.cpu().numpy()


def _local_vectors(rows, size, device, seed):
    contexts = min(size, 10002)
    matrix = sp.csr_matrix((contexts, size), dtype=np.float32)
    for start in range(0, len(rows), 3072):
        block = rows[start:start + 3072]
        rr, cc, values = [], [], []
        for d in (1, 2, 3, 5):
            left, right = block[:, :-d], block[:, d:]
            for ctx, word in ((left, right), (right, left)):
                use = (ctx > 1) & (ctx < contexts) & (word > 1)
                r = ctx[use]
                rr.append(r)
                cc.append(word[use])
                values.append(np.full(r.size, d ** -0.5, np.float32))
        matrix += sp.coo_matrix(
            (np.concatenate(values), (np.concatenate(rr), np.concatenate(cc))),
            shape=matrix.shape,
        ).tocsr()
    if matrix.nnz == 0:
        return np.zeros((size, 80), dtype=np.float32)
    context_mass = np.maximum(np.asarray(matrix.sum(1)).ravel(), 1) ** 0.75
    word_mass = np.maximum(np.asarray(matrix.sum(0)).ravel(), 1)
    matrix.data *= context_mass.sum()
    matrix.data /= np.repeat(context_mass, np.diff(matrix.indptr))
    matrix.data /= word_mass[matrix.indices]
    np.log(matrix.data, out=matrix.data)
    np.maximum(matrix.data, 0, out=matrix.data)
    matrix.eliminate_zeros()
    basis, singular = _right_basis(matrix, 80, device, seed)
    return normalize(basis * np.sqrt(singular), copy=False) * math.sqrt(len(singular))


def _ratio(counts, sizes):
    total = counts.sum(0)
    rest = total[None, :] - counts
    prior = np.log((sizes.sum() - sizes + 1) / (sizes + 1))
    r = np.log((counts + 0.5) / (rest + 1.5)) + prior[:, None]
    r[:, total == 0] = 0
    return np.ascontiguousarray(np.clip(r.T, -5, 5), dtype=np.float32)


class _Evidence(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, 4))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, ptr, ratio):
        lengths = ptr.diff()
        values = (0.35 + self.weight[ids]) * ratio[ids]
        values = F.dropout(values, 0.35, self.training)
        summed = torch.segment_reduce(values, "sum", offsets=ptr)
        return summed / lengths.clamp_min(1).sqrt()[:, None] + self.bias


class _Encoder(nn.Module):
    def __init__(self, initial, doc_dim, centers, use_attention):
        super().__init__()
        self.semantic = nn.Embedding.from_pretrained(
            torch.from_numpy(initial.copy()), freeze=False, padding_idx=0
        )
        self.lexical = nn.Embedding(len(initial), 48, padding_idx=0)
        self.project = nn.Linear(initial.shape[1] + 48, 144)
        self.context = nn.Conv1d(144, 144, 3, padding=1)
        self.norm = nn.LayerNorm(144)
        self.use_attention = use_attention
        if use_attention:
            self.position = nn.Parameter(torch.randn(1, 88, 144) * 0.025)
            self.qkv = nn.Linear(144, 432)
            self.out = nn.Linear(144, 144)
            self.attn_norm = nn.LayerNorm(144)
        self.pool = nn.Linear(144, 1)
        self.centers = nn.Parameter(centers.clone())
        self.topic = nn.Sequential(
            nn.Linear(doc_dim, 128), nn.LayerNorm(128), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Dropout(0.32), nn.Linear(144 * 4 + 128, 224),
            nn.LayerNorm(224), nn.GELU(), nn.Dropout(0.40), nn.Linear(224, 4),
        )
        self.prototype_head = nn.Linear(len(centers), 4, bias=False)
        nn.init.zeros_(self.prototype_head.weight)

    def forward(self, ids, doc):
        mask = ids.ne(0)
        if self.training:
            ids = ids.masked_fill((torch.rand_like(ids, dtype=torch.float32) < 0.075) & mask, 1)
        x = torch.cat((self.semantic(ids), self.lexical(ids)), dim=-1)
        x = F.gelu(self.project(F.dropout(x, 0.16, self.training)))
        x = x * mask.unsqueeze(-1)
        h = self.norm(x + F.gelu(self.context(x.transpose(1, 2)).transpose(1, 2)))
        if self.use_attention:
            b, n, _ = h.shape
            qkv = self.qkv(h + self.position[:, :n]).view(b, n, 3, 4, 36)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
            h = self.attn_norm(h + self.out(a.transpose(1, 2).reshape(b, n, 144)))
        valid = mask.unsqueeze(-1)
        mean = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        title = (h[:, :10] * valid[:, :10]).sum(1) / valid[:, :10].sum(1).clamp_min(1)
        peak = h.masked_fill(~valid, -1e4).amax(1)
        attention = self.pool(h).masked_fill(~valid, -1e4).softmax(1)
        pooled = (attention * h).sum(1)
        doc = F.normalize(F.dropout(doc, 0.12, self.training), dim=1)
        similarity = doc @ F.normalize(self.centers, dim=1).T
        local = F.relu(similarity - 0.22).square() * 8
        topic = self.topic(doc * math.sqrt(doc.shape[1]))
        return self.head(torch.cat((mean, title, peak, pooled, topic), dim=1)) + self.prototype_head(local)


class Classifier:
    def _topic_features(self, word_matrix):
        weighted = word_matrix[:, self.topic_columns].tocsr()
        weighted.data *= self.idf[weighted.indices]
        projected = weighted @ self.topic_basis
        return np.ascontiguousarray(normalize(projected, copy=False), dtype=np.float32)

    def _fit_topics(self, matrix, seed):
        frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
        self.topic_columns = np.flatnonzero(frequency >= 4)
        if not len(self.topic_columns):
            self.topic_columns = np.flatnonzero(frequency)
        weighted = matrix[:, self.topic_columns].tocsr()
        df = frequency[self.topic_columns]
        self.idf = (1 + np.log((len(matrix.indptr)) / (1 + df))).astype(np.float32)
        weighted.data *= self.idf[weighted.indices]
        weighted = normalize(weighted, copy=False)
        basis, singular = _right_basis(weighted, 192, self.device, seed)
        self.topic_basis = np.ascontiguousarray(basis / singular.clip(1e-4) ** 0.4)
        docs = normalize(weighted @ self.topic_basis, copy=False)
        return docs, normalize(basis * np.sqrt(singular), copy=False)

    def _train_evidence(self, matrix, labels, seed):
        size = matrix.shape[1]
        rng = np.random.RandomState(seed)
        folds = np.array_split(rng.permutation(len(labels)), 5)
        counts = np.zeros((5, 4, size), np.float32)
        sizes = np.zeros((5, 4), np.float32)
        for f, fold in enumerate(folds):
            for k in range(4):
                sel = fold[labels[fold] == k]
                sizes[f, k] = len(sel)
                counts[f, k] = np.bincount(matrix[sel].indices, minlength=size)
        total, pop = counts.sum(0), sizes.sum(0)
        ratios = [
            torch.from_numpy(_ratio(total - c, pop - s)).to(self.device)
            for c, s in zip(counts, sizes)
        ]
        full = torch.from_numpy(_ratio(total, pop)).to(self.device)
        ids = torch.from_numpy(matrix.indices).to(self.device)
        ptr = torch.as_tensor(matrix.indptr, device=self.device, dtype=torch.long)
        labels_gpu = torch.from_numpy(labels).to(self.device)
        model = _Evidence(size).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.014, weight_decay=0.025)
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.014 * (0.3 + 0.35 * (1 + math.cos(math.pi * epoch / 8)))
            batches = []
            for f, fold in enumerate(folds):
                perm = rng.permutation(fold)
                batches.extend((f, perm[i:i + 256]) for i in range(0, len(perm), 256))
            rng.shuffle(batches)
            for f, batch in batches:
                idx = torch.from_numpy(batch).to(self.device)
                starts = ptr[idx]
                lengths = ptr[idx + 1] - starts
                ends = lengths.cumsum(0)
                offsets = F.pad(ends, (1, 0))
                gather = (starts - offsets[:-1]).repeat_interleave(lengths)
                gather += torch.arange(gather.numel(), device=self.device)
                logits = model(ids[gather], offsets, ratios[f])
                loss = F.cross_entropy(logits, labels_gpu[idx], label_smoothing=0.025)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.evidence_weight = ((0.35 + model.weight.detach()) * full).cpu().numpy()
        self.evidence_bias = model.bias.detach().cpu().numpy()

    def fit(self, X_train, y_train, seed=0):
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            limit = min(40 * 1024 ** 3, total - 4 * 1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(limit / total, self.device)
            torch.backends.cudnn.benchmark = False
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        texts = [_clean(t) for t in X_train]
        counts = Counter(w for t in texts for w in t.split())
        self.vocab = {w: i + 2 for i, (w, n) in enumerate(counts.most_common(95000)) if n >= 2}
        rows = _sequences(texts, self.vocab)
        self.words = CountVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False, binary=True,
            ngram_range=(1, 2), min_df=2, max_features=480000, dtype=np.float32,
        )
        self.chars = CountVectorizer(
            analyzer="char_wb", lowercase=False, binary=True, ngram_range=(3, 5),
            min_df=3, max_features=260000, dtype=np.float32,
        )
        word_matrix = self.words.fit_transform(texts).tocsr()
        word_matrix.sort_indices()
        docs, word_topics = self._fit_topics(word_matrix, seed)
        lookup = np.full(word_matrix.shape[1], -1, dtype=np.int32)
        lookup[self.topic_columns] = np.arange(len(self.topic_columns), dtype=np.int32)
        topic_dim = word_topics.shape[1]
        topical = np.zeros((len(self.vocab) + 2, topic_dim), np.float32)
        for word, index in self.vocab.items():
            column = self.words.vocabulary_.get(word)
            if column is not None and lookup[column] >= 0:
                topical[index] = word_topics[lookup[column]] * math.sqrt(topic_dim)
        del word_topics, lookup
        char_matrix = self.chars.fit_transform(texts)
        matrix = sp.hstack((word_matrix, char_matrix), format="csr")
        del word_matrix, char_matrix, texts
        matrix.sort_indices()
        self._train_evidence(matrix, labels, seed)
        del matrix
        local = _local_vectors(rows, len(self.vocab) + 2, self.device, seed + 37)
        x = torch.from_numpy(rows).to(self.device)
        d = torch.from_numpy(np.ascontiguousarray(docs)).to(self.device)
        y = torch.from_numpy(labels).to(self.device)
        self.models = []
        for member in range(2):
            torch.manual_seed(seed + 101 + member)
            initial = (np.concatenate((local, topical[:, :min(96, topic_dim)]), axis=1)
                       if member == 0 else np.concatenate((topical, local[:, :40]), axis=1))
            centers = d[torch.randperm(len(y), device=self.device)[:1536]]
            model = _Encoder(initial, topic_dim, centers, member == 1).to(self.device)
            base_lr = [0.003, 0.005, 0.0011]
            opt = torch.optim.AdamW([
                {"params": model.semantic.parameters(), "lr": base_lr[0]},
                {"params": model.lexical.parameters(), "lr": base_lr[1]},
                {"params": [p for n, p in model.named_parameters()
                            if not n.startswith(("semantic.", "lexical."))], "lr": base_lr[2]},
            ], weight_decay=0.015, fused=self.device.type == "cuda")
            epochs = 13
            batch_size = 192
            schedule = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=base_lr, epochs=epochs, steps_per_epoch=math.ceil(len(y) / batch_size),
                pct_start=0.12, div_factor=8,
            )
            for epoch in range(epochs):
                for idx in torch.randperm(len(y), device=self.device).split(batch_size):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                        enabled=self.device.type == "cuda"):
                        logits = model(x[idx], d[idx])
                        loss = F.cross_entropy(logits, y[idx], label_smoothing=0.045)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                    schedule.step()
            self.models.append(model.eval())
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 32):
            texts = [_clean(t) for t in X[start:start + 32]]
            words = self.words.transform(texts)
            chars = self.chars.transform(texts)
            matrix = sp.hstack((words, chars), format="csr")
            matrix.sort_indices()
            evidence = matrix @ self.evidence_weight
            lengths = np.maximum(1, np.diff(matrix.indptr)).astype(np.float32)
            evidence = evidence / np.sqrt(lengths[:, None]) + self.evidence_bias
            docs = self._topic_features(words)
            rows = _sequences(texts, self.vocab)
            n = len(texts)
            fixed = np.zeros((32, rows.shape[1]), dtype=np.int32)
            fixed[:, 0] = 1
            fixed[:n] = rows
            topics = np.zeros((32, docs.shape[1]), dtype=np.float32)
            topics[:n] = docs
            ids = torch.from_numpy(fixed).to(self.device)
            d = torch.from_numpy(topics).to(self.device)
            neural = sum(model(ids, d)[:n] for model in self.models).cpu().numpy()
            logits = 0.38 * evidence + (0.62 / len(self.models)) * neural
            result[start:start + n] = logits.argmax(axis=1)
        return result
