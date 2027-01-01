import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F


_TRANSLATE = str.maketrans({
    c: " " for c in
    ".,!?;:/\\|()[]{}<>\"`~@#$%^&*=+_\t\r\n-\u2013\u2014\u2026"
})


def _words(text):
    text = text.replace("&amp;", "&").replace("&quot;", " ")
    text = text.replace("&#39;", "'").replace("’", "'").replace("\\n", " ")
    words = text.lower().translate(_TRANSLATE).split()
    if len(words) > 160:
        words = words[:128] + words[-32:]
    return words or ["emptydocument"]


def _lexical_features(words):
    yield from words
    for a, b in zip(words, words[1:]):
        yield a + " " + b
    for word in words[:12]:
        yield "T " + word
    for word in words:
        if len(word) >= 5:
            yield "P " + word[:4]
            yield "S " + word[-4:]
        if len(word) >= 7:
            yield "P " + word[:6]


def _pieces(word):
    padded = "^" + word[:35] + "$"
    return [padded[:4], padded[-4:]] + [
        padded[i:i + 3] for i in range(len(padded) - 2)
    ][:10]


def _ratios(counts, sizes):
    others = counts.sum(0) - counts
    background = sizes.sum() - sizes
    r = np.log((counts + 0.5) / (others + 1.5))
    r += np.log((background + 1.5) / (sizes + 0.5))[:, None]
    r[:, counts.sum(0) == 0] = 0
    return np.ascontiguousarray(r.T.clip(-5, 5), dtype=np.float32)


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, width * 3), nn.GELU(),
                                nn.Linear(width * 3, width))
        self.dropout = nn.Dropout(0.10)

    def forward(self, h, valid):
        b, n, d = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(b, n, 3, 4, d // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=valid[:, None, None, :]
        )
        h = h + self.dropout(self.out(a.transpose(1, 2).reshape(b, n, d)))
        return h + self.dropout(self.ff(self.norm2(h)))


class _Reader(nn.Module):
    def __init__(self, vocab_size, piece_count, width=160):
        super().__init__()
        self.word = nn.Embedding(vocab_size, width, padding_idx=0)
        self.fragment = nn.Embedding(piece_count, width, padding_idx=0)
        self.position = nn.Parameter(torch.randn(96, width) * 0.08)
        self.layers = nn.ModuleList([_Block(width) for _ in range(4)])
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 3), nn.Dropout(0.28),
            nn.Linear(width * 3, width), nn.GELU(), nn.Dropout(0.24),
            nn.Linear(width, 4)
        )
        self.mlm = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                 nn.LayerNorm(width))
        self.output = nn.Embedding(vocab_size, width)
        nn.init.normal_(self.output.weight, std=0.025)

    def embed_fragments(self, pieces):
        return (self.fragment(pieces).sum(-2) /
                pieces.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt())

    def encode(self, words, fragment_vectors, valid):
        h = self.word(words) + fragment_vectors + self.position[:words.size(1)]
        for layer in self.layers:
            h = layer(h, valid)
        return self.norm(h)

    def classify(self, h, valid):
        mask = valid.unsqueeze(-1)
        scores = self.attention(h).masked_fill(~mask, -10000).softmax(1)
        early = mask[:, :10]
        title = (h[:, :10] * early).sum(1) / early.sum(1).clamp_min(1)
        mean = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.head(torch.cat((title, mean, (h * scores).sum(1)), -1))


class Classifier:
    def _rows(self, documents):
        rows = np.zeros((len(documents), 96), np.int32)
        for i, words in enumerate(documents):
            if len(words) > 96:
                words = words[:80] + words[-16:]
            rows[i, :len(words)] = [self.surface.get(w, 1) for w in words]
        return rows

    def _dictionary(self, documents):
        counts = Counter(w for words in documents for w in words)
        ordered = counts.most_common()
        self.surface = {w: i + 3 for i, (w, _) in enumerate(ordered)}
        base = np.ones(len(ordered) + 3, np.int32)
        base[:3] = np.arange(3)
        frequencies = [0, 1, 0]
        fragments = {}
        table = np.zeros((len(base), 12), np.int32)
        for idx, (w, count) in enumerate(ordered, 3):
            if count >= 2 and len(frequencies) < 85000:
                base[idx] = len(frequencies)
                frequencies.append(count)
            for j, piece in enumerate(_pieces(w)):
                table[idx, j] = fragments.setdefault(piece, len(fragments) + 1)
        self.base = torch.as_tensor(base, device=self.device)
        self.table = torch.as_tensor(table, device=self.device)
        self.fragments = fragments
        return np.asarray(frequencies), len(fragments) + 1

    def _fit_lexical(self, documents, labels, rng):
        self.vectorizer = CountVectorizer(
            analyzer=_lexical_features, min_df=2, max_features=560000,
            binary=True, dtype=np.float32, lowercase=False
        )
        matrix = self.vectorizer.fit_transform(documents).tocsr()
        matrix.sort_indices()
        n, size = matrix.shape
        folds = np.array_split(rng.permutation(n), 5)
        counts = np.zeros((5, 4, size), np.float32)
        sizes = np.zeros((5, 4), np.float32)
        for f, fold in enumerate(folds):
            for k in range(4):
                idx = fold[labels[fold] == k]
                counts[f, k] = np.bincount(matrix[idx].indices, minlength=size)
                sizes[f, k] = len(idx)
        total = counts.sum(0)
        population = sizes.sum(0)
        ratios = [torch.from_numpy(_ratios(total - c, population - s)).to(self.device)
                  for c, s in zip(counts, sizes)]
        ratio = torch.from_numpy(_ratios(total, population)).to(self.device)
        ids = torch.as_tensor(matrix.indices, device=self.device)
        ptr = torch.as_tensor(matrix.indptr, device=self.device, dtype=torch.long)
        targets = torch.as_tensor(labels, device=self.device)
        weights = nn.Parameter(torch.zeros_like(ratio))
        bias = nn.Parameter(torch.zeros(4, device=self.device))
        opt = torch.optim.AdamW([weights, bias], lr=0.012, weight_decay=0.03)
        for epoch in range(7):
            opt.param_groups[0]["lr"] = 0.003 + 0.009 * (1 + math.cos(epoch * math.pi / 7)) / 2
            batches = []
            for f, fold in enumerate(folds):
                order = rng.permutation(fold)
                batches.extend((f, order[j:j + 256]) for j in range(0, len(order), 256))
            rng.shuffle(batches)
            for f, batch in batches:
                idx = torch.as_tensor(batch, device=self.device)
                starts = ptr[idx]
                lengths = ptr[idx + 1] - starts
                offsets = lengths.cumsum(0) - lengths
                source = (starts - offsets).repeat_interleave(lengths)
                source += torch.arange(source.numel(), device=self.device)
                features = ids[source]
                v = (0.32 + weights[features]) * ratios[f][features]
                v = F.dropout(v, 0.30, True)
                logits = torch.segment_reduce(v, "sum", lengths=lengths)
                logits = logits / lengths.clamp_min(1).sqrt()[:, None] + bias
                loss = F.cross_entropy(logits, targets[idx], label_smoothing=0.035)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.lex_weights = ((0.32 + weights.detach()) * ratio).cpu().numpy()
        self.lex_bias = bias.detach().cpu().numpy()
        self.idf = np.log1p(n / (1.0 + total.sum(0))).astype(np.float32)
        matrix.data *= self.idf[matrix.indices]
        normalize(matrix, copy=False)
        self.postings = matrix.T.tocsr()
        self.labels = labels.copy()

    def _lex_predict(self, documents):
        matrix = self.vectorizer.transform(documents).tocsr()
        matrix.sort_indices()
        logits = np.tile(self.lex_bias, (len(documents), 1))
        for i, (a, b) in enumerate(zip(matrix.indptr, matrix.indptr[1:])):
            if b > a:
                logits[i] += self.lex_weights[matrix.indices[a:b]].sum(0) / math.sqrt(b - a)
        matrix.data *= self.idf[matrix.indices]
        normalize(matrix, copy=False)
        scores = (matrix @ self.postings).tocsr()
        boost = np.zeros_like(logits)
        for i, (a, b) in enumerate(zip(scores.indptr, scores.indptr[1:])):
            vals = scores.data[a:b]
            if len(vals) == 0 or vals.max() < 0.13:
                continue
            neighbors = scores.indices[a:b]
            threshold = np.partition(vals, -12)[-12] if len(vals) > 12 else 0
            keep = vals >= max(threshold, 0.13)
            strength = np.maximum(vals[keep] - 0.10, 0) ** 3
            votes = np.bincount(self.labels[neighbors[keep]], weights=strength, minlength=4)
            votes /= max(votes.sum(), 1e-10)
            boost[i] = votes * min(6.0, 7.5 * (float(vals.max()) - 0.10))
        return logits, boost

    def _batches(self, lengths, rng, batch_size):
        order = rng.permutation(len(lengths))
        batches = []
        for i in range(0, len(order), batch_size * 24):
            group = order[i:i + batch_size * 24]
            group = group[np.argsort(lengths[group], kind="stable")]
            for j in range(0, len(group), batch_size):
                batch = group[j:j + batch_size]
                width = min(96, 8 * ((int(lengths[batch].max()) + 7) // 8))
                batches.append((batch, width))
        rng.shuffle(batches)
        return batches

    def _train_reader(self, model, rows, labels, frequencies, rng, deadline):
        lengths = np.count_nonzero(rows, axis=1)
        data = torch.from_numpy(rows).to(self.device)
        y = torch.as_tensor(labels, device=self.device)
        noise = torch.as_tensor(frequencies ** 0.65, device=self.device, dtype=torch.float32)
        noise /= noise.sum()
        log_noise = noise.clamp_min(1e-15).log()
        batch_size = 160
        steps = math.ceil(len(rows) / batch_size)
        pre_start = time.monotonic()
        pre_end = pre_start + max(0, deadline - pre_start) * 0.62
        for pretrain, epochs, cutoff in ((True, 32, pre_end), (False, 14, deadline)):
            opt = torch.optim.AdamW(
                [{"params": [model.word.weight, model.fragment.weight], "lr": 0.0028},
                 {"params": [p for name, p in model.named_parameters()
                             if name not in ("word.weight", "fragment.weight")],
                  "lr": 0.001 if pretrain else 0.00065}],
                weight_decay=0.017, fused=self.device.type == "cuda"
            )
            rates = [group["lr"] for group in opt.param_groups]
            start = time.monotonic()
            running_step = 0
            stop = False
            for epoch in range(epochs):
                for batch, width in self._batches(lengths, rng, batch_size):
                    if running_step % 20 == 0:
                        if self.device.type == "cuda":
                            torch.cuda.synchronize()
                        now = time.monotonic()
                        if now >= cutoff and (pretrain or running_step >= steps):
                            stop = True
                            break
                        elapsed_fraction = (now - start) / max(1, cutoff - start)
                    fraction = min(1, max(running_step / (steps * epochs), elapsed_fraction))
                    warm = min(1.0, (running_step + 12) / (steps * 0.65))
                    factor = warm * (0.10 + 0.90 * (1 + math.cos(math.pi * fraction)) / 2)
                    for group, rate in zip(opt.param_groups, rates):
                        group["lr"] = rate * factor
                    idx = torch.as_tensor(batch, device=self.device)
                    surface = data[idx, :width]
                    valid = surface.ne(0)
                    words = self.base[surface]
                    pieces = self.table[surface]
                    with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                        enabled=self.device.type == "cuda"):
                        fragments = model.embed_fragments(pieces)
                        if pretrain:
                            # Each sampled slot names a real token, including in short articles.
                            slots = max(1, round(width * 0.19))
                            priority = torch.rand(words.shape, device=self.device)
                            positions = priority.masked_fill(~valid, -1).topk(slots, dim=1).indices
                            target = words.gather(1, positions)
                            masked = torch.zeros_like(valid).scatter_(1, positions, True)
                            hidden = masked & (torch.rand(words.shape, device=self.device) < 0.96)
                            words = words.masked_fill(hidden, 2)
                            fragments = fragments.masked_fill(hidden.unsqueeze(-1), 0)
                            h = model.encode(words, fragments, valid)
                            selected = h.gather(1, positions.unsqueeze(-1).expand(-1, -1, h.size(2)))
                            query = model.mlm(selected).reshape(-1, h.size(2))
                            target = target.reshape(-1).long()
                            neg = torch.multinomial(noise, 1536, replacement=True)
                            positive = (query * model.output(target)).sum(-1).float()
                            negative = (query @ model.output(neg).T).float()
                            negative -= log_noise[neg]
                            negative.masked_fill_(target[:, None] == neg, -1e5)
                            positive -= log_noise[target]
                            scores = torch.cat((positive[:, None], negative), 1)
                            token_loss = torch.logsumexp(scores, 1) - positive
                            eligible = target.gt(2)
                            loss = (token_loss * eligible).sum() / eligible.sum().clamp_min(1)
                        else:
                            drop = torch.rand(words.shape, device=self.device) < 0.065
                            words = words.masked_fill(drop & valid, 1)
                            fragments = F.dropout(fragments, 0.12, True)
                            h = model.encode(words, fragments, valid)
                            logits = model.classify(h, valid)
                            loss = F.cross_entropy(logits.float(), y[idx], label_smoothing=0.045)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    running_step += 1
                if stop:
                    break

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        seed = int(seed)
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            total_bytes = torch.cuda.get_device_properties(self.device).total_memory
            free_bytes, _ = torch.cuda.mem_get_info()
            cap = min(40 * 1024 ** 3, free_bytes - 4 * 1024 ** 3)
            if cap <= 0:
                raise RuntimeError("Insufficient free GPU memory")
            torch.cuda.set_per_process_memory_fraction(cap / total_bytes)
        documents = [_words(t) for t in X_train]
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        self._fit_lexical(documents, labels, rng)
        frequencies, piece_count = self._dictionary(documents)
        rows = self._rows(documents)
        del documents
        self.model = _Reader(len(frequencies), piece_count).to(self.device)
        self._train_reader(self.model, rows, labels, frequencies, rng, started + 4140)
        self.model.eval()
        with torch.no_grad():
            self.lookup = torch.cat([
                self.model.word(self.base[i:i + 2048]) +
                self.model.embed_fragments(self.table[i:i + 2048])
                for i in range(0, len(self.base), 2048)
            ])
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), np.int64)
        for start in range(0, len(X), 16):
            docs = [_words(t) for t in X[start:start + 16]]
            lexical, boost = self._lex_predict(docs)
            rows = np.zeros((16, 96), np.int32)
            rows[:, 0] = 1
            rows[:len(docs)] = self._rows(docs)
            ids = torch.from_numpy(rows).to(self.device)
            valid = ids.ne(0)
            h = self.lookup[ids]
            unknown_rows, unknown_positions, unknown_pieces = [], [], []
            for i, words in enumerate(docs):
                if len(words) > 96:
                    words = words[:80] + words[-16:]
                for j, w in enumerate(words):
                    if rows[i, j] == 1:
                        pieces = [self.fragments.get(p, 0) for p in _pieces(w)]
                        unknown_rows.append(i)
                        unknown_positions.append(j)
                        unknown_pieces.append(pieces + [0] * (12 - len(pieces)))
            if unknown_pieces:
                pieces = torch.tensor(unknown_pieces, device=self.device)
                h[unknown_rows, unknown_positions] += self.model.embed_fragments(pieces)
            h = h + self.model.position
            for layer in self.model.layers:
                h = layer(h, valid)
            logits = self.model.classify(self.model.norm(h), valid)
            neural = logits[:len(docs)].cpu().numpy()
            combined = 0.58 * neural + 0.42 * lexical + boost
            result[start:start + len(docs)] = combined.argmax(1)
        return result
