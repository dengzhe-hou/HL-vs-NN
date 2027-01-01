import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


_PUNCT = str.maketrans({
    c: " " for c in
    ".,!?;:\"()[]{}<>|/\\=*+~`_^@#$%&-—–…“”‘’•\t\r\n"
})
_DIGITS = str.maketrans("0123456789", "0000000000")
_WINDOW = 96
_LEX_WIDTH = 6 * _WINDOW + 12


def _tokens(text):
    text = (text.lower().replace("&amp;", " and ").replace("&quot;", " ")
            .replace("&#39;", "'").replace("&apos;", "'")
            .replace("&lt;", " ").replace("&gt;", " ")
            .replace("’", "'").translate(_DIGITS))
    words = text.translate(_PUNCT).split()
    if len(words) > _WINDOW:
        words = words[:80] + words[-16:]
    return words or ["<empty>"]


def _vocab(counts, limit):
    return {word: i + 2 for i, (word, count) in enumerate(counts.most_common(limit))
            if count >= 2}


class _Encoder(nn.Module):
    def __init__(self, sizes, width, kernel, use_attention):
        super().__init__()
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], 32, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], 32, padding_idx=0)
        self.morph = nn.Linear(64, width, bias=False)
        self.position = nn.Parameter(torch.randn(_WINDOW, width) * 0.018)
        self.input_norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.local_norm = nn.LayerNorm(width)
        self.context = nn.Conv1d(width, width, 3, padding=1)
        self.output_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width) if use_attention else None
        self.attn_proj = nn.Linear(width, width) if use_attention else None
        self.pool = nn.Linear(width, 2)
        self.drop = nn.Dropout(0.18)
        self.head = nn.Sequential(
            nn.LayerNorm(5 * width), nn.Dropout(0.35),
            nn.Linear(5 * width, 192), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(192, 4)
        )
        for table in (self.word, self.prefix, self.suffix):
            nn.init.normal_(table.weight, std=0.08)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, x):
        w, p, s = x.unbind(-1)
        mask = w.ne(0)
        valid = mask.unsqueeze(-1)
        if self.training:
            hide = torch.rand(w.shape, device=w.device).lt(0.06) & w.gt(1)
            w = w.masked_fill(hide, 1)
        h = self.word(w) + self.morph(torch.cat((self.prefix(p), self.suffix(s)), -1))
        h = self.input_norm(h + self.position[:w.size(1)]) * valid
        z = self.conv(self.drop(h).transpose(1, 2)).transpose(1, 2)
        z = self.local_norm(h + F.gelu(z)) * valid
        context = self.context(self.drop(z).transpose(1, 2)).transpose(1, 2)
        if self.qkv is not None:
            b, n, d = z.shape
            q, k, v = self.qkv(z).reshape(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
            context = context + self.attn_proj(a.transpose(1, 2).reshape(b, n, d))
        v = self.output_norm(z + F.gelu(context)) * valid
        scores = self.pool(v).float().masked_fill(~valid, -1e4)
        pooled = torch.bmm(scores.softmax(1).transpose(1, 2), v.float()).flatten(1)
        features = torch.cat((
            h.sum(1) / valid.sum(1).clamp_min(1),
            z.masked_fill(~valid, -1e4).amax(1),
            v.masked_fill(~valid, -1e4).amax(1), pooled
        ), -1)
        return self.head(features)


class _Lexical(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weights = nn.Embedding(n, 4, padding_idx=0)
        nn.init.constant_(self.weights.weight, 0.45)
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, ratios):
        norm = ids.ne(0).sum(1, keepdim=True).float().clamp_min(1).sqrt()
        return (self.weights(ids) * ratios).sum(1) / norm + self.bias


class Classifier:
    def _encode(self, texts):
        dense = np.zeros((len(texts), _WINDOW, 3), dtype=np.int32)
        lex = np.zeros((len(texts), _LEX_WIDTH), dtype=np.int32)
        cache = {}
        for i, text in enumerate(texts):
            words = _tokens(text)
            rows, features = [], []
            prev = older = 0
            for j, word in enumerate(words):
                record = cache.get(word)
                if record is None:
                    record = (self.word.get(word, 1), self.prefix.get(word[:4], 1),
                              self.suffix.get(word[-4:], 1))
                    cache[word] = record
                rows.append(record)
                w, p, s = record
                if w > 1:
                    features.append(w)
                    if j < 10:
                        features.append(self.title_off + w)
                    if prev > 1:
                        pair = ((prev * 1000003) ^ (w * 91771)) & 1048575
                        features.append(self.pair_off + pair)
                    if older > 1:
                        pair = ((older * 1000003) ^ (w * 91771)) & 262143
                        features.append(self.skip_off + pair)
                if p > 1:
                    features.append(self.prefix_off + p)
                if s > 1:
                    features.append(self.suffix_off + s)
                older, prev = prev, w
            dense[i, :len(rows)] = rows
            unique = list(dict.fromkeys(features))
            lex[i, :len(unique)] = unique
        return dense, lex

    def _term_matrix(self, x):
        words = np.ascontiguousarray(x[:, :, 0])
        valid = words > 1
        indptr = np.empty(len(x) + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(valid.sum(1), out=indptr[1:])
        weights = np.broadcast_to(self.position_weights, words.shape)[valid]
        matrix = sp.csr_matrix((weights, words[valid], indptr),
                               shape=(len(x), len(self.word) + 2))
        matrix.sum_duplicates()
        matrix.data = np.log1p(matrix.data)
        return matrix

    def _weight_terms(self, matrix):
        matrix.data *= self.idf[matrix.indices]
        squared = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
        matrix.data *= np.repeat(1 / np.sqrt(np.maximum(squared, 1e-12)),
                                 np.diff(matrix.indptr))
        return matrix

    def _index_documents(self, x, y):
        self.position_weights = np.ones(_WINDOW, dtype=np.float32)
        self.position_weights[:10] = 1.6
        matrix = self._term_matrix(x)
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        self.idf = np.log1p((len(x) - df + 0.5) / (df + 0.5)).astype(np.float32)
        matrix = self._weight_terms(matrix)
        self.postings = matrix.T.tocsr()
        self.train_labels = np.asarray(y, dtype=np.int64).copy()
        return matrix

    def _neighbors(self, x):
        query = self._weight_terms(self._term_matrix(x))
        matches = (query @ self.postings).tocsr()
        result = np.zeros((len(x), 4), dtype=np.float32)
        for j in range(len(x)):
            a, b = matches.indptr[j:j + 2]
            values = matches.data[a:b]
            if not len(values):
                continue
            docs = matches.indices[a:b]
            if len(values) > 48:
                cutoff = np.partition(values, -48)[-48]
                keep = values >= cutoff
                values, docs = values[keep], docs[keep]
            weights = np.exp((values - values.max()) * 14) * values ** 3
            counts = np.bincount(self.train_labels[docs], weights=weights, minlength=4)
            prob = (counts + 0.025 * counts.sum() + 1e-12)
            result[j] = np.log(prob / prob.sum()) * min(1.0, 2.5 * float(values.max()))
        return result

    def _semantic_init(self, matrix, width):
        def csr(m):
            return torch.sparse_csr_tensor(
                torch.as_tensor(m.indptr, device=self.device),
                torch.as_tensor(m.indices, device=self.device),
                torch.as_tensor(m.data, device=self.device),
                size=m.shape, device=self.device)
        a, at = csr(matrix), csr(self.postings)
        rank = min(width + 12, min(matrix.shape))
        q = torch.randn(matrix.shape[1], rank, device=self.device)
        for _ in range(4):
            doc = torch.linalg.qr(torch.sparse.mm(a, q), mode="reduced").Q
            q = torch.linalg.qr(torch.sparse.mm(at, doc), mode="reduced").Q
        doc = torch.sparse.mm(a, q)
        _, rotation = torch.linalg.eigh(doc.T @ doc)
        basis = q @ rotation[:, -width:].flip(1)
        return F.normalize(basis, dim=1) * (0.075 * math.sqrt(basis.size(1)))

    def _train_lex(self, ids, y):
        folds = torch.randperm(len(y), device=self.device).tensor_split(4)
        tables = []
        totals = []
        fold_ids = torch.empty_like(y)
        for j, fold in enumerate(folds):
            counts = torch.zeros(self.nlex * 4, device=self.device)
            for batch in fold.split(512):
                keys = (ids[batch].long() * 4 + y[batch, None]).flatten()
                counts.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.float32))
            counts = counts.view(-1, 4)
            counts[0].zero_()
            tables.append(counts)
            totals.append(torch.bincount(y[fold], minlength=4).float())
            fold_ids[fold] = j

        def ratios(c, totals):
            others = c.sum(1, keepdim=True) - c
            odds = (totals.sum() - totals) / totals.clamp_min(1)
            return ((c + 0.8) / (others / odds.clamp_min(1e-5) + 0.8)).log().clamp(-5, 5)

        full, total = sum(tables), sum(totals)
        self.ratios = ratios(full, total)
        crossfit = torch.stack([ratios(full - c, total - t) for c, t in zip(tables, totals)])
        del tables, full
        self.lex = _Lexical(self.nlex).to(self.device)
        opt = torch.optim.AdamW(self.lex.parameters(), lr=0.014, weight_decay=0.02,
                                fused=self.gpu)
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.014 * (0.65 + 0.35 * math.cos(epoch * math.pi / 8))
            for batch in torch.randperm(len(y), device=self.device).split(512):
                x = ids[batch]
                logits = self.lex(x, crossfit[fold_ids[batch, None], x.long()])
                loss = F.cross_entropy(logits, y[batch], label_smoothing=0.03)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.lex.eval()

    def _train_encoder(self, x, y, sizes, init, kernel, attention, deadline):
        width = 128
        model = _Encoder(sizes, width, kernel, attention).to(self.device)
        with torch.no_grad():
            model.word.weight[2:, :init.size(1)].add_(init[2:], alpha=1.25 if attention else 0.8)
        embeddings = ("word.weight", "prefix.weight", "suffix.weight")
        opt = torch.optim.AdamW([
            {"params": [p for n, p in model.named_parameters() if n in embeddings]},
            {"params": [p for n, p in model.named_parameters() if n not in embeddings]}
        ], weight_decay=0.012, fused=self.gpu)
        batch_size = 192
        steps = math.ceil(len(y) / batch_size)
        epochs = 15
        averaged = None
        snapshots = 0
        for epoch in range(epochs):
            batches = torch.randperm(len(y), device=self.device).split(batch_size)
            finished = True
            for j, batch in enumerate(batches):
                step = epoch * steps + j
                fraction = step / (steps * epochs)
                factor = min(1, (step + 1) / 100) * (0.55 + 0.45 * math.cos(math.pi * fraction))
                for group, base in zip(opt.param_groups, (0.003, 0.001)):
                    group["lr"] = base * factor
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                    logits = model(x[batch])
                loss = F.cross_entropy(logits.float(), y[batch], label_smoothing=0.045)
                loss.backward()
                opt.step()
                if j % 48 == 0:
                    if self.gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        finished = False
                        break
            if not finished:
                break
            if epoch >= 6:
                snapshots += 1
                with torch.no_grad():
                    if averaged is None:
                        averaged = [p.clone() for p in model.parameters()]
                    else:
                        for a, p in zip(averaged, model.parameters()):
                            a.lerp_(p, 1 / snapshots)
        if averaged is not None:
            with torch.no_grad():
                for p, a in zip(model.parameters(), averaged):
                    p.copy_(a)
        return model.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.gpu else "cpu")
        if self.gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        counts = Counter()
        for text in X_train:
            counts.update(_tokens(text))
        pre, suf = Counter(), Counter()
        for w, c in counts.items():
            pre[w[:4]] += c
            suf[w[-4:]] += c
        self.word = _vocab(counts, 110000)
        self.prefix = _vocab(pre, 32000)
        self.suffix = _vocab(suf, 32000)
        del counts, pre, suf
        sizes = tuple(len(v) + 2 for v in (self.word, self.prefix, self.suffix))
        self.title_off = sizes[0]
        self.prefix_off = self.title_off + sizes[0]
        self.suffix_off = self.prefix_off + sizes[1]
        self.pair_off = self.suffix_off + sizes[2]
        self.skip_off = self.pair_off + 1048576
        self.nlex = self.skip_off + 262144
        dense, lex = self._encode(X_train)
        matrix = self._index_documents(dense, y_train)
        init = self._semantic_init(matrix, 128)
        del matrix
        x = torch.as_tensor(dense, device=self.device)
        ids = torch.as_tensor(lex, device=self.device)
        del dense, lex
        y = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        self._train_lex(ids, y)
        del ids
        end = start + 4140
        first_deadline = time.monotonic() + 0.49 * max(0, end - time.monotonic())
        self.models = []
        for kernel, attention, deadline in ((3, False, first_deadline), (5, True, end)):
            if time.monotonic() + 30 < deadline:
                self.models.append(self._train_encoder(x, y, sizes, init, kernel,
                                                       attention, deadline))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            dense, lexical = self._encode(X[i:i + 16])
            near = self._neighbors(dense)
            n = len(dense)
            x = torch.as_tensor(dense, device=self.device)
            ids = torch.as_tensor(lexical, device=self.device)
            if n < 16:
                x = torch.cat((x, x[-1:].expand(16 - n, -1, -1)))
                ids = torch.cat((ids, ids[-1:].expand(16 - n, -1)))
            lex = self.lex(ids, self.ratios[ids.long()])
            if self.models:
                neural = sum(model(x).float() for model in self.models) / len(self.models)
                logits = 0.63 * neural + 0.37 * lex
            else:
                logits = lex
            scores = logits[:n].cpu().numpy() + 0.37 * near
            result[i:i + n] = scores.argmax(axis=1)
        return result
