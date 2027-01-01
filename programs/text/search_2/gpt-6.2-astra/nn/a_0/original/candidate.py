import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F


_SEPARATORS = str.maketrans({
    c: " " for c in
    ".,!?;:\"()[]{}<>|/\\=*+~`_^@#$%&-—–…“”‘’•\t\r\n"
})
_DIGITS = str.maketrans("0123456789", "0000000000")


def _tokens(text):
    text = (text.lower().replace("&amp;", " and ").replace("&quot;", " ")
            .replace("&#39;", "'").replace("&lt;", " ").replace("&gt;", " "))
    words = text.translate(_SEPARATORS).split()
    if len(words) > 96:
        words = words[:80] + words[-16:]
    return words or ["<empty>"]


def _vocabulary(counts, limit, minimum):
    return {key: i + 2 for i, (key, count) in enumerate(counts.most_common(limit))
            if count >= minimum}


class _Encoder(nn.Module):
    def __init__(self, sizes, width, kernel):
        super().__init__()
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], 32, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], 32, padding_idx=0)
        self.morph = nn.Linear(64, width, bias=False)
        self.pos = nn.Parameter(torch.randn(96, width) * 0.02)
        self.norm = nn.LayerNorm(width)
        self.conv1 = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.att = nn.Linear(width, 2)
        self.drop = nn.Dropout(0.17)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 5), nn.Dropout(0.32),
            nn.Linear(width * 5, 192), nn.GELU(), nn.Dropout(0.32),
            nn.Linear(192, 4)
        )
        for table in (self.word, self.prefix, self.suffix):
            nn.init.normal_(table.weight, std=0.09)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, x):
        word, prefix, suffix = x.unbind(-1)
        mask = word.ne(0).unsqueeze(-1)
        if self.training:
            lose = torch.rand(word.shape, device=word.device) < 0.045
            word = word.masked_fill(lose & word.gt(1), 1)
        h = self.word(word) + self.morph(torch.cat((self.prefix(prefix),
                                                    self.suffix(suffix)), -1))
        h = self.norm(h + self.pos[:x.size(1)]) * mask
        z = self.conv1(self.drop(h).transpose(1, 2)).transpose(1, 2)
        z = self.norm1(h + F.gelu(z)) * mask
        v = self.conv2(self.drop(z).transpose(1, 2)).transpose(1, 2)
        v = self.norm2(z + F.gelu(v)) * mask
        attention = self.att(v).float().masked_fill(~mask, -10000).softmax(1)
        pooled = torch.bmm(attention.transpose(1, 2), v).flatten(1)
        return self.head(torch.cat((
            h.sum(1) / mask.sum(1), z.masked_fill(~mask, -10000).amax(1),
            v.masked_fill(~mask, -10000).amax(1), pooled
        ), -1))


class Classifier:
    def _encode(self, texts):
        dense = np.zeros((len(texts), 96, 3), np.int32)
        lex = np.zeros((len(texts), 480), np.int32)
        cache = {}
        for i, text in enumerate(texts):
            words = _tokens(text)
            rows = []
            features = []
            previous = 0
            for j, raw in enumerate(words):
                record = cache.get(raw)
                if record is None:
                    norm = raw.translate(_DIGITS)
                    record = (self.word.get(norm, 1), self.pre.get(norm[:4], 1),
                              self.suf.get(norm[-4:], 1))
                    cache[raw] = record
                rows.append(record)
                w, p, s = record
                if w > 1:
                    features.append(w)
                    if previous > 1:
                        pair = ((previous * 1000003) ^ (w * 91771)) % 524288
                        features.append(self.pair_offset + pair)
                    if j < 9:
                        features.append(self.title_offset + w)
                if p > 1:
                    features.append(self.pre_offset + p)
                if s > 1:
                    features.append(self.suf_offset + s)
                previous = w
            unique = list(dict.fromkeys(features))
            dense[i, :len(rows)] = rows
            lex[i, :len(unique)] = unique
        return dense, lex

    def _documents(self, lex):
        indices = []
        lengths = []
        for row in lex:
            keys = row[(row > 1) & ((row < self.pre_offset) |
                                    (row >= self.pair_offset))]
            lengths.append(len(keys))
            indices.append(keys)
        ptr = np.empty(len(lex) + 1, dtype=np.int32)
        ptr[0] = 0
        np.cumsum(lengths, out=ptr[1:])
        columns = np.concatenate(indices)
        if self.idf is None:
            df = np.bincount(columns, minlength=self.nlex)
            self.idf = np.log1p((len(lex) + 1) / (df + 1)).astype(np.float32)
            self.idf[self.title_offset:self.pre_offset] *= 0.75
            self.idf[self.pair_offset:] *= 0.67
        values = self.idf[columns].copy()
        matrix = sp.csr_matrix((values, columns, ptr), shape=(len(lex), self.nlex))
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        matrix.data *= np.repeat(1 / np.maximum(norms, 1e-8), lengths)
        return matrix

    def _neighbors(self, lex):
        matches = (self._documents(lex) @ self.postings).tocsr()
        votes = np.zeros((len(lex), 4), np.float32)
        for i in range(len(lex)):
            left, right = matches.indptr[i:i + 2]
            similarities = matches.data[left:right]
            if not len(similarities):
                continue
            best = np.argpartition(similarities, -min(12, len(similarities)))[-12:]
            scores = similarities[best]
            maximum = scores.max()
            if maximum < 0.16:
                continue
            weights = (scores / maximum) ** 8
            labels = self.train_labels[matches.indices[left:right][best]]
            mass = np.bincount(labels, weights=weights, minlength=4)
            votes[i] = (min(7.0, 8.5 * (maximum - 0.16)) * mass / mass.sum())
        return votes

    def _lexical(self, ids, y):
        folds = torch.randperm(len(y), device=self.device).tensor_split(4)
        counts = []
        totals = []
        assignment = torch.empty_like(y)
        for i, fold in enumerate(folds):
            assignment[fold] = i
            count = torch.zeros(self.nlex * 4, device=self.device)
            for idx in fold.split(256):
                keys = (ids[idx].long() * 4 + y[idx, None]).flatten()
                count.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.float))
            count = count.view(-1, 4)
            count[0].zero_()
            counts.append(count)
            totals.append(torch.bincount(y[fold], minlength=4).float())

        def ratios(count, total):
            other = count.sum(1, keepdim=True) - count
            odds = (total.sum() - total).clamp_min(1) / total.clamp_min(1)
            return ((count + 1) / (other / odds + 1)).log().clamp(-5, 5)

        full = sum(counts)
        total = sum(totals)
        tables = torch.stack([ratios(full - c, total - t) for c, t in zip(counts, totals)])
        scale = nn.Embedding(self.nlex, 4, padding_idx=0, device=self.device)
        nn.init.constant_(scale.weight, 0.45)
        bias = nn.Parameter(torch.zeros(4, device=self.device))
        opt = torch.optim.AdamW([scale.weight, bias], lr=0.014, weight_decay=0.025,
                                fused=self.gpu)
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.014 * (0.65 + 0.35 * math.cos(epoch * math.pi / 8))
            for idx in torch.randperm(len(y), device=self.device).split(512):
                x = ids[idx]
                r = tables[assignment[idx, None], x.long()]
                scores = (scale(x) * r).sum(1) / x.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
                loss = F.cross_entropy(scores + bias, y[idx], label_smoothing=0.035)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.lex_weight = (scale.weight.detach() * ratios(full, total)).contiguous()
        self.lex_bias = bias.detach()

    def _pretrain(self, x, width, deadline):
        # Learn distributional word vectors by predicting a center word from
        # surrounding words in the supplied training articles.
        words = x[:, :, 0].contiguous()
        centers = torch.nonzero(words.flatten().gt(1)).flatten()
        freq = torch.bincount(words.flatten().long(), minlength=len(self.word) + 2).float()
        keep = (0.004 * len(centers) / freq.clamp_min(1)).sqrt().clamp_max(1)
        keep[:2] = 0
        inp = nn.Embedding(len(freq), width, padding_idx=0, device=self.device)
        out = nn.Embedding(len(freq), width, device=self.device)
        nn.init.normal_(inp.weight, std=0.06)
        nn.init.normal_(out.weight, std=0.03)
        offsets = torch.tensor([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5], device=self.device)
        opt = torch.optim.AdamW([inp.weight, out.weight], lr=0.006, weight_decay=0.002,
                                fused=self.gpu)
        flat = words.flatten()
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.006 * (1 - 0.65 * epoch / 7)
            order = centers[torch.randperm(len(centers), device=self.device)]
            order = order[torch.rand(len(order), device=self.device) < keep[flat[order].long()]]
            for step, pos in enumerate(order.split(2048)):
                if len(pos) < 64:
                    continue
                usable = len(pos) // 64 * 64
                pos = pos[:usable]
                local = pos[:, None] % 96 + offsets
                context = flat[(pos[:, None] + offsets).clamp(0, len(flat) - 1)]
                mask = local.ge(0) & local.lt(96) & context.gt(1)
                mask &= torch.rand(context.shape, device=self.device) < 0.82
                weights = mask.float() * offsets.abs().float().rsqrt()
                hidden = (inp(context) * weights.unsqueeze(-1)).sum(1)
                hidden = hidden / weights.sum(1, keepdim=True).clamp_min(1).sqrt()
                target = flat[pos].long().reshape(-1, 64)
                logits = torch.bmm(hidden.reshape(-1, 64, width),
                                   out(target).transpose(1, 2))
                correct = target[:, :, None].eq(target[:, None, :])
                loss = (logits.logsumexp(-1) -
                        logits.masked_fill(~correct, -10000).logsumexp(-1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % 32 == 0:
                    if self.gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if time.monotonic() >= deadline:
                break
        vectors = F.normalize(inp.weight.detach(), dim=-1) * (0.10 * math.sqrt(width))
        vectors[0].zero_()
        return vectors

    def _train_encoder(self, x, y, vectors, kernel, deadline):
        model = _Encoder(self.sizes, vectors.shape[1], kernel).to(self.device)
        with torch.no_grad():
            model.word.weight.copy_(vectors)
        embeddings = [model.word.weight, model.prefix.weight, model.suffix.weight]
        emb_ids = {id(p) for p in embeddings}
        opt = torch.optim.AdamW([
            {"params": embeddings},
            {"params": [p for p in model.parameters() if id(p) not in emb_ids]}
        ], weight_decay=0.012, fused=self.gpu)
        epochs = 15
        steps = math.ceil(len(y) / 192)
        average = None
        snapshots = 0
        for epoch in range(epochs):
            for j, idx in enumerate(torch.randperm(len(y), device=self.device).split(192)):
                step = steps * epoch + j
                rate = min(1.0, (step + 1) / 100) * (
                    0.55 + 0.45 * math.cos(math.pi * step / (steps * epochs)))
                for group, base in zip(opt.param_groups, (0.0023, 0.00105)):
                    group["lr"] = base * rate
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.gpu):
                    scores = model(x[idx])
                loss = F.cross_entropy(scores.float(), y[idx], label_smoothing=0.045)
                loss.backward()
                opt.step()
                if j % 32 == 0:
                    if self.gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if time.monotonic() >= deadline:
                break
            if epoch >= 6:
                snapshots += 1
                with torch.no_grad():
                    if average is None:
                        average = [p.detach().clone() for p in model.parameters()]
                    else:
                        for a, p in zip(average, model.parameters()):
                            a.lerp_(p, 1 / snapshots)
        if average is not None:
            with torch.no_grad():
                for p, a in zip(model.parameters(), average):
                    p.copy_(a)
        return model.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.gpu = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.gpu else "cpu")
        if self.gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        counts = Counter()
        for text in X_train:
            counts.update(w.translate(_DIGITS) for w in _tokens(text))
        prefixes, suffixes = Counter(), Counter()
        for w, count in counts.items():
            prefixes[w[:4]] += count
            suffixes[w[-4:]] += count
        self.word = _vocabulary(counts, 95000, 2)
        self.pre = _vocabulary(prefixes, 30000, 2)
        self.suf = _vocabulary(suffixes, 30000, 2)
        self.sizes = tuple(len(v) + 2 for v in (self.word, self.pre, self.suf))
        self.title_offset = self.sizes[0]
        self.pre_offset = self.title_offset + self.sizes[0]
        self.suf_offset = self.pre_offset + self.sizes[1]
        self.pair_offset = self.suf_offset + self.sizes[2]
        self.nlex = self.pair_offset + 524288
        dense, lexical = self._encode(X_train)
        self.idf = None
        self.postings = self._documents(lexical).T.tocsr()
        self.train_labels = np.asarray(y_train, dtype=np.int64).copy()
        y = torch.as_tensor(self.train_labels, device=self.device)
        self._lexical(torch.as_tensor(lexical, device=self.device), y)
        del lexical
        x = torch.as_tensor(dense, device=self.device)
        vectors = self._pretrain(x, 128, start + 960)
        self.models = []
        remaining = start + 4130 - time.monotonic()
        first_deadline = time.monotonic() + remaining * 0.52
        for kernel, deadline in ((3, first_deadline), (5, start + 4130)):
            if time.monotonic() + 30 < deadline:
                self.models.append(self._train_encoder(x, y, vectors, kernel, deadline))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            dense, lexical = self._encode(X[i:i + 16])
            n = len(dense)
            neighbors = self._neighbors(lexical)
            if n < 16:
                dense = np.pad(dense, ((0, 16 - n), (0, 0), (0, 0)), mode="edge")
                lexical = np.pad(lexical, ((0, 16 - n), (0, 0)), mode="edge")
            x = torch.as_tensor(dense, device=self.device)
            ids = torch.as_tensor(lexical, device=self.device)
            scores = self.lex_weight[ids.long()].sum(1)
            scores = scores / ids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt() + self.lex_bias
            if self.models:
                neural = sum(model(x) for model in self.models) / len(self.models)
                scores = 0.68 * neural + 0.32 * scores
            result[i:i + n] = (scores[:n].cpu().numpy() + neighbors).argmax(axis=1)
        return result
