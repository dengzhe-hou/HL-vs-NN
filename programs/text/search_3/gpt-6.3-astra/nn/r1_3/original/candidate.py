import math
import time
from collections import Counter
from itertools import chain

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_SEQ_LEN = 80
_SUB_LEN = 18
_WORD_LEN = 160
_CHAR_LEN = 640
_PRED_BATCH = 32


_TRANSLATE = str.maketrans(
    {c: " " for c in
     "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
     "‘’“”«»–—…·•©®™\u00a0\u200b"}
)


def _tokenize(text):
    s = str(text).lower()
    s = (s.replace("&#39;", "'")
          .replace("&#36;", " dollar ")
          .replace("&quot;", " ")
          .replace("&amp;", " and ")
          .replace("&lt;", " ")
          .replace("&gt;", " ")
          .replace("#39;", "'")
          .replace("#36;", " dollar ")
          .replace("\\'", "'")
          .replace("u.s.", " us ")
          .replace("u.n.", " un ")
          .replace("u.k.", " uk ")
          .replace("'s ", " ")
          .replace("’s ", " "))
    words = s.translate(_TRANSLATE).split()
    result = []
    for w in words:
        if w.isdigit() and len(w) > 4:
            w = "longnumber"
        result.append(w[:48])
        if len(result) == 112:
            break
    return result or ["emptytext"]


def _ngrams(word):
    s = "^" + word + "$"
    return [s[i:i + n] for n in (3, 4, 5, 6)
            for i in range(len(s) - n + 1)]


def _subword_ids(word, vocab):
    s = "^" + word + "$"
    ids = []
    for n in (3, 4, 5, 6):
        count = len(s) - n + 1
        if count <= 0:
            continue
        for i in range((count + 1) // 2):
            j = count - 1 - i
            a = vocab.get(s[i:i + n], 0)
            if a:
                ids.append(a)
            if j != i:
                b = vocab.get(s[j:j + n], 0)
                if b:
                    ids.append(b)
            if len(ids) >= _SUB_LEN:
                return ids[:_SUB_LEN]
    return ids[:_SUB_LEN]


class _Distributional(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.left = nn.Embedding(size, dim, padding_idx=0)
        self.right = nn.Embedding(size, dim, padding_idx=0)
        nn.init.normal_(self.left.weight, std=0.075)
        nn.init.normal_(self.right.weight, std=0.075)
        with torch.no_grad():
            self.left.weight[0].zero_()
            self.right.weight[0].zero_()

    def forward(self, a, b, group):
        u = self.left(a).reshape(-1, group, self.left.embedding_dim)
        v = self.right(b).reshape(-1, group, self.right.embedding_dim)
        scores = torch.bmm(u, v.transpose(1, 2))
        targets = torch.arange(group, device=a.device).repeat(u.shape[0])
        scores = scores.reshape(-1, group)
        return F.cross_entropy(scores, targets)

    @torch.no_grad()
    def vectors(self):
        a = self.left.weight.float()
        b = self.right.weight.float()
        a = a - a[2:].mean(0, keepdim=True)
        b = b - b[2:].mean(0, keepdim=True)
        a = F.normalize(a, dim=1)
        b = F.normalize(b, dim=1)
        z = torch.cat((a, b), dim=1)
        z = z * (0.1 * math.sqrt(z.shape[1] / 2))
        z[0].zero_()
        z[1] = z[2:].mean(0)
        return z.detach().clone()


class _BagNet(nn.Module):
    def __init__(self, size, dim, feature_drop, hidden_drop):
        super().__init__()
        self.embedding = nn.Embedding(size, dim, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.04)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.feature_drop = feature_drop
        self.norm = nn.BatchNorm1d(dim)
        self.direct = nn.Linear(dim, 4)
        self.hidden = nn.Sequential(
            nn.Linear(dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(hidden_drop),
            nn.Linear(128, 4)
        )

    def forward(self, ids, weights):
        w = F.dropout(weights, self.feature_drop, self.training)
        z = self.embedding(ids)
        h = torch.bmm(w.unsqueeze(1), z).squeeze(1)
        h = self.norm(h)
        return self.direct(h) + self.hidden(h)


class _TokenEmbedding(nn.Module):
    def __init__(self, initial, nsub, subdim, dropout, word_drop):
        super().__init__()
        self.word = nn.Embedding(initial.shape[0], initial.shape[1], padding_idx=0)
        with torch.no_grad():
            self.word.weight.copy_(initial)
        self.sub = nn.Embedding(nsub, subdim, padding_idx=0)
        nn.init.normal_(self.sub.weight, std=0.08)
        with torch.no_grad():
            self.sub.weight[0].zero_()
        self.word_norm = nn.LayerNorm(initial.shape[1])
        self.sub_norm = nn.LayerNorm(subdim)
        self.dropout = dropout
        self.word_drop = word_drop
        self.out_dim = initial.shape[1] + subdim

    def forward(self, words, subwords):
        mask = words.ne(0)
        w = self.word_norm(self.word(words))
        if self.training:
            keep = torch.rand(words.shape, device=words.device).ge(self.word_drop)
            w = w * keep.unsqueeze(-1)
        shape = subwords.shape
        s = F.embedding_bag(
            subwords.reshape(-1, shape[-1]),
            self.sub.weight,
            mode="sum",
            padding_idx=0
        ).reshape(shape[0], shape[1], -1)
        s = self.sub_norm(s)
        h = torch.cat((w, s), dim=-1)
        if self.training:
            h = F.dropout(h, self.dropout, True)
        return h * mask.unsqueeze(-1), mask


class _Pool(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False)
        )
        self.mean_norm = nn.LayerNorm(dim)
        self.max_norm = nn.LayerNorm(dim)
        self.attn_norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim * 3, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(192, 4)
        )
        self.shortcut = nn.Linear(dim, 4)

    def forward(self, h, mask):
        m = mask.unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp_min(1)
        maximum = h.masked_fill(~m, -1e4).amax(1)
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        attended = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        mean = self.mean_norm(mean)
        maximum = self.max_norm(maximum)
        attended = self.attn_norm(attended)
        return self.head(torch.cat((mean, maximum, attended), 1)) + self.shortcut(mean)


class _ConvNet(nn.Module):
    def __init__(self, initial, nsub, kernels, width, dropout, word_drop):
        super().__init__()
        self.tokens = _TokenEmbedding(initial, nsub, 64, dropout, word_drop)
        self.proj = nn.Sequential(
            nn.Linear(self.tokens.out_dim, 192),
            nn.LayerNorm(192),
            nn.GELU()
        )
        self.kernels = kernels
        self.convs = nn.ModuleList(
            nn.Conv1d(192, width, k) for k in kernels
        )
        dim = len(kernels) * width
        self.norm = nn.LayerNorm(dim)
        self.residual = nn.Linear(192, dim, bias=False)
        self.pool = _Pool(dim, 0.35)

    def forward(self, words, subwords):
        h, mask = self.tokens(words, subwords)
        h = self.proj(h) * mask.unsqueeze(-1)
        x = h.transpose(1, 2)
        branches = []
        for k, conv in zip(self.kernels, self.convs):
            left = (k - 1) // 2
            right = k - 1 - left
            z = conv(F.pad(x, (left, right))) if k > 1 else conv(x)
            branches.append(z)
        z = torch.cat(branches, 1).transpose(1, 2)
        z = F.gelu(self.norm(z + self.residual(h)))
        return self.pool(z, mask)


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dim = dim
        self.dropout = dropout
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, x, mask):
        b, t, d = x.shape
        z = self.qkv(self.norm1(x))
        z = z.reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0
        )
        h = h.transpose(1, 2).reshape(b, t, d)
        x = x + F.dropout(self.out(h), self.dropout, self.training)
        return x + F.dropout(self.ff(self.norm2(x)), self.dropout, self.training)


class _AttentionNet(nn.Module):
    def __init__(self, initial, nsub, depth, dropout):
        super().__init__()
        self.tokens = _TokenEmbedding(initial, nsub, 64, dropout, 0.08)
        self.proj = nn.Linear(self.tokens.out_dim, 192)
        self.pos = nn.Parameter(torch.randn(1, _SEQ_LEN, 192) * 0.035)
        self.blocks = nn.ModuleList(
            _AttentionBlock(192, 4, 0.15) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(192)
        self.pool = _Pool(192, 0.35)

    def forward(self, words, subwords):
        h, mask = self.tokens(words, subwords)
        h = self.proj(h) + self.pos[:, :words.shape[1]]
        for block in self.blocks:
            h = block(h, mask)
        return self.pool(self.norm(h), mask)


class Classifier:
    def __init__(self):
        self.models = []

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _make_vocab(self, docs):
        counts = Counter(chain.from_iterable(docs))
        ordered = counts.most_common()
        self.word_vocab = {w: i + 2 for i, (w, _) in enumerate(ordered)}
        self.seq_size = 2 + sum(c >= 2 for _, c in ordered)
        self.seq_size = min(self.seq_size, 100002)
        self.seq_lookup = np.arange(len(ordered) + 2, dtype=np.int32)
        self.seq_lookup[self.seq_lookup >= self.seq_size] = 1
        self.word_counts = np.zeros(self.seq_size, dtype=np.float32)
        for i, (_, c) in enumerate(ordered[:self.seq_size - 2], 2):
            self.word_counts[i] = c

        char_counts = Counter()
        for w, c in ordered:
            for g in _ngrams(w):
                char_counts[g] += c
        self.char_vocab = {
            g: i + 1 for i, (g, c) in enumerate(char_counts.most_common(230000))
            if c >= 4
        }
        del char_counts
        self.sub_vocab = {
            g: i for g, i in self.char_vocab.items() if i <= 105000
        }

        self.sub_table = np.zeros((len(ordered) + 2, _SUB_LEN), dtype=np.int32)
        self.char_table = [(), ()]
        for i, (w, _) in enumerate(ordered, 2):
            sub = _subword_ids(w, self.sub_vocab)
            self.sub_table[i, :len(sub)] = sub
            self.char_table.append(tuple(
                self.char_vocab[g] for g in _ngrams(w) if g in self.char_vocab
            ))

        word_ids = [[self.word_vocab[w] for w in doc] for doc in docs]
        pairs = Counter()
        for row in word_ids:
            pairs.update(zip(row, row[1:]))
        offset = len(ordered) + 2
        self.pair_vocab = {
            pair: offset + i
            for i, (pair, count) in enumerate(pairs.most_common(320000))
            if count >= 2
        }
        self.word_size = offset + len(self.pair_vocab)
        self.char_size = len(self.char_vocab) + 1
        return word_ids

    def _make_training_arrays(self, rows):
        n = len(rows)
        seq = np.zeros((n, _SEQ_LEN), dtype=np.int32)
        wi = np.zeros((n, _WORD_LEN), dtype=np.int32)
        wv = np.zeros((n, _WORD_LEN), dtype=np.float32)
        ci = np.zeros((n, _CHAR_LEN), dtype=np.int32)
        cv = np.zeros((n, _CHAR_LEN), dtype=np.float32)
        word_df = np.zeros(self.word_size, dtype=np.int32)
        char_df = np.zeros(self.char_size, dtype=np.int32)
        pairs = self.pair_vocab
        chars = self.char_table

        for j, row in enumerate(rows):
            r = row[:_SEQ_LEN]
            seq[j, :len(r)] = r

            wc = Counter(row)
            for a, b in zip(row, row[1:]):
                p = pairs.get((a, b))
                if p is not None:
                    wc[p] += 1
            items = list(wc.items())[:_WORD_LEN]
            if items:
                ids, vals = zip(*items)
                size = len(ids)
                wi[j, :size] = ids
                wv[j, :size] = vals
                word_df[wi[j, :size]] += 1

            cc = Counter(chain.from_iterable(chars[t] for t in row))
            if len(cc) > _CHAR_LEN:
                items = cc.most_common(_CHAR_LEN)
            else:
                items = list(cc.items())
            if items:
                ids, vals = zip(*items)
                size = len(ids)
                ci[j, :size] = ids
                cv[j, :size] = vals
                char_df[ci[j, :size]] += 1

        self.word_idf = np.log((n + 1.0) / (word_df + 1.0)).astype(np.float32) + 1
        self.char_idf = np.log((n + 1.0) / (char_df + 1.0)).astype(np.float32) + 1
        self.word_idf[0] = 0
        self.char_idf[0] = 0
        self.word_idf[len(self.word_vocab) + 2:] *= 0.82

        for start in range(0, n, 2048):
            end = min(start + 2048, n)
            self._weight_bag(wi[start:end], wv[start:end], self.word_idf, 0.60)
            self._weight_bag(ci[start:end], cv[start:end], self.char_idf, 0.72)

        return seq, wi, wv, ci, cv

    @staticmethod
    def _weight_bag(ids, values, idf, exponent):
        np.log1p(values, out=values)
        values *= np.power(idf[ids], exponent)
        scale = np.sqrt((values * values).sum(axis=1, keepdims=True))
        values /= np.maximum(scale, 1e-8)

    def _learn_distribution(self, seq, epochs, dim, local_probability):
        device = self.device
        model = _Distributional(self.seq_size, dim).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.012, weight_decay=0.002,
            fused=self.cuda
        )
        counts = torch.as_tensor(self.word_counts, device=device)
        freq = counts / counts.sum().clamp_min(1)
        keep = (0.0025 / freq.clamp_min(1e-9)).sqrt()
        keep = (keep + 0.0025 / freq.clamp_min(1e-9)).clamp_max(1)
        keep[:2] = 0

        n, length = seq.shape
        positions = torch.arange(length, device=device)[None, :]
        batch = 8192 if self.cuda else 2048
        group = 256 if self.cuda else 128

        for epoch in range(epochs):
            if self._remaining() < 260:
                break
            select = torch.rand(seq.shape, device=device) < keep[seq.long()]
            lengths = select.sum(1)
            good = lengths.ge(2)
            select &= good[:, None]
            rank = select.long().cumsum(1) - 1
            packed = torch.zeros_like(seq)
            row, col = select.nonzero(as_tuple=True)
            packed[row, rank[row, col]] = seq[row, col]

            valid = (positions < lengths[:, None]) & good[:, None]
            rows, cols = valid.nonzero(as_tuple=True)
            count = rows.numel()
            if count < group:
                break
            order = torch.randperm(count, device=device)
            rows = rows[order]
            cols = cols[order]
            sizes = lengths[rows]
            other = (torch.rand(count, device=device) * (sizes - 1)).long()
            other += other.ge(cols).long()
            if local_probability > 0:
                delta = torch.randint(1, 7, (count,), device=device)
                sign = torch.randint(0, 2, (count,), device=device) * 2 - 1
                near = cols + delta * sign
                valid_near = near.ge(0) & near.lt(sizes)
                use_near = torch.rand(count, device=device).lt(local_probability)
                other = torch.where(valid_near & use_near, near, other)

            centers = packed[rows, cols]
            contexts = packed[rows, other]
            rate = 0.002 + 0.010 * 0.5 * (
                1.0 + math.cos(math.pi * epoch / max(epochs, 1))
            )
            for param_group in opt.param_groups:
                param_group["lr"] = rate

            for start in range(0, count - group + 1, batch):
                end = min(start + batch, count)
                end -= (end - start) % group
                if end <= start:
                    continue
                opt.zero_grad(set_to_none=True)
                loss = model(centers[start:end], contexts[start:end], group)
                loss.backward()
                opt.step()

            if self.cuda:
                torch.cuda.synchronize()

        return model.vectors()

    def _train_bag(self, ids, vals, y, kind, epochs, dim, drop, weight):
        size = self.word_size if kind == "word" else self.char_size
        model = _BagNet(size, dim, drop, 0.35).to(self.device)
        base_lr = 0.005 if kind == "word" else 0.004
        optimizer = torch.optim.AdamW(
            [
                {"params": model.embedding.parameters(), "lr": base_lr},
                {"params": list(model.norm.parameters()) +
                           list(model.direct.parameters()) +
                           list(model.hidden.parameters()), "lr": 0.0025}
            ],
            weight_decay=0.025,
            fused=self.cuda
        )
        batch = 512 if self.cuda else 256
        total_steps = epochs * math.ceil(len(y) / batch)
        step = 0
        finished = 0
        for epoch in range(epochs):
            if self._remaining() < 65:
                break
            model.train()
            permutation = torch.randperm(len(y), device=self.device)
            for idx in permutation.split(batch):
                if idx.numel() < 2:
                    continue
                progress = step / max(1, total_steps)
                warm = min(1.0, (step + 1) / max(1, total_steps * 0.05))
                factor = warm * (0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * progress)))
                optimizer.param_groups[0]["lr"] = base_lr * factor
                optimizer.param_groups[1]["lr"] = 0.0025 * factor
                optimizer.zero_grad(set_to_none=True)
                logits = model(ids[idx], vals[idx])
                loss = F.cross_entropy(logits, y[idx], label_smoothing=0.025)
                loss.backward()
                optimizer.step()
                step += 1
            if self.cuda:
                torch.cuda.synchronize()
            finished += 1
        if finished:
            model.eval()
            self.models.append((kind, model, weight))

    def _train_sequence(self, model, seq, subs, y, epochs, lr, weight):
        model = model.to(self.device)
        embedding_params = [model.tokens.word.weight, model.tokens.sub.weight]
        embedding_ids = {id(p) for p in embedding_params}
        other = [p for p in model.parameters() if id(p) not in embedding_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": [embedding_params[0]], "lr": 0.0022, "weight_decay": 0.015},
                {"params": [embedding_params[1]], "lr": 0.0030, "weight_decay": 0.015},
                {"params": other, "lr": lr, "weight_decay": 0.035}
            ],
            fused=self.cuda
        )
        batch = 256 if self.cuda else 64
        steps = epochs * math.ceil(len(y) / batch)
        warmup = max(1, int(steps * 0.075))
        step = 0
        finished = 0
        averaged = None
        average_count = 0
        last_epoch_time = 0.0

        for epoch in range(epochs):
            if self._remaining() < max(65, last_epoch_time * 1.4 + 20):
                break
            epoch_start = time.monotonic()
            model.train()
            permutation = torch.randperm(len(y), device=self.device)
            for idx in permutation.split(batch):
                if step < warmup:
                    factor = 0.08 + 0.92 * (step + 1) / warmup
                else:
                    p = (step - warmup) / max(1, steps - warmup)
                    factor = 0.075 + 0.925 * (1 + math.cos(math.pi * p)) * 0.5
                for g, base in zip(optimizer.param_groups, (0.0022, 0.0030, lr)):
                    g["lr"] = base * factor
                optimizer.zero_grad(set_to_none=True)
                raw = seq[idx]
                words = self.gpu_lookup[raw.long()]
                subwords = subs[raw.long()]
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda
                ):
                    logits = model(words, subwords)
                    loss = F.cross_entropy(logits.float(), y[idx], label_smoothing=0.035)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                step += 1

            if self.cuda:
                torch.cuda.synchronize()
            last_epoch_time = time.monotonic() - epoch_start
            finished += 1

            if epoch >= epochs - 3:
                with torch.no_grad():
                    if averaged is None:
                        averaged = [p.detach().clone() for p in model.parameters()]
                        average_count = 1
                    else:
                        average_count += 1
                        for a, p in zip(averaged, model.parameters()):
                            a.lerp_(p, 1.0 / average_count)

        if finished:
            if averaged is not None:
                with torch.no_grad():
                    for p, a in zip(model.parameters(), averaged):
                        p.copy_(a)
            model.eval()
            self.models.append(("seq", model, weight))

    def fit(self, X_train, y_train, seed=0):
        self.deadline = time.monotonic() + 4140.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda else "cpu")
        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.models = []
        docs = [_tokenize(t) for t in X_train]
        rows = self._make_vocab(docs)
        del docs
        seq_np, wi_np, wv_np, ci_np, cv_np = self._make_training_arrays(rows)
        del rows

        y = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=self.device)
        seq = torch.as_tensor(seq_np, device=self.device)
        self.gpu_lookup = torch.as_tensor(self.seq_lookup, device=self.device)
        subs = torch.as_tensor(self.sub_table, device=self.device)
        wi = torch.as_tensor(wi_np, device=self.device)
        wv = torch.as_tensor(wv_np, device=self.device)
        ci = torch.as_tensor(ci_np, device=self.device)
        cv = torch.as_tensor(cv_np, device=self.device)
        del seq_np, wi_np, wv_np, ci_np, cv_np

        self._train_bag(wi, wv, y, "word", 10, 64, 0.42, 1.10)
        self._train_bag(ci, cv, y, "char", 10, 48, 0.38, 0.85)

        mapped = self.gpu_lookup[seq.long()]
        initial = self._learn_distribution(
            mapped, 26 if self.cuda else 4, 96, 0.48
        )

        if self._remaining() > 100:
            model = _ConvNet(
                initial, len(self.sub_vocab) + 1,
                (1, 2, 3, 5), 80, 0.28, 0.075
            )
            self._train_sequence(model, seq, subs, y, 11, 0.0011, 1.30)

        if self._remaining() > 150:
            model = _AttentionNet(initial, len(self.sub_vocab) + 1, 2, 0.28)
            self._train_sequence(model, seq, subs, y, 11, 0.0008, 1.10)

        if self._remaining() > 160:
            model = _ConvNet(
                initial, len(self.sub_vocab) + 1,
                (1, 3, 5), 112, 0.34, 0.12
            )
            self._train_sequence(model, seq, subs, y, 12, 0.0010, 1.20)

        if self._remaining() > 180:
            self._train_bag(wi, wv, y, "word", 12, 48, 0.52, 0.75)

        if self._remaining() > 180:
            self._train_bag(ci, cv, y, "char", 11, 64, 0.48, 0.60)

        if self.cuda and self._remaining() > 500:
            second = self._learn_distribution(mapped, 24, 96, 0.10)
            if self._remaining() > 170:
                model = _ConvNet(
                    second, len(self.sub_vocab) + 1,
                    (1, 2, 4, 6), 80, 0.30, 0.10
                )
                self._train_sequence(model, seq, subs, y, 11, 0.0011, 1.15)
            if self._remaining() > 200:
                model = _AttentionNet(second, len(self.sub_vocab) + 1, 2, 0.32)
                self._train_sequence(model, seq, subs, y, 11, 0.0008, 1.00)
            del second

        del mapped, initial, seq, subs, wi, wv, ci, cv, y
        del self.gpu_lookup
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        self.has_seq = any(k == "seq" for k, _, _ in self.models)
        self.has_word = any(k == "word" for k, _, _ in self.models)
        self.has_char = any(k == "char" for k, _, _ in self.models)
        self.total_weight = sum(w for _, _, w in self.models)

        if len(X_train):
            self.predict(X_train[:1])
        return self

    def _prediction_features(self, texts):
        batch = _PRED_BATCH
        words = np.zeros((batch, _SEQ_LEN), dtype=np.int32)
        subs = np.zeros((batch, _SEQ_LEN, _SUB_LEN), dtype=np.int32)
        wi = np.zeros((batch, _WORD_LEN), dtype=np.int32)
        wv = np.zeros((batch, _WORD_LEN), dtype=np.float32)
        ci = np.zeros((batch, _CHAR_LEN), dtype=np.int32)
        cv = np.zeros((batch, _CHAR_LEN), dtype=np.float32)

        words[:, 0] = 1
        pairs = self.pair_vocab
        for j, text in enumerate(texts):
            tokens = _tokenize(text)
            row = [self.word_vocab.get(w, 1) for w in tokens]

            if self.has_seq:
                r = row[:_SEQ_LEN]
                words[j, :len(r)] = self.seq_lookup[r]
                subs[j, :len(r)] = self.sub_table[r]
                for i, t in enumerate(r):
                    if t == 1:
                        ss = _subword_ids(tokens[i], self.sub_vocab)
                        subs[j, i, :len(ss)] = ss

            if self.has_word:
                wc = Counter(t for t in row if t > 1)
                for a, b in zip(row, row[1:]):
                    p = pairs.get((a, b))
                    if p is not None:
                        wc[p] += 1
                items = list(wc.items())[:_WORD_LEN]
                if items:
                    ids, vals = zip(*items)
                    wi[j, :len(ids)] = ids
                    wv[j, :len(ids)] = vals

            if self.has_char:
                cc = Counter()
                for w, t in zip(tokens, row):
                    if t != 1:
                        cc.update(self.char_table[t])
                    else:
                        cc.update(self.char_vocab[g] for g in _ngrams(w)
                                  if g in self.char_vocab)
                if len(cc) > _CHAR_LEN:
                    items = cc.most_common(_CHAR_LEN)
                else:
                    items = list(cc.items())
                if items:
                    ids, vals = zip(*items)
                    ci[j, :len(ids)] = ids
                    cv[j, :len(ids)] = vals

        features = {}
        if self.has_seq:
            features["seq"] = (
                torch.as_tensor(words, device=self.device),
                torch.as_tensor(subs, device=self.device)
            )
        if self.has_word:
            self._weight_bag(wi, wv, self.word_idf, 0.60)
            features["word"] = (
                torch.as_tensor(wi, device=self.device),
                torch.as_tensor(wv, device=self.device)
            )
        if self.has_char:
            self._weight_bag(ci, cv, self.char_idf, 0.72)
            features["char"] = (
                torch.as_tensor(ci, device=self.device),
                torch.as_tensor(cv, device=self.device)
            )
        return features

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        result = np.empty(n, dtype=np.int64)
        for start in range(0, n, _PRED_BATCH):
            texts = X[start:start + _PRED_BATCH]
            features = self._prediction_features(texts)
            aggregate = torch.zeros(
                (_PRED_BATCH, 4), dtype=torch.float32, device=self.device
            )
            for kind, model, weight in self.models:
                logits = model(*features[kind]).float()
                logits = logits - logits.mean(dim=1, keepdim=True)
                probs = torch.softmax(logits / 1.25, dim=1)
                aggregate.add_(logits, alpha=weight * 0.70)
                aggregate.add_(probs, alpha=weight * 1.50)
            prediction = aggregate.argmax(dim=1)
            result[start:start + len(texts)] = prediction[:len(texts)].cpu().numpy()
        return result
