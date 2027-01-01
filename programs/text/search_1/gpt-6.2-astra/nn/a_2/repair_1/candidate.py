import math
import time
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from torch import nn
from torch.nn import functional as F


_BREAKS = str.maketrans({
    c: " " for c in
    ".,!?;:/\\|()[]{}<>\"`~@#%^&*=+_\t\r\n-\u2013\u2014\u2026"
})
_LENGTH = 112


def _words(text):
    text = text.lower().replace("\\n", " ").replace("&amp;", " and ")
    text = text.replace("&quot;", " ").replace("&#39;", "'").replace("’", "'")
    text = text.replace("$", " $ ").replace("%", " % ")
    return text.translate(_BREAKS).split() or ["emptydocument"]


def _lexical_features(text):
    words = text.split()
    yield from words
    for a, b in zip(words, words[1:]):
        yield a + "|" + b
    for a, b in zip(words, words[2:]):
        yield a + "|*|" + b
    for word in words[:12]:
        yield "^" + word
    for word in set(words):
        if len(word) >= 5:
            yield "<" + word[:4]
            yield word[-4:] + ">"
        if len(word) >= 7:
            yield "<" + word[:6]
            yield word[-5:] + ">"


def _ratios(counts, sizes):
    rest = counts.sum(axis=0) - counts
    odds = np.log((counts + 0.5) / (rest + 1.5))
    odds += np.log((sizes.sum() - sizes + 1) / (sizes + 1))[:, None]
    odds[:, counts.sum(axis=0) == 0] = 0
    return np.ascontiguousarray(np.clip(odds.T, -5, 5), dtype=np.float32)


class _LexicalModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, 4))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, ptr, ratios):
        values = (0.45 + self.weight[ids]) * ratios[ids]
        values = F.dropout(values, 0.3, self.training)
        sums = torch.segment_reduce(values, "sum", offsets=ptr)
        return sums / ptr.diff().clamp_min(1).float().sqrt()[:, None] + self.bias


class _Tokenizer:
    def __init__(self, texts):
        counts = Counter(w for text in texts for w in text.split())
        self.whole = {
            w: i + 4 for i, (w, _) in enumerate(counts.most_common(18500))
        }
        pieces = Counter()
        for word, freq in counts.items():
            if word in self.whole:
                continue
            word = word[:48]
            for i in range(len(word)):
                marker = "~" if i else "^"
                for length in range(1, min(6, len(word) - i) + 1):
                    pieces[marker + word[i:i + length]] += freq
        ranked = sorted(pieces, key=lambda p: pieces[p] * (len(p) - 1) ** 1.5,
                        reverse=True)
        selected = list(dict.fromkeys(
            [p for p in pieces if len(p) == 2] + ranked[:6500]
        ))
        base = 4 + len(self.whole)
        self.pieces = {p: base + i for i, p in enumerate(selected)}
        self.size = base + len(selected)

    def split_word(self, word):
        token = self.whole.get(word)
        if token is not None:
            return (token,)
        word = word[:48]
        result = []
        i = 0
        while i < len(word):
            marker = "~" if i else "^"
            for end in range(min(i + 6, len(word)), i, -1):
                part = self.pieces.get(marker + word[i:end])
                if part is not None:
                    result.append(part)
                    i = end
                    break
            else:
                result.append(1)
                i += 1
        return tuple(result)

    def encode(self, texts):
        rows = np.zeros((len(texts), _LENGTH), np.int32)
        lengths = np.empty(len(texts), np.int32)
        lookup = {}
        for i, text in enumerate(texts):
            row = [2]
            for word in text.split():
                pieces = lookup.get(word)
                if pieces is None:
                    pieces = self.split_word(word)
                    lookup[word] = pieces
                row.extend(pieces)
            if len(row) > _LENGTH:
                row = row[:_LENGTH - 16] + row[-16:]
            rows[i, :len(row)] = row
            lengths[i] = len(row)
        return rows, lengths


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 3 * width), nn.GELU(approximate="tanh"),
            nn.Linear(3 * width, width)
        )

    def forward(self, h, valid):
        b, n, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).reshape(
            b, n, 3, 4, d // 4
        ).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        h = h + self.out(a.transpose(1, 2).reshape(b, n, d))
        return h + self.mlp(self.norm2(h))


class _LanguageModel(nn.Module):
    def __init__(self, size, width=192):
        super().__init__()
        self.words = nn.Embedding(size, width, padding_idx=0)
        self.positions = nn.Parameter(torch.empty(_LENGTH, width))
        self.blocks = nn.ModuleList([_Block(width) for _ in range(4)])
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width)
        )
        self.attn = nn.Linear(width, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(3 * width), nn.Dropout(0.2),
            nn.Linear(3 * width, width), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(width, 4)
        )
        nn.init.normal_(self.words.weight, std=0.035)
        nn.init.normal_(self.positions, std=0.015)

    def states(self, ids):
        valid = ids.ne(0)
        h = self.words(ids) + self.positions[:ids.shape[1]]
        for block in self.blocks:
            h = block(h, valid)
        return self.norm(h)

    def masked_loss(self, ids, size):
        # Choose prediction sites without allocating vocabulary logits for padding.
        chosen = (torch.rand(ids.shape, device=ids.device) < 0.19) & ids.gt(2)
        targets = ids[chosen].long()
        corrupted = ids.masked_fill(chosen, 3)
        h = self.readout(self.states(corrupted)[chosen])
        return F.cross_entropy(F.linear(h, self.words.weight).float(), targets,
                               reduction="sum") / max(1, targets.numel())

    def forward(self, ids):
        valid = ids.ne(0)
        if self.training:
            drop = torch.rand(ids.shape, device=ids.device) < 0.055
            ids = ids.masked_fill(drop & ids.gt(2), 3)
        h = self.states(ids)
        score = self.attn(h).masked_fill(~valid.unsqueeze(-1), -10000).softmax(1)
        mean = (h * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        return self.classifier(torch.cat((h[:, 0], mean, (score * h).sum(1)), -1))


def _batches(lengths, batch_size, rng):
    order = np.argsort(lengths + rng.uniform(0, 12, len(lengths)))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches


class Classifier:
    def _fit_lexical(self, texts, labels, rng):
        self.vectorizer = CountVectorizer(
            analyzer=_lexical_features, binary=True, min_df=2,
            max_features=620000, dtype=np.float32
        )
        matrix = self.vectorizer.fit_transform(texts).tocsr()
        matrix.sort_indices()
        size = matrix.shape[1]
        folds = np.array_split(rng.permutation(len(labels)), 5)
        counts = np.zeros((5, 4, size), dtype=np.float32)
        sizes = np.zeros((5, 4), dtype=np.float32)
        for f, fold in enumerate(folds):
            for k in range(4):
                group = fold[labels[fold] == k]
                sizes[f, k] = len(group)
                counts[f, k] = np.bincount(matrix[group].indices, minlength=size)
        total = counts.sum(0)
        population = sizes.sum(0)
        ratios = [torch.from_numpy(_ratios(total - c, population - s)).to(self.device)
                  for c, s in zip(counts, sizes)]
        self.ratio = torch.from_numpy(_ratios(total, population)).to(self.device)
        ids = torch.from_numpy(matrix.indices).to(self.device)
        ptr = torch.as_tensor(matrix.indptr, device=self.device, dtype=torch.long)
        y = torch.from_numpy(labels).to(self.device)
        self.lexical = _LexicalModel(size).to(self.device)
        opt = torch.optim.AdamW(self.lexical.parameters(), lr=0.014, fused=self.cuda)
        for epoch in range(9):
            batches = []
            for fold_id, fold in enumerate(folds):
                order = rng.permutation(fold)
                batches.extend((fold_id, order[i:i + 320])
                               for i in range(0, len(order), 320))
            rng.shuffle(batches)
            opt.param_groups[0]["lr"] = 0.014 * (1 - 0.75 * epoch / 8)
            for f, indices in batches:
                idx = torch.as_tensor(indices, device=self.device)
                starts = ptr[idx]
                lengths = ptr[idx + 1] - starts
                offsets = F.pad(lengths.cumsum(0), (1, 0))
                gather = (starts - offsets[:-1]).repeat_interleave(lengths)
                gather += torch.arange(gather.numel(), device=self.device)
                pred = self.lexical(ids[gather], offsets, ratios[f])
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(pred, y[idx], label_smoothing=0.025).backward()
                opt.step()
        self.lexical.eval()

    def _input(self, rows, lengths, indices):
        width = min(_LENGTH, (int(lengths[indices].max()) + 7) // 8 * 8)
        return rows[torch.as_tensor(indices, device=self.device), :width].contiguous()

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def fit(self, X_train, y_train, seed):
        begin = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            self.device = torch.device("cuda", torch.cuda.current_device())
            total = torch.cuda.get_device_properties(self.device).total_memory
            free = torch.cuda.mem_get_info(self.device)[0]
            allowed = min(39 * 1024 ** 3, free - 4 * 1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(allowed / total, self.device)
        else:
            self.device = torch.device("cpu")
        rng = np.random.RandomState(int(seed))
        labels = np.ascontiguousarray(y_train, dtype=np.int64)
        texts = [" ".join(_words(t)) for t in X_train]
        self._fit_lexical(texts, labels, rng)
        self.tokenizer = _Tokenizer(texts)
        encoded, lengths = self.tokenizer.encode(texts)
        rows = torch.from_numpy(encoded).to(self.device)
        y = torch.from_numpy(labels).to(self.device)
        del encoded, texts
        model = _LanguageModel(self.tokenizer.size).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.98),
                                weight_decay=0.02, fused=self.cuda)
        deadline = begin + 4135
        phase_start = time.monotonic()
        mlm_end = phase_start + max(0, deadline - phase_start) * 0.62
        step = 0
        for epoch in range(50):
            for indices in _batches(lengths, 160, rng):
                elapsed = (time.monotonic() - phase_start) / max(1, mlm_end - phase_start)
                progress = min(1, max(elapsed, epoch / 50))
                lr = 0.0012 * min(1, (step + 1) / 400) * (1 - 0.85 * progress)
                opt.param_groups[0]["lr"] = lr
                ids = self._input(rows, lengths, indices)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                    enabled=self.cuda):
                    loss = model.masked_loss(ids, self.tokenizer.size)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                step += 1
                if step % 16 == 0:
                    self._sync()
                    if time.monotonic() >= mlm_end:
                        break
            if time.monotonic() >= mlm_end:
                break
        del opt
        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.encoders = []
        for member in range(2):
            if member:
                model = _LanguageModel(self.tokenizer.size).to(self.device)
                model.load_state_dict(initial)
            start = time.monotonic()
            end = start + (deadline - start) / (2 - member)
            if member and end - start < 12:
                break
            opt = torch.optim.AdamW(model.parameters(), lr=0.0005,
                                    weight_decay=0.025, fused=self.cuda)
            epochs = 10
            step = 0
            steps = epochs * math.ceil(len(labels) / 192)
            model.train()
            for epoch in range(epochs):
                for indices in _batches(lengths, 192, rng):
                    timed = (time.monotonic() - start) / max(1, end - start)
                    p = min(1, max(step / steps, timed))
                    rate = (0.00055 if member == 0 else 0.00042)
                    opt.param_groups[0]["lr"] = rate * min(1, (step + 1) / 100) * (
                        0.1 + 0.9 * (1 + math.cos(math.pi * p)) / 2
                    )
                    ids = self._input(rows, lengths, indices)
                    target = y[torch.as_tensor(indices, device=self.device)]
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                        enabled=self.cuda):
                        logits = model(ids)
                        loss = F.cross_entropy(logits.float(), target,
                                               label_smoothing=0.045)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    step += 1
                    if step % 16 == 0:
                        self._sync()
                        if time.monotonic() >= end:
                            break
                if time.monotonic() >= end:
                    break
            self.encoders.append(model.eval())
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            texts = [" ".join(_words(t)) for t in X[i:i + 16]]
            matrix = self.vectorizer.transform(texts)
            matrix.sort_indices()
            ids = torch.as_tensor(matrix.indices, device=self.device)
            ptr = torch.as_tensor(matrix.indptr, device=self.device, dtype=torch.long)
            scores = 0.33 * self.lexical(ids, ptr, self.ratio)
            encoded, _ = self.tokenizer.encode(texts)
            fixed = np.zeros((16, _LENGTH), dtype=np.int32)
            fixed[:, 0] = 2
            fixed[:len(texts)] = encoded
            rows = torch.from_numpy(fixed).to(self.device)
            for model in self.encoders:
                scores = scores + (0.67 / len(self.encoders)) * model(rows)[:len(texts)]
            result[i:i + len(texts)] = scores.argmax(1).cpu().numpy()
        return result
