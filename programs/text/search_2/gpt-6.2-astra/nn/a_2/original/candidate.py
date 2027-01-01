import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_PUNCT = str.maketrans({c: " " for c in
    ".,!?;:\"()[]{}<>|/\\=*+~`_^@#$%&-—–…“”‘’•\t\r\n"})
_DIGITS = str.maketrans("0123456789", "0000000000")
_LENGTH = 96


def _tokens(text):
    text = (text.lower().replace("&amp;", " and ").replace("&quot;", " ")
            .replace("&#39;", "'").replace("&lt;", " ").replace("&gt;", " ")
            .replace("\\n", " ").translate(_DIGITS))
    words = text.translate(_PUNCT).split()
    if len(words) > _LENGTH:
        words = words[:80] + words[-16:]
    return words or ["<empty>"]


def _vocabulary(counts, limit):
    return {w: i + 2 for i, (w, count) in enumerate(counts.most_common(limit))
            if count >= 2}


@torch.no_grad()
def _corpus_vectors(tokens, vocab_size, width):
    # Factor a smoothed positive-PMI matrix estimated solely from training news.
    contexts = min(8192, vocab_size)
    device = tokens.device
    matrix = torch.zeros((vocab_size, contexts), device=device)
    flat = matrix.view(-1)
    for block in tokens.split(384):
        block = block.long()
        for distance in (1, 2, 3, 4, 5, 7, 10, 14):
            left, right = block[:, :-distance], block[:, distance:]
            for target, context in ((left, right), (right, left)):
                valid = (target > 1) & (context > 1) & (context < contexts)
                keys = (target * contexts + context)[valid]
                flat.index_add_(0, keys, torch.full(
                    keys.shape, 1.0 / math.sqrt(distance), device=device))
    marginal = matrix.sum(0).pow_(0.75)
    inverse = marginal.sum() / marginal.clamp_min(1)
    for rows in matrix.split(512):
        totals = rows.sum(1, keepdim=True).clamp_min_(1)
        confidence = rows / (rows + 2.0)
        rows.mul_(inverse).div_(totals).clamp_min_(1).log_().mul_(confidence)
    rank = min(width + 32, contexts, vocab_size)
    projection = torch.randn(contexts, rank, device=device)
    basis = torch.linalg.qr(matrix @ projection, mode="reduced").Q
    for _ in range(3):
        right = torch.linalg.qr(matrix.T @ basis, mode="reduced").Q
        basis = torch.linalg.qr(matrix @ right, mode="reduced").Q
    small = basis.T @ matrix
    values, rotation = torch.linalg.eigh(small @ small.T)
    keep = min(width, rank)
    vectors = (basis @ rotation[:, -keep:]) * values[-keep:].clamp_min(1e-8).pow(0.25)
    vectors = F.normalize(vectors, dim=1)
    if keep < width:
        vectors = F.pad(vectors, (0, width - keep))
    return vectors.contiguous()


class _NewsNet(nn.Module):
    def __init__(self, sizes, vectors, kernel):
        super().__init__()
        width = vectors.size(1)
        self.words = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], 32, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], 32, padding_idx=0)
        self.affix = nn.Linear(64, width, bias=False)
        self.position = nn.Parameter(torch.randn(_LENGTH, width) * 0.018)
        self.input_norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.context = nn.Conv1d(width, width, 3, padding=1)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 4)
        self.dropout = nn.Dropout(0.18)
        self.head = nn.Sequential(nn.LayerNorm(5 * width), nn.Dropout(0.32),
                                  nn.Linear(5 * width, 192), nn.GELU(),
                                  nn.Dropout(0.32), nn.Linear(192, 4))
        with torch.no_grad():
            self.words.weight.normal_(std=0.038)
            self.words.weight.add_(vectors.to(self.words.weight.device) *
                                   (0.10 * math.sqrt(width)))
            self.prefix.weight.normal_(std=0.065)
            self.suffix.weight.normal_(std=0.065)
            for table in (self.words, self.prefix, self.suffix):
                table.weight[0].zero_()

    def forward(self, x):
        w, p, s = x.unbind(-1)
        valid = w.ne(0).unsqueeze(-1)
        if self.training:
            drop = torch.rand(w.shape, device=w.device) < 0.05
            w = torch.where(drop & w.gt(1), 1, w)
        h = self.words(w) + self.affix(torch.cat((self.prefix(p), self.suffix(s)), -1))
        h = self.input_norm(h + self.position[:w.size(1)]) * valid
        z = self.conv(self.dropout(h).transpose(1, 2)).transpose(1, 2)
        z = self.norm1(h + F.gelu(z)) * valid
        v = self.context(self.dropout(z).transpose(1, 2)).transpose(1, 2)
        v = self.norm2(z + F.gelu(v)) * valid
        a = self.attention(v).float().masked_fill(~valid, -1e4).softmax(1)
        pooled = (v.reshape(*w.shape, 4, -1) * a.unsqueeze(-1)).sum(1).flatten(1)
        features = torch.cat((
            h.sum(1) / valid.sum(1).clamp_min(1),
            z.masked_fill(~valid, -1e4).amax(1),
            v.masked_fill(~valid, -1e4).amax(1),
            v[:, :10].sum(1) / valid[:, :10].sum(1).clamp_min(1),
            pooled), -1)
        return self.head(features)


class Classifier:
    def _encode(self, texts):
        dense = np.zeros((len(texts), _LENGTH, 3), dtype=np.int32)
        lexical = np.zeros((len(texts), 6 * _LENGTH), dtype=np.int32)
        cache = {}
        title, prefix, suffix, pair = self.offsets
        for i, text in enumerate(texts):
            rows = []
            features = []
            previous = second = 0
            for j, word in enumerate(_tokens(text)):
                record = cache.get(word)
                if record is None:
                    record = (self.word.get(word, 1), self.pre.get(word[:4], 1),
                              self.suf.get(word[-4:], 1))
                    cache[word] = record
                rows.append(record)
                a, b, c = record
                if a > 1:
                    features.append(a)
                    if j < 9:
                        features.append(title + a)
                    if previous > 1:
                        features.append(pair + (((previous * 1000003) ^ (a * 91771))
                                                & 524287))
                    if second > 1:
                        features.append(pair + 524288 + (((second * 91771) ^ (a * 1000003))
                                                          & 262143))
                if b > 1:
                    features.append(prefix + b)
                if c > 1:
                    features.append(suffix + c)
                second, previous = previous, a
            dense[i, :len(rows)] = rows
            unique = list(dict.fromkeys(features))
            lexical[i, :len(unique)] = unique
        return (torch.as_tensor(dense, device=self.device),
                torch.as_tensor(lexical, device=self.device))

    def _train_lexical(self, ids, y):
        device = self.device
        folds = torch.randperm(len(y), device=device).tensor_split(4)
        counts = torch.zeros(4, self.nlex, 4, device=device)
        assignment = torch.empty_like(y)
        totals = []
        for f, fold in enumerate(folds):
            assignment[fold] = f
            totals.append(torch.bincount(y[fold], minlength=4).float())
            for idx in fold.split(512):
                x = ids[idx].long()
                keys = (x * 4 + y[idx, None])[x != 0]
                counts[f].view(-1).index_add_(0, keys, torch.ones_like(keys, dtype=torch.float32))

        def ratios(c, total):
            other = c.sum(1, keepdim=True) - c
            odds = (total.sum() - total).clamp_min(1) / total.clamp_min(1)
            return ((c + 1) / (other / odds + 1)).log_().clamp_(-5, 5)

        total = torch.stack(totals).sum(0)
        full = counts.sum(0)
        tables = torch.stack([ratios(full - counts[f], total - totals[f]) for f in range(4)])
        final_ratios = ratios(full, total)
        del counts, full
        scale = nn.Embedding(self.nlex, 4, padding_idx=0, device=device)
        nn.init.constant_(scale.weight, 0.45)
        bias = nn.Parameter(torch.zeros(4, device=device))
        opt = torch.optim.AdamW([scale.weight, bias], lr=0.014, weight_decay=0.025,
                                fused=device.type == "cuda")
        for epoch in range(8):
            opt.param_groups[0]["lr"] = 0.014 * (0.65 + 0.35 * math.cos(epoch * math.pi / 8))
            for idx in torch.randperm(len(y), device=device).split(512):
                x = ids[idx]
                weights = tables[assignment[idx, None], x.long()] * scale(x)
                scores = weights.sum(1) / x.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt() + bias
                loss = F.cross_entropy(scores, y[idx], label_smoothing=0.035)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        self.lex_weights = final_ratios.mul_(scale.weight.detach())
        self.lex_bias = bias.detach()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            free, total = torch.cuda.mem_get_info()
            cap = min(36 * 1024 ** 3, free - 4 * 1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(cap / total)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        counts = Counter()
        for text in X_train:
            counts.update(_tokens(text))
        prefixes, suffixes = Counter(), Counter()
        for w, count in counts.items():
            prefixes[w[:4]] += count
            suffixes[w[-4:]] += count
        self.word = _vocabulary(counts, 95000)
        self.pre = _vocabulary(prefixes, 30000)
        self.suf = _vocabulary(suffixes, 30000)
        del counts, prefixes, suffixes
        sizes = tuple(len(v) + 2 for v in (self.word, self.pre, self.suf))
        nw, nprefix, nsuffix = sizes
        self.offsets = (nw, 2 * nw, 2 * nw + nprefix, 2 * nw + nprefix + nsuffix)
        self.nlex = self.offsets[-1] + 786432
        x, ids = self._encode(X_train)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        self._train_lexical(ids, y)
        del ids
        vectors = _corpus_vectors(x[:, :, 0], nw, 128).cpu()
        lengths = x[:, :, 0].ne(0).sum(1)
        groups = [(length, torch.where((lengths > lower) & (lengths <= length))[0])
                  for lower, length in ((0, 32), (32, 48), (48, 64), (64, 96))]
        self.models = []
        for member, kernel in enumerate((3, 5, 3)):
            remaining = start + 4160 - time.monotonic()
            if remaining < 50:
                break
            deadline = time.monotonic() + remaining / (3 - member)
            model = _NewsNet(sizes, vectors, kernel).to(self.device)
            embeddings = [model.words.weight, model.prefix.weight, model.suffix.weight]
            others = [p for p in model.parameters() if all(p is not e for e in embeddings)]
            opt = torch.optim.AdamW([{"params": embeddings}, {"params": others}],
                                    lr=0.001, weight_decay=0.012, fused=gpu)
            averaged = None
            snapshots = 0
            epoch_target = 15
            epoch = 0
            while epoch < epoch_target:
                epoch_start = time.monotonic()
                batches = []
                for length, indices in groups:
                    if indices.numel():
                        order = torch.randperm(len(indices), device=self.device)
                        batches.extend((length, chunk) for chunk in indices[order].split(192))
                shuffled = torch.randperm(len(batches)).tolist()
                finished = True
                for j, index in enumerate(shuffled):
                    length, idx = batches[index]
                    progress = (epoch + j / len(batches)) / epoch_target
                    warmup = min(1.0, (epoch * len(batches) + j + 1) / 90)
                    factor = warmup * (0.14 + 0.86 * (1 + math.cos(math.pi * progress)) / 2)
                    for group, base in zip(opt.param_groups, (0.0027, 0.001)):
                        group["lr"] = base * factor
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                        logits = model(x[idx, :length])
                    loss = F.cross_entropy(logits.float(), y[idx], label_smoothing=0.045)
                    loss.backward()
                    opt.step()
                    if j % 32 == 31:
                        if gpu:
                            torch.cuda.synchronize()
                        if time.monotonic() >= deadline:
                            finished = False
                            break
                if not finished:
                    break
                if gpu:
                    torch.cuda.synchronize()
                epoch += 1
                if epoch == 1:
                    duration = max(1, time.monotonic() - epoch_start)
                    epoch_target = min(15, max(1, 1 + int((deadline - time.monotonic()) / duration)))
                if epoch >= max(2, math.ceil(0.48 * epoch_target)):
                    with torch.no_grad():
                        snapshots += 1
                        if averaged is None:
                            averaged = [p.detach().clone() for p in model.parameters()]
                        else:
                            for avg, param in zip(averaged, model.parameters()):
                                avg.lerp_(param, 1.0 / snapshots)
                if time.monotonic() >= deadline:
                    break
            if averaged is not None:
                with torch.no_grad():
                    for param, avg in zip(model.parameters(), averaged):
                        param.copy_(avg)
            if epoch or not self.models:
                self.models.append(model.eval())
            del opt, averaged
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 16):
            x, ids = self._encode(X[i:i + 16])
            n = x.size(0)
            if n < 16:
                x = torch.cat((x, x[-1:].expand(16 - n, -1, -1)))
                ids = torch.cat((ids, ids[-1:].expand(16 - n, -1)))
            scores = self.lex_weights[ids.long()].sum(1)
            scores = scores / ids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt() + self.lex_bias
            if self.models:
                neural = sum(model(x).float() for model in self.models) / len(self.models)
                scores = 0.70 * neural + 0.30 * scores
            labels[i:i + n] = scores[:n].argmax(1).cpu().numpy()
        return labels
