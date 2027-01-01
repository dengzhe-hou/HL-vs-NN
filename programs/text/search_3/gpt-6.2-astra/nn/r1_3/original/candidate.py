import math
import time
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from torch import nn
from torch.nn import functional as F


class _NewsEncoder(nn.Module):
    def __init__(self, words, affixes, width, kernel):
        super().__init__()
        self.word = nn.Embedding(words, width, padding_idx=0)
        self.affix = nn.Embedding(affixes, width // 2, padding_idx=0)
        self.affix_proj = nn.Linear(width // 2, width, bias=False)
        self.position = nn.Embedding(80, width)
        self.register_buffer("positions", torch.arange(80))
        self.input_norm = nn.LayerNorm(width)
        self.conv1 = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 2)
        self.head = nn.Sequential(
            nn.LayerNorm(5 * width),
            nn.Dropout(0.42),
            nn.Linear(5 * width, width),
            nn.GELU(),
            nn.Dropout(0.28),
            nn.Linear(width, 4),
        )
        nn.init.normal_(self.word.weight, std=0.16)
        nn.init.normal_(self.affix.weight, std=0.16)
        nn.init.normal_(self.position.weight, std=0.015)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.affix.weight[0].zero_()

    def forward(self, words, parts, mask):
        if self.training:
            dropped = torch.rand(words.shape, device=words.device) < 0.13
            words = words.masked_fill(dropped & mask, 1)
        subwords = self.affix(parts).sum(dim=2) * 0.5
        h = self.word(words) + self.affix_proj(subwords)
        h = self.input_norm(h + self.position(self.positions))
        keep = mask.unsqueeze(-1)
        h = F.dropout(h, 0.16, self.training) * keep
        c = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm1(h + F.gelu(c)) * keep
        c = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm2(h + F.dropout(F.gelu(c), 0.17, self.training))
        scores = self.attention(h).masked_fill(~keep, -10000)
        attended = torch.bmm(scores.softmax(dim=1).transpose(1, 2), h)
        mean = (h * keep).sum(1) / keep.sum(1).clamp_min(1)
        maximum = h.masked_fill(~keep, -10000).amax(dim=1)
        title = h[:, :10].masked_fill(~keep[:, :10], -10000).amax(dim=1)
        return self.head(torch.cat((mean, maximum, title, attended.flatten(1)), 1))


class _LexicalNet(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.scale = nn.Embedding(size, 4, padding_idx=0)
        nn.init.ones_(self.scale.weight)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, features, ratios):
        values = ratios * self.scale(features)
        if self.training:
            keep = torch.rand(features.shape, device=features.device) >= 0.18
            values = values * (keep.unsqueeze(-1) / 0.82)
        length = features.ne(0).sum(1, keepdim=True).clamp_min(1)
        return self.bias + self.gain * values.sum(1) / length.float().sqrt()


class Classifier:
    def __init__(self):
        self.tokenize = CountVectorizer(
            token_pattern=r"(?u)[^\W_]+(?:['’][^\W_]+)?|[$%]"
        ).build_tokenizer()
        self.clean = str.maketrans({ch: "0" for ch in "123456789"})
        self.buckets = 262144

    def _tokens(self, text):
        text = text.lower().replace("&amp;", "&").replace("&quot;", " ")
        text = text.replace("&#39;", "'").replace("\\", " ").translate(self.clean)
        return self.tokenize(text)[:80] or ["<empty>"]

    @staticmethod
    def _parts(word):
        return ("p" + word[:3], "P" + word[:5], "s" + word[-3:], "S" + word[-5:])

    def _lex_features(self, ids):
        ids = ids.long()
        left, right = ids[:, :-1], ids[:, 1:]
        pairs = ((left * 1000003) ^ (right * 91771)) % self.buckets
        pairs = (pairs + self.offset).masked_fill((left < 2) | (right < 2), 0)
        features = torch.cat((ids.masked_fill(ids < 2, 0), pairs), 1)
        features = features.sort(1).values
        repeated = features[:, 1:] == features[:, :-1]
        features[:, 1:] = features[:, 1:].masked_fill(repeated, 0)
        return features.int()

    def _fit_lexical(self, ids, y):
        size = self.offset + self.buckets
        features = torch.cat([self._lex_features(b) for b in ids.split(1024)])
        n = len(y)
        folds = torch.randperm(n, device=self.device) % 4
        counts = torch.zeros(4 * 4 * size, device=self.device)
        for start in range(0, n, 512):
            sl = slice(start, start + 512)
            f = features[sl].long()
            index = f + ((folds[sl] * 4 + y[sl]) * size)[:, None]
            counts.scatter_add_(0, index.flatten(), f.ne(0).float().flatten())
        counts = counts.reshape(4, 4, size)
        totals = counts.sum(0)
        class_sizes = torch.bincount(folds * 4 + y, minlength=16).reshape(4, 4)
        total_sizes = class_sizes.sum(0)

        def ratios(count, populations):
            other = count.sum(0, keepdim=True) - count
            adjustment = (populations.sum() - populations) / populations.clamp_min(1)
            result = ((count + 0.6) / (other / adjustment[:, None] + 0.6)).log()
            result[:, 0] = 0
            return result.T.contiguous()

        train_ratios = torch.stack([
            ratios(totals - counts[i], total_sizes - class_sizes[i]) for i in range(4)
        ])
        self.ratios = ratios(totals, total_sizes)
        self.lexical = _LexicalNet(size).to(self.device)
        optimizer = torch.optim.AdamW(self.lexical.parameters(), lr=0.006)
        for epoch in range(7):
            for group in optimizer.param_groups:
                group["lr"] = 0.001 + 0.005 * (1 + math.cos(math.pi * epoch / 7)) / 2
            for ix in torch.randperm(n, device=self.device).split(384):
                f = features[ix].long()
                r = train_ratios[folds[ix, None], f]
                logits = self.lexical(f, r)
                loss = F.cross_entropy(logits, y[ix], label_smoothing=0.025)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        self.lexical.eval()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        counts = Counter()
        for text in X_train:
            counts.update(self._tokens(text))
        self.ids = {w: i for i, w in enumerate(counts, 2)}
        self.offset = len(counts) + 2
        self.affixes = {}
        parts = np.zeros((self.offset, 4), dtype=np.int32)
        parts[1] = 1
        word_map = np.ones(self.offset, dtype=np.int32)
        word_map[0] = 0
        next_word = 2
        for w, idx in self.ids.items():
            if counts[w] >= 2:
                word_map[idx] = next_word
                next_word += 1
            parts[idx] = [
                self.affixes.setdefault(p, len(self.affixes) + 2)
                for p in self._parts(w)
            ]
        del counts
        self._parts_np = parts
        self._words_np = word_map
        train = np.zeros((len(X_train), 80), dtype=np.int32)
        for row, text in enumerate(X_train):
            tokens = self._tokens(text)
            train[row, :len(tokens)] = [self.ids[w] for w in tokens]
        ids = torch.as_tensor(train, device=self.device)
        y = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=self.device)
        self._fit_lexical(ids, y)
        word_lookup = torch.as_tensor(word_map, device=self.device)
        part_lookup = torch.as_tensor(parts, device=self.device)
        self.encoders = []
        for member, (width, kernel) in enumerate(((96, 3), (96, 5))):
            torch.manual_seed(int(seed) + 103 * member + 1)
            model = _NewsEncoder(next_word, len(self.affixes) + 2, width, kernel)
            model.to(self.device)
            optimizer = torch.optim.AdamW([
                {"params": list(model.word.parameters()) + list(model.affix.parameters()),
                 "peak": 0.0035},
                {"params": [p for name, p in model.named_parameters()
                            if name not in ("word.weight", "affix.weight")],
                 "peak": 0.0013},
            ], weight_decay=0.012)
            steps = (len(y) + 191) // 192
            epochs = 12
            average = None
            snapshots = 0
            step = 0
            for epoch in range(epochs):
                model.train()
                for ix in torch.randperm(len(y), device=self.device).split(192):
                    step += 1
                    progress = step / (steps * epochs)
                    factor = min(1.0, step / max(1, steps * 0.6))
                    factor *= 0.12 + 0.88 * (1 + math.cos(math.pi * progress)) / 2
                    for group in optimizer.param_groups:
                        group["lr"] = group["peak"] * factor
                    batch = ids[ix].long()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                        enabled=self.device.type == "cuda"):
                        logits = model(word_lookup[batch], part_lookup[batch], batch.ne(0))
                        loss = F.cross_entropy(logits.float(), y[ix], label_smoothing=0.055)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()
                    if step % 32 == 0:
                        if self.device.type == "cuda":
                            torch.cuda.synchronize()
                        if time.monotonic() - started > 4100:
                            break
                if epoch >= 6:
                    with torch.no_grad():
                        snapshots += 1
                        if average is None:
                            average = [p.detach().clone() for p in model.parameters()]
                        else:
                            for target, param in zip(average, model.parameters()):
                                target.lerp_(param.detach(), 1 / snapshots)
                if time.monotonic() - started > 4100:
                    break
            if average is not None:
                with torch.no_grad():
                    for param, target in zip(model.parameters(), average):
                        param.copy_(target)
            self.encoders.append(model.eval())
            del optimizer, average
            if time.monotonic() - started > 3900:
                break
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for i, text in enumerate(X):
            tokens = self._tokens(text)
            row = np.zeros((1, 80), dtype=np.int32)
            row[0, :len(tokens)] = [self.ids.get(w, 1) for w in tokens]
            parts = self._parts_np[row]
            for j in np.flatnonzero(row[0] == 1):
                parts[0, j] = [self.affixes.get(p, 1) for p in self._parts(tokens[j])]
            ids = torch.as_tensor(row, device=self.device)
            words = torch.as_tensor(self._words_np[row], device=self.device)
            parts = torch.as_tensor(parts, device=self.device)
            mask = ids.ne(0)
            features = self._lex_features(ids).long()
            logits = 0.34 * self.lexical(features, self.ratios[features])
            for model in self.encoders:
                logits = logits + (0.66 / len(self.encoders)) * model(words, parts, mask)
            labels[i] = logits.argmax(1).item()
        return labels
