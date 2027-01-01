import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _tokenize(text, table):
    text = text.lower()
    for entity, replacement in (
        ("&amp;", " & "), ("&quot;", " "), ("&#39;", "'"),
        ("&apos;", "'"), ("&lt;", " "), ("&gt;", " "),
        ("&nbsp;", " "), ("\\n", " "), ("’", "'"),
    ):
        text = text.replace(entity, replacement)
    words = text.translate(table).split()
    if len(words) > 112:
        words = words[:88] + words[-24:]
    return words or ["<empty>"]


def _shape(word):
    if any(c.isdigit() for c in word):
        return "".join("0" if c.isdigit() else c for c in word)
    return word


class _WordVectors(nn.Module):
    def __init__(self, sizes, width):
        super().__init__()
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.prefix = nn.Embedding(sizes[1], width, padding_idx=0)
        self.suffix = nn.Embedding(sizes[2], width, padding_idx=0)
        for emb in (self.word, self.prefix, self.suffix):
            nn.init.normal_(emb.weight, std=0.06)
            with torch.no_grad():
                emb.weight[0].zero_()

    def forward(self, words, prefixes, suffixes):
        return self.word(words) + 0.5 * (
            self.prefix(prefixes) + self.suffix(suffixes)
        )


class _ContextModel(nn.Module):
    def __init__(self, sizes, width):
        super().__init__()
        self.vectors = _WordVectors(sizes, width)
        self.target = nn.Embedding(sizes[0], width)
        nn.init.normal_(self.target.weight, std=0.035)
        self.mix = nn.Linear(width * 3, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, ids, prefix, suffix, lengths, negatives, log_q):
        batch, length = ids.shape
        h = self.vectors(ids, prefix, suffix)
        pos = (torch.rand(batch, 20, device=ids.device) *
               lengths[:, None]).long()
        offsets = torch.arange(-5, 6, device=ids.device)
        places = pos[:, :, None] + offsets
        valid = (places >= 0) & (places < lengths[:, None, None])
        rows = torch.arange(batch, device=ids.device)
        neighbors = h[rows[:, None, None], places.clamp(0, length - 1)]

        def summarize(values, mask):
            return (values * mask.unsqueeze(-1)).sum(2) / (
                mask.sum(2, keepdim=True).clamp_min(1)
            )

        left = summarize(neighbors[:, :, :5], valid[:, :, :5])
        right = summarize(neighbors[:, :, 6:], valid[:, :, 6:])
        center = neighbors[:, :, 5]
        surrounding = (h.sum(1)[:, None] - center) / (
            lengths[:, None, None] - 1
        ).clamp_min(1)
        ctx = self.norm(self.mix(torch.cat((left, right, surrounding), -1)))
        ctx = ctx.reshape(-1, ctx.shape[-1])
        targets = ids.gather(1, pos).reshape(-1)
        positive = (ctx * self.target(targets)).sum(1) - log_q[targets]
        noise = ctx @ self.target(negatives).T - log_q[negatives]
        noise = noise.masked_fill(targets[:, None] == negatives, -1e4)
        logits = torch.cat((positive[:, None], noise), dim=1)
        return F.cross_entropy(logits, torch.zeros_like(targets))


class _ArticleNet(nn.Module):
    def __init__(self, sizes, width, target_width, kernel):
        super().__init__()
        self.vectors = _WordVectors(sizes, width)
        self.output_vectors = nn.Embedding(sizes[0], target_width, padding_idx=0)
        self.phrase = nn.Embedding(131072, 32, padding_idx=0)
        nn.init.normal_(self.phrase.weight, std=0.025)
        self.input = nn.Linear(width + target_width + 32, width)
        self.position = nn.Parameter(torch.randn(1, 112, width) * 0.015)
        self.conv1 = nn.Conv1d(width, width, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.attention = nn.Linear(width, 4)
        self.head = nn.Sequential(
            nn.LayerNorm(7 * width),
            nn.Dropout(0.45),
            nn.Linear(7 * width, width * 2),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(width * 2, 4),
        )

    def forward(self, ids, prefixes, suffixes):
        valid = ids.ne(0)
        previous = F.pad(ids[:, :-1], (1, 0))
        phrases = 1 + ((previous * 1000003 + ids * 9176) % 131071)
        if self.training:
            drop = torch.rand(ids.shape, device=ids.device)
            words = ids.masked_fill(valid & (drop < 0.07), 1)
            phrases = phrases.masked_fill(drop < 0.22, 0)
        else:
            words = ids
        raw = torch.cat((
            self.vectors(words, prefixes, suffixes),
            self.output_vectors(words),
            self.phrase(phrases),
        ), dim=-1)
        mask = valid.unsqueeze(-1)
        h = F.gelu(self.input(F.dropout(raw, 0.15, self.training)))
        h = (h + self.position[:, :ids.shape[1]]) * mask
        local = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm1(h + F.gelu(local)) * mask
        local = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm2(h + F.gelu(local)) * mask

        scores = self.attention(h).masked_fill(~mask, -1e4)
        attended = scores.softmax(dim=1).transpose(1, 2) @ h
        mean = h.sum(1) / mask.sum(1).clamp_min(1)
        peak = h.masked_fill(~mask, -1e4).amax(1)
        lead = h[:, :12].sum(1) / mask[:, :12].sum(1).clamp_min(1)
        return self.head(torch.cat((attended.flatten(1), mean, peak, lead), 1))


class Classifier:
    def __init__(self):
        self.table = str.maketrans({
            c: " " for c in
            ".,:;!?()[]{}<>/\\|\"`~*+=#@^%_$&-—–“”‘…\u00a0"
        })

    def _encode(self, text):
        result = []
        for word in _tokenize(text, self.table):
            entry = self.entries.get(word)
            if entry is None:
                form = _shape(word)
                entry = (self.word_ids.get(form, 1),
                         self.prefix_ids.get(form[:4], 1),
                         self.suffix_ids.get(form[-4:], 1))
            result.append(entry)
        return result

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        counts = Counter()
        for text in X_train:
            counts.update(_tokenize(text, self.table))
        normalized = Counter()
        prefixes = Counter()
        suffixes = Counter()
        for token, n in counts.items():
            form = _shape(token)
            normalized[form] += n
            prefixes[form[:4]] += n
            suffixes[form[-4:]] += n

        def vocabulary(freq, minimum):
            return {w: i + 2 for i, w in enumerate(
                w for w, n in freq.items() if n >= minimum
            )}

        self.word_ids = vocabulary(normalized, 2)
        self.prefix_ids = vocabulary(prefixes, 2)
        self.suffix_ids = vocabulary(suffixes, 2)
        self.entries = {}
        for token in counts:
            form = _shape(token)
            self.entries[token] = (
                self.word_ids.get(form, 1), self.prefix_ids.get(form[:4], 1),
                self.suffix_ids.get(form[-4:], 1),
            )
        sizes = tuple(len(v) + 2 for v in (
            self.word_ids, self.prefix_ids, self.suffix_ids
        ))
        freq = np.ones(sizes[0], dtype=np.float32)
        freq[0] = 0
        for form, n in normalized.items():
            freq[self.word_ids.get(form, 1)] += n
        q = torch.as_tensor(freq ** 0.65, device=self.device)
        q /= q.sum()
        log_q = q.clamp_min(1e-20).log()
        n = len(X_train)
        data = np.zeros((n, 112, 3), dtype=np.int32)
        lengths = np.empty(n, dtype=np.int64)
        for i, text in enumerate(X_train):
            seq = self._encode(text)
            lengths[i] = len(seq)
            data[i, :len(seq)] = seq
        data = torch.as_tensor(data, device=self.device)
        lens = torch.as_tensor(lengths, device=self.device)
        labels = torch.as_tensor(y_train, device=self.device, dtype=torch.long)
        width = 128
        pre = _ContextModel(sizes, width).to(self.device)
        optim = torch.optim.AdamW(pre.parameters(), lr=0.0025,
                                  weight_decay=0.001, fused=gpu)
        batch = 192
        steps = math.ceil(n / batch)
        pre_epochs = 22
        done = False
        for epoch in range(pre_epochs):
            order = torch.randperm(n, device=self.device)
            rate = 0.0005 + 0.002 * (1 + math.cos(math.pi * epoch / pre_epochs)) / 2
            optim.param_groups[0]["lr"] = rate
            for j, ix in enumerate(order.split(batch)):
                inputs = data[ix].long().unbind(-1)
                noise = torch.multinomial(q, 384, replacement=True)
                optim.zero_grad(set_to_none=True)
                loss = pre(*inputs, lens[ix], noise, log_q)
                loss.backward()
                optim.step()
                if j % 32 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() - start > 1250:
                        done = True
                        break
            if done:
                break
        del optim
        self.models = []
        ensemble_size = 3
        for member in range(ensemble_size):
            model = _ArticleNet(sizes, width, width, (3, 5, 3)[member]).to(self.device)
            model.vectors.load_state_dict(pre.vectors.state_dict())
            with torch.no_grad():
                model.output_vectors.weight.copy_(pre.target.weight)
                model.output_vectors.weight[0].zero_()
            embed_params = (list(model.vectors.parameters()) +
                            list(model.output_vectors.parameters()))
            embedding_ids = {id(p) for p in embed_params}
            other_params = [p for p in model.parameters() if id(p) not in embedding_ids]
            optim = torch.optim.AdamW([
                {"params": embed_params, "lr": 0.0012},
                {"params": other_params, "lr": 0.001},
            ], weight_decay=0.015, fused=gpu)
            epochs = (13, 14, 12)[member]
            member_start = time.monotonic()
            allocation = (start + 4140 - member_start) / (ensemble_size - member)
            if allocation <= 3 and self.models:
                break
            order_batch = 160
            batches = math.ceil(n / order_batch)
            done = False
            for epoch in range(epochs):
                order = torch.randperm(n, device=self.device)
                for j, ix in enumerate(order.split(order_batch)):
                    progress = (epoch + j / batches) / epochs
                    if j % 16 == 0:
                        if gpu:
                            torch.cuda.synchronize()
                        elapsed = time.monotonic() - member_start
                        if elapsed >= allocation:
                            done = True
                            break
                        progress = max(progress, elapsed / max(allocation, 1))
                        factor = (0.055 + 0.945 * (1 + math.cos(math.pi * progress)) / 2)
                        warmup = min(1.0, (epoch * batches + j + 20) / 100)
                        optim.param_groups[0]["lr"] = 0.0012 * factor * warmup
                        optim.param_groups[1]["lr"] = 0.001 * factor * warmup
                    optim.zero_grad(set_to_none=True)
                    logits = model(*data[ix].long().unbind(-1))
                    loss = F.cross_entropy(logits, labels[ix], label_smoothing=0.035)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                    optim.step()
                if done:
                    break
            self.models.append(model.eval())
            del optim
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i, text in enumerate(X):
            seq = self._encode(text)
            data = torch.tensor(seq, dtype=torch.long, device=self.device).unsqueeze(0)
            inputs = data.unbind(-1)
            scores = self.models[0](*inputs)
            for model in self.models[1:]:
                scores.add_(model(*inputs))
            result[i] = scores.argmax(1).item()
        return result
