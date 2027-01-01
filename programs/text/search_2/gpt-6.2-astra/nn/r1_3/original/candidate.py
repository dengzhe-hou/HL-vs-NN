import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_SEPARATORS = str.maketrans({
    chr(i): " " for i in range(128)
    if not chr(i).isalnum() and chr(i) != "'"
})
_DIGITS = str.maketrans("0123456789", "0000000000")


def _words(text):
    text = text.lower().replace("&#39;", "'").replace("&apos;", "'")
    text = text.replace("&amp;", " and ").replace("&quot;", " ")
    text = text.replace("’", "'").replace("–", " ").replace("—", " ")
    words = text.translate(_SEPARATORS).split()
    return [w[:48] for w in words[:112]] or ["<empty>"]


def _lexical(words):
    features = {}
    prev = ""
    prev2 = ""
    for i, word in enumerate(words):
        features["w:" + word] = None
        if i < 10:
            features["h:" + word] = None
        if prev:
            features["b:" + prev + " " + word] = None
        if prev2 and i < 40:
            features["s:" + prev2 + " " + word] = None
            features["t:" + prev2 + " " + prev + " " + word] = None
        if len(word) >= 5:
            features["p:" + word[:4]] = None
            features["e:" + word[-4:]] = None
        if len(word) >= 7:
            features["q:" + word[:6]] = None
        if any(c.isdigit() for c in word):
            features["n:" + word.translate(_DIGITS)] = None
        prev2, prev = prev, word
    return features


class _LexicalNet(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.adjustment = nn.Embedding(size, 4, padding_idx=0)
        self.direct = nn.Embedding(size, 4, padding_idx=0)
        nn.init.zeros_(self.adjustment.weight)
        nn.init.zeros_(self.direct.weight)
        self.scale = nn.Parameter(torch.tensor(0.8))
        self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, ids, ratios):
        mask = ids.ne(0)
        counts = mask.sum(1, keepdim=True).clamp_min(1)
        weight = ratios * (self.scale + self.adjustment(ids)) + self.direct(ids)
        multiplier = F.dropout(mask.float(), 0.32, self.training)
        return (weight * multiplier.unsqueeze(-1)).sum(1) / counts.float().sqrt() + self.bias


class _TextNet(nn.Module):
    def __init__(self, words, affixes):
        super().__init__()
        width = 144
        self.word = nn.Embedding(words, width, padding_idx=0)
        self.prefix = nn.Embedding(affixes, width, padding_idx=0)
        self.suffix = nn.Embedding(affixes, width, padding_idx=0)
        self.position = nn.Embedding(32, width)
        self.register_buffer("positions", torch.arange(112).clamp_max(31))
        self.norm = nn.LayerNorm(width)
        self.convs = nn.ModuleList([
            nn.Conv1d(width, width, 3, padding=1),
            nn.Conv1d(width, width, 3, padding=2, dilation=2),
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in self.convs])
        self.attention = nn.Linear(width, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Dropout(0.42),
            nn.Linear(width * 4, 192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 4),
        )

    def forward(self, ids):
        w, p, s = ids.unbind(-1)
        valid = w.ne(0).unsqueeze(-1)
        if self.training:
            w = torch.where(valid.squeeze(-1) & (torch.rand(w.shape, device=w.device) < 0.10), 1, w)
        x = self.word(w) + 0.55 * (self.prefix(p) + self.suffix(s))
        x = self.norm(x + 0.12 * self.position(self.positions[:w.size(1)]))
        x = F.dropout(x, 0.15, self.training) * valid
        count = valid.sum(1).clamp_min(1)
        mean = x.sum(1) / count
        title = x[:, :10].sum(1) / valid[:, :10].sum(1).clamp_min(1)
        for conv, norm in zip(self.convs, self.norms):
            update = conv(x.transpose(1, 2)).transpose(1, 2)
            x = norm(x + F.dropout(F.gelu(update), 0.18, self.training)) * valid
        attention = self.attention(x).masked_fill(~valid, -10000).softmax(1)
        peak = x.masked_fill(~valid, -10000).amax(1)
        return self.head(torch.cat((mean, title, (x * attention).sum(1), peak), dim=1))


class Classifier:
    seq_len = 112
    lex_len = 480

    def _encode(self, words, seq, lex):
        n = len(words)
        seq[:n, 0] = [self.word_ids.get(w, 1) for w in words]
        seq[:n, 1] = [self.affix_ids.get(w[:4], 1) for w in words]
        seq[:n, 2] = [self.affix_ids.get(w[-4:], 1) for w in words]
        ids = []
        for feature in _lexical(words):
            index = self.lex_ids.get(feature)
            if index is not None:
                ids.append(index)
                if len(ids) == self.lex_len:
                    break
        lex[:len(ids)] = ids
        return ids

    def _ratios(self, counts, sizes):
        counts = counts.float()
        complement = counts.sum(1, keepdim=True) - counts
        prior = (sizes / (sizes.sum() - sizes).clamp_min(1)).view(1, 4)
        ratios = ((counts + 0.8) / (complement + 0.8 / prior) / prior).log()
        ratios[0].zero_()
        return ratios.clamp_(-6, 6)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(36 * 1024**3, total - 4 * 1024**3) / total)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        word_counts = Counter()
        affix_counts = Counter()
        doc_counts = Counter()
        for text in X_train:
            words = _words(text)
            word_counts.update(words)
            affix_counts.update(w[:4] for w in words)
            affix_counts.update(w[-4:] for w in words)
            doc_counts.update(_lexical(words).keys())

        self.word_ids = {w: i + 2 for i, (w, _) in enumerate(word_counts.most_common(85000))}
        self.affix_ids = {a: i + 2 for i, (a, _) in enumerate(affix_counts.most_common(45000))}
        self.lex_ids = {
            f: i + 1 for i, (f, freq) in enumerate(doc_counts.most_common(600000)) if freq >= 2
        }
        del word_counts, affix_counts, doc_counts

        labels = np.asarray(y_train, dtype=np.int64)
        n = len(labels)
        folds = np.empty(n, dtype=np.int64)
        for c in range(4):
            ix = rng.permutation(np.flatnonzero(labels == c))
            folds[ix] = np.arange(len(ix)) % 5
        size = len(self.lex_ids) + 1
        counts = np.zeros((5, 4, size), dtype=np.int32)
        seq = np.zeros((n, self.seq_len, 3), dtype=np.int32)
        lex = np.zeros((n, self.lex_len), dtype=np.int32)
        for i, text in enumerate(X_train):
            ids = self._encode(_words(text), seq[i], lex[i])
            if ids:
                counts[folds[i], labels[i], ids] += 1

        device = self.device
        seq = torch.as_tensor(seq, device=device)
        lex = torch.as_tensor(lex, device=device)
        y = torch.as_tensor(labels, device=device)
        fold = torch.as_tensor(folds, device=device)
        counts = torch.as_tensor(counts, device=device).transpose(1, 2)
        sizes = torch.bincount(fold * 4 + y, minlength=20).reshape(5, 4).float()
        combined = counts.sum(0, dtype=torch.int32)
        totals = sizes.sum(0)
        self.ratios = self._ratios(combined, totals)
        training_ratios = torch.stack([
            self._ratios(combined - counts[f], totals - sizes[f]) for f in range(5)
        ])
        del counts, combined

        self.lex_net = _LexicalNet(size).to(device)
        self.text_net = _TextNet(len(self.word_ids) + 2, len(self.affix_ids) + 2).to(device)
        fused = device.type == "cuda"
        lex_opt = torch.optim.AdamW(self.lex_net.parameters(), lr=0.012, weight_decay=0.015, fused=fused)
        text_opt = torch.optim.AdamW([
            {"params": list(self.text_net.word.parameters()) + list(self.text_net.prefix.parameters())
             + list(self.text_net.suffix.parameters()), "lr": 0.007},
            {"params": [v for k, v in self.text_net.named_parameters()
                        if k.split(".")[0] not in {"word", "prefix", "suffix"}], "lr": 0.0015},
        ], weight_decay=0.012, fused=fused)

        epochs = 16
        batch_size = 192
        batches = math.ceil(n / batch_size)
        for epoch in range(epochs):
            for step, idx in enumerate(torch.randperm(n, device=device).split(batch_size)):
                progress = epoch + step / batches
                warm = min(1.0, 0.15 + progress * 1.7)
                decay = 0.12 + 0.88 * (1 + math.cos(math.pi * progress / epochs)) / 2
                for group, rate in zip(text_opt.param_groups, (0.007, 0.0015)):
                    group["lr"] = rate * warm * decay
                batch = seq[idx]
                text_opt.zero_grad(set_to_none=True)
                scores = self.text_net(batch)
                F.cross_entropy(scores, y[idx], label_smoothing=0.045).backward()
                nn.utils.clip_grad_norm_(self.text_net.parameters(), 4.0)
                text_opt.step()

                if epoch < 10:
                    lex_opt.param_groups[0]["lr"] = 0.012 * (0.18 + 0.82 * (1 + math.cos(math.pi * progress / 10)) / 2)
                    ids = lex[idx]
                    ratio = training_ratios[fold[idx, None], ids.long()]
                    lex_opt.zero_grad(set_to_none=True)
                    logits = self.lex_net(ids, ratio)
                    F.cross_entropy(logits, y[idx], label_smoothing=0.035).backward()
                    lex_opt.step()
                if step % 64 == 0:
                    if fused:
                        torch.cuda.synchronize(device)
                    if time.monotonic() - started > 4110:
                        break
            if time.monotonic() - started > 4110:
                break
        self.text_net.eval()
        self.lex_net.eval()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        width = 16
        for start in range(0, len(X), width):
            texts = X[start:start + width]
            seq = np.zeros((width, self.seq_len, 3), dtype=np.int32)
            lex = np.zeros((width, self.lex_len), dtype=np.int32)
            for row, text in enumerate(texts):
                self._encode(_words(text), seq[row], lex[row])
            seq = torch.as_tensor(seq, device=self.device)
            lex = torch.as_tensor(lex, device=self.device)
            neural = self.text_net(seq)
            lexical = self.lex_net(lex, self.ratios[lex.long()])
            scores = 0.51 * neural + 0.49 * lexical
            result[start:start + len(texts)] = scores[:len(texts)].argmax(1).cpu().numpy()
        return result
