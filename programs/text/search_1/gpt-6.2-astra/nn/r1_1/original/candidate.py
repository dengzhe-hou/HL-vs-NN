import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


_TRANSLATE = str.maketrans({
    chr(i): " " for i in range(128)
    if not chr(i).isalnum()
})
_LENGTH = 88
_DIM = 128
_SUB_BUCKETS = 65536
_SUB_COUNT = 16


def _words(text):
    text = text.lower().replace("&#39;", "'").replace("&amp;", "&")
    text = text.replace("&quot;", " ").replace("\\", " ")
    return text.translate(_TRANSLATE).split()[:_LENGTH]


def _subwords(word):
    s = "<" + word[:40] + ">"
    grams = []
    for width in (3, 4, 5):
        for i in range(len(s) - width + 1):
            h = 0
            for ch in s[i:i + width]:
                h = (h * 257 + ord(ch)) & 0xffffffff
            grams.append(1 + ((h ^ (h >> 16)) % _SUB_BUCKETS))
    if len(grams) > _SUB_COUNT:
        grams = [grams[i * (len(grams) - 1) // (_SUB_COUNT - 1)]
                 for i in range(_SUB_COUNT)]
    return grams + [0] * (_SUB_COUNT - len(grams))


class _Context(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.word = nn.Embedding(vocab_size, _DIM, padding_idx=0)
        self.sub = nn.Embedding(_SUB_BUCKETS + 1, _DIM, padding_idx=0)
        self.target = nn.Embedding(vocab_size, _DIM, padding_idx=0)
        for table in (self.word, self.sub, self.target):
            nn.init.normal_(table.weight, std=0.05)
            table.weight.data[0].zero_()

    def vectors(self, ids, pieces):
        sub_ids = pieces[ids].long()
        scale = sub_ids.ne(0).sum(-1, keepdim=True).clamp_min(1).rsqrt()
        return self.word(ids) + self.sub(sub_ids).sum(-2) * scale


class _NewsNet(nn.Module):
    def __init__(self, initial, wide):
        super().__init__()
        self.words = nn.Embedding.from_pretrained(initial.clone(), freeze=False,
                                                  padding_idx=0)
        self.phrases = nn.Embedding(131073, 48, padding_idx=0)
        nn.init.normal_(self.phrases.weight, std=0.04)
        self.phrases.weight.data[0].zero_()
        self.project = nn.Linear(_DIM, 128)
        self.conv = nn.Conv1d(128, 128, wide, padding=wide // 2)
        self.attend = nn.Linear(128, 1)
        self.hidden = nn.Linear(128 * 4 + 48, 192)
        self.out = nn.Linear(192, 4)
        self.norm = nn.LayerNorm(128 * 4 + 48)

    def forward(self, ids):
        valid = ids.ne(0)
        if self.training:
            ids = ids.masked_fill(valid & (torch.rand(ids.shape, device=ids.device)
                                          < 0.075), 1)
        mask = valid.unsqueeze(-1)
        length = mask.sum(1).clamp_min(1)
        word = F.dropout(self.words(ids), 0.16, self.training)
        token = F.gelu(self.project(word)) * mask
        local = F.gelu(self.conv(token.transpose(1, 2)).transpose(1, 2))
        score = self.attend(local).masked_fill(~mask, -10000)
        weighted = (local * score.softmax(dim=1)).sum(1)
        peak = local.masked_fill(~mask, -10000).amax(1)
        head_len = mask[:, :10].sum(1).clamp_min(1)
        pair = ((ids[:, 1:] * 1000003 + ids[:, :-1] * 9176)
                .remainder(131072) + 1) * valid[:, 1:]
        pooled = torch.cat([
            token.sum(1) / length.sqrt(),
            token[:, :10].sum(1) / head_len.sqrt(),
            weighted, peak,
            self.phrases(pair).sum(1) / length.sqrt()
        ], dim=1)
        hidden = F.gelu(self.hidden(F.dropout(self.norm(pooled), 0.25,
                                               self.training)))
        return self.out(F.dropout(hidden, 0.35, self.training))


class Classifier:
    def _encode(self, X):
        result = np.zeros((len(X), _LENGTH), dtype=np.int32)
        for i, text in enumerate(X):
            ids = [self.vocab.get(w, 1) for w in _words(text)] or [1]
            result[i, :len(ids)] = ids
        return result

    def _pretrain(self, x, pieces, cutoff):
        device = x.device
        model = _Context(len(self.vocab) + 2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003,
                                weight_decay=0.001, fused=device.type == "cuda")
        positions = x.flatten().ne(0).nonzero().flatten()
        # Each group uses the observed context words of its other examples
        # as negatives, so frequent words receive little discriminative weight.
        count = len(positions)
        for epoch in range(10):
            if time.monotonic() >= cutoff:
                break
            order = torch.randperm(count, device=device)
            opt.param_groups[0]["lr"] = 0.003 * (1 - 0.065 * epoch)
            for start in range(0, count, 4096):
                if start % (4096 * 32) == 0 and time.monotonic() >= cutoff:
                    break
                p = positions[order[start:start + 4096]]
                size = len(p) // 64 * 64
                if not size:
                    continue
                p = p[:size]
                row, col = p // _LENGTH, p % _LENGTH
                offset = torch.randint(1, 10, (size,), device=device)
                sign = torch.randint(0, 2, (size,), device=device) * 2 - 1
                offset *= sign
                other = col + offset
                target = x[row, other.clamp(0, _LENGTH - 1)]
                bad = (other < 0) | (other >= _LENGTH) | target.eq(0)
                other = torch.where(bad, col - offset, other).clamp(0, _LENGTH - 1)
                target = x[row, other].long()
                center = x[row, col].long()
                u = F.normalize(model.vectors(center, pieces), dim=-1)
                v = F.normalize(model.target(target), dim=-1)
                logits = torch.bmm(u.reshape(-1, 64, _DIM),
                                   v.reshape(-1, 64, _DIM).transpose(1, 2)) * 12
                label = torch.arange(size, device=device) % 64
                loss = F.cross_entropy(logits.reshape(-1, 64), label,
                                       reduction="none")
                keep = target.ne(0) & other.ne(col)
                loss = (loss * keep).sum() / keep.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
        with torch.no_grad():
            vectors = []
            for ids in torch.arange(len(self.vocab) + 2, device=device).split(2048):
                a = F.normalize(model.vectors(ids, pieces), dim=-1)
                b = F.normalize(model.target(ids), dim=-1)
                vectors.append(F.normalize(a + 0.5 * b, dim=-1) * 3)
            initial = torch.cat(vectors)
            initial[0].zero_()
        return initial

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        counts = Counter()
        for text in X_train:
            counts.update(_words(text))
        self.vocab = {w: i for i, w in enumerate(counts, 2)}
        del counts
        pieces = np.zeros((len(self.vocab) + 2, _SUB_COUNT), dtype=np.int32)
        for w, i in self.vocab.items():
            pieces[i] = _subwords(w)
        x = torch.as_tensor(self._encode(X_train), device=self.device)
        y = torch.as_tensor(np.asarray(y_train, dtype=np.int64), device=self.device)
        pieces = torch.as_tensor(pieces, device=self.device)
        initial = self._pretrain(x, pieces, started + 1450)
        del pieces
        self.models = []
        for member, width in enumerate((3, 5)):
            now = time.monotonic()
            deadline = now + (started + 4130 - now) / (2 - member)
            net = _NewsNet(initial, width).to(self.device)
            dense = [p for name, p in net.named_parameters()
                     if name not in ("words.weight", "phrases.weight")]
            rates = (0.0018, 0.003, 0.0013)
            opt = torch.optim.AdamW([
                {"params": [net.words.weight], "lr": rates[0]},
                {"params": [net.phrases.weight], "lr": rates[1]},
                {"params": dense, "lr": rates[2]}
            ], weight_decay=0.01, fused=self.device.type == "cuda")
            average = None
            averaged = 0
            epochs = 15
            for epoch in range(epochs):
                order = torch.randperm(len(y), device=self.device)
                batches = order.split(256)
                for step, idx in enumerate(batches):
                    progress = epoch + step / len(batches)
                    factor = (0.12 + 0.88 * (1 + math.cos(math.pi * progress /
                                                           epochs)) / 2)
                    factor *= min(1, 0.1 + progress * 2.5)
                    for group, lr in zip(opt.param_groups, rates):
                        group["lr"] = lr * factor
                    opt.zero_grad(set_to_none=True)
                    logits = net(x[idx].long())
                    loss = F.cross_entropy(logits, y[idx], label_smoothing=0.045)
                    loss.backward()
                    opt.step()
                    if step % 32 == 31:
                        if self.device.type == "cuda":
                            torch.cuda.synchronize()
                        if time.monotonic() >= deadline:
                            break
                if epoch >= 5:
                    with torch.no_grad():
                        if average is None:
                            average = [p.detach().clone() for p in net.parameters()]
                        else:
                            for a, p in zip(average, net.parameters()):
                                a.lerp_(p, 1 / (averaged + 1))
                        averaged += 1
                if time.monotonic() >= deadline:
                    break
            if average is not None:
                with torch.no_grad():
                    for p, a in zip(net.parameters(), average):
                        p.copy_(a)
            self.models.append(net.eval())
            del opt, average
        return self

    @torch.inference_mode()
    def predict(self, X):
        # Fixed single-document execution keeps the reduction order identical
        # across all caller batch sizes and permutations.
        labels = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            x = torch.as_tensor(self._encode(X[start:start + 256]),
                                device=self.device, dtype=torch.long)
            scores = []
            for row in x.split(1):
                logits = self.models[0](row)
                for model in self.models[1:]:
                    logits = logits + model(row)
                scores.append(logits.argmax(1))
            labels[start:start + len(x)] = torch.cat(scores).cpu().numpy()
        return labels
