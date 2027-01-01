import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import CountVectorizer


class _DistributionalModel(nn.Module):
    def __init__(self, vocab_size, piece_count, pieces, width):
        super().__init__()
        self.words = nn.Embedding(vocab_size, width, padding_idx=0)
        self.parts = nn.Embedding(piece_count, width, padding_idx=0)
        self.context = nn.Embedding(vocab_size, width, padding_idx=0)
        self.register_buffer("pieces", pieces)
        nn.init.normal_(self.words.weight, std=0.045)
        nn.init.normal_(self.parts.weight, std=0.055)
        nn.init.normal_(self.context.weight, std=0.035)
        with torch.no_grad():
            self.words.weight[0].zero_()
            self.parts.weight[0].zero_()
            self.context.weight[0].zero_()

    def encode(self, ids):
        parts = self.pieces[ids].long()
        scale = parts.ne(0).sum(-1, keepdim=True).clamp_min(1).rsqrt()
        return self.words(ids) + self.parts(parts).sum(-2) * scale

    def forward(self, center, neighbors, negatives):
        vectors = self.encode(center)
        context = self.context(neighbors)
        positive = (vectors.unsqueeze(1) * context).sum(-1)
        mask = neighbors.ne(0)
        positive_loss = (F.softplus(-positive) * mask).sum() / mask.sum().clamp_min(1)
        negative = vectors @ self.context(negatives).T
        return positive_loss + 6.0 * F.softplus(negative).mean()


class _ArticleModel(nn.Module):
    def __init__(self, initial, length, variant):
        super().__init__()
        width = initial.shape[1]
        self.words = nn.Embedding.from_pretrained(initial.clone(), freeze=False, padding_idx=0)
        self.position = nn.Parameter(torch.randn(length, width) * 0.035)
        self.input_norm = nn.LayerNorm(width)
        self.variant = variant
        self.local = nn.Conv1d(width, width * 2, 3, padding=1)
        self.norm = nn.LayerNorm(width)
        if variant:
            self.context = nn.MultiheadAttention(width, 4, dropout=0.1, batch_first=True)
        else:
            self.context = nn.Conv1d(width, width, 5, padding=2)
        self.norm2 = nn.LayerNorm(width)
        self.score = nn.Linear(width, 4)
        self.drop = nn.Dropout(0.18)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 7),
            nn.Dropout(0.35),
            nn.Linear(width * 7, 192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 4),
        )

    def forward(self, ids):
        valid = ids.ne(0)
        mask = valid.unsqueeze(-1)
        if self.training:
            replace = torch.rand(ids.shape, device=ids.device) < 0.065
            ids = ids.masked_fill(replace & valid, 1)
        x = self.input_norm(self.words(ids) + self.position[:ids.shape[1]])
        x = self.drop(x) * mask
        conv = self.local(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm(x + self.drop(F.glu(conv, dim=-1))) * mask
        if self.variant:
            ctx = self.context(x, x, x, key_padding_mask=~valid, need_weights=False)[0]
        else:
            ctx = F.gelu(self.context(x.transpose(1, 2)).transpose(1, 2))
        h = self.norm2(x + self.drop(ctx))
        weights = self.score(h).masked_fill(~mask, -10000).softmax(dim=1)
        attentive = (weights.transpose(1, 2) @ h).flatten(1)
        mean = (h * mask).sum(1) / valid.sum(1, keepdim=True)
        peak = h.masked_fill(~mask, -10000).amax(dim=1)
        title = (h[:, :10] * mask[:, :10]).sum(1) / valid[:, :10].sum(1, keepdim=True)
        return self.head(torch.cat((attentive, mean, peak, title), dim=-1))


class Classifier:
    def __init__(self):
        self.length = 96
        self.tokenize = CountVectorizer(
            token_pattern=r"(?u)[^\W\d_]+|\d+(?:[.,]\d+)*|[$%&!?]"
        ).build_tokenizer()

    def _tokens(self, text):
        text = text.lower().replace("&amp;", "&").replace("&quot;", " ")
        text = text.replace("&#39;", "'").replace("#39;", "'").replace("\\", " ")
        words = self.tokenize(text)
        if len(words) > self.length:
            words = words[:self.length - 12] + words[-12:]
        return ["0" * min(4, len(w)) if w[0].isdigit() else w for w in words]

    def _matrix(self, texts):
        matrix = np.zeros((len(texts), self.length), dtype=np.int32)
        lookup = self.vocab.get
        for i, text in enumerate(texts):
            ids = [lookup(word, 1) for word in self._tokens(text)] or [1]
            matrix[i, :len(ids)] = ids
        return torch.from_numpy(matrix).to(self.device)

    def _piece_table(self):
        part_ids = {}
        table = np.zeros((len(self.vocab) + 2, 16), dtype=np.int32)
        for word, idx in self.vocab.items():
            padded = "^" + word + "$"
            grams = [padded[:k] for k in (3, 4, 5)]
            grams.extend(padded[-k:] for k in (3, 4, 5))
            middle = [word[j:j + 3] for j in range(len(word) - 2)]
            if len(middle) > 10:
                middle = middle[:5] + middle[-5:]
            grams.extend(middle)
            ids = [part_ids.setdefault(g, len(part_ids) + 1) for g in dict.fromkeys(grams)]
            table[idx, :len(ids)] = ids
        return torch.from_numpy(table).to(self.device), len(part_ids) + 1

    def _pretrain(self, x, freq, deadline):
        pieces, count = self._piece_table()
        model = _DistributionalModel(len(freq), count, pieces, 96).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0,
                                fused=self.device == "cuda")
        flat = x.flatten()
        locations = flat.nonzero().flatten()
        noise = freq.pow(0.75)
        noise[:2] = 0
        if not noise.any():
            noise[1] = 1
        frac = freq / freq.sum()
        keep = (0.002 / frac.clamp_min(1e-10)).sqrt().clamp_max(1)
        offsets = torch.tensor([-4, -3, -2, -1, 1, 2, 3, 4], device=self.device)
        for epoch in range(8):
            order = locations[torch.randperm(locations.numel(), device=self.device)]
            selected = torch.rand(order.shape, device=self.device) < keep[flat[order].long()]
            order = order[selected]
            batches = order.split(2048)
            neg = torch.multinomial(noise, len(batches) * 128, replacement=True).view(-1, 128)
            opt.param_groups[0]["lr"] = 0.003 * (1.0 - 0.075 * epoch)
            for step, loc in enumerate(batches):
                if step % 32 == 0 and time.monotonic() >= deadline:
                    break
                col = loc[:, None] % self.length + offsets
                neighbor = flat[(loc[:, None] + offsets).clamp(0, flat.numel() - 1)]
                neighbor = neighbor.masked_fill((col < 0) | (col >= self.length), 0)
                loss = model(flat[loc].long(), neighbor.long(), neg[step])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if time.monotonic() >= deadline:
                break
        with torch.no_grad():
            ids = torch.arange(len(freq), device=self.device)
            embeddings = torch.cat([model.encode(chunk) for chunk in ids.split(4096)])
            embeddings -= embeddings[2:].mean(dim=0, keepdim=True) if len(freq) > 2 else 0
            embeddings = F.normalize(embeddings, dim=1)
            embeddings[0].zero_()
            embeddings[1].zero_()
        return embeddings

    def _train_article(self, x, y, initial, variant, deadline):
        model = _ArticleModel(initial, self.length, variant).to(self.device)
        params = [p for name, p in model.named_parameters() if name != "words.weight"]
        opt = torch.optim.AdamW(
            [{"params": [model.words.weight], "weight_decay": 0.0},
             {"params": params, "weight_decay": 0.015}],
            fused=self.device == "cuda",
        )
        epochs = 12
        batch_size = 192
        steps = math.ceil(len(y) / batch_size)
        average = None
        snapshots = 0
        for epoch in range(epochs):
            order = torch.randperm(len(y), device=self.device)
            for step, idx in enumerate(order.split(batch_size)):
                progress = epoch + step / steps
                schedule = min(1.0, (progress + 0.02) / 0.45)
                schedule *= 0.12 + 0.88 * (1 + math.cos(math.pi * progress / epochs)) / 2
                opt.param_groups[0]["lr"] = 0.0016 * schedule
                opt.param_groups[1]["lr"] = 0.0011 * schedule
                logits = model(x[idx].long())
                loss = F.cross_entropy(logits, y[idx], label_smoothing=0.045)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                if step % 24 == 0 and time.monotonic() >= deadline:
                    break
            if epoch >= 5:
                with torch.no_grad():
                    if average is None:
                        average = [p.detach().clone() for p in model.parameters()]
                    else:
                        for a, p in zip(average, model.parameters()):
                            a.lerp_(p, 1.0 / (snapshots + 1))
                    snapshots += 1
            if time.monotonic() >= deadline:
                break
        if average is not None:
            with torch.no_grad():
                for p, a in zip(model.parameters(), average):
                    p.copy_(a)
        return model.eval()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        frequencies = Counter()
        for text in X_train:
            frequencies.update(self._tokens(text))
        self.vocab = {w: i for i, (w, _) in enumerate(frequencies.most_common(160000), 2)}
        freq = torch.tensor([0, 1] + [frequencies[w] for w in self.vocab],
                            dtype=torch.float32, device=self.device)
        del frequencies
        x = self._matrix(X_train)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        initial = self._pretrain(x, freq, start + 1300)
        end = start + 4130
        now = time.monotonic()
        self.models = [self._train_article(x, y, initial, 0, now + (end - now) * 0.47)]
        if time.monotonic() < end - 60:
            self.models.append(self._train_article(x, y, initial, 1, end))
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for i in range(0, len(X), 32):
            ids = self._matrix(X[i:i + 32]).long()
            n = len(ids)
            if n < 32:
                ids = torch.cat((ids, ids[:1].expand(32 - n, -1)), dim=0)
            scores = self.models[0](ids)
            for model in self.models[1:]:
                scores = scores + model(ids)
            labels[i:i + n] = scores[:n].argmax(1).cpu().numpy()
        return labels
