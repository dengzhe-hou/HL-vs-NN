import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import HashingVectorizer


_WORD_TRANS = str.maketrans({
    chr(i): " " for i in range(128)
    if not (48 <= i <= 57 or 97 <= i <= 122)
})
_DIGIT_TRANS = str.maketrans("123456789", "000000000")


def _clean(text):
    text = text.lower()
    text = text.replace("&amp;", " and ").replace("&quot;", " ")
    text = text.replace("&lt;", " ").replace("&gt;", " ")
    text = text.replace("&#39;", "'").replace("&apos;", "'")
    text = text.replace("#39;", "'").replace("quot;", " ")
    text = text.replace("\\", " ").replace("\n", " ")
    return " ".join(text.split())


def _words(text):
    return text.translate(_WORD_TRANS).translate(_DIGIT_TRANS).split()


def _grams(word):
    word = "<" + word[:36] + ">"
    return [
        word[i:i + k]
        for k in (3, 4, 5)
        for i in range(len(word) - k + 1)
    ]


class _SparseFeatures:
    def __init__(self):
        self.specs = [
            (HashingVectorizer(
                n_features=1 << 23,
                analyzer="word",
                tokenizer=str.split,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 3),
                alternate_sign=False,
                binary=True,
                norm=None,
                dtype=np.float32,
            ), 192, 2),
            (HashingVectorizer(
                n_features=1 << 24,
                analyzer="char",
                lowercase=False,
                ngram_range=(3, 5),
                alternate_sign=False,
                binary=True,
                norm=None,
                dtype=np.float32,
            ), 1024, 3),
        ]
        self.maps = []
        self.width = sum(s[1] for s in self.specs)

    def _documents(self, texts, kind):
        if kind == 0:
            return [" ".join(_words(t)[:120]) or "empty" for t in texts]
        return [" " + t[:600] + " " for t in texts]

    @staticmethod
    def _pack(matrix, mapping, width):
        n = matrix.shape[0]
        ids = mapping[matrix.indices]
        valid = ids != 0
        rows = np.repeat(
            np.arange(n, dtype=np.int32),
            np.diff(matrix.indptr)
        )[valid]
        ids = ids[valid]
        counts = np.bincount(rows, minlength=n)
        starts = np.cumsum(counts) - counts
        positions = np.arange(len(ids), dtype=np.int64) - starts[rows]
        keep = positions < width
        result = np.zeros((n, width), dtype=np.int32)
        result[rows[keep], positions[keep]] = ids[keep]
        return result

    def fit_transform(self, texts):
        n = len(texts)
        result = np.zeros((n, self.width), dtype=np.int32)
        weights = [np.zeros(1, dtype=np.float32)]
        offset = 1
        col = 0
        for kind, (vectorizer, width, minimum) in enumerate(self.specs):
            df = np.zeros(vectorizer.n_features, dtype=np.int32)
            matrices = []
            for start in range(0, n, 2048):
                docs = self._documents(texts[start:start + 2048], kind)
                matrix = vectorizer.transform(docs)
                matrix.sum_duplicates()
                np.add.at(df, matrix.indices, 1)
                matrices.append(matrix)
            selected = np.flatnonzero(df >= minimum)
            mapping = np.zeros(vectorizer.n_features, dtype=np.int32)
            mapping[selected] = np.arange(
                offset, offset + len(selected), dtype=np.int32
            )
            freq = df[selected].astype(np.float32)
            idf = np.log((n + 1.0) / (freq + 1.0)) + 1.0
            weights.append(np.power(idf / 5.0, 0.65).astype(np.float32))
            self.maps.append(mapping)
            offset += len(selected)
            for j, matrix in enumerate(matrices):
                start = j * 2048
                result[start:start + matrix.shape[0], col:col + width] = (
                    self._pack(matrix, mapping, width)
                )
            col += width
            del matrices, df, selected
        self.size = offset
        self.idf = np.concatenate(weights)
        return result

    def transform(self, texts):
        result = np.zeros((len(texts), self.width), dtype=np.int32)
        col = 0
        for kind, (vectorizer, width, _) in enumerate(self.specs):
            docs = self._documents(texts, kind)
            matrix = vectorizer.transform(docs)
            matrix.sum_duplicates()
            result[:, col:col + width] = self._pack(
                matrix, self.maps[kind], width
            )
            col += width
        return result


class _BagNet(nn.Module):
    def __init__(self, size, idf, hidden, word_weight, dropout, power):
        super().__init__()
        self.hidden = hidden
        self.word_weight = word_weight
        self.dropout = dropout
        self.power = power
        self.register_buffer("idf", idf)
        self.emb = nn.Embedding(size, hidden or 4, padding_idx=0)
        if hidden:
            nn.init.normal_(self.emb.weight, std=0.025)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(hidden, 4),
            )
        else:
            nn.init.zeros_(self.emb.weight)
            self.bias = nn.Parameter(torch.zeros(4))
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def forward(self, ids):
        weights = self.idf[ids.long()]
        if self.power != 1.0:
            weights = weights.pow(self.power)
        a = weights[:, :192]
        b = weights[:, 192:]
        a = a * (
            self.word_weight /
            a.square().sum(1, keepdim=True).clamp_min(1.0).sqrt()
        )
        b = b * (
            (1.0 - self.word_weight) /
            b.square().sum(1, keepdim=True).clamp_min(1.0).sqrt()
        )
        weights = F.dropout(
            torch.cat((a, b), dim=1), self.dropout, self.training
        )
        emb = self.emb(ids)
        h = torch.bmm(weights.unsqueeze(1), emb).squeeze(1)
        if self.hidden:
            return self.head(h)
        return h + self.bias


class _Vocabulary:
    def __init__(self, texts, length=88, gram_count=16):
        self.length = length
        self.gram_count = gram_count
        count = Counter()
        for text in texts:
            count.update(_words(text)[:length])
        self.words = ["<pad>", "<unk>"] + [
            word for word, _ in count.most_common()
        ]
        self.lookup = {w: i for i, w in enumerate(self.words[2:], 2)}
        self.freq = np.array(
            [0, 1] + [count[w] for w in self.words[2:]],
            dtype=np.float32,
        )
        gc = Counter()
        for word in self.words[2:]:
            gc.update(_grams(word))
        self.grams = {
            g: i + 1
            for i, (g, _) in enumerate(gc.most_common(120000))
        }
        self.table = np.zeros(
            (len(self.words), gram_count), dtype=np.int32
        )
        for i, word in enumerate(self.words[2:], 2):
            self.table[i] = self.encode_grams(word)

    def encode_grams(self, word):
        ids = [self.grams.get(g, 0) for g in _grams(word)]
        ids = [i for i in ids if i]
        if len(ids) > self.gram_count:
            step = len(ids) / self.gram_count
            ids = [
                ids[int((j + 0.5) * step)]
                for j in range(self.gram_count)
            ]
        return ids + [0] * (self.gram_count - len(ids))

    def encode(self, texts, include_oov=False):
        x = np.zeros((len(texts), self.length), dtype=np.int32)
        extra = None
        if include_oov:
            extra = np.zeros(
                (len(texts), self.length, self.gram_count),
                dtype=np.int32,
            )
        for j, text in enumerate(texts):
            words = _words(text)[:self.length]
            if not words:
                x[j, 0] = 1
                continue
            ids = [self.lookup.get(w, 1) for w in words]
            x[j, :len(ids)] = ids
            if include_oov:
                for k, idx in enumerate(ids):
                    if idx == 1:
                        extra[j, k] = self.encode_grams(words[k])
        return x, extra


class _SkipGram(nn.Module):
    def __init__(self, nwords, ngrams, dim):
        super().__init__()
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        self.context = nn.Embedding(nwords, dim, padding_idx=0)
        for table in (self.word, self.sub, self.context):
            nn.init.normal_(table.weight, std=0.055)
            with torch.no_grad():
                table.weight[0].zero_()

    def forward(self, centers, targets, gram_table):
        grams = gram_table[centers.long()]
        norm = grams.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        h = self.word(centers) + self.sub(grams).sum(1) / norm
        c = self.context(targets)
        group = 256
        h = h.reshape(-1, group, h.shape[-1])
        c = c.reshape(-1, group, c.shape[-1])
        scores = torch.bmm(h, c.transpose(1, 2))
        labels = torch.arange(group, device=h.device)
        labels = labels.unsqueeze(0).expand(h.shape[0], -1).reshape(-1)
        return F.cross_entropy(scores.reshape(-1, group), labels)


class _ConvBlock(nn.Module):
    def __init__(self, dim, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim, dim * 2, 3, padding=dilation, dilation=dilation
        )
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, valid):
        z = self.norm(h) * valid
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)
        z = F.glu(z, dim=-1)
        return (h + self.drop(self.out(z))) * valid


class _AttentionBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, h, valid):
        batch, length, dim = h.shape
        qkv = self.qkv(self.norm(h))
        qkv = qkv.reshape(
            batch, length, 3, self.heads, dim // self.heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        mask = valid.squeeze(-1).bool()[:, None, None, :]
        z = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        z = z.transpose(1, 2).reshape(batch, length, dim)
        h = h + self.drop(self.out(z))
        return (h + self.ff(h)) * valid


class _SequenceNet(nn.Module):
    def __init__(
        self, nwords, ngrams, dim, length, architecture,
        pretrained=None, word_dropout=0.12
    ):
        super().__init__()
        self.word_dropout = word_dropout
        self.word = nn.Embedding(nwords, dim, padding_idx=0)
        self.sub = nn.Embedding(ngrams, dim, padding_idx=0)
        if pretrained is None:
            nn.init.normal_(self.word.weight, std=0.10)
            nn.init.normal_(self.sub.weight, std=0.08)
        else:
            with torch.no_grad():
                self.word.weight.copy_(pretrained[0])
                self.sub.weight.copy_(pretrained[1])
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.sub.weight[0].zero_()
            self.word.weight[1].zero_()
        self.input_norm = nn.LayerNorm(dim)
        self.pos = nn.Parameter(torch.randn(1, length, dim) * 0.025)
        self.input_dropout = nn.Dropout(0.30)
        self.blocks = nn.ModuleList()
        for kind in architecture:
            if kind == "a":
                self.blocks.append(_AttentionBlock(dim, 4, 0.15))
            else:
                self.blocks.append(_ConvBlock(dim, int(kind), 0.18))
        self.norm = nn.LayerNorm(dim)
        self.pool_score = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(0.35),
            nn.Linear(dim * 3, dim),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(dim, 4),
        )
        self.direct = nn.Linear(dim, 4)

    def forward(self, x, grams):
        valid = x.ne(0)
        if self.training and self.word_dropout:
            keep = torch.rand(x.shape, device=x.device) >= self.word_dropout
            keep[:, 0] = True
            valid = valid & keep
        mask = valid.unsqueeze(-1)
        norm = grams.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()
        sub = self.sub(grams).sum(2) / norm
        h = self.input_norm(self.word(x) + sub)
        h = self.input_dropout(h + self.pos) * mask
        for block in self.blocks:
            h = block(h, mask)
        h = self.norm(h)
        count = mask.sum(1).clamp_min(1)
        mean = (h * mask).sum(1) / count
        maximum = h.masked_fill(~mask, -1e4).amax(1)
        score = self.pool_score(h).masked_fill(~mask, -1e4)
        attention = torch.softmax(score, dim=1)
        attended = (attention * h).sum(1)
        pooled = torch.cat((mean, maximum, attended), dim=1)
        return self.head(pooled) + self.direct(mean)


def _lr_factor(step, total, warmup=0.08):
    progress = step / max(1, total)
    if progress < warmup:
        return 0.08 + 0.92 * progress / warmup
    phase = (progress - warmup) / (1.0 - warmup)
    return 0.06 + 0.94 * (0.5 + 0.5 * math.cos(math.pi * phase))


class Classifier:
    def __init__(self):
        self.batch_size = 32

    def _optimizer(self, params, lr, decay):
        return torch.optim.AdamW(
            params,
            lr=lr,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=decay,
            fused=self.device.type == "cuda",
        )

    def _remaining(self):
        return self.deadline - time.monotonic()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def _train_bag(self, x, y, config):
        hidden, word_weight, dropout, power, lr, epochs, weight = config
        model = _BagNet(
            self.sparse.size, self.idf, hidden,
            word_weight, dropout, power,
        ).to(self.device)
        opt = self._optimizer(model.parameters(), lr, 0.01)
        batch = 512 if hidden else 768
        total = epochs * math.ceil(len(y) / batch)
        step = 0
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(y), device=self.device)
            for idx in order.split(batch):
                opt.param_groups[0]["lr"] = lr * _lr_factor(step, total, 0.04)
                opt.zero_grad(set_to_none=True)
                logits = model(x[idx])
                loss = F.cross_entropy(
                    logits, y[idx],
                    label_smoothing=0.014 if hidden else 0.006,
                )
                loss.backward()
                opt.step()
                step += 1
                if step % 128 == 0:
                    self._sync()
                    if self._remaining() < 75:
                        break
            self._sync()
            if self._remaining() < 75:
                break
        model.eval()
        del opt
        with torch.no_grad():
            scores = []
            for z in x[:2048].split(256):
                scores.append(model(z))
            scores = torch.cat(scores)
            scale = (
                scores - scores.mean(1, keepdim=True)
            ).square().mean().sqrt().clamp_min(0.25)
            calibration = float(scale)
        self.bag_models.append((model, weight, calibration))

    def _pretrain(self, x_np, dim, epochs, window, seed):
        rng = np.random.default_rng(seed)
        model = _SkipGram(
            len(self.vocab.words), len(self.vocab.grams) + 1, dim
        ).to(self.device)
        opt = self._optimizer(model.parameters(), 0.004, 0.002)
        freq = self.vocab.freq / max(1.0, self.vocab.freq.sum())
        freq = np.maximum(freq, 1e-12)
        keep_prob = np.minimum(
            1.0, np.sqrt(0.0015 / freq) + 0.0015 / freq
        )
        keep_prob[0] = 0.0
        n, length = x_np.shape
        batch = 8192
        repeats = 3
        for epoch in range(epochs):
            keep = rng.random(x_np.shape, dtype=np.float32) < keep_prob[x_np]
            lengths = keep.sum(1, dtype=np.int32)
            flat_np = x_np[keep]
            if len(flat_np) < batch:
                break
            ends = np.cumsum(lengths, dtype=np.int32)
            starts = ends - lengths
            flat = torch.as_tensor(flat_np, device=self.device)
            left = torch.as_tensor(
                np.repeat(starts, lengths), device=self.device
            )
            right = torch.as_tensor(
                np.repeat(ends, lengths), device=self.device
            )
            positions = torch.arange(
                len(flat), device=self.device, dtype=torch.int32
            )
            lo = torch.maximum(left, positions - window)
            hi = torch.minimum(right, positions + window + 1)
            eligible = torch.nonzero(
                hi - lo > 1, as_tuple=False
            ).flatten()
            if len(eligible) < batch:
                break
            for repetition in range(repeats):
                order = eligible[
                    torch.randperm(len(eligible), device=self.device)
                ]
                nb = len(order) // batch
                for j in range(nb):
                    idx = order[j * batch:(j + 1) * batch]
                    lower = lo[idx]
                    span = hi[idx] - lower - 1
                    target_idx = lower + (
                        torch.rand(batch, device=self.device) * span
                    ).to(torch.int32)
                    target_idx = target_idx + (
                        target_idx >= idx
                    ).to(torch.int32)
                    p = (
                        epoch + (repetition + j / nb) / repeats
                    ) / epochs
                    opt.param_groups[0]["lr"] = 0.004 * _lr_factor(
                        p, 1.0, 0.06
                    )
                    opt.zero_grad(set_to_none=True)
                    loss = model(
                        flat[idx], flat[target_idx.long()], self.gram_table
                    )
                    loss.backward()
                    opt.step()
                    if j % 160 == 159:
                        self._sync()
                        if self._remaining() < 550:
                            break
                self._sync()
                if self._remaining() < 550:
                    break
            if self._remaining() < 550:
                break
        with torch.no_grad():
            word = (
                model.word.weight.detach() +
                0.40 * model.context.weight.detach()
            )
            sub = model.sub.weight.detach().clone()
            word[0].zero_()
            word[1].zero_()
            sub[0].zero_()
        del opt, model
        return word, sub

    def _train_sequence(
        self, x, y, architecture, pretrained,
        dim, epochs, weight, dropout, lr
    ):
        model = _SequenceNet(
            len(self.vocab.words),
            len(self.vocab.grams) + 1,
            dim, self.vocab.length, architecture,
            pretrained, dropout,
        ).to(self.device)
        embedding_params = list(model.word.parameters()) + list(
            model.sub.parameters()
        )
        embedding_ids = {id(p) for p in embedding_params}
        rest = [
            p for p in model.parameters() if id(p) not in embedding_ids
        ]
        embedding_lr = lr * (0.48 if pretrained is not None else 1.65)
        opt = self._optimizer([
            {"params": embedding_params, "lr": embedding_lr,
             "weight_decay": 0.003},
            {"params": rest, "lr": lr, "weight_decay": 0.025},
        ], lr, 0.025)
        batch = 256
        total = epochs * math.ceil(len(y) / batch)
        step = 0
        average = None
        average_count = 0
        use_amp = self.device.type == "cuda"
        for epoch in range(epochs):
            model.train()
            order = torch.randperm(len(y), device=self.device)
            for idx in order.split(batch):
                factor = _lr_factor(step, total, 0.09)
                opt.param_groups[0]["lr"] = embedding_lr * factor
                opt.param_groups[1]["lr"] = lr * factor
                xb = x[idx]
                grams = self.gram_table[xb.long()]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    logits = model(xb, grams)
                    loss = F.cross_entropy(
                        logits.float(), y[idx], label_smoothing=0.025
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                step += 1
                if step % 128 == 0:
                    self._sync()
                    if self._remaining() < 65:
                        break
            self._sync()
            if epoch >= max(2, epochs // 2):
                with torch.no_grad():
                    if average is None:
                        average = [
                            p.detach().clone() for p in model.parameters()
                        ]
                    else:
                        for a, p in zip(average, model.parameters()):
                            a.lerp_(p.detach(), 1.0 / (average_count + 1))
                    average_count += 1
            if self._remaining() < 65:
                break
        if average is not None:
            with torch.no_grad():
                for p, a in zip(model.parameters(), average):
                    p.copy_(a)
        del opt, average
        model.eval()
        with torch.no_grad():
            result = []
            for xb in x[:2048].split(128):
                result.append(model(xb, self.gram_table[xb.long()]))
            scores = torch.cat(result)
            scale = (
                scores - scores.mean(1, keepdim=True)
            ).square().mean().sqrt().clamp_min(0.25)
            calibration = float(scale)
        self.seq_models.append((model, weight, calibration))

    def fit(self, X_train, y_train, seed):
        self.deadline = time.monotonic() + 4100
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(0).total_memory
            fraction = min(
                0.875, (total_memory - 4.5 * 1024 ** 3) / total_memory
            )
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
        self.bag_models = []
        self.seq_models = []
        texts = [_clean(t) for t in X_train]
        y = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64),
            device=self.device,
        )

        self.sparse = _SparseFeatures()
        sparse_np = self.sparse.fit_transform(texts)
        sparse_x = torch.as_tensor(sparse_np, device=self.device)
        del sparse_np
        self.idf = torch.as_tensor(
            self.sparse.idf, device=self.device
        )
        self._train_bag(
            sparse_x, y,
            (0, 0.60, 0.35, 1.0, 0.075, 15, 1.05),
        )
        if self._remaining() > 350:
            self._train_bag(
                sparse_x, y,
                (64, 0.52, 0.48, 1.0, 0.009, 9, 1.10),
            )
        if self._remaining() > 550:
            self._train_bag(
                sparse_x, y,
                (48, 0.33, 0.42, 0.60, 0.007, 9, 0.85),
            )
        del sparse_x
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        if self._remaining() > 280:
            self.vocab = _Vocabulary(texts)
            sequence_np, _ = self.vocab.encode(texts)
            x = torch.as_tensor(sequence_np, device=self.device)
            self.gram_table = torch.as_tensor(
                self.vocab.table, device=self.device
            )
            if self._remaining() > 350:
                self._train_sequence(
                    x, y, "112", None, 128, 9,
                    0.90, 0.115, 0.0020,
                )
            if self._remaining() > 650:
                pretrained = self._pretrain(
                    sequence_np, 128, 8, 7, int(seed) + 107
                )
                if self._remaining() > 200:
                    self._train_sequence(
                        x, y, "11a", pretrained, 128, 8,
                        1.20, 0.13, 0.0016,
                    )
                if self._remaining() > 220:
                    self._train_sequence(
                        x, y, "12", pretrained, 128, 8,
                        1.15, 0.10, 0.0018,
                    )
                if self._remaining() > 240:
                    self._train_sequence(
                        x, y, "1aa", pretrained, 128, 8,
                        1.05, 0.15, 0.0014,
                    )
                del pretrained
            if self._remaining() > 750:
                pretrained = self._pretrain(
                    sequence_np, 128, 7, 15, int(seed) + 311
                )
                if self._remaining() > 220:
                    self._train_sequence(
                        x, y, "121", pretrained, 128, 8,
                        1.10, 0.14, 0.0017,
                    )
                if self._remaining() > 240:
                    self._train_sequence(
                        x, y, "1a", pretrained, 128, 8,
                        1.10, 0.11, 0.0015,
                    )
                del pretrained
            del x, sequence_np

        self._sync()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        for model, _, _ in self.bag_models + self.seq_models:
            model.eval()
        if len(X_train):
            self.predict(X_train[:1])
        return self

    @staticmethod
    def _combine(outputs):
        total = 0.0
        logits = None
        probabilities = None
        for score, weight, scale in outputs:
            score = score.float()
            score = (score - score.mean(1, keepdim=True)) / scale
            probability = torch.softmax(score * 2.0, dim=1)
            if logits is None:
                logits = score * weight
                probabilities = probability * weight
            else:
                logits = logits + score * weight
                probabilities = probabilities + probability * weight
            total += weight
        return 0.78 * logits / total + 0.72 * probabilities / total

    @torch.inference_mode()
    def predict(self, X):
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        answers = []
        batch = self.batch_size
        for start in range(0, n, 1024):
            texts = [_clean(t) for t in X[start:start + 1024]]
            size = len(texts)
            sparse_np = self.sparse.transform(texts)
            if self.seq_models:
                seq_np, extra_np = self.vocab.encode(
                    texts, include_oov=True
                )
            for j in range(0, size, batch):
                count = min(batch, size - j)
                sparse_batch = np.zeros(
                    (batch, self.sparse.width), dtype=np.int32
                )
                sparse_batch[:count] = sparse_np[j:j + count]
                sparse_x = torch.as_tensor(
                    sparse_batch, device=self.device
                )
                bag_scores = self._combine([
                    (model(sparse_x), weight, scale)
                    for model, weight, scale in self.bag_models
                ])
                if self.seq_models:
                    seq_batch = np.zeros(
                        (batch, self.vocab.length), dtype=np.int32
                    )
                    seq_batch[:, 0] = 1
                    seq_batch[:count] = seq_np[j:j + count]
                    extra_batch = np.zeros(
                        (batch, self.vocab.length, self.vocab.gram_count),
                        dtype=np.int32,
                    )
                    extra_batch[:count] = extra_np[j:j + count]
                    seq_x = torch.as_tensor(
                        seq_batch, device=self.device
                    )
                    extra = torch.as_tensor(
                        extra_batch, device=self.device
                    )
                    grams = self.gram_table[seq_x.long()] + extra
                    seq_scores = self._combine([
                        (model(seq_x, grams), weight, scale)
                        for model, weight, scale in self.seq_models
                    ])
                    seq_weight = min(
                        0.62, 0.35 + 0.065 * len(self.seq_models)
                    )
                    score = (
                        (1.0 - seq_weight) * bag_scores +
                        seq_weight * seq_scores
                    )
                else:
                    score = bag_scores
                answers.append(score[:count].argmax(dim=1))
        return torch.cat(answers).cpu().numpy().astype(np.int64, copy=False)
