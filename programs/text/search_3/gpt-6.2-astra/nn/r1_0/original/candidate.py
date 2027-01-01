import math
import time
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from torch import nn
from torch.nn import functional as F


_tokenize = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_tokenizer()
_translation = str.maketrans({
    "\\": " ", "_": " ", "&": " ", "\u2019": "'", "\u2018": "'",
})


def _words(text):
    text = text.lower().replace("&amp;", " and ").replace("&quot;", " ")
    text = text.replace("&#39;", "'").replace("&lt;", " ").replace("&gt;", " ")
    return _tokenize(text.translate(_translation))[:128] or ["<empty>"]


def _lexical_features(words):
    yield from words
    for left, right in zip(words, words[1:]):
        yield left + "|" + right
    for word in words[:8]:
        yield "t:" + word
    for word in words:
        if len(word) >= 5:
            yield "p:" + word[:4]
            yield "s:" + word[-4:]
        if len(word) >= 7:
            yield "p:" + word[:6]


def _parts(word):
    if word.isdecimal():
        return ("#num", "n" + str(min(len(word), 6)), word[:2], word[-2:])
    return (word[:3], word[:5], word[-3:], word[-5:])


class _ContextNet(nn.Module):
    def __init__(self, sizes, width, dilation):
        super().__init__()
        self.word = nn.Embedding(sizes[0], width, padding_idx=0)
        self.pieces = nn.ModuleList(
            nn.Embedding(size, 32, padding_idx=0) for size in sizes[1:]
        )
        self.combine = nn.Linear(width + 128, width)
        self.position = nn.Embedding(80, width)
        self.register_buffer("positions", torch.arange(80))
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in dilation
        )
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in dilation)
        self.attention = nn.Linear(width, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(width * 4),
            nn.Dropout(0.35),
            nn.Linear(width * 4, width),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(width, 4),
        )
        nn.init.normal_(self.position.weight, std=0.04)

    def forward(self, x):
        word_ids = x[:, :, 0]
        mask = word_ids.ne(0)
        if self.training:
            dropped = torch.rand(word_ids.shape, device=x.device) < 0.10
            word_ids = word_ids.masked_fill(dropped & mask, 1)
        vectors = [self.word(word_ids)]
        for col, emb in enumerate(self.pieces, 1):
            vectors.append(emb(x[:, :, col]))
        h = self.combine(torch.cat(vectors, dim=-1)) + self.position(self.positions)
        h = h * mask.unsqueeze(-1)
        for conv, norm in zip(self.convs, self.norms):
            residual = conv(h.transpose(1, 2)).transpose(1, 2)
            h = norm(h + F.dropout(F.gelu(residual), 0.16, self.training))
            h = h * mask.unsqueeze(-1)
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, -10000)
        attended = (h * scores.softmax(1).unsqueeze(-1)).sum(1)
        peak = h.masked_fill(~mask.unsqueeze(-1), -10000).amax(1)
        mean = h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        title = h[:, :10].sum(1) / mask[:, :10].sum(1, keepdim=True).clamp_min(1)
        return self.classifier(torch.cat((peak, attended, mean, title), dim=1))


class Classifier:
    def _encode(self, documents):
        data = np.zeros((len(documents), 80, 5), dtype=np.int32)
        for i, words in enumerate(documents):
            selected = words[:80]
            data[i, :len(selected)] = [self.encode_word(w) for w in selected]
        return data

    def _train_lexical(self, documents, labels, seed):
        self.vectorizer = CountVectorizer(
            analyzer=_lexical_features, min_df=2, binary=True, dtype=np.float32
        )
        matrix = self.vectorizer.fit_transform(documents).tocsr()
        matrix.sort_indices()
        n, v = matrix.shape
        total = np.asarray(matrix.sum(axis=0)).ravel()
        ratios = np.empty((v, 4), dtype=np.float32)
        for c in range(4):
            selected = labels == c
            pos = np.asarray(matrix[selected].sum(axis=0)).ravel()
            neg = total - pos
            ratios[:, c] = np.log(
                ((pos + 0.5) / (selected.sum() + 1.0))
                / ((neg + 0.5) / (n - selected.sum() + 1.0))
            )
        scale = torch.tensor(np.abs(ratios) + 0.35, device=self.device)
        weights = nn.Parameter(torch.tensor(0.045 * ratios, device=self.device))
        bias = nn.Parameter(torch.zeros(4, device=self.device))
        optimizer = torch.optim.AdamW([weights, bias], lr=0.009, weight_decay=0.08)
        rng = np.random.default_rng(seed)
        y = torch.as_tensor(labels, device=self.device)
        average = torch.zeros_like(weights)
        average_bias = torch.zeros_like(bias)
        snapshots = 0
        for epoch in range(10):
            optimizer.param_groups[0]["lr"] = 0.001 + 0.008 * (
                1 + math.cos(math.pi * epoch / 10)
            ) / 2
            for rows in np.array_split(rng.permutation(n), max(1, math.ceil(n / 512))):
                batch = matrix[rows]
                ids = torch.as_tensor(batch.indices, device=self.device)
                offsets = torch.as_tensor(batch.indptr[:-1], device=self.device)
                keep = (torch.rand(ids.shape, device=self.device) >= 0.22).float() / 0.78
                logits = F.embedding_bag(
                    ids, weights * scale, offsets, mode="sum", per_sample_weights=keep
                ) + bias
                target = y[torch.as_tensor(rows, device=self.device)]
                loss = F.cross_entropy(logits, target, label_smoothing=0.035)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            if epoch >= 4:
                average.add_(weights.detach())
                average_bias.add_(bias.detach())
                snapshots += 1
        self.lex_weights = ((average / snapshots) * scale).cpu().numpy()
        self.lex_bias = (average_bias / snapshots).cpu().numpy()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        documents = [_words(t) for t in X_train]
        labels = np.asarray(y_train, dtype=np.int64)
        self._train_lexical(documents, labels, seed)
        counts = Counter(w for words in documents for w in words[:80])
        word_vocab = {w: i for i, (w, _) in enumerate(counts.most_common(110000), 2)}
        piece_counts = [Counter() for _ in range(4)]
        for word, count in counts.items():
            for counter, part in zip(piece_counts, _parts(word)):
                counter[part] += count
        vocabs = [
            {part: i for i, (part, _) in enumerate(counter.most_common(45000), 2)}
            for counter in piece_counts
        ]

        @lru_cache(maxsize=140000)
        def encode_word(word):
            return (word_vocab.get(word, 1),) + tuple(
                vocab.get(part, 1) for vocab, part in zip(vocabs, _parts(word))
            )

        self.encode_word = encode_word
        sizes = [len(v) + 2 for v in [word_vocab] + vocabs]
        data = torch.as_tensor(self._encode(documents), device=self.device)
        del documents, counts, piece_counts
        targets = torch.as_tensor(labels, device=self.device)
        self.models = []
        for member, dilation in enumerate(((1, 1, 2), (1, 2, 3))):
            elapsed = time.monotonic() - started
            if member and elapsed >= 3870:
                break
            model = _ContextNet(sizes, 128, dilation).to(self.device)
            embeddings = [model.word.weight] + [e.weight for e in model.pieces]
            embedding_ids = {id(p) for p in embeddings}
            dense = [p for p in model.parameters() if id(p) not in embedding_ids]
            optimizer = torch.optim.AdamW(
                [{"params": embeddings, "lr": 0.008, "weight_decay": 0.003},
                 {"params": dense, "lr": 0.0014, "weight_decay": 0.025}],
                fused=self.device.type == "cuda",
            )
            deadline = started + (elapsed + (4050 - elapsed) * 0.51 if member == 0 else 4050)
            epoch_time = 0
            for epoch in range(18):
                epoch_start = time.monotonic()
                if epoch and epoch_start + epoch_time * 1.05 > deadline:
                    break
                factor = 0.12 + 0.88 * (1 + math.cos(math.pi * epoch / 18)) / 2
                optimizer.param_groups[0]["lr"] = 0.008 * factor
                optimizer.param_groups[1]["lr"] = 0.0014 * factor
                for step, indices in enumerate(
                    torch.randperm(len(labels), device=self.device).split(192)
                ):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(
                        device_type=self.device.type, dtype=torch.bfloat16,
                        enabled=self.device.type == "cuda",
                    ):
                        logits = model(data[indices])
                        loss = F.cross_entropy(logits, targets[indices], label_smoothing=0.055)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()
                    if step % 40 == 39 and time.monotonic() >= deadline:
                        break
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                epoch_time = time.monotonic() - epoch_start
            self.models.append(model.eval())
            del optimizer
        return self

    @torch.inference_mode()
    def predict(self, X):
        answer = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            documents = [_words(t) for t in X[start:start + 256]]
            matrix = self.vectorizer.transform(documents)
            matrix.sort_indices()
            lexical = matrix @ self.lex_weights + self.lex_bias
            encoded = torch.as_tensor(self._encode(documents), device=self.device)
            for i in range(len(documents)):
                single = encoded[i:i + 1]
                scores = sum(model(single) for model in self.models)
                contextual = scores[0].cpu().numpy() / len(self.models)
                answer[start + i] = np.argmax(0.53 * contextual + 0.47 * lexical[i])
        return answer
