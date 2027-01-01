import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


_TRANSLATION = str.maketrans({
    c: " " for c in '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n\r'
})


def _tokenize(text):
    return str(text).lower().translate(_TRANSLATION).split()


class _LexicalNetwork(nn.Module):
    def __init__(self, size, classes, scores):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            size, 128, mode="sum", include_last_offset=True
        )
        self.linear = nn.EmbeddingBag(
            size, classes, mode="sum", include_last_offset=True
        )
        self.norm = nn.LayerNorm(128)
        self.hidden = nn.Linear(128, 192)
        self.output = nn.Linear(192, classes)
        self.bias = nn.Parameter(torch.zeros(classes))
        nn.init.normal_(self.embedding.weight, std=0.025)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(scores))

    def forward(self, indices, offsets, weights):
        if self.training:
            weights = weights * (
                torch.rand_like(weights) >= 0.12
            ).to(weights.dtype) / 0.88
        h = self.embedding(indices, offsets, per_sample_weights=weights)
        h = F.dropout(F.gelu(self.norm(h)), 0.35, self.training)
        h = F.dropout(F.gelu(self.hidden(h)), 0.35, self.training)
        direct = self.linear(indices, offsets, per_sample_weights=weights)
        return direct + self.output(h) + self.bias


class _ConvolutionalNetwork(nn.Module):
    def __init__(self, size, classes, length):
        super().__init__()
        self.embedding = nn.Embedding(size, 128, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.07)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.convolutions = nn.ModuleList([
            nn.Conv1d(128, 160, k, padding=k // 2)
            for k in (1, 3, 5)
        ])
        self.hidden = nn.Linear(160 * 4 + 128 * 2, 256)
        self.output = nn.Linear(256, classes)
        self.register_buffer(
            "title_mask", torch.arange(length).unsqueeze(0) < 16
        )

    def forward(self, tokens):
        mask = tokens.ne(0)
        if self.training:
            dropped = torch.rand_like(tokens, dtype=torch.float32) < 0.035
            tokens = tokens.masked_fill(dropped & mask, 1)

        embedded = self.embedding(tokens)
        if self.training:
            channels = embedded.new_empty(
                embedded.shape[0], 1, embedded.shape[2]
            ).bernoulli_(0.9).div_(0.9)
            embedded = embedded * channels

        title = mask & self.title_mask
        average = (
            embedded * mask.unsqueeze(-1)
        ).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        title_average = (
            embedded * title.unsqueeze(-1)
        ).sum(1) / title.sum(1, keepdim=True).clamp_min(1)

        pooled = []
        for i, convolution in enumerate(self.convolutions):
            h = F.gelu(convolution(embedded.transpose(1, 2)))
            pooled.append(h.masked_fill(~mask.unsqueeze(1), -1e4).amax(2))
            if i == 1:
                pooled.append(
                    h.masked_fill(~title.unsqueeze(1), -1e4).amax(2)
                )

        h = torch.cat(pooled + [average, title_average], dim=1)
        h = F.dropout(h, 0.45, self.training)
        h = F.dropout(F.gelu(self.hidden(h)), 0.4, self.training)
        return self.output(h)


class Classifier:
    def __init__(self):
        self.max_length = 144
        self.lexical_weight = 0.65

    def _bag(self, matrix):
        return (
            torch.as_tensor(
                matrix.indices.astype(np.int64, copy=False),
                device=self.device,
            ),
            torch.as_tensor(
                matrix.indptr.astype(np.int64, copy=False),
                device=self.device,
            ),
            torch.as_tensor(matrix.data, device=self.device),
        )

    def _encode(self, texts):
        result = np.zeros((len(texts), self.max_length), dtype=np.int64)
        for i, text in enumerate(texts):
            words = _tokenize(text)
            if len(words) > self.max_length:
                words = words[:112] + words[-32:]
            ids = [self.vocab.get(word, 1) for word in words] or [1]
            result[i, :len(ids)] = ids
        return result

    def _lexical_features(self, texts, fit=False):
        if fit:
            words = self.word_vectorizer.fit_transform(texts)
            chars = self.char_vectorizer.fit_transform(texts)
        else:
            words = self.word_vectorizer.transform(texts)
            chars = self.char_vectorizer.transform(texts)
        chars.data *= 0.55
        matrix = sp.hstack((words, chars), format="csr", dtype=np.float32)
        matrix.sort_indices()
        return matrix

    def _forward(self, model, features, rows, lexical):
        if lexical:
            return model(*self._bag(features[rows]))
        indices = torch.as_tensor(
            rows, dtype=torch.long, device=self.device
        )
        return model(features.index_select(0, indices))

    @torch.inference_mode()
    def _probabilities(self, model, features, rows, lexical):
        model.eval()
        result = []
        batch_size = 512 if lexical else 256
        for start in range(0, len(rows), batch_size):
            logits = self._forward(
                model, features, rows[start:start + batch_size], lexical
            )
            result.append(logits.float().softmax(1).cpu().numpy())
        return np.concatenate(result)

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def _optimizer(self, model, rate, decay):
        return torch.optim.AdamW(
            model.parameters(),
            lr=rate,
            weight_decay=decay,
            fused=self.device.type == "cuda",
        )

    def _train(
        self, model, features, labels, training, validation,
        lexical, deadline, epochs, rate,
    ):
        batch_size = 512 if lexical else 256
        optimizer = self._optimizer(
            model, rate, 0.01 if lexical else 0.025
        )
        steps_per_epoch = math.ceil(len(training) / batch_size)
        total_steps = epochs * steps_per_epoch
        warmup = max(1, steps_per_epoch // 2)
        best_loss = float("inf")
        best_state = None
        best_probabilities = None
        stale = 0
        step = 0

        for epoch in range(epochs):
            if time.monotonic() >= deadline:
                break
            model.train()
            rows = self.rng.permutation(training)
            completed = True
            for start in range(0, len(rows), batch_size):
                if time.monotonic() >= deadline:
                    completed = False
                    break
                if step < warmup:
                    scale = 0.2 + 0.8 * (step + 1) / warmup
                else:
                    progress = (step - warmup) / max(1, total_steps - warmup)
                    scale = 0.08 + 0.92 * (
                        1.0 + math.cos(math.pi * progress)
                    ) / 2.0
                for group in optimizer.param_groups:
                    group["lr"] = rate * scale

                selected = rows[start:start + batch_size]
                targets = torch.as_tensor(
                    labels[selected], dtype=torch.long, device=self.device
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self._forward(
                    model, features, selected, lexical
                )
                loss = F.cross_entropy(
                    logits, targets, label_smoothing=0.015
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                step += 1

            probabilities = self._probabilities(
                model, features, validation, lexical
            )
            loss = float(-np.log(
                probabilities[
                    np.arange(len(validation)), labels[validation]
                ].clip(1e-8, 1.0)
            ).mean())
            if loss < best_loss - 0.00015:
                best_loss = loss
                best_state = self._snapshot(model)
                best_probabilities = probabilities
                stale = 0
            else:
                stale += 1
            if stale >= 3 or not completed:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return best_probabilities

    def _finish(self, model, features, labels, lexical, deadline, rate):
        if time.monotonic() >= deadline:
            return
        optimizer = self._optimizer(model, rate, 0.015)
        batch_size = 512 if lexical else 256
        rows = self.rng.permutation(len(labels))
        model.train()
        for start in range(0, len(rows), batch_size):
            if time.monotonic() >= deadline:
                break
            selected = rows[start:start + batch_size]
            targets = torch.as_tensor(
                labels[selected], dtype=torch.long, device=self.device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = self._forward(model, features, selected, lexical)
            F.cross_entropy(
                logits, targets, label_smoothing=0.015
            ).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            total = torch.cuda.get_device_properties(self.device).total_memory
            limit = min(36 * 1024 ** 3, total - 4 * 1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(
                limit / total, self.device
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        if (
            texts.ndim != 1 or labels.ndim != 1
            or len(texts) != len(labels) or not len(labels)
        ):
            raise ValueError("Expected nonempty, equally sized 1D inputs.")
        self.n_classes = int(labels.max()) + 1
        rows = np.arange(len(labels), dtype=np.int64)
        training, validation = train_test_split(
            rows,
            test_size=min(6000, max(self.n_classes, len(labels) // 12)),
            stratify=labels,
            random_state=seed,
        )

        self.word_vectorizer = TfidfVectorizer(
            tokenizer=_tokenize,
            token_pattern=None,
            preprocessor=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=220000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=4,
            max_df=0.98,
            max_features=100000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        lexical_features = self._lexical_features(texts, fit=True)

        counts = np.empty(
            (self.n_classes, lexical_features.shape[1]),
            dtype=np.float32,
        )
        for label in range(self.n_classes):
            selected = training[labels[training] == label]
            counts[label] = np.asarray(
                lexical_features[selected].sum(axis=0)
            ).ravel()
        totals = counts.sum(axis=0)
        scores = np.empty(
            (lexical_features.shape[1], self.n_classes),
            dtype=np.float32,
        )
        for label in range(self.n_classes):
            positive = counts[label] + 0.5
            negative = totals - counts[label] + 0.5
            positive /= positive.sum()
            negative /= negative.sum()
            scores[:, label] = 0.1 * np.log(positive / negative)

        self.lexical = _LexicalNetwork(
            lexical_features.shape[1], self.n_classes, scores
        ).to(self.device)
        del counts, totals, scores

        lexical_probabilities = self._train(
            self.lexical, lexical_features, labels,
            training, validation, True,
            started + 1550, 18, 0.0015,
        )

        vocabulary_counts = Counter()
        for text in texts:
            vocabulary_counts.update(_tokenize(text))
        self.vocab = {
            word: i + 2
            for i, (word, count) in enumerate(
                item for item in vocabulary_counts.most_common(80000)
                if item[1] >= 2
            )
        }
        del vocabulary_counts
        word_features = torch.as_tensor(
            self._encode(texts), dtype=torch.long, device=self.device
        )
        self.convolutional = _ConvolutionalNetwork(
            len(self.vocab) + 2, self.n_classes, self.max_length
        ).to(self.device)

        with torch.no_grad():
            pairs = [
                (self.word_vectorizer.vocabulary_[word], destination)
                for word, destination in self.vocab.items()
                if word in self.word_vectorizer.vocabulary_
            ]
            if pairs:
                source, destination = zip(*pairs)
                source = torch.tensor(
                    source, dtype=torch.long, device=self.device
                )
                destination = torch.tensor(
                    destination, dtype=torch.long, device=self.device
                )
                learned = self.lexical.embedding.weight.index_select(0, source)
                learned = learned / learned.square().mean(
                    1, keepdim=True
                ).sqrt().clamp_min(1e-6) * 0.07
                self.convolutional.embedding.weight.index_copy_(
                    0, destination, learned
                )
                del source, destination, learned
            del pairs

        convolutional_probabilities = self._train(
            self.convolutional, word_features, labels,
            training, validation, False,
            started + 3770, 18, 0.0012,
        )

        if (
            lexical_probabilities is not None
            and convolutional_probabilities is not None
        ):
            candidates = []
            target = labels[validation]
            for weight in np.linspace(0.0, 1.0, 21):
                probabilities = (
                    weight * lexical_probabilities
                    + (1.0 - weight) * convolutional_probabilities
                )
                accuracy = float(
                    np.mean(probabilities.argmax(1) == target)
                )
                loss = float(-np.log(
                    probabilities[
                        np.arange(len(target)), target
                    ].clip(1e-8, 1.0)
                ).mean())
                candidates.append((accuracy, -loss, float(weight)))
            self.lexical_weight = max(candidates)[2]
        elif lexical_probabilities is not None:
            self.lexical_weight = 1.0
        elif convolutional_probabilities is not None:
            self.lexical_weight = 0.0
        else:
            self.lexical_weight = 1.0

        if self.lexical_weight > 0.0:
            self._finish(
                self.lexical, lexical_features, labels, True,
                min(started + 3970, time.monotonic() + 180),
                0.00012,
            )
        if self.lexical_weight < 1.0:
            self._finish(
                self.convolutional, word_features, labels, False,
                started + 4140, 0.0001,
            )

        self.lexical.eval()
        self.convolutional.eval()
        del lexical_features, word_features
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        texts = np.asarray(X, dtype=object)
        if texts.ndim != 1:
            raise ValueError("Expected a one-dimensional array of strings.")
        result = np.empty(len(texts), dtype=np.int64)
        self.lexical.eval()
        self.convolutional.eval()

        for index, text in enumerate(texts):
            probabilities = None
            if self.lexical_weight > 0.0:
                features = self._lexical_features([text])
                logits = self.lexical(*self._bag(features))
                probabilities = (
                    self.lexical_weight * logits.softmax(dim=1)
                )
            if self.lexical_weight < 1.0:
                tokens = torch.as_tensor(
                    self._encode([text]),
                    dtype=torch.long,
                    device=self.device,
                )
                logits = self.convolutional(tokens)
                contribution = (
                    (1.0 - self.lexical_weight) * logits.softmax(dim=1)
                )
                probabilities = (
                    contribution if probabilities is None
                    else probabilities + contribution
                )
            result[index] = int(probabilities.argmax(dim=1).item())
        return result
