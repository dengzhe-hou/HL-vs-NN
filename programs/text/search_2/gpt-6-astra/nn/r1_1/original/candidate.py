import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _NewsNetwork(nn.Module):
    def __init__(self, vocabulary_size, ngram_size, classes):
        super().__init__()
        self.words = nn.Embedding(vocabulary_size, 160, padding_idx=0)
        self.ngrams = nn.EmbeddingBag(
            ngram_size, 96, mode="mean", padding_idx=0
        )
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(160, 128, 3, padding=1),
                nn.Conv1d(160, 128, 5, padding=2),
            ]
        )
        self.embedding_dropout = nn.Dropout(0.15)
        self.features_norm = nn.LayerNorm(928)
        self.head = nn.Sequential(
            nn.Dropout(0.40),
            nn.Linear(928, 256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, classes),
        )
        self.bag_head = nn.Linear(256, classes)

        nn.init.normal_(self.words.weight, std=0.08)
        nn.init.normal_(self.ngrams.weight, std=0.05)
        with torch.no_grad():
            self.words.weight[0].zero_()
            self.ngrams.weight[0].zero_()

    def forward(self, tokens, ngrams):
        valid = tokens.ne(0)
        mask = valid.unsqueeze(-1)
        embedded = self.words(tokens)
        denominator = valid.sum(1, keepdim=True).clamp_min(1)
        mean_words = (embedded * mask).sum(1) / denominator
        title_mask = mask[:, :20]
        title_mean = (
            (embedded[:, :20] * title_mask).sum(1)
            / title_mask.sum(1).clamp_min(1)
        )

        convolution_input = self.embedding_dropout(embedded).transpose(1, 2)
        convolution_mask = valid.unsqueeze(1)
        pooled = []
        for convolution in self.convolutions:
            features = F.gelu(convolution(convolution_input))
            maximum = features.masked_fill(~convolution_mask, -1e4).amax(2)
            average = (
                (features * convolution_mask).sum(2) / denominator
            )
            pooled.extend((maximum, average))

        bag = self.ngrams(ngrams)
        combined = torch.cat(
            [mean_words, title_mean, bag] + pooled, dim=1
        )
        logits = self.head(self.features_norm(combined))
        return logits + self.bag_head(torch.cat([mean_words, bag], dim=1))


class Classifier:
    def __init__(self):
        self.max_length = 160
        self.max_ngrams = 317
        self.word_limit = 65000
        self.ngram_limit = 320000
        punctuation = '.,!?;:()[]{}<>"\\/|=+*~`^'
        self.translation = str.maketrans(
            {character: " " for character in punctuation}
        )

    def _tokenize(self, text):
        text = str(text).lower()
        text = (
            text.replace("&amp;", " & ")
            .replace("&quot;", " ")
            .replace("&#39;", "'")
            .replace("&lt;", " ")
            .replace("&gt;", " ")
        )
        return text.translate(self.translation).split()[:self.max_length]

    def _ngram_keys(self, ids):
        base = self.key_base
        offset = self.trigram_offset
        length = len(ids)
        for position in range(length - 1):
            first = ids[position]
            second = ids[position + 1]
            if first > 1 and second > 1:
                yield first * base + second
        for position in range(length - 2):
            first = ids[position]
            second = ids[position + 1]
            third = ids[position + 2]
            if first > 1 and second > 1 and third > 1:
                yield offset + (first * base + second) * base + third

    def _make_features(self, texts):
        count = len(texts)
        words = np.zeros((count, self.max_length), dtype=np.int32)
        ngrams = np.zeros((count, self.max_ngrams), dtype=np.int32)
        word_lookup = self.vocabulary.get
        ngram_lookup = self.ngram_vocabulary.get
        for row, text in enumerate(texts):
            ids = [word_lookup(word, 1) for word in self._tokenize(text)]
            if not ids:
                ids = [1]
            words[row, :len(ids)] = ids
            position = 0
            for key in self._ngram_keys(ids):
                index = ngram_lookup(key)
                if index is not None:
                    ngrams[row, position] = index
                    position += 1
        return words, ngrams

    def _build_features(self, texts):
        word_counts = Counter()
        for text in texts:
            word_counts.update(self._tokenize(text))
        self.vocabulary = {
            word: index + 2
            for index, (word, count) in enumerate(
                (
                    item
                    for item in word_counts.most_common(self.word_limit)
                    if item[1] >= 2
                )
            )
        }
        del word_counts

        self.key_base = len(self.vocabulary) + 2
        self.trigram_offset = self.key_base * self.key_base
        words = np.zeros(
            (len(texts), self.max_length), dtype=np.int32
        )
        lengths = np.empty(len(texts), dtype=np.int32)
        ngram_counts = Counter()
        lookup = self.vocabulary.get

        for row, text in enumerate(texts):
            ids = [lookup(word, 1) for word in self._tokenize(text)]
            if not ids:
                ids = [1]
            words[row, :len(ids)] = ids
            lengths[row] = len(ids)
            ngram_counts.update(self._ngram_keys(ids))

        selected = (
            item
            for item in ngram_counts.most_common(self.ngram_limit)
            if item[1] >= 2
        )
        self.ngram_vocabulary = {
            key: index + 1 for index, (key, count) in enumerate(selected)
        }
        del ngram_counts

        ngrams = np.zeros(
            (len(texts), self.max_ngrams), dtype=np.int32
        )
        lookup = self.ngram_vocabulary.get
        for row in range(len(texts)):
            ids = words[row, :int(lengths[row])].tolist()
            position = 0
            for key in self._ngram_keys(ids):
                index = lookup(key)
                if index is not None:
                    ngrams[row, position] = index
                    position += 1

        return words, ngrams

    def _optimizer(self, learning_rate):
        embeddings = [
            self.model.words.weight,
            self.model.ngrams.weight,
        ]
        embedding_ids = {id(parameter) for parameter in embeddings}
        remaining = [
            parameter
            for parameter in self.model.parameters()
            if id(parameter) not in embedding_ids
        ]
        return torch.optim.AdamW(
            [
                {"params": embeddings, "weight_decay": 0.0},
                {"params": remaining, "weight_decay": 0.01},
            ],
            lr=learning_rate,
            foreach=False,
        )

    @torch.inference_mode()
    def _validate(self, words, ngrams, labels, indices):
        self.model.eval()
        correct = 0
        total_loss = 0.0
        for batch in indices.split(384):
            logits = self.model(words[batch], ngrams[batch])
            correct += int(
                logits.argmax(1).eq(labels[batch]).sum().item()
            )
            total_loss += float(
                F.cross_entropy(
                    logits, labels[batch], reduction="sum"
                ).item()
            )
        return correct / len(indices), total_loss / len(indices)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4120.0

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        labels_array = np.asarray(y_train, dtype=np.int64)
        if len(labels_array) == 0:
            raise ValueError("Training data must contain at least one sample.")
        if len(X_train) != len(labels_array):
            raise ValueError("Training texts and labels must have equal lengths.")

        classes = int(labels_array.max()) + 1
        word_array, ngram_array = self._build_features(X_train)
        words = torch.from_numpy(word_array).to(self.device)
        ngrams = torch.from_numpy(ngram_array).to(self.device)
        labels = torch.from_numpy(labels_array.copy()).to(self.device)
        del word_array, ngram_array

        training_parts = []
        validation_parts = []
        for label in np.unique(labels_array):
            indices = np.flatnonzero(labels_array == label)
            rng.shuffle(indices)
            validation_count = (
                max(1, int(round(len(indices) * 0.045)))
                if len(indices) >= 20
                else 0
            )
            validation_parts.append(indices[:validation_count])
            training_parts.append(indices[validation_count:])

        training_array = np.concatenate(training_parts)
        validation_array = np.concatenate(validation_parts)
        training_indices = torch.as_tensor(
            training_array, dtype=torch.long, device=self.device
        )
        validation_indices = torch.as_tensor(
            validation_array, dtype=torch.long, device=self.device
        )

        self.model = _NewsNetwork(
            len(self.vocabulary) + 2,
            len(self.ngram_vocabulary) + 1,
            classes,
        ).to(self.device)

        optimizer = self._optimizer(0.002)
        batch_size = 256 if self.device.type == "cuda" else 64
        epochs = 20
        batches_per_epoch = max(
            1, math.ceil(len(training_indices) / batch_size)
        )
        total_steps = epochs * batches_per_epoch
        warmup_steps = max(1, batches_per_epoch)
        best_accuracy = -1.0
        best_loss = float("inf")
        best_state = None
        stale_epochs = 0
        step = 0
        expired = False

        for epoch in range(epochs):
            if time.monotonic() >= deadline - 90:
                break
            self.model.train()
            order = training_indices[
                torch.randperm(len(training_indices), device=self.device)
            ]
            completed = True

            for batch in order.split(batch_size):
                if step % 16 == 0 and time.monotonic() >= deadline - 75:
                    expired = True
                    completed = False
                    break

                if step < warmup_steps:
                    learning_rate = 0.002 * (
                        0.15 + 0.85 * (step + 1) / warmup_steps
                    )
                else:
                    progress = (
                        (step - warmup_steps)
                        / max(1, total_steps - warmup_steps)
                    )
                    learning_rate = 0.00012 + 0.00188 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                optimizer.zero_grad(set_to_none=True)
                logits = self.model(words[batch], ngrams[batch])
                loss = F.cross_entropy(
                    logits, labels[batch], label_smoothing=0.025
                )
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                step += 1

            if len(validation_indices):
                accuracy, validation_loss = self._validate(
                    words, ngrams, labels, validation_indices
                )
                improved = (
                    accuracy > best_accuracy
                    or (
                        accuracy == best_accuracy
                        and validation_loss < best_loss
                    )
                )
                if improved:
                    best_accuracy = accuracy
                    best_loss = validation_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.model.state_dict().items()
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1
            if expired or not completed:
                break
            if epoch >= 7 and stale_epochs >= 4:
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            del best_state
        del optimizer

        if (
            len(validation_indices)
            and step > 0
            and time.monotonic() < deadline - 150
        ):
            optimizer = self._optimizer(0.00018)
            refinement_steps = max(
                1, 2 * math.ceil(len(labels) / batch_size)
            )
            refinement_step = 0
            for epoch in range(2):
                self.model.train()
                order = torch.randperm(len(labels), device=self.device)
                for batch in order.split(batch_size):
                    if (
                        refinement_step % 16 == 0
                        and time.monotonic() >= deadline - 30
                    ):
                        expired = True
                        break
                    progress = refinement_step / refinement_steps
                    learning_rate = 0.00004 + 0.00014 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate
                    optimizer.zero_grad(set_to_none=True)
                    logits = self.model(words[batch], ngrams[batch])
                    loss = F.cross_entropy(
                        logits, labels[batch], label_smoothing=0.025
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                    optimizer.step()
                    refinement_step += 1
                if expired:
                    break
            del optimizer

        self.model.eval()
        for parameter in self.model.parameters():
            parameter.grad = None
        del words, ngrams, labels, training_indices, validation_indices
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        self.model.eval()
        predictions = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 256):
            stop = min(start + 256, len(X))
            word_array, ngram_array = self._make_features(X[start:stop])
            words = torch.from_numpy(word_array).to(self.device)
            ngrams = torch.from_numpy(ngram_array).to(self.device)
            logits = self.model(words, ngrams)
            predictions[start:stop] = logits.argmax(1).cpu().numpy()
        return predictions
