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


_TRANSLATION = str.maketrans(
    {c: " " for c in '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n\r'}
)


def _clean(text):
    return (
        str(text).lower()
        .replace("&quot;", " ")
        .replace("&amp;", " and ")
        .replace("&#39;", "'")
        .replace("&lt;", " ")
        .replace("&gt;", " ")
        .replace("\\", " ")
    )


def _tokenize(text):
    return _clean(text).translate(_TRANSLATION).split()


class _LexicalNetwork(nn.Module):
    def __init__(self, n_features, n_classes, initial_scores):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, 128, mode="sum", include_last_offset=True
        )
        self.linear = nn.EmbeddingBag(
            n_features, n_classes, mode="sum", include_last_offset=True
        )
        self.norm = nn.LayerNorm(128)
        self.hidden = nn.Linear(128, 192)
        self.output = nn.Linear(192, n_classes)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.dropout = nn.Dropout(0.35)
        nn.init.normal_(self.embedding.weight, std=0.025)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(initial_scores))

    def forward(self, indices, offsets, weights):
        if self.training:
            weights = weights * (
                torch.rand_like(weights) >= 0.12
            ).to(weights.dtype) / 0.88
        h = self.embedding(indices, offsets, per_sample_weights=weights)
        h = self.dropout(F.gelu(self.norm(h)))
        h = self.dropout(F.gelu(self.hidden(h)))
        direct = self.linear(indices, offsets, per_sample_weights=weights)
        return direct + self.output(h) + self.bias


class _ConvolutionalNetwork(nn.Module):
    def __init__(self, vocabulary_size, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 128, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.07)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(128, 160, k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.hidden = nn.Linear(160 * 6 + 256, 256)
        self.norm = nn.LayerNorm(256)
        self.output = nn.Linear(256, n_classes)
        self.dropout = nn.Dropout(0.4)

    def forward(self, tokens):
        mask = tokens.ne(0)
        if self.training:
            dropped = torch.rand(tokens.shape, device=tokens.device) < 0.035
            tokens = tokens.masked_fill(dropped & mask, 1)

        embedded = self.embedding(tokens)
        if self.training:
            channel_mask = embedded.new_empty(
                embedded.shape[0], 1, embedded.shape[2]
            ).bernoulli_(0.9).div_(0.9)
            embedded = embedded * channel_mask

        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1)
        average = (
            embedded * mask.unsqueeze(-1)
        ).sum(dim=1) / denominator

        prefix_mask = mask[:, :24]
        prefix = (
            embedded[:, :24] * prefix_mask.unsqueeze(-1)
        ).sum(dim=1) / prefix_mask.sum(dim=1, keepdim=True).clamp_min(1)

        channels = embedded.transpose(1, 2)
        channel_mask = mask.unsqueeze(1)
        pooled = [average, prefix]
        for convolution in self.convolutions:
            h = F.gelu(convolution(channels))
            pooled.append(h.masked_fill(~channel_mask, -1e4).amax(dim=2))
            pooled.append(
                h.masked_fill(~channel_mask, 0).sum(dim=2) / denominator
            )

        h = self.dropout(torch.cat(pooled, dim=1))
        h = self.dropout(F.gelu(self.norm(self.hidden(h))))
        return self.output(h)


class Classifier:
    def __init__(self):
        self.max_length = 160
        self.lexical_weight = 0.65

    def _bag_inputs(self, matrix):
        return (
            torch.as_tensor(
                matrix.indices.astype(np.int64, copy=False),
                device=self.device,
            ),
            torch.as_tensor(
                matrix.indptr.astype(np.int64, copy=False),
                device=self.device,
            ),
            torch.as_tensor(
                matrix.data.astype(np.float32, copy=False),
                device=self.device,
            ),
        )

    def _lexical_features(self, texts, fit=False):
        if fit:
            word = self.vectorizer.fit_transform(texts)
            char = self.char_vectorizer.fit_transform(texts)
        else:
            word = self.vectorizer.transform(texts)
            char = self.char_vectorizer.transform(texts)
        char.data *= 0.45
        matrix = sp.hstack((word, char), format="csr", dtype=np.float32)
        matrix.sort_indices()
        return matrix

    def _encode_words(self, texts):
        result = np.zeros((len(texts), self.max_length), dtype=np.int64)
        for i, text in enumerate(texts):
            words = _tokenize(text)
            if len(words) > self.max_length:
                words = words[:128] + words[-32:]
            ids = [self.vocab.get(word, 1) for word in words] or [1]
            result[i, :len(ids)] = ids
        return result

    @staticmethod
    def _snapshot(model):
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }

    def _forward_rows(self, model, features, rows, lexical):
        if lexical:
            return model(*self._bag_inputs(features[rows]))
        row_tensor = torch.as_tensor(
            rows, dtype=torch.long, device=self.device
        )
        return model(features.index_select(0, row_tensor))

    @torch.inference_mode()
    def _validation_probabilities(self, model, features, rows, lexical):
        model.eval()
        outputs = []
        batch_size = 512 if lexical else 256
        for start in range(0, len(rows), batch_size):
            logits = self._forward_rows(
                model, features, rows[start:start + batch_size], lexical
            )
            outputs.append(logits.float().softmax(dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def _train_model(
        self, model, features, labels, train_rows, valid_rows,
        lexical, deadline, max_epochs, learning_rate
    ):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01 if lexical else 0.025,
        )
        batch_size = 512 if lexical else 256
        steps_per_epoch = math.ceil(len(train_rows) / batch_size)
        total_steps = max_epochs * steps_per_epoch
        warmup_steps = max(1, steps_per_epoch // 2)
        best_loss = float("inf")
        best_state = None
        best_probabilities = None
        patience = 0
        step = 0

        for epoch in range(max_epochs):
            if time.monotonic() >= deadline - 12:
                break
            model.train()
            shuffled = self.rng.permutation(train_rows)
            completed = True

            for start in range(0, len(shuffled), batch_size):
                if time.monotonic() >= deadline - 12:
                    completed = False
                    break

                rows = shuffled[start:start + batch_size]
                if step < warmup_steps:
                    factor = 0.2 + 0.8 * (step + 1) / warmup_steps
                else:
                    progress = (step - warmup_steps) / max(
                        1, total_steps - warmup_steps
                    )
                    factor = 0.15 + 0.85 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate * factor

                targets = torch.as_tensor(
                    labels[rows], dtype=torch.long, device=self.device
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda" and not lexical,
                ):
                    logits = self._forward_rows(
                        model, features, rows, lexical
                    )
                    loss = F.cross_entropy(
                        logits, targets, label_smoothing=0.015
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                step += 1

            probabilities = self._validation_probabilities(
                model, features, valid_rows, lexical
            )
            validation_loss = -np.log(
                probabilities[
                    np.arange(len(valid_rows)), labels[valid_rows]
                ].clip(1e-8, 1.0)
            ).mean()

            if validation_loss < best_loss - 0.00015:
                best_loss = float(validation_loss)
                best_state = self._snapshot(model)
                best_probabilities = probabilities
                patience = 0
            else:
                patience += 1

            if patience >= 3 or not completed:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return best_probabilities

    def _finish_training(
        self, model, features, labels, lexical, deadline, learning_rate
    ):
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=0.015
        )
        batch_size = 512 if lexical else 256
        for epoch in range(2):
            if time.monotonic() >= deadline:
                break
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
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda" and not lexical,
                ):
                    logits = self._forward_rows(
                        model, features, selected, lexical
                    )
                    loss = F.cross_entropy(
                        logits, targets, label_smoothing=0.015
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
        model.eval()

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            device_index = torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(
                device_index
            ).total_memory
            allowed_memory = min(
                36 * 1024 ** 3, total_memory - 4 * 1024 ** 3
            )
            torch.cuda.set_per_process_memory_fraction(
                allowed_memory / total_memory, device=device_index
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        texts = np.asarray(X_train, dtype=object)
        labels = np.asarray(y_train, dtype=np.int64)
        if texts.ndim != 1 or labels.ndim != 1 or len(texts) != len(labels):
            raise ValueError("Expected equally sized one-dimensional inputs.")
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")

        self.n_classes = int(labels.max()) + 1
        all_rows = np.arange(len(labels), dtype=np.int64)
        train_rows, valid_rows = train_test_split(
            all_rows,
            test_size=min(6000, max(self.n_classes, len(labels) // 12)),
            random_state=seed,
            stratify=labels,
        )

        self.vectorizer = TfidfVectorizer(
            tokenizer=_tokenize,
            token_pattern=None,
            preprocessor=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=240000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            preprocessor=_clean,
            lowercase=False,
            ngram_range=(3, 5),
            min_df=4,
            max_df=0.99,
            max_features=60000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        lexical_features = self._lexical_features(texts, fit=True)

        feature_count = lexical_features.shape[1]
        class_counts = np.empty(
            (self.n_classes, feature_count), dtype=np.float32
        )
        for label in range(self.n_classes):
            rows = train_rows[labels[train_rows] == label]
            class_counts[label] = np.asarray(
                lexical_features[rows].sum(axis=0)
            ).ravel()
        total_counts = class_counts.sum(axis=0)
        initial_scores = np.empty(
            (feature_count, self.n_classes), dtype=np.float32
        )
        for label in range(self.n_classes):
            positive = class_counts[label] + 0.5
            negative = total_counts - class_counts[label] + 0.5
            positive /= positive.sum()
            negative /= negative.sum()
            initial_scores[:, label] = 0.10 * np.log(positive / negative)
        initial_scores -= initial_scores.mean(axis=1, keepdims=True)
        del class_counts, total_counts

        self.lexical = _LexicalNetwork(
            feature_count, self.n_classes, initial_scores
        ).to(self.device)
        del initial_scores

        lexical_probabilities = self._train_model(
            self.lexical,
            lexical_features,
            labels,
            train_rows,
            valid_rows,
            lexical=True,
            deadline=started + 1550,
            max_epochs=20,
            learning_rate=0.0016,
        )

        counts = Counter()
        for text in texts:
            counts.update(_tokenize(text))
        self.vocab = {
            word: index + 2
            for index, (word, count) in enumerate(
                item for item in counts.most_common(80000) if item[1] >= 2
            )
        }
        del counts

        word_features = torch.as_tensor(
            self._encode_words(texts),
            dtype=torch.long,
            device=self.device,
        )
        self.convolutional = _ConvolutionalNetwork(
            len(self.vocab) + 2, self.n_classes
        ).to(self.device)

        with torch.no_grad():
            source_indices = []
            destination_indices = []
            for word, destination in self.vocab.items():
                source = self.vectorizer.vocabulary_.get(word)
                if source is not None:
                    source_indices.append(source)
                    destination_indices.append(destination)
            if source_indices:
                source_tensor = torch.as_tensor(
                    source_indices, dtype=torch.long, device=self.device
                )
                destination_tensor = torch.as_tensor(
                    destination_indices, dtype=torch.long, device=self.device
                )
                learned = self.lexical.embedding.weight.index_select(
                    0, source_tensor
                )
                learned = learned / learned.square().mean(
                    dim=1, keepdim=True
                ).sqrt().clamp_min(1e-6) * 0.07
                self.convolutional.embedding.weight.index_copy_(
                    0, destination_tensor, learned
                )

        convolutional_probabilities = self._train_model(
            self.convolutional,
            word_features,
            labels,
            train_rows,
            valid_rows,
            lexical=False,
            deadline=started + 3700,
            max_epochs=22,
            learning_rate=0.0013,
        )

        if (
            lexical_probabilities is not None
            and convolutional_probabilities is not None
        ):
            best_key = None
            for weight in np.linspace(0.0, 1.0, 41):
                probabilities = (
                    weight * lexical_probabilities
                    + (1.0 - weight) * convolutional_probabilities
                )
                accuracy = np.mean(
                    probabilities.argmax(axis=1) == labels[valid_rows]
                )
                loss = -np.log(
                    probabilities[
                        np.arange(len(valid_rows)), labels[valid_rows]
                    ].clip(1e-8, 1.0)
                ).mean()
                key = (float(accuracy), -float(loss))
                if best_key is None or key > best_key:
                    best_key = key
                    self.lexical_weight = float(weight)
        elif convolutional_probabilities is None:
            self.lexical_weight = 1.0
        else:
            self.lexical_weight = 0.0

        if self.lexical_weight > 0:
            self._finish_training(
                self.lexical,
                lexical_features,
                labels,
                lexical=True,
                deadline=min(started + 3930, time.monotonic() + 220),
                learning_rate=0.00012,
            )
        if self.lexical_weight < 1:
            self._finish_training(
                self.convolutional,
                word_features,
                labels,
                lexical=False,
                deadline=started + 4130,
                learning_rate=0.00010,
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
                logits = self.lexical(*self._bag_inputs(features))
                probabilities = (
                    self.lexical_weight * logits.softmax(dim=1)
                )
            if self.lexical_weight < 1.0:
                tokens = torch.as_tensor(
                    self._encode_words([text]),
                    dtype=torch.long,
                    device=self.device,
                )
                logits = self.convolutional(tokens)
                contribution = (
                    (1.0 - self.lexical_weight) * logits.softmax(dim=1)
                )
                probabilities = (
                    contribution
                    if probabilities is None
                    else probabilities + contribution
                )
            result[index] = int(probabilities.argmax(dim=1).item())
        return result
