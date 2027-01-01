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


def _tokenize(text):
    return str(text).lower().translate(_TRANSLATION).split()


def _character_text(text):
    return " ".join(str(text).lower().split())


class _LexicalNetwork(nn.Module):
    def __init__(self, feature_count, class_count, initial_scores):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            feature_count, 192, mode="sum", include_last_offset=True
        )
        self.linear = nn.EmbeddingBag(
            feature_count, class_count, mode="sum",
            include_last_offset=True
        )
        self.norm = nn.LayerNorm(192)
        self.hidden = nn.Linear(192, 128)
        self.output = nn.Linear(128, class_count)
        self.bias = nn.Parameter(torch.zeros(class_count))
        self.dropout = nn.Dropout(0.4)
        nn.init.normal_(self.embedding.weight, std=0.025)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.linear.weight.copy_(torch.from_numpy(initial_scores))

    def forward(self, indices, offsets, weights):
        if self.training:
            keep = torch.rand_like(weights).ge_(0.12)
            weights = weights * keep / 0.88
        embedded = self.embedding(
            indices, offsets, per_sample_weights=weights
        )
        hidden = self.dropout(F.gelu(self.norm(embedded)))
        hidden = self.dropout(F.gelu(self.hidden(hidden)))
        direct = self.linear(
            indices, offsets, per_sample_weights=weights
        )
        return direct + self.output(hidden) + self.bias


class _ConvolutionalNetwork(nn.Module):
    def __init__(self, vocabulary_size, class_count):
        super().__init__()
        self.embedding = nn.Embedding(
            vocabulary_size, 192, padding_idx=0
        )
        nn.init.normal_(self.embedding.weight, std=0.07)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

        self.convolutions = nn.ModuleList([
            nn.Conv1d(192, 128, kernel, padding=kernel // 2)
            for kernel in (3, 5, 7)
        ])
        self.hidden = nn.Linear(128 * 6 + 192 * 2, 256)
        self.output = nn.Linear(256, class_count)
        self.dropout = nn.Dropout(0.45)

    def forward(self, tokens):
        mask = tokens.ne(0)
        if self.training:
            dropped = torch.rand(
                tokens.shape, device=tokens.device
            ).lt_(0.035)
            tokens = tokens.masked_fill(dropped & mask, 1)

        embedded = self.embedding(tokens)
        if self.training:
            channel_mask = embedded.new_empty(
                embedded.shape[0], 1, embedded.shape[2]
            ).bernoulli_(0.88).div_(0.88)
            embedded = embedded * channel_mask

        float_mask = mask.unsqueeze(-1)
        average = (embedded * float_mask).sum(1)
        average = average / mask.sum(1, keepdim=True).clamp_min(1)

        title_mask = mask[:, :20]
        title_average = (
            embedded[:, :20] * title_mask.unsqueeze(-1)
        ).sum(1)
        title_average = title_average / title_mask.sum(
            1, keepdim=True
        ).clamp_min(1)

        channels = embedded.transpose(1, 2)
        pooled = []
        for convolution in self.convolutions:
            hidden = F.gelu(convolution(channels))
            hidden = hidden.masked_fill(
                ~mask.unsqueeze(1), -1e4
            )
            pooled.append(hidden.amax(2))
            pooled.append(hidden[:, :, :20].amax(2))

        hidden = torch.cat(
            pooled + [average, title_average], dim=1
        )
        hidden = self.dropout(hidden)
        hidden = self.dropout(F.gelu(self.hidden(hidden)))
        return self.output(hidden)


class Classifier:
    def __init__(self):
        self.max_length = 144
        self.lexical_weight = 0.65
        self.lexical_temperature = 1.0
        self.convolutional_temperature = 1.0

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
            word = self.vectorizer.fit_transform(texts).tocsr()
            character = self.character_vectorizer.fit_transform(
                texts
            ).tocsr()
        else:
            word = self.vectorizer.transform(texts).tocsr()
            character = self.character_vectorizer.transform(
                texts
            ).tocsr()
        character.data *= 0.45
        matrix = sp.hstack(
            (word, character), format="csr", dtype=np.float32
        )
        matrix.sort_indices()
        return matrix

    def _encode_words(self, texts):
        result = np.zeros(
            (len(texts), self.max_length), dtype=np.int64
        )
        vocabulary = self.vocab
        for index, text in enumerate(texts):
            words = _tokenize(text)
            if len(words) > self.max_length:
                words = words[:112] + words[-32:]
            ids = [vocabulary.get(word, 1) for word in words] or [1]
            result[index, :len(ids)] = ids
        return result

    @staticmethod
    def _snapshot(model):
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def _forward_rows(self, model, features, rows, lexical):
        if lexical:
            return model(*self._bag_inputs(features[rows]))
        indices = torch.as_tensor(
            rows, dtype=torch.long, device=self.device
        )
        return model(features.index_select(0, indices))

    @torch.inference_mode()
    def _validation_logits(self, model, features, rows, lexical):
        model.eval()
        outputs = []
        batch_size = 512 if lexical else 256
        for start in range(0, len(rows), batch_size):
            logits = self._forward_rows(
                model, features, rows[start:start + batch_size],
                lexical
            )
            outputs.append(logits.float().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    @staticmethod
    def _probabilities(logits, temperature=1.0):
        values = logits.astype(np.float64) / temperature
        values -= values.max(axis=1, keepdims=True)
        np.exp(values, out=values)
        values /= values.sum(axis=1, keepdims=True)
        return values

    def _train_model(
        self, model, features, labels, train_rows, valid_rows,
        lexical, deadline, epochs, learning_rate
    ):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01 if lexical else 0.025,
        )
        batch_size = 512 if lexical else 256
        steps_per_epoch = math.ceil(len(train_rows) / batch_size)
        total_steps = epochs * steps_per_epoch
        warmup_steps = max(1, steps_per_epoch // 2)

        best_loss = float("inf")
        best_state = None
        best_logits = None
        patience = 0
        step = 0
        estimated_epoch = 0.0

        for epoch in range(epochs):
            if time.monotonic() + 8 >= deadline:
                break

            epoch_started = time.monotonic()
            model.train()
            shuffled = self.rng.permutation(train_rows)
            completed = True

            for start in range(0, len(shuffled), batch_size):
                if time.monotonic() + 8 >= deadline:
                    completed = False
                    break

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

                rows = shuffled[start:start + batch_size]
                targets = torch.as_tensor(
                    labels[rows], dtype=torch.long, device=self.device
                )
                optimizer.zero_grad(set_to_none=True)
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

            if step == 0:
                break

            validation_logits = self._validation_logits(
                model, features, valid_rows, lexical
            )
            probabilities = self._probabilities(validation_logits)
            validation_loss = -np.log(
                probabilities[
                    np.arange(len(valid_rows)), labels[valid_rows]
                ].clip(1e-12, 1.0)
            ).mean()

            if validation_loss < best_loss - 0.00015:
                best_loss = float(validation_loss)
                best_state = self._snapshot(model)
                best_logits = validation_logits
                patience = 0
            else:
                patience += 1

            estimated_epoch = time.monotonic() - epoch_started
            if patience >= 3 or not completed:
                break
            if time.monotonic() + estimated_epoch + 8 >= deadline:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return best_logits

    def _finish_training(
        self, model, features, labels, lexical,
        deadline, learning_rate
    ):
        if time.monotonic() + 10 >= deadline:
            return

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=0.015
        )
        batch_size = 512 if lexical else 256
        rows = self.rng.permutation(len(labels))
        model.train()
        for start in range(0, len(rows), batch_size):
            if time.monotonic() + 5 >= deadline:
                break
            selected = rows[start:start + batch_size]
            targets = torch.as_tensor(
                labels[selected], dtype=torch.long, device=self.device
            )
            optimizer.zero_grad(set_to_none=True)
            logits = self._forward_rows(
                model, features, selected, lexical
            )
            loss = F.cross_entropy(
                logits, targets, label_smoothing=0.015
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()

    def _select_ensemble(self, lexical_logits, cnn_logits, targets):
        if cnn_logits is None:
            self.lexical_weight = 1.0
            return
        if lexical_logits is None:
            self.lexical_weight = 0.0
            return

        positions = np.arange(len(targets))
        best_key = None
        for lexical_temperature in (0.85, 1.0, 1.15):
            lexical = self._probabilities(
                lexical_logits, lexical_temperature
            )
            for cnn_temperature in (0.85, 1.0, 1.15):
                convolutional = self._probabilities(
                    cnn_logits, cnn_temperature
                )
                for weight in np.linspace(0.2, 0.9, 15):
                    probabilities = (
                        weight * lexical +
                        (1.0 - weight) * convolutional
                    )
                    accuracy = np.mean(
                        probabilities.argmax(1) == targets
                    )
                    loss = -np.log(
                        probabilities[positions, targets].clip(
                            1e-12, 1.0
                        )
                    ).mean()
                    key = (float(accuracy), -float(loss))
                    if best_key is None or key > best_key:
                        best_key = key
                        self.lexical_weight = float(weight)
                        self.lexical_temperature = lexical_temperature
                        self.convolutional_temperature = cnn_temperature

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.lexical_weight = 0.65
        self.lexical_temperature = 1.0
        self.convolutional_temperature = 1.0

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
        if (
            texts.ndim != 1 or labels.ndim != 1
            or len(texts) != len(labels) or len(labels) == 0
        ):
            raise ValueError(
                "Expected nonempty, equally sized one-dimensional inputs."
            )

        self.n_classes = int(labels.max()) + 1
        all_rows = np.arange(len(labels), dtype=np.int64)
        train_rows, valid_rows = train_test_split(
            all_rows,
            test_size=min(4800, max(self.n_classes, len(labels) // 16)),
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
            max_features=250000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.character_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            preprocessor=_character_text,
            lowercase=False,
            ngram_range=(3, 5),
            min_df=4,
            max_df=0.98,
            max_features=80000,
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
            initial_scores[:, label] = (
                0.15 * np.log(positive / negative)
            )
        del class_counts, total_counts

        self.lexical = _LexicalNetwork(
            feature_count, self.n_classes, initial_scores
        ).to(self.device)
        del initial_scores

        lexical_logits = self._train_model(
            self.lexical,
            lexical_features,
            labels,
            train_rows,
            valid_rows,
            lexical=True,
            deadline=started + 1550,
            epochs=18,
            learning_rate=0.0015,
        )

        counts = Counter()
        for text in texts:
            counts.update(_tokenize(text))
        self.vocab = {
            word: index + 2
            for index, (word, count) in enumerate(
                item for item in counts.most_common(80000)
                if item[1] >= 2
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
                    destination_indices, dtype=torch.long,
                    device=self.device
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
                del learned, source_tensor, destination_tensor
            del source_indices, destination_indices

        convolutional_logits = self._train_model(
            self.convolutional,
            word_features,
            labels,
            train_rows,
            valid_rows,
            lexical=False,
            deadline=started + 3750,
            epochs=18,
            learning_rate=0.0012,
        )

        if lexical_logits is None and convolutional_logits is None:
            raise RuntimeError(
                "The fit budget expired before a model could be trained."
            )

        self._select_ensemble(
            lexical_logits, convolutional_logits, labels[valid_rows]
        )

        if self.lexical_weight > 0:
            self._finish_training(
                self.lexical,
                lexical_features,
                labels,
                lexical=True,
                deadline=min(started + 3960, time.monotonic() + 180),
                learning_rate=0.00012,
            )
        if self.lexical_weight < 1:
            self._finish_training(
                self.convolutional,
                word_features,
                labels,
                lexical=False,
                deadline=started + 4140,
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
            if self.lexical_weight > 0:
                features = self._lexical_features([text])
                logits = self.lexical(*self._bag_inputs(features))
                probabilities = self.lexical_weight * (
                    logits / self.lexical_temperature
                ).softmax(dim=1)

            if self.lexical_weight < 1:
                tokens = torch.as_tensor(
                    self._encode_words([text]),
                    dtype=torch.long,
                    device=self.device,
                )
                logits = self.convolutional(tokens)
                contribution = (1.0 - self.lexical_weight) * (
                    logits / self.convolutional_temperature
                ).softmax(dim=1)
                probabilities = (
                    contribution if probabilities is None
                    else probabilities + contribution
                )

            result[index] = int(probabilities.argmax(dim=1).item())

        return result
