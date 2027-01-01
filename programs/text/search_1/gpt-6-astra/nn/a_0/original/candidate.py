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
    return " ".join(_tokenize(text))


class _LexicalNetwork(nn.Module):
    def __init__(self, n_features, n_classes, initial_scores):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            n_features, 160, mode="sum", include_last_offset=True
        )
        self.direct = nn.EmbeddingBag(
            n_features, n_classes, mode="sum", include_last_offset=True
        )
        self.norm = nn.LayerNorm(160)
        self.hidden = nn.Linear(160, 160)
        self.output = nn.Linear(160, n_classes)
        self.bias = nn.Parameter(torch.zeros(n_classes))
        self.dropout = nn.Dropout(0.45)
        nn.init.normal_(self.embedding.weight, std=0.025)
        with torch.no_grad():
            self.direct.weight.copy_(torch.from_numpy(initial_scores))

    def forward(self, indices, offsets, weights):
        if self.training:
            keep = torch.rand_like(weights).ge(0.12)
            weights = weights * keep.to(weights.dtype) / 0.88
        embedded = self.embedding(
            indices, offsets, per_sample_weights=weights
        )
        hidden = self.dropout(F.gelu(self.norm(embedded)))
        hidden = self.dropout(F.gelu(self.hidden(hidden)))
        direct = self.direct(indices, offsets, per_sample_weights=weights)
        return direct + self.output(hidden) + self.bias


class _ConvolutionalNetwork(nn.Module):
    def __init__(self, vocabulary_size, n_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 160, padding_idx=0)
        nn.init.normal_(self.embedding.weight, std=0.07)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(160, 160, k, padding=k // 2) for k in (3, 5, 7)]
        )
        self.attention = nn.Linear(160, 1)
        self.hidden = nn.Linear(800, 256)
        self.output = nn.Linear(256, n_classes)
        self.dropout = nn.Dropout(0.45)

    def forward(self, tokens):
        mask = tokens.ne(0)
        if self.training:
            dropped = torch.rand(tokens.shape, device=tokens.device).lt(0.035)
            tokens = tokens.masked_fill(dropped & mask, 1)

        embedded = self.embedding(tokens)
        if self.training:
            channel_mask = embedded.new_empty(
                embedded.shape[0], 1, embedded.shape[2]
            ).bernoulli_(0.85).div_(0.85)
            embedded = embedded * channel_mask

        average = (embedded * mask.unsqueeze(-1)).sum(dim=1)
        average = average / mask.sum(dim=1, keepdim=True).clamp_min(1)
        attention_scores = self.attention(embedded).squeeze(-1)
        attention_scores = attention_scores.masked_fill(~mask, -1e4)
        attention = attention_scores.softmax(dim=1)
        attended = (embedded * attention.unsqueeze(-1)).sum(dim=1)

        channels = embedded.transpose(1, 2)
        pooled = []
        for convolution in self.convolutions:
            hidden = F.gelu(convolution(channels))
            hidden = hidden.masked_fill(~mask.unsqueeze(1), -1e4)
            pooled.append(hidden.amax(dim=2))

        hidden = torch.cat(pooled + [average, attended], dim=1)
        hidden = self.dropout(hidden)
        hidden = self.dropout(F.gelu(self.hidden(hidden)))
        return self.output(hidden)


class Classifier:
    def __init__(self):
        self.max_length = 160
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
            words = self.word_vectorizer.fit_transform(texts)
            characters = self.char_vectorizer.fit_transform(texts)
        else:
            words = self.word_vectorizer.transform(texts)
            characters = self.char_vectorizer.transform(texts)
        characters.data *= np.float32(0.55)
        result = sp.hstack(
            (words, characters), format="csr", dtype=np.float32
        )
        result.sort_indices()
        return result

    def _encode_words(self, texts):
        result = np.zeros((len(texts), self.max_length), dtype=np.int64)
        for row, text in enumerate(texts):
            words = _tokenize(text)
            if len(words) > self.max_length:
                words = words[:128] + words[-32:]
            ids = [self.vocab.get(word, 1) for word in words] or [1]
            result[row, :len(ids)] = ids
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
        rows = torch.as_tensor(
            rows, dtype=torch.long, device=self.device
        )
        return model(features.index_select(0, rows))

    @torch.inference_mode()
    def _validation_logits(self, model, features, rows, lexical):
        model.eval()
        result = []
        batch_size = 384 if lexical else 256
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start + batch_size]
            logits = self._forward_rows(
                model, features, selected, lexical
            )
            result.append(logits.float().cpu().numpy())
        return np.concatenate(result, axis=0)

    @staticmethod
    def _probabilities(logits, temperature=1.0):
        scaled = logits.astype(np.float64) / temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        probabilities = np.exp(scaled)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    @staticmethod
    def _loss(probabilities, labels):
        return float(
            -np.log(
                probabilities[np.arange(len(labels)), labels].clip(1e-12)
            ).mean()
        )

    def _train_model(
        self, model, features, labels, train_rows, valid_rows,
        lexical, deadline, max_epochs, learning_rate
    ):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.008 if lexical else 0.025,
            foreach=False,
        )
        batch_size = 384 if lexical else 256
        steps_per_epoch = math.ceil(len(train_rows) / batch_size)
        warmup = max(1, steps_per_epoch // 2)
        total_steps = steps_per_epoch * max_epochs
        best_loss = float("inf")
        best_state = None
        best_logits = None
        best_epoch = 0
        patience = 0
        step = 0

        for epoch in range(max_epochs):
            if time.monotonic() >= deadline:
                break
            model.train()
            shuffled = self.rng.permutation(train_rows)
            completed = True

            for start in range(0, len(shuffled), batch_size):
                if time.monotonic() >= deadline:
                    completed = False
                    break
                rows = shuffled[start:start + batch_size]
                if step < warmup:
                    factor = 0.2 + 0.8 * (step + 1) / warmup
                else:
                    progress = (step - warmup) / max(1, total_steps - warmup)
                    factor = 0.10 + 0.90 * (
                        0.5 + 0.5 * math.cos(math.pi * min(1.0, progress))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate * factor

                targets = torch.as_tensor(
                    labels[rows], dtype=torch.long, device=self.device
                )
                optimizer.zero_grad(set_to_none=True)
                logits = self._forward_rows(
                    model, features, rows, lexical
                )
                loss = F.cross_entropy(
                    logits, targets, label_smoothing=0.02
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                step += 1

            validation_logits = self._validation_logits(
                model, features, valid_rows, lexical
            )
            probabilities = self._probabilities(validation_logits)
            validation_loss = self._loss(
                probabilities, labels[valid_rows]
            )

            if validation_loss < best_loss - 0.00015:
                best_loss = validation_loss
                best_state = self._snapshot(model)
                best_logits = validation_logits
                best_epoch = epoch + 1
                patience = 0
            else:
                patience += 1

            if patience >= 3 or not completed:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        else:
            best_logits = self._validation_logits(
                model, features, valid_rows, lexical
            )
        model.eval()
        return best_logits, best_epoch

    def _finish_training(
        self, model, features, labels, lexical, deadline, learning_rate
    ):
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=0.01 if lexical else 0.025,
            foreach=False,
        )
        batch_size = 384 if lexical else 256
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
            logits = self._forward_rows(
                model, features, selected, lexical
            )
            loss = F.cross_entropy(
                logits, targets, label_smoothing=0.02
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()

    def _calibrate(self, lexical_logits, convolutional_logits, labels):
        temperatures = (0.8, 1.0, 1.2, 1.4)
        lexical_options = [
            self._probabilities(lexical_logits, temperature)
            for temperature in temperatures
        ]
        convolutional_options = [
            self._probabilities(convolutional_logits, temperature)
            for temperature in temperatures
        ]
        best_key = None
        for i, lexical in enumerate(lexical_options):
            for j, convolutional in enumerate(convolutional_options):
                for weight in np.linspace(0.0, 1.0, 21):
                    combined = weight * lexical + (1.0 - weight) * convolutional
                    accuracy = float(
                        np.mean(combined.argmax(axis=1) == labels)
                    )
                    loss = self._loss(combined, labels)
                    key = (accuracy, -loss)
                    if best_key is None or key > best_key:
                        best_key = key
                        self.lexical_weight = float(weight)
                        self.lexical_temperature = temperatures[i]
                        self.convolutional_temperature = temperatures[j]

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allowed_memory = min(
                36 * 1024 ** 3, total_memory - 4 * 1024 ** 3
            )
            torch.cuda.set_per_process_memory_fraction(
                allowed_memory / total_memory, device=0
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
        rows = np.arange(len(labels), dtype=np.int64)
        train_rows, valid_rows = train_test_split(
            rows,
            test_size=min(6000, max(self.n_classes, len(labels) // 12)),
            random_state=seed,
            stratify=labels,
        )

        self.word_vectorizer = TfidfVectorizer(
            tokenizer=_tokenize,
            token_pattern=None,
            preprocessor=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.995,
            max_features=260000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            preprocessor=_character_text,
            lowercase=False,
            ngram_range=(3, 5),
            min_df=4,
            max_features=65000,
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
            selected = train_rows[labels[train_rows] == label]
            class_counts[label] = np.asarray(
                lexical_features[selected].sum(axis=0)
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
            initial_scores[:, label] = 0.12 * np.log(positive / negative)
        del class_counts, total_counts

        self.lexical = _LexicalNetwork(
            feature_count, self.n_classes, initial_scores
        ).to(self.device)
        del initial_scores

        lexical_logits, lexical_epochs = self._train_model(
            self.lexical,
            lexical_features,
            labels,
            train_rows,
            valid_rows,
            lexical=True,
            deadline=started + 1580,
            max_epochs=16,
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
            sources = []
            destinations = []
            for word, destination in self.vocab.items():
                source = self.word_vectorizer.vocabulary_.get(word)
                if source is not None:
                    sources.append(source)
                    destinations.append(destination)
            if sources:
                source_tensor = torch.as_tensor(
                    sources, dtype=torch.long, device=self.device
                )
                destination_tensor = torch.as_tensor(
                    destinations, dtype=torch.long, device=self.device
                )
                learned = self.lexical.embedding.weight.index_select(
                    0, source_tensor
                )
                learned = learned / learned.square().mean(
                    dim=1, keepdim=True
                ).sqrt().clamp_min(1e-6)
                self.convolutional.embedding.weight.index_copy_(
                    0, destination_tensor, learned * 0.07
                )
                del source_tensor, destination_tensor, learned
            del sources, destinations

        convolutional_logits, convolutional_epochs = self._train_model(
            self.convolutional,
            word_features,
            labels,
            train_rows,
            valid_rows,
            lexical=False,
            deadline=started + 3760,
            max_epochs=17,
            learning_rate=0.0012,
        )

        if convolutional_epochs > 0:
            self._calibrate(
                lexical_logits, convolutional_logits, labels[valid_rows]
            )
        else:
            self.lexical_weight = 1.0
            self.lexical_temperature = 1.0

        if self.lexical_weight > 0.0 and lexical_epochs > 0:
            self._finish_training(
                self.lexical,
                lexical_features,
                labels,
                lexical=True,
                deadline=min(started + 3980, time.monotonic() + 180),
                learning_rate=0.00012,
            )
        if self.lexical_weight < 1.0 and convolutional_epochs > 0:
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
        del lexical_features, word_features, lexical_logits, convolutional_logits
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

        # Fixed singleton execution makes each prediction independent of
        # surrounding samples, input order, and the caller's batch size.
        for index, text in enumerate(texts):
            probabilities = None
            if self.lexical_weight > 0.0:
                features = self._lexical_features([text])
                logits = self.lexical(*self._bag_inputs(features))
                probabilities = self.lexical_weight * (
                    logits / self.lexical_temperature
                ).softmax(dim=1)
            if self.lexical_weight < 1.0:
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
                    contribution
                    if probabilities is None
                    else probabilities + contribution
                )
            result[index] = int(probabilities.argmax(dim=1).item())
        return result
