import math
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _NewsNet(nn.Module):
    def __init__(self, vocabulary_size, character_buckets):
        super().__init__()
        self.words = nn.EmbeddingBag(
            vocabulary_size, 128, mode="sum", padding_idx=0
        )
        self.characters = nn.EmbeddingBag(
            character_buckets + 1, 64, mode="sum", padding_idx=0
        )
        self.word_norm = nn.LayerNorm(128)
        self.character_norm = nn.LayerNorm(64)
        self.hidden = nn.Linear(192, 256)
        self.output = nn.Linear(256, 4)
        self.direct = nn.Linear(192, 4)
        self.dropout = nn.Dropout(0.40)

        nn.init.normal_(self.words.weight, std=0.08)
        nn.init.normal_(self.characters.weight, std=0.08)
        with torch.no_grad():
            self.words.weight[0].zero_()
            self.characters.weight[0].zero_()

    def forward(self, word_ids, word_weights, char_ids, char_weights):
        batch_size, word_width = word_ids.shape
        char_width = char_ids.shape[1]
        word_offsets = torch.arange(
            batch_size, device=word_ids.device, dtype=torch.long
        ) * word_width
        char_offsets = torch.arange(
            batch_size, device=char_ids.device, dtype=torch.long
        ) * char_width

        if self.training:
            word_weights = word_weights * (
                torch.rand_like(word_weights) >= 0.12
            ).to(word_weights.dtype) / 0.88
            char_weights = char_weights * (
                torch.rand_like(char_weights) >= 0.10
            ).to(char_weights.dtype) / 0.90

        words = self.words(
            word_ids.reshape(-1),
            word_offsets,
            per_sample_weights=word_weights.reshape(-1),
        )
        chars = self.characters(
            char_ids.reshape(-1),
            char_offsets,
            per_sample_weights=char_weights.reshape(-1),
        )
        features = torch.cat(
            (self.word_norm(words), self.character_norm(chars)), dim=1
        )
        hidden = F.gelu(self.hidden(self.dropout(features)))
        return self.output(self.dropout(hidden)) + self.direct(features)


class Classifier:
    def __init__(self):
        self.max_tokens = 128
        self.word_width = 255
        self.char_width = 512
        self.char_buckets = 131072
        punctuation = (
            "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
            "\u2010\u2011\u2012\u2013\u2014\u2015"
            "\u2018\u2019\u201c\u201d\u2026"
        )
        self.translation = str.maketrans(
            {character: " " for character in punctuation}
        )
        self.models = []

    def _tokenize(self, text):
        text = str(text).lower()
        text = (
            text.replace("&amp;", " and ")
            .replace("&quot;", " ")
            .replace("&lt;", " ")
            .replace("&gt;", " ")
            .replace("&#39;", " ")
            .replace("\\n", " ")
        )
        words = text.translate(self.translation).split()
        if len(words) > self.max_tokens:
            words = words[:112] + words[-16:]
        return [
            "<year>" if word.isdigit() and len(word) == 4
            else "<number>" if word.isdigit()
            else word[:48]
            for word in words
        ] or ["<empty>"]

    def _character_ids(self, word):
        bounded = "<" + word + ">"
        grams = []
        for width in (3, 4, 5):
            count = len(bounded) - width + 1
            if count <= 0:
                continue
            if count <= 4:
                positions = range(count)
            else:
                positions = (
                    0, (count - 1) // 3,
                    2 * (count - 1) // 3, count - 1
                )
            for position in positions:
                value = 2166136261
                for character in bounded[position:position + width]:
                    value = ((value ^ ord(character)) * 16777619) & 0xFFFFFFFF
                grams.append(1 + (value & (self.char_buckets - 1)))
        if not grams:
            grams.append(1)
        return tuple(grams)

    def _encode_tokens(self, tokens):
        ids = []
        weights = []
        chars = []

        for word in tokens:
            word_id = self.vocab.get(word, 1)
            ids.append(word_id)
            weights.append(float(self.idf[word_id]))
            character_ids = self.char_lookup.get(word)
            if character_ids is None:
                character_ids = self._character_ids(word)
            chars.extend(character_ids)

        for first, second in zip(tokens, tokens[1:]):
            bigram_id = self.bigrams.get((first, second))
            if bigram_id is not None:
                ids.append(bigram_id)
                weights.append(0.8 * float(self.idf[bigram_id]))

        weights = np.asarray(weights, dtype=np.float32)
        weights /= max(float(weights.sum()), 1.0e-8)

        if len(chars) > self.char_width:
            length = len(chars)
            chars = [
                chars[(index * length) // self.char_width]
                for index in range(self.char_width)
            ]

        char_weights = np.full(
            len(chars), 1.0 / max(len(chars), 1), dtype=np.float32
        )
        return ids, weights, chars, char_weights

    def _training_arrays(self, documents):
        count = len(documents)
        word_ids = np.zeros((count, self.word_width), dtype=np.int32)
        word_weights = np.zeros((count, self.word_width), dtype=np.float32)
        char_ids = np.zeros((count, self.char_width), dtype=np.int32)
        char_weights = np.zeros((count, self.char_width), dtype=np.float32)

        for row, tokens in enumerate(documents):
            ids, weights, chars, character_weights = self._encode_tokens(tokens)
            word_ids[row, :len(ids)] = ids
            word_weights[row, :len(ids)] = weights
            char_ids[row, :len(chars)] = chars
            char_weights[row, :len(chars)] = character_weights

        return word_ids, word_weights, char_ids, char_weights

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 3950.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        labels = np.asarray(y_train, dtype=np.int64)
        if len(labels) == 0 or len(labels) != len(X_train):
            raise ValueError("Training inputs and labels must have equal nonzero length.")
        if np.any(labels < 0) or np.any(labels > 3):
            raise ValueError("Labels must be integers in the range 0 through 3.")

        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(device).total_memory
            free_memory, _ = torch.cuda.mem_get_info(device)
            usable_memory = min(total_memory, free_memory) - 4 * 1024 ** 3
            if usable_memory <= 0:
                raise RuntimeError("Insufficient GPU memory to retain 4 GiB free.")
            torch.cuda.set_per_process_memory_fraction(
                min(0.90, usable_memory / total_memory), device
            )
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.models = []
        documents = [self._tokenize(text) for text in X_train]
        word_counts = Counter()
        word_df = Counter()
        bigram_df = Counter()

        for tokens in documents:
            word_counts.update(tokens)
            word_df.update(set(tokens))
            bigram_df.update(set(zip(tokens, tokens[1:])))

        selected_words = [
            word for word, count in word_counts.most_common(90000)
            if count >= 2
        ]
        self.vocab = {
            word: index + 2 for index, word in enumerate(selected_words)
        }
        next_id = len(self.vocab) + 2
        selected_bigrams = [
            pair for pair, count in bigram_df.most_common(200000)
            if count >= 2
        ]
        self.bigrams = {
            pair: next_id + index
            for index, pair in enumerate(selected_bigrams)
        }
        vocabulary_size = next_id + len(self.bigrams)
        self.idf = np.ones(vocabulary_size, dtype=np.float32)
        count = len(documents)

        for word, index in self.vocab.items():
            self.idf[index] = math.sqrt(
                1.0 + math.log((count + 1.0) / (word_df[word] + 1.0))
            )
        for pair, index in self.bigrams.items():
            self.idf[index] = math.sqrt(
                1.0 + math.log((count + 1.0) / (bigram_df[pair] + 1.0))
            )

        self.char_lookup = {
            word: self._character_ids(word) for word in selected_words
        }
        del word_counts, word_df, bigram_df, selected_words, selected_bigrams

        arrays = self._training_arrays(documents)
        del documents

        tensors = tuple(torch.from_numpy(array).to(device) for array in arrays)
        del arrays
        target = torch.from_numpy(labels).to(device)

        batch_size = 512 if device.type == "cuda" else 256
        epochs = 24
        model_count = 2
        steps_per_epoch = (count + batch_size - 1) // batch_size

        for model_index in range(model_count):
            now = time.monotonic()
            if model_index and now >= deadline - 25.0:
                break
            remaining_models = model_count - model_index
            model_deadline = now + max(
                0.0, deadline - now - 20.0
            ) / remaining_models

            torch.manual_seed(int(seed) + 1009 * model_index)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(int(seed) + 1009 * model_index)

            model = _NewsNet(vocabulary_size, self.char_buckets).to(device)
            embedding_parameters = [
                model.words.weight, model.characters.weight
            ]
            embedding_parameter_ids = {
                id(parameter) for parameter in embedding_parameters
            }
            other_parameters = [
                parameter for parameter in model.parameters()
                if id(parameter) not in embedding_parameter_ids
            ]

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": embedding_parameters,
                        "lr": 0.003,
                        "weight_decay": 0.0,
                    },
                    {
                        "params": other_parameters,
                        "lr": 0.0015,
                        "weight_decay": 0.01,
                    },
                ],
                foreach=False,
            )

            averaged = None
            averaged_count = 0
            global_step = 0
            total_steps = epochs * steps_per_epoch
            stop = False
            epoch_seconds = None

            for epoch in range(epochs):
                epoch_started = time.monotonic()
                if epoch > 0 and epoch_started >= model_deadline:
                    break

                model.train()
                permutation = torch.randperm(count, device=device)

                for start in range(0, count, batch_size):
                    if global_step % 16 == 0:
                        if time.monotonic() >= model_deadline:
                            stop = True
                            break

                    indices = permutation[start:start + batch_size]
                    batch = tuple(tensor[indices] for tensor in tensors)
                    progress = global_step / max(total_steps - 1, 1)
                    warmup = min(1.0, (global_step + 1) / 150.0)
                    multiplier = warmup * (
                        0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
                    )
                    optimizer.param_groups[0]["lr"] = 0.003 * multiplier
                    optimizer.param_groups[1]["lr"] = 0.0015 * multiplier

                    optimizer.zero_grad(set_to_none=True)
                    logits = model(*batch)
                    loss = F.cross_entropy(
                        logits, target[indices], label_smoothing=0.025
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    global_step += 1

                if device.type == "cuda":
                    torch.cuda.synchronize(device)

                elapsed = time.monotonic() - epoch_started
                epoch_seconds = elapsed if epoch_seconds is None else (
                    0.5 * epoch_seconds + 0.5 * elapsed
                )

                if epoch >= epochs - 4 and not stop:
                    state = model.state_dict()
                    if averaged is None:
                        averaged = {
                            name: value.detach().cpu().clone()
                            for name, value in state.items()
                        }
                    else:
                        for name, value in state.items():
                            averaged[name].add_(value.detach().cpu())
                    averaged_count += 1

                if stop:
                    break
                if time.monotonic() + 1.10 * epoch_seconds > model_deadline:
                    break

            del optimizer
            model.to("cpu")
            if averaged_count:
                for value in averaged.values():
                    value.div_(averaged_count)
                model.load_state_dict(averaged)
            del averaged
            model.eval()
            model.requires_grad_(False)
            self.models.append(model)

            if device.type == "cuda":
                torch.cuda.empty_cache()

        del tensors, target
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if not self.models:
            raise RuntimeError("The fit time budget expired before training.")
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not self.models:
            raise RuntimeError("Call fit before predict.")

        torch.set_num_threads(1)
        predictions = np.empty(len(X), dtype=np.int64)

        for row, text in enumerate(X):
            ids, weights, chars, char_weights = self._encode_tokens(
                self._tokenize(text)
            )
            word_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
            word_weights = torch.from_numpy(weights).unsqueeze(0)
            char_ids = torch.tensor(chars, dtype=torch.long).unsqueeze(0)
            character_weights = torch.from_numpy(char_weights).unsqueeze(0)

            probabilities = None
            for model in self.models:
                logits = model(
                    word_ids, word_weights, char_ids, character_weights
                )
                current = logits.softmax(dim=-1)
                probabilities = (
                    current if probabilities is None
                    else probabilities + current
                )
            predictions[row] = int(probabilities.argmax(dim=-1).item())

        return predictions
