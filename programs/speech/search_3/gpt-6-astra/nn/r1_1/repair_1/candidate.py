import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400))
        edges = 700.0 * (
            torch.linspace(
                math.log1p(20.0 / 700.0),
                math.log1p(7600.0 / 700.0),
                66,
            ).exp() - 1.0
        )
        frequencies = torch.arange(257, dtype=torch.float32) * 31.25
        rising = (
            (frequencies[None] - edges[:-2, None])
            / (edges[1:-1] - edges[:-2])[:, None]
        )
        falling = (
            (edges[2:, None] - frequencies[None])
            / (edges[2:] - edges[1:-1])[:, None]
        )
        self.register_buffer("filters", torch.minimum(rising, falling).clamp_min(0))

    def forward(self, x):
        x = x.float() / 32768.0
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1)
        spectrum = torch.stft(
            x,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        features = torch.matmul(self.filters, power).clamp_min(1e-7).log()
        mean = features.mean(dim=(1, 2), keepdim=True)
        variance = (features - mean).square().mean(dim=(1, 2), keepdim=True)
        return ((features - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean(dim=(2, 3), keepdim=True)
        gate = self.expand(F.silu(self.reduce(gate))).sigmoid()
        return x * gate


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        self.se = _SE(outgoing)
        if incoming != outgoing or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = F.silu(self.bn1(self.conv1(x)))
        x = self.se(self.bn2(self.conv2(x)))
        return F.silu(x + residual)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _Residual(24, 24),
            _Residual(24, 32, (2, 2)),
            _Residual(32, 32),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48),
            _Residual(48, 80, (2, 1)),
            _Residual(80, 80),
            _Residual(80, 128, (2, 1)),
        )
        self.dropout = nn.Dropout(0.15)
        self.classifier = nn.Linear(256, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _Residual):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = x.mean(dim=2)
        mean = x.mean(dim=2)
        std = ((x - mean.unsqueeze(2)).square().mean(dim=2) + 1e-5).sqrt()
        return self.classifier(self.dropout(torch.cat((mean, std), dim=1)))


class Classifier:
    def __init__(self):
        self.model = None

    def _augment(self, x, strength):
        n, _, height, width = x.shape
        device = x.device
        theta = torch.zeros(n, 2, 3, device=device)
        theta[:, 0, 0] = torch.empty(n, device=device).uniform_(
            1.0 - 0.15 * strength, 1.0 + 0.15 * strength
        )
        theta[:, 1, 1] = torch.empty(n, device=device).uniform_(
            1.0 - 0.075 * strength, 1.0 + 0.075 * strength
        )
        theta[:, 0, 2] = torch.empty(n, device=device).uniform_(
            -0.18 * strength, 0.18 * strength
        )
        theta[:, 1, 2] = torch.empty(n, device=device).uniform_(
            -0.025 * strength, 0.025 * strength
        )
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

        time_positions = torch.arange(width, device=device)[None, :]
        frequency_positions = torch.arange(height, device=device)[None, :]
        time_mask = torch.zeros(n, width, dtype=torch.bool, device=device)
        frequency_mask = torch.zeros(n, height, dtype=torch.bool, device=device)
        for _ in range(2):
            span = torch.randint(
                0, max(2, int(13 * strength)), (n, 1), device=device
            )
            start = (
                torch.rand(n, 1, device=device) * (width - span + 1)
            ).floor()
            time_mask |= (
                (time_positions >= start) & (time_positions < start + span)
            )
            span = torch.randint(
                0, max(2, int(9 * strength)), (n, 1), device=device
            )
            start = (
                torch.rand(n, 1, device=device) * (height - span + 1)
            ).floor()
            frequency_mask |= (
                (frequency_positions >= start)
                & (frequency_positions < start + span)
            )
        x.masked_fill_(
            time_mask[:, None, None, :] | frequency_mask[:, None, :, None], 0
        )
        return x

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            allocation_limit = min(36 * 1024**3, total_memory - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(
                allocation_limit / total_memory, self.device
            )

        labels_numpy = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.unique(labels_numpy)
        encoded = np.searchsorted(self.classes_, labels_numpy)
        count = len(encoded)
        if count == 0:
            raise ValueError("Training data is empty.")

        self.frontend = _Frontend().to(self.device).eval()
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        features = torch.empty(
            count, 1, 64, 101,
            dtype=torch.float16 if cuda else torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            for offset in range(0, count, 256):
                waveform = torch.as_tensor(
                    np.asarray(X_train[offset:offset + 256]),
                    device=self.device,
                )
                features[offset:offset + len(waveform)].copy_(
                    self.frontend(waveform)
                )

        self.model = _Network(len(self.classes_)).to(self.device)
        averaged = _Network(len(self.classes_)).to(self.device)
        averaged.load_state_dict(self.model.state_dict())
        averaged.eval()
        for parameter in averaged.parameters():
            parameter.requires_grad_(False)
        if cuda:
            self.model.to(memory_format=torch.channels_last)
            averaged.to(memory_format=torch.channels_last)

        parameters = list(self.model.parameters())
        average_parameters = list(averaged.parameters())
        optimizer = torch.optim.AdamW(
            parameters,
            lr=0.003,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=0.01,
            foreach=True,
        )
        frequencies = torch.bincount(
            labels, minlength=len(self.classes_)
        ).float()
        class_weights = frequencies.clamp_min(1).rsqrt()
        class_weights /= class_weights.mean()

        batch_size = 256 if cuda else 64
        steps_per_epoch = math.ceil(count / batch_size)
        target_epochs = 120
        training_started = time.monotonic()
        deadline = started + 4050.0
        usable_seconds = max(1.0, deadline - training_started)
        global_step = 0
        finished = False
        epoch = 0

        while epoch < target_epochs and not finished:
            epoch_started = time.monotonic()
            self.model.train()
            permutation = torch.randperm(count, device=self.device)
            for offset in range(0, count, batch_size):
                if global_step % 10 == 0 and time.monotonic() >= deadline:
                    finished = True
                    break

                elapsed_progress = (
                    time.monotonic() - training_started
                ) / usable_seconds
                step_progress = global_step / max(
                    1, target_epochs * steps_per_epoch
                )
                progress = min(1.0, max(elapsed_progress, step_progress))
                warmup = min(
                    1.0, (global_step + 1) / max(1, 3 * steps_per_epoch)
                )
                learning_rate = warmup * (
                    0.000025
                    + 0.002975 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                indices = permutation[offset:offset + batch_size]
                batch = features[indices].float()
                targets = labels[indices]
                strength = 1.0 if progress < 0.85 else 0.75
                batch = self._augment(batch, strength)

                mixing = rng.random() < (0.65 if progress < 0.85 else 0.25)
                if mixing and len(indices) > 1:
                    coefficient = float(rng.beta(0.25, 0.25))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    order = torch.randperm(len(indices), device=self.device)
                    batch = (
                        coefficient * batch
                        + (1.0 - coefficient) * batch[order]
                    )
                    second_targets = targets[order]
                else:
                    coefficient = 1.0
                    second_targets = targets

                if cuda:
                    batch = batch.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = self.model(batch)
                    first_loss = F.cross_entropy(
                        logits,
                        targets,
                        weight=class_weights,
                        label_smoothing=0.025,
                        reduction="none",
                    )
                    if coefficient < 1.0:
                        second_loss = F.cross_entropy(
                            logits,
                            second_targets,
                            weight=class_weights,
                            label_smoothing=0.025,
                            reduction="none",
                        )
                        loss = (
                            coefficient * first_loss
                            + (1.0 - coefficient) * second_loss
                        ).mean()
                    else:
                        loss = first_loss.mean()

                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0, foreach=True)
                optimizer.step()
                global_step += 1

                decay = min(0.995, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    torch._foreach_mul_(average_parameters, decay)
                    torch._foreach_add_(
                        average_parameters, parameters, alpha=1.0 - decay
                    )

            with torch.no_grad():
                for destination, source in zip(
                    averaged.buffers(), self.model.buffers()
                ):
                    destination.copy_(source)
            if cuda:
                torch.cuda.synchronize()
            epoch += 1

            if epoch == 1:
                epoch_seconds = time.monotonic() - epoch_started
                estimated_epochs = int(
                    0.95 * usable_seconds / max(epoch_seconds, 0.01)
                )
                target_epochs = max(1, min(140, estimated_epochs))
            if time.monotonic() >= deadline:
                finished = True

        self.model = averaged
        self.model.eval()

        batch_norms = [
            module for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < started + 4080.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.no_grad():
                calibration_order = torch.randperm(count, device=self.device)
                for offset in range(0, min(count, 8192), batch_size):
                    indices = calibration_order[offset:offset + batch_size]
                    batch = features[indices].float()
                    if cuda:
                        batch = batch.contiguous(
                            memory_format=torch.channels_last
                        )
                    self.model(batch)
                    if time.monotonic() >= started + 4130.0:
                        break
            self.model.eval()

        del features, labels, optimizer, parameters, average_parameters
        if cuda:
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        predictions = np.empty(len(X), dtype=np.int64)
        self.model.eval()
        for index in range(len(X)):
            waveform = torch.as_tensor(
                np.asarray(X[index:index + 1]), device=self.device
            )
            features = self.frontend(waveform)
            if self.device.type == "cuda":
                features = features.contiguous(memory_format=torch.channels_last)
            label = int(self.model(features).argmax(dim=1).item())
            predictions[index] = self.classes_[label]
        return predictions
