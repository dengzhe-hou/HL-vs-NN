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
        mel_low = 2595.0 * math.log10(1.0 + 40.0 / 700.0)
        mel_high = 2595.0 * math.log10(1.0 + 7800.0 / 700.0)
        edges = 700.0 * (
            torch.pow(10.0, torch.linspace(mel_low, mel_high, 66) / 2595.0) - 1.0
        )
        frequencies = torch.arange(257).float() * (16000.0 / 512.0)
        left = (frequencies[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - frequencies[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        filters = torch.minimum(left, right).clamp_min(0)
        filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
        self.register_buffer("filters", filters)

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
        features = torch.matmul(self.filters, power).clamp_min(1e-8).log()
        mean = features.mean(dim=(1, 2), keepdim=True)
        variance = features.var(dim=(1, 2), unbiased=False, keepdim=True)
        return ((features - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            incoming, outgoing, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(outgoing)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outgoing)
        if incoming != outgoing or stride != (1, 1):
            self.skip = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class _Network(nn.Module):
    def __init__(self, classes=35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _Residual(24, 24, (2, 1)),
            _Residual(24, 24),
            _Residual(24, 40, (2, 2)),
            _Residual(40, 40),
            _Residual(40, 64, (2, 2)),
            _Residual(64, 64),
            _Residual(64, 96, (2, 2)),
            _Residual(96, 96),
        )
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(192, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _Residual):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = x.float()
        mean = x.mean(dim=(2, 3))
        std = torch.sqrt(x.var(dim=(2, 3), unbiased=False) + 1e-5)
        return self.head(self.dropout(torch.cat((mean, std), dim=1)))


class Classifier:
    def __init__(self):
        self.device = None
        self.frontend = None
        self.model = None

    def _augment(self, x):
        n, _, frequency_bins, frames = x.shape
        theta = torch.zeros((n, 2, 3), device=self.device)
        theta[:, 0, 0].uniform_(0.85, 1.18)
        theta[:, 1, 1].uniform_(0.96, 1.04)
        theta[:, 0, 2].uniform_(-0.20, 0.20)
        theta[:, 1, 2].uniform_(-0.035, 0.035)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

        time_axis = torch.arange(frames, device=self.device)[None, :]
        frequency_axis = torch.arange(
            frequency_bins, device=self.device
        )[None, :]
        time_mask = torch.zeros(
            (n, frames), dtype=torch.bool, device=self.device
        )
        frequency_mask = torch.zeros(
            (n, frequency_bins), dtype=torch.bool, device=self.device
        )
        for _ in range(2):
            width = torch.randint(0, 13, (n, 1), device=self.device)
            start = (
                torch.rand((n, 1), device=self.device) * (frames - width + 1)
            ).floor()
            time_mask |= (time_axis >= start) & (time_axis < start + width)
            width = torch.randint(0, 8, (n, 1), device=self.device)
            start = (
                torch.rand((n, 1), device=self.device)
                * (frequency_bins - width + 1)
            ).floor()
            frequency_mask |= (
                (frequency_axis >= start) & (frequency_axis < start + width)
            )
        mask = time_mask[:, None, None, :] | frequency_mask[:, None, :, None]
        x.masked_fill_(mask, 0.0)
        return x

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.frontend = _Frontend().to(self.device).eval()
        count = len(y_train)
        labels = torch.as_tensor(
            np.asarray(y_train, dtype=np.int64), device=self.device
        )
        feature_dtype = torch.float16 if use_cuda else torch.float32
        features = torch.empty(
            (count, 1, 64, 101), dtype=feature_dtype, device=self.device
        )

        with torch.inference_mode():
            for first in range(0, count, 384):
                last = min(first + 384, count)
                wave = torch.as_tensor(
                    np.asarray(X_train[first:last]), device=self.device
                )
                features[first:last].copy_(self.frontend(wave))
        del wave

        model = _Network(35).to(self.device)
        ema = _Network(35).to(self.device)
        ema.load_state_dict(model.state_dict())
        ema.eval()
        for parameter in ema.parameters():
            parameter.requires_grad_(False)

        if use_cuda:
            model = model.to(memory_format=torch.channels_last)
            ema = ema.to(memory_format=torch.channels_last)

        decay_parameters = []
        other_parameters = []
        for parameter in model.parameters():
            if parameter.ndim > 1:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_parameters, "weight_decay": 0.01},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.003,
            betas=(0.9, 0.98),
            foreach=True,
        )

        model_state = model.state_dict()
        ema_state = ema.state_dict()
        source_floats = []
        target_floats = []
        source_integers = []
        target_integers = []
        for name, value in model_state.items():
            if value.is_floating_point():
                source_floats.append(value)
                target_floats.append(ema_state[name])
            else:
                source_integers.append(value)
                target_integers.append(ema_state[name])

        batch_size = 256 if use_cuda else 64
        maximum_epochs = 180
        train_started = time.monotonic()
        deadline = started + 4080.0
        training_budget = max(1.0, deadline - train_started)
        steps_per_epoch = (count + batch_size - 1) // batch_size
        warmup_steps = 3 * steps_per_epoch
        step = 0
        stop = False
        model.train()

        for epoch in range(maximum_epochs):
            permutation = torch.randperm(count, device=self.device)
            for first in range(0, count, batch_size):
                now = time.monotonic()
                if now >= deadline:
                    stop = True
                    break

                progress = max(
                    (epoch + first / count) / maximum_epochs,
                    (now - train_started) / training_budget,
                )
                progress = min(1.0, progress)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                warmup = min(1.0, (step + 1) / max(1, warmup_steps))
                learning_rate = (0.000015 + 0.002985 * cosine) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                indices = permutation[first:first + batch_size]
                batch = self._augment(features[indices].float())
                targets = labels[indices]
                mix = rng.random() < 0.65
                if mix:
                    coefficient = float(rng.beta(0.25, 0.25))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    partners = torch.randperm(len(indices), device=self.device)
                    batch = batch.mul(coefficient).add(
                        batch[partners], alpha=1.0 - coefficient
                    )
                    other_targets = targets[partners]

                if use_cuda:
                    batch = batch.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(batch)
                    loss = F.cross_entropy(
                        logits, targets, label_smoothing=0.04
                    )
                    if mix:
                        loss = coefficient * loss + (
                            1.0 - coefficient
                        ) * F.cross_entropy(
                            logits, other_targets, label_smoothing=0.04
                        )
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 5.0, foreach=True
                )
                optimizer.step()
                step += 1

                with torch.no_grad():
                    ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
                    torch._foreach_lerp_(
                        target_floats, source_floats, 1.0 - ema_decay
                    )
                    torch._foreach_copy_(target_integers, source_integers)

                if step % 32 == 0:
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise FloatingPointError("Non-finite training loss")

            if use_cuda:
                torch.cuda.synchronize()
            if stop:
                break

        self.model = ema.eval()
        del features, optimizer, model, model_state
        del source_floats, target_floats, source_integers, target_integers
        if use_cuda:
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warmup_wave = torch.zeros(
                (1, 16000), device=self.device, dtype=torch.int16
            )
            self._single_logits(warmup_wave)
            if use_cuda:
                torch.cuda.synchronize()
        return self

    def _single_logits(self, wave):
        features = self.frontend(wave)
        if self.device.type == "cuda":
            features = features.contiguous(memory_format=torch.channels_last)
        return self.model(features)

    @torch.inference_mode()
    def predict(self, X):
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)
        predictions = torch.empty(
            count, device=self.device, dtype=torch.int64
        )
        for index in range(count):
            wave = torch.as_tensor(
                np.asarray(X[index:index + 1]), device=self.device
            )
            predictions[index] = self._single_logits(wave).argmax(dim=1)[0]
        return predictions.cpu().numpy()
