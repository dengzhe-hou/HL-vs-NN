import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        s = F.silu(self.reduce(s))
        return x * torch.sigmoid(self.expand(s))


class _Block(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1), expansion=2):
        super().__init__()
        hidden = cin * expansion
        self.body = nn.Sequential(
            nn.Conv2d(cin, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden, hidden, 5, stride=stride, padding=2,
                groups=hidden, bias=False
            ),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            _SE(hidden),
            nn.Conv2d(hidden, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )
        if cin == cout and stride == (1, 1):
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _Block(24, 32),
            _Block(32, 32),
            _Block(32, 48, (2, 2)),
            _Block(48, 48),
            _Block(48, 80, (2, 2)),
            _Block(80, 80),
            _Block(80, 128, (2, 1)),
            _Block(128, 128),
        )
        self.head = nn.Sequential(
            nn.Conv2d(128, 160, 1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
        )
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(160 * 4 * 2, classes)

    def forward(self, x):
        x = self.head(self.blocks(self.stem(x)))
        mean = x.mean(dim=-1)
        std = (x.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        x = torch.cat((mean.flatten(1), std.flatten(1)), dim=1)
        return self.classifier(self.dropout(x))


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_features(self):
        device = self.device
        self.window = torch.hann_window(480, device=device)
        mel_lo = math.log1p(20.0 / 700.0)
        mel_hi = math.log1p(7600.0 / 700.0)
        edges = 700.0 * (
            torch.linspace(mel_lo, mel_hi, 66, device=device).exp() - 1.0
        )
        frequencies = torch.arange(257, device=device) * (16000.0 / 512)
        left = (
            (frequencies[None, :] - edges[:-2, None])
            / (edges[1:-1] - edges[:-2])[:, None]
        )
        right = (
            (edges[2:, None] - frequencies[None, :])
            / (edges[2:] - edges[1:-1])[:, None]
        )
        self.mel_filters = torch.minimum(left, right).clamp_min_(0)
        self.mel_filters *= (
            2.0 / (edges[2:] - edges[:-2])
        )[:, None]

    @torch.no_grad()
    def _features(self, samples):
        x = torch.as_tensor(
            np.asarray(samples), device=self.device, dtype=torch.float32
        ) / 32768.0
        x = torch.cat(
            (x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), dim=1
        )
        spectrum = torch.stft(
            x,
            n_fft=512,
            hop_length=160,
            win_length=480,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = spectrum.real.square() + spectrum.imag.square()
        mel = torch.matmul(self.mel_filters, power).clamp_min_(1e-10).log_()
        mean = mel.mean((1, 2), keepdim=True)
        std = mel.std((1, 2), keepdim=True, unbiased=False).clamp_min_(0.5)
        return ((mel - mean) / std).unsqueeze(1)

    def _augment(self, x):
        n, _, nf, nt = x.shape
        device = x.device
        theta = torch.zeros(n, 2, 3, device=device)
        theta[:, 0, 0] = torch.empty(n, device=device).uniform_(0.85, 1.15)
        theta[:, 1, 1] = torch.empty(n, device=device).uniform_(0.95, 1.05)
        theta[:, 0, 2] = torch.empty(n, device=device).uniform_(-0.16, 0.16)
        theta[:, 1, 2] = torch.empty(n, device=device).uniform_(-0.035, 0.035)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="zeros",
            align_corners=False
        )
        tilt = torch.empty(n, 1, 1, 1, device=device).uniform_(-0.15, 0.15)
        x = x + tilt * self.frequency_axis
        x = x + torch.randn_like(x) * 0.025

        f_width = torch.randint(0, 9, (n, 1, 1, 1), device=device)
        f_start = (
            torch.rand(n, 1, 1, 1, device=device) * (nf - f_width + 1)
        ).floor()
        f_mask = (
            (self.frequency_indices >= f_start)
            & (self.frequency_indices < f_start + f_width)
        )
        t_mask = torch.zeros(n, 1, 1, nt, device=device, dtype=torch.bool)
        for _ in range(2):
            width = torch.randint(0, 13, (n, 1, 1, 1), device=device)
            start = (
                torch.rand(n, 1, 1, 1, device=device) * (nt - width + 1)
            ).floor()
            t_mask |= (
                (self.time_indices >= start)
                & (self.time_indices < start + width)
            )
        return x.masked_fill(f_mask | t_mask, 0)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_amp = self.device.type == "cuda"
        if self.use_amp:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_features()
        n = len(y_train)
        classes = int(np.max(y_train)) + 1
        targets = torch.as_tensor(
            np.asarray(y_train), dtype=torch.long, device=self.device
        )

        features = torch.empty(
            (n, 1, 64, 101), dtype=torch.float16, device=self.device
        )
        for start in range(0, n, 256):
            end = min(start + 256, n)
            features[start:end].copy_(self._features(X_train[start:end]))

        self.frequency_axis = torch.linspace(
            -1, 1, 64, device=self.device
        ).view(1, 1, 64, 1)
        self.frequency_indices = torch.arange(
            64, device=self.device
        ).view(1, 1, 64, 1)
        self.time_indices = torch.arange(
            101, device=self.device
        ).view(1, 1, 1, 101)

        self.model = _Network(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _Network(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(self.model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        decay_parameters = []
        other_parameters = []
        for parameter in self.model.parameters():
            if parameter.ndim > 1:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_parameters, "weight_decay": 0.012},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.003,
            betas=(0.9, 0.99),
            eps=1e-8,
            foreach=True,
        )
        counts = torch.bincount(targets, minlength=classes).float().clamp_min_(1)
        weights = (counts.mean() / counts).sqrt()
        weights /= weights.mean()

        parameters = list(self.model.parameters())
        ema_parameters = list(ema.parameters())
        batch_size = 256 if self.use_amp else 64
        steps_per_epoch = (n + batch_size - 1) // batch_size
        max_epochs = 120
        max_steps = max_epochs * steps_per_epoch
        train_started = time.monotonic()
        train_deadline = started + 4010.0
        train_budget = max(1.0, train_deadline - train_started)
        step = 0
        last_check = train_started
        step_time = 0.1
        finished = False

        for epoch in range(max_epochs):
            self.model.train()
            permutation = torch.randperm(n, device=self.device)
            for indices in permutation.split(batch_size):
                now = time.monotonic()
                if now + max(2.0, 2.0 * step_time) >= train_deadline:
                    finished = True
                    break
                elapsed_progress = (now - train_started) / train_budget
                progress = min(1.0, max(step / max_steps, elapsed_progress))
                warmup = min(1.0, (step + 1) / (2 * steps_per_epoch))
                lr = warmup * (
                    0.000025
                    + 0.002975 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                batch = self._augment(features[indices].float())
                labels = targets[indices]
                mixed = rng.random() < 0.55
                if mixed:
                    coefficient = float(rng.beta(0.25, 0.25))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    other = torch.randperm(len(indices), device=self.device)
                    batch = (
                        coefficient * batch
                        + (1.0 - coefficient) * batch[other]
                    )

                batch = batch.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_amp,
                ):
                    logits = self.model(batch)
                    loss = F.cross_entropy(
                        logits, labels, weight=weights, label_smoothing=0.04
                    )
                    if mixed:
                        second_loss = F.cross_entropy(
                            logits, labels[other], weight=weights,
                            label_smoothing=0.04
                        )
                        loss = (
                            coefficient * loss
                            + (1.0 - coefficient) * second_loss
                        )
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0, foreach=True)
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    decay = min(0.98, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_parameters, decay)
                        torch._foreach_add_(
                            ema_parameters, parameters, alpha=1.0 - decay
                        )

                if step % 20 == 0:
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise FloatingPointError("Non-finite training loss")
                    checked = time.monotonic()
                    step_time = (checked - last_check) / 20.0
                    last_check = checked

            with torch.no_grad():
                for destination, source in zip(
                    ema.buffers(), self.model.buffers()
                ):
                    destination.copy_(source)
            if finished:
                break

        if step < 4:
            ema.load_state_dict(self.model.state_dict())
        self.model = ema
        del optimizer, parameters, ema_parameters
        del decay_parameters, other_parameters

        self.model.eval()
        batch_norms = [
            module for module in self.model.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        calibration_indices = torch.randperm(
            n, device=self.device
        )[:min(n, 8192)]
        with torch.no_grad():
            for offset, indices in enumerate(
                calibration_indices.split(batch_size)
            ):
                if offset > 0 and time.monotonic() >= started + 4130.0:
                    break
                batch = features[indices].float().contiguous(
                    memory_format=torch.channels_last
                )
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_amp,
                ):
                    self.model(batch)

        self.model.eval()
        self.model.requires_grad_(False)
        del features, targets, calibration_indices
        if self.use_amp:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warmup = self._features(X_train[:1]).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.use_amp,
            ):
                self.model(warmup)
        if self.use_amp:
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        self.model.eval()
        for i in range(len(X)):
            features = self._features(X[i:i + 1]).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.use_amp,
            ):
                logits = self.model(features)
            result[i] = logits.argmax(dim=1).item()
        return result
