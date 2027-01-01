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
            torch.linspace(math.log1p(20.0 / 700.0),
                           math.log1p(7600.0 / 700.0), 66).exp() - 1.0
        )
        hz = torch.arange(257, dtype=torch.float32) * (16000.0 / 512.0)
        left = (hz[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - hz[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        filters = torch.minimum(left, right).clamp_min(0)
        filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
        self.register_buffer("filters", filters)

    def forward(self, waveform):
        waveform = waveform.float() / 32768.0
        waveform = torch.cat(
            [waveform[:, :1],
             waveform[:, 1:] - 0.97 * waveform[:, :-1]], dim=1
        )
        spectrum = torch.stft(
            waveform, n_fft=512, hop_length=160, win_length=400,
            window=self.window, center=True, pad_mode="constant",
            return_complex=True
        )
        power = spectrum.real.square() + spectrum.imag.square()
        return torch.log(torch.matmul(self.filters, power).clamp_min(1e-10))


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 8)
        self.down = nn.Conv2d(channels, hidden, 1)
        self.up = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        gate = x.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid(self.up(F.silu(self.down(gate))))
        return x * gate


class _Residual(nn.Module):
    def __init__(self, incoming, outgoing, stride=(1, 1), expansion=2):
        super().__init__()
        hidden = incoming * expansion
        self.body = nn.Sequential(
            nn.Conv2d(incoming, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                hidden, hidden, 5, stride=stride, padding=2,
                groups=hidden, bias=False
            ),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            _SE(hidden),
            nn.Conv2d(hidden, outgoing, 1, bias=False),
            nn.BatchNorm2d(outgoing),
        )
        if incoming == outgoing and stride == (1, 1):
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(incoming, outgoing, 1, stride=stride, bias=False),
                nn.BatchNorm2d(outgoing),
            )

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
            _Residual(24, 32, (1, 1)),
            _Residual(32, 48, (2, 2)),
            _Residual(48, 48),
            _Residual(48, 80, (2, 2)),
            _Residual(80, 80),
            _Residual(80, 128, (2, 1)),
            _Residual(128, 128),
            nn.Conv2d(128, 192, 1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(384, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(192, classes),
        )

    def forward(self, x):
        x = self.layers(x)
        mean = x.mean(dim=(2, 3))
        std = (x.float().var(dim=(2, 3), unbiased=False) + 1e-5).sqrt()
        return self.head(torch.cat([mean, std.to(mean.dtype)], dim=1))


class Classifier:
    def __init__(self):
        self.device = None
        self.model = None

    @staticmethod
    def _normalize(z):
        mean = z.mean(dim=(1, 2), keepdim=True)
        variance = (z - mean).square().mean(dim=(1, 2), keepdim=True)
        return ((z - mean) * torch.rsqrt(variance + 1e-5)).unsqueeze(1)

    def _augment(self, z):
        x = self._normalize(z.float())
        batch, _, frequencies, frames = x.shape
        device = x.device

        theta = torch.zeros(batch, 2, 3, device=device)
        theta[:, 0, 0] = torch.empty(batch, device=device).uniform_(0.88, 1.12)
        theta[:, 1, 1] = torch.empty(batch, device=device).uniform_(0.94, 1.06)
        theta[:, 0, 2] = torch.empty(batch, device=device).uniform_(-0.16, 0.16)
        theta[:, 1, 2] = torch.empty(batch, device=device).uniform_(-0.025, 0.025)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="border",
            align_corners=False
        )

        time_axis = torch.arange(frames, device=device)[None, :]
        frequency_axis = torch.arange(frequencies, device=device)[None, :]
        for _ in range(2):
            width = torch.randint(0, 13, (batch, 1), device=device)
            start = (
                torch.rand(batch, 1, device=device) * (frames - width + 1)
            ).floor()
            mask = (time_axis >= start) & (time_axis < start + width)
            x = x.masked_fill(mask[:, None, None, :], 0)

        width = torch.randint(0, 9, (batch, 1), device=device)
        start = (
            torch.rand(batch, 1, device=device) * (frequencies - width + 1)
        ).floor()
        mask = (frequency_axis >= start) & (frequency_axis < start + width)
        x = x.masked_fill(mask[:, None, :, None], 0)

        noise_scale = torch.rand(batch, 1, 1, 1, device=device) * 0.035
        return x + torch.randn_like(x) * noise_scale

    @torch.no_grad()
    def _update_average(self, decay):
        torch._foreach_mul_(self._average_parameters, decay)
        torch._foreach_add_(
            self._average_parameters, self._training_parameters,
            alpha=1.0 - decay
        )
        for average, current in zip(self.average.buffers(), self.model.buffers()):
            if average.is_floating_point():
                average.lerp_(current, 1.0 - decay)
            else:
                average.copy_(current)

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            allowed_memory = min(
                36 * 1024 ** 3, total_memory - 4 * 1024 ** 3
            )
            torch.cuda.set_per_process_memory_fraction(
                allowed_memory / total_memory, self.device
            )
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        labels = np.asarray(y_train, dtype=np.int64)
        count = len(labels)
        classes = int(labels.max()) + 1
        targets = torch.as_tensor(labels, device=self.device)
        self.frontend = _Frontend().to(self.device).eval()

        features = torch.empty(
            (count, 64, 101), device=self.device, dtype=torch.float16
        )
        with torch.inference_mode():
            for start in range(0, count, 512):
                stop = min(start + 512, count)
                waveform = torch.as_tensor(
                    np.asarray(X_train[start:stop]), device=self.device
                )
                features[start:stop].copy_(self.frontend(waveform))
        if use_cuda:
            torch.cuda.synchronize()

        self.model = _Network(classes).to(self.device)
        self.average = _Network(classes).to(self.device)
        self.average.load_state_dict(self.model.state_dict())
        self.average.requires_grad_(False)
        self.average.eval()

        self._training_parameters = list(self.model.parameters())
        self._average_parameters = list(self.average.parameters())
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=0.0025, weight_decay=0.015,
            betas=(0.9, 0.98), fused=use_cuda
        )

        batch_size = 256 if use_cuda else 64
        steps_per_epoch = math.ceil(count / batch_size)
        epochs = 120
        total_steps = epochs * steps_per_epoch
        warmup_steps = 3 * steps_per_epoch
        training_started = time.monotonic()
        stop_time = started + 4120.0
        elapsed_epochs = []
        step = 0
        updates = 0
        finished = False
        latest_loss = None

        self.model.train()
        for epoch in range(160):
            if epoch >= epochs:
                break
            epoch_started = time.monotonic()
            permutation = torch.randperm(count, device=self.device)

            for indices in permutation.split(batch_size):
                if step % 10 == 0 and time.monotonic() >= stop_time:
                    finished = True
                    break

                elapsed = time.monotonic() - training_started
                available = max(stop_time - training_started, 1.0)
                progress = max(
                    step / max(total_steps - 1, 1),
                    elapsed / available
                )
                progress = min(progress, 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                learning_rate = 0.0025 * (0.025 + 0.975 * cosine)
                learning_rate *= min(1.0, (step + 1) / warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                inputs = self._augment(features[indices])
                target = targets[indices]
                mixing = rng.random() < 0.65
                if mixing:
                    coefficient = float(rng.beta(0.25, 0.25))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    other = torch.randperm(len(indices), device=self.device)
                    inputs = (
                        coefficient * inputs +
                        (1.0 - coefficient) * inputs[other]
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16, enabled=use_cuda
                ):
                    logits = self.model(inputs)
                    loss = F.cross_entropy(
                        logits, target, label_smoothing=0.04
                    )
                    if mixing:
                        loss = (
                            coefficient * loss +
                            (1.0 - coefficient) * F.cross_entropy(
                                logits, target[other], label_smoothing=0.04
                            )
                        )

                loss.backward()
                nn.utils.clip_grad_norm_(self._training_parameters, 5.0)
                optimizer.step()
                latest_loss = loss.detach()

                if step % 4 == 0:
                    updates += 1
                    decay = min(0.98, (1.0 + updates) / (10.0 + updates))
                    self._update_average(decay)
                step += 1

            if use_cuda:
                torch.cuda.synchronize()
            if latest_loss is not None and not bool(torch.isfinite(latest_loss)):
                raise FloatingPointError("Non-finite training loss")

            elapsed_epochs.append(time.monotonic() - epoch_started)
            if finished:
                break

            if epoch == 1:
                seconds_per_epoch = sum(elapsed_epochs) / len(elapsed_epochs)
                remaining_epochs = int(
                    max(0.0, stop_time - time.monotonic()) /
                    max(seconds_per_epoch * 1.05, 1e-6)
                )
                epochs = min(160, max(3, epoch + 1 + remaining_epochs))
                total_steps = epochs * steps_per_epoch

        if step == 0:
            raise RuntimeError("The fit budget expired before training started")

        self.model = self.average
        self.model.eval()
        del self.average
        del self._average_parameters
        del self._training_parameters
        del optimizer
        del features
        del targets
        if use_cuda:
            torch.cuda.empty_cache()

        # Warm the exact singleton inference path used for every prediction.
        with torch.inference_mode():
            dummy = torch.zeros(1, 16000, device=self.device, dtype=torch.int16)
            self.model(self._normalize(self.frontend(dummy).half().float()))
        if use_cuda:
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict")
        result = np.empty(len(X), dtype=np.int64)
        self.model.eval()

        # Fixed singleton execution makes predictions independent of batching
        # and input ordering, without caching predictions or input features.
        for index in range(len(X)):
            waveform = torch.as_tensor(
                np.asarray(X[index:index + 1]), device=self.device
            )
            features = self.frontend(waveform).half().float()
            logits = self.model(self._normalize(features))
            result[index] = int(logits.argmax(dim=1).item())
        return result
