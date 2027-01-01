import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        hidden = max(8, cout // 8)
        self.se1 = nn.Conv2d(cout, hidden, 1)
        self.se2 = nn.Conv2d(hidden, cout, 1)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )
            if cin != cout or stride != (1, 1)
            else nn.Identity()
        )

    def forward(self, x):
        z = F.silu(self.bn1(self.conv1(x)))
        z = self.bn2(self.conv2(z))
        gate = torch.sigmoid(
            self.se2(F.silu(self.se1(z.mean((2, 3), keepdim=True))))
        )
        return F.silu(self.skip(x) + z * gate)


class _Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 5, stride=(2, 2), padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _Block(24, 32),
            _Block(32, 32),
            _Block(32, 48, (2, 1)),
            _Block(48, 48),
            _Block(48, 80, (2, 2)),
            _Block(80, 80),
            _Block(80, 128, (2, 1)),
            _Block(128, 128),
        )
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(1024, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _Block):
                nn.init.constant_(module.bn2.weight, 0.1)

    def forward(self, x):
        z = self.blocks(self.stem(x)).float()
        mean = z.mean(dim=3)
        std = (z.var(dim=3, unbiased=False) + 1e-5).sqrt()
        return self.head(self.dropout(torch.cat((mean, std), 1).flatten(1)))

    def fuse(self):
        self.eval()
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.stem[0] = fuse(self.stem[0], self.stem[1])
        self.stem[1] = nn.Identity()
        for block in self.blocks:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if isinstance(block.skip, nn.Sequential):
                block.skip[0] = fuse(block.skip[0], block.skip[1])
                block.skip[1] = nn.Identity()
        return self


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_frontend(self):
        self.window = torch.hann_window(400, device=self.device)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(20.0 / 700.0),
                math.log1p(7600.0 / 700.0),
                66,
                device=self.device,
            ).exp() - 1.0
        )
        hz = torch.arange(257, device=self.device) * 31.25
        left = (hz[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - hz[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        self.filters = torch.minimum(left, right).clamp_min(0)
        self.filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
        self.fp = torch.arange(64, device=self.device).view(1, 1, 64, 1)
        self.tp = torch.arange(101, device=self.device).view(1, 1, 1, 101)

    @torch.no_grad()
    def _frontend(self, pcm):
        x = pcm.to(self.device, dtype=torch.float32) / 32768.0
        x = torch.cat((x[:, :1], x[:, 1:] - 0.97 * x[:, :-1]), 1)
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
        return (self.filters @ power).clamp_min_(1e-10).log_()

    def _normalize(self, x):
        variance, mean = torch.var_mean(
            x, dim=(2, 3), unbiased=False, keepdim=True
        )
        return (x - mean) * torch.rsqrt(variance + 1e-5)

    @torch.no_grad()
    def _augment(self, features, strength):
        x = features.float().unsqueeze(1)
        batch = len(x)

        theta = torch.zeros(batch, 2, 3, device=self.device)
        theta[:, 0, 0].uniform_(1.0 - 0.16 * strength, 1.0 + 0.16 * strength)
        theta[:, 1, 1].uniform_(1.0 - 0.09 * strength, 1.0 + 0.09 * strength)
        theta[:, 0, 2].uniform_(-0.22 * strength, 0.22 * strength)
        theta[:, 1, 2].uniform_(-0.035 * strength, 0.035 * strength)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        floor = x.amin((2, 3), keepdim=True)
        x = F.grid_sample(
            x - floor, grid, align_corners=False, padding_mode="zeros"
        ) + floor

        # Quiet, stationary backgrounds derived only from training examples.
        if self.rng.random() < 0.35:
            permutation = torch.randperm(batch, device=self.device)
            background = torch.logsumexp(x[permutation], dim=3, keepdim=True)
            background -= math.log(x.shape[3])
            signal_energy = torch.logsumexp(x.flatten(1), dim=1).view(
                batch, 1, 1, 1
            ) - math.log(x.shape[2] * x.shape[3])
            background_energy = torch.logsumexp(
                background, dim=2, keepdim=True
            ) - math.log(x.shape[2])
            snr = torch.empty(batch, 1, 1, 1, device=self.device).uniform_(
                15.0, 35.0
            )
            background += signal_energy - background_energy
            background -= snr * (math.log(10.0) / 10.0)
            x = torch.logaddexp(x, background)

        x = self._normalize(x)
        x += torch.randn(batch, 1, 64, 1, device=self.device) * (
            0.04 * strength
        )

        for _ in range(2):
            width = torch.randint(
                0, max(2, int(8 * strength) + 1),
                (batch, 1, 1, 1), device=self.device
            )
            start = (
                torch.rand(batch, 1, 1, 1, device=self.device) * (65 - width)
            ).floor()
            x.masked_fill_((self.fp >= start) & (self.fp < start + width), 0)
            width = torch.randint(
                0, max(2, int(12 * strength) + 1),
                (batch, 1, 1, 1), device=self.device
            )
            start = (
                torch.rand(batch, 1, 1, 1, device=self.device) * (102 - width)
            ).floor()
            x.masked_fill_((self.tp >= start) & (self.tp < start + width), 0)

        return x.contiguous(memory_format=torch.channels_last)

    def fit(self, X_train, y_train, seed=0):
        started = time.perf_counter()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            limit = min(36 * 1024**3, total - 4 * 1024**3)
            torch.cuda.set_per_process_memory_fraction(limit / total, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_frontend()
        labels = np.array(y_train, dtype=np.int64, order="C", copy=True)
        count = len(labels)
        classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, device=self.device)
        features = torch.empty(
            count, 64, 101, device=self.device, dtype=torch.float16
        )
        with torch.no_grad():
            for start in range(0, count, 512):
                pcm = torch.as_tensor(
                    np.array(
                        X_train[start:start + 512],
                        dtype=np.int16,
                        order="C",
                        copy=True,
                    )
                )
                features[start:start + len(pcm)].copy_(self._frontend(pcm))

        model = _Net(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _Net(classes).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(model.buffers())
        ema_buffers = list(ema.buffers())

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for p in parameters if p.ndim > 1],
                    "weight_decay": 0.015,
                },
                {
                    "params": [p for p in parameters if p.ndim <= 1],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.003,
            betas=(0.9, 0.98),
            fused=cuda,
        )
        frequencies = torch.bincount(y, minlength=classes).float().clamp_min(1)
        weights = (frequencies.mean() / frequencies).pow(0.35)
        weights /= weights.mean()

        batch_size = 256 if cuda else 64
        steps_per_epoch = math.ceil(count / batch_size)
        deadline = started + 4050.0
        planned_epochs = 110
        durations = []
        step = 0
        stopped = False

        for epoch in range(180):
            if epoch >= planned_epochs or time.perf_counter() >= deadline:
                break
            epoch_started = time.perf_counter()
            model.train()
            order = torch.randperm(count, device=self.device)
            for batch_number, indices in enumerate(order.split(batch_size)):
                if time.perf_counter() >= deadline:
                    stopped = True
                    break
                position = epoch + batch_number / steps_per_epoch
                progress = position / max(1, planned_epochs)
                warmup = min(1.0, (position + 0.1) / 3.0)
                cosine = min(1.0, max(0.0, (position - 3.0) / (
                    max(1.0, planned_epochs - 3.0)
                )))
                lr = warmup * (
                    0.000015 + 0.002985 * (1 + math.cos(math.pi * cosine)) / 2
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = 1.0 if progress < 0.85 else 0.65
                x = self._augment(features[indices], strength)
                target = y[indices]
                mix = progress < 0.9 and self.rng.random() < 0.55
                if mix:
                    coefficient = float(self.rng.beta(0.15, 0.15))
                    coefficient = max(coefficient, 1.0 - coefficient)
                    permutation = torch.randperm(len(indices), device=self.device)
                    x = coefficient * x + (1.0 - coefficient) * x[permutation]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=cuda
                ):
                    logits = model(x).float()
                    loss = F.cross_entropy(
                        logits, target, weight=weights, label_smoothing=0.02
                    )
                    if mix:
                        loss = coefficient * loss + (
                            1.0 - coefficient
                        ) * F.cross_entropy(
                            logits, target[permutation],
                            weight=weights, label_smoothing=0.02
                        )
                loss.backward()
                optimizer.step()
                step += 1
                if step % 4 == 0:
                    decay = min(0.99, (step + 1.0) / (step + 20.0))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        for dst, src in zip(ema_buffers, buffers):
                            if src.is_floating_point():
                                dst.lerp_(src, 1.0 - decay)
                            else:
                                dst.copy_(src)

            if cuda:
                torch.cuda.synchronize()
            if stopped:
                break
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite training loss")
            durations.append(time.perf_counter() - epoch_started)
            if epoch in (1, 3):
                seconds = float(np.mean(durations[-2:]))
                remaining = max(0.0, deadline - time.perf_counter())
                planned_epochs = min(
                    180, epoch + 1 + max(1, int(0.95 * remaining / seconds))
                )

        if step < 4:
            ema.load_state_dict(model.state_dict())
        self.model = ema
        del optimizer, model, parameters, ema_parameters, buffers, ema_buffers

        # Re-estimate inference statistics with clean training features.
        self.model.eval()
        calibration_deadline = started + 4160.0
        if time.perf_counter() < calibration_deadline - 5.0:
            norms = [
                module for module in self.model.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            for module in norms:
                module.train()
                module.momentum = None
                module.reset_running_stats()
            with torch.no_grad():
                order = torch.randperm(count, device=self.device)[:8192]
                for indices in order.split(batch_size):
                    if time.perf_counter() >= calibration_deadline:
                        break
                    x = self._normalize(features[indices].float().unsqueeze(1))
                    x = x.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(
                        self.device.type, dtype=torch.bfloat16, enabled=cuda
                    ):
                        self.model(x)
            self.model.eval()

        del features, y
        self.model.fuse()
        self.model.to(memory_format=torch.channels_last)
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.cuda.empty_cache()

        with torch.inference_mode():
            pcm = torch.zeros(1, 16000, dtype=torch.int16, device=self.device)
            x = self._normalize(
                self._frontend(pcm).half().float().unsqueeze(1)
            ).contiguous(memory_format=torch.channels_last)
            for _ in range(3):
                self.model(x)
            if cuda:
                torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict")
        count = len(X)
        if count == 0:
            return np.empty(0, dtype=np.int64)
        predictions = torch.empty(count, dtype=torch.long, device=self.device)
        self.model.eval()
        # A fixed singleton computation makes predictions independent of grouping.
        for index in range(count):
            pcm = torch.as_tensor(
                np.array(
                    X[index:index + 1],
                    dtype=np.int16,
                    order="C",
                    copy=True,
                )
            )
            x = self._frontend(pcm).half().float().unsqueeze(1)
            x = self._normalize(x).contiguous(memory_format=torch.channels_last)
            predictions[index] = self.model(x).argmax(dim=1)[0]
        return predictions.cpu().numpy()
