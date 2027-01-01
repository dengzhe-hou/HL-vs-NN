import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (
            nn.Identity()
            if cin == cout and stride == (1, 1)
            else nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        )

    def forward(self, x):
        residual = self.skip(x)
        x = F.silu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.silu(x + residual, inplace=True)


class _SpeechNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(32, 32),
            _ResidualBlock(32, 48, (2, 2)),
            _ResidualBlock(48, 48),
            _ResidualBlock(48, 80, (2, 2)),
            _ResidualBlock(80, 80),
            _ResidualBlock(80, 128, (2, 1)),
            _ResidualBlock(128, 128),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(192, classes),
        )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
        for module in self.modules():
            if isinstance(module, _ResidualBlock):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = x.mean(dim=2)
        mean = x.mean(dim=-1)
        std = (x.float().var(dim=-1, unbiased=False) + 1e-5).sqrt()
        return self.head(torch.cat((mean, std.to(mean.dtype)), dim=1))


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_frontend(self):
        self.window = torch.hann_window(400, device=self.device)
        low = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
        high = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
        mel = torch.linspace(low, high, 66, device=self.device)
        edges = 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)
        hz = torch.arange(257, device=self.device) * (16000.0 / 512.0)
        left = (hz[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - hz[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        filters = torch.minimum(left, right).clamp_min_(0)
        self.filters = filters / filters.sum(dim=1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def _frontend(self, pcm):
        x = pcm.float() / 32768.0
        x = x - x.mean(dim=-1, keepdim=True)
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
        features = torch.matmul(self.filters, power).clamp_min_(1e-9).log_()
        return features.unsqueeze(1)

    def _normalize(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        variance = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + 1e-5)

    def _augment(self, x):
        n, _, height, width = x.shape
        theta = torch.zeros(n, 2, 3, device=self.device)
        theta[:, 0, 0].uniform_(0.85, 1.18)
        theta[:, 1, 1].uniform_(0.94, 1.06)
        theta[:, 0, 2].uniform_(-0.16, 0.16)
        theta[:, 1, 2].uniform_(-0.025, 0.025)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        x = self._normalize(x)

        frequencies = torch.arange(height, device=self.device)[None, :, None]
        frames = torch.arange(width, device=self.device)[None, None, :]
        for _ in range(2):
            fw = torch.randint(0, 9, (n, 1, 1), device=self.device)
            fs = (torch.rand(n, 1, 1, device=self.device) * (height - fw + 1)).long()
            tw = torch.randint(0, 14, (n, 1, 1), device=self.device)
            ts = (torch.rand(n, 1, 1, device=self.device) * (width - tw + 1)).long()
            mask = ((frequencies >= fs) & (frequencies < fs + fw)) | (
                (frames >= ts) & (frames < ts + tw)
            )
            x = x.masked_fill(mask[:, None], 0.0)
        return x

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        np.random.seed(int(seed) % (2**32))
        self.rng = np.random.default_rng(seed)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.set_per_process_memory_fraction(0.90, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_frontend()
        n = len(y_train)
        labels = np.array(y_train, dtype=np.int64, order="C", copy=True)
        classes = int(labels.max()) + 1
        y = torch.as_tensor(labels, device=self.device)

        cache = torch.empty(
            (n, 1, 64, 101), dtype=torch.float16, device=self.device
        )
        for start in range(0, n, 256):
            end = min(start + 256, n)
            pcm = torch.as_tensor(
                np.array(X_train[start:end], dtype=np.int16, order="C", copy=True),
                device=self.device,
            )
            cache[start:end].copy_(self._frontend(pcm))
        del pcm

        self.model = _SpeechNet(classes).to(self.device)
        teacher = _SpeechNet(classes).to(self.device)
        teacher.load_state_dict(self.model.state_dict())
        teacher.requires_grad_(False)
        teacher.eval()

        parameters = list(self.model.parameters())
        teacher_parameters = list(teacher.parameters())
        buffers = list(self.model.buffers())
        teacher_buffers = list(teacher.buffers())

        optimizer = torch.optim.AdamW(
            parameters,
            lr=0.003,
            betas=(0.9, 0.999),
            weight_decay=0.01,
            fused=self.cuda,
        )
        batch_size = 192 if self.cuda else 64
        steps_per_epoch = math.ceil(n / batch_size)
        planned_epochs = 140
        epoch_durations = []
        global_step = 0
        ema_updates = 0
        deadline = started + 4090.0
        stopped = False

        for epoch in range(planned_epochs):
            epoch_start = time.monotonic()
            self.model.train()
            order = torch.randperm(n, device=self.device)

            for step, indices in enumerate(order.split(batch_size)):
                if step % 32 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break

                progress = epoch + step / steps_per_epoch
                warmup = min(1.0, (progress + 0.1) / 5.0)
                decay_progress = max(
                    0.0, min(1.0, (progress - 5.0) / max(1.0, planned_epochs - 5.0))
                )
                lr = 0.003 * warmup * (
                    0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * decay_progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                features = self._augment(cache[indices].float())
                targets = y[indices]
                do_mix = self.rng.random() < 0.65
                if do_mix:
                    lam = float(self.rng.beta(0.2, 0.2))
                    lam = max(lam, 1.0 - lam)
                    permutation = torch.randperm(len(indices), device=self.device)
                    features = features * lam + features[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = self.model(features)
                    loss = F.cross_entropy(logits, targets, label_smoothing=0.04)
                    if do_mix:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits,
                            targets[permutation],
                            label_smoothing=0.04,
                        )
                loss.backward()
                optimizer.step()
                global_step += 1

                if global_step % 4 == 0:
                    ema_updates += 1
                    decay = min(0.98, (1.0 + ema_updates) / (10.0 + ema_updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            teacher_parameters, parameters, 1.0 - decay
                        )
                        for destination, source in zip(teacher_buffers, buffers):
                            destination.copy_(source)

            if self.cuda:
                torch.cuda.synchronize()
            epoch_durations.append(time.monotonic() - epoch_start)

            if stopped:
                break
            if epoch == 2:
                remaining = max(0.0, deadline - time.monotonic() - 45.0)
                epoch_cost = max(epoch_durations[-2:])
                affordable = int(0.90 * remaining / max(epoch_cost, 1e-3))
                planned_epochs = min(140, max(4, epoch + 1 + affordable))
            if epoch + 1 >= planned_epochs:
                break

        if ema_updates:
            self.model = teacher
        self.model.eval()

        if time.monotonic() < started + 4120.0:
            bn_layers = [
                module
                for module in self.model.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            momenta = [module.momentum for module in bn_layers]
            for module in bn_layers:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            with torch.no_grad():
                calibration_order = torch.randperm(n, device=self.device)
                for step, indices in enumerate(
                    calibration_order[: min(n, 192 * 96)].split(192)
                ):
                    if step and time.monotonic() >= started + 4150.0:
                        break
                    features = self._normalize(cache[indices].float())
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.cuda,
                    ):
                        self.model(features)

            for module, momentum in zip(bn_layers, momenta):
                module.momentum = momentum

        self.model.eval()
        del cache, optimizer, teacher, parameters, teacher_parameters
        del buffers, teacher_buffers
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        with torch.inference_mode():
            self._predict_one(np.zeros((1, 16000), dtype=np.int16))
        return self

    def _predict_one(self, x):
        pcm = torch.as_tensor(
            np.array(x, dtype=np.int16, order="C", copy=True),
            device=self.device,
        )
        features = self._normalize(self._frontend(pcm))
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
        ):
            return self.model(features).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        self.model.eval()
        result = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            result[i] = self._predict_one(X[i : i + 1]).item()
        return result
