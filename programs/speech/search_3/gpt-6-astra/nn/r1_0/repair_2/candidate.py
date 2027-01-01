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
        hidden = max(8, cout // 8)
        self.se1 = nn.Conv2d(cout, hidden, 1)
        self.se2 = nn.Conv2d(hidden, cout, 1)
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
        z = F.relu(self.bn1(self.conv1(x)), inplace=True)
        z = self.bn2(self.conv2(z))
        gate = z.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid(self.se2(F.relu(self.se1(gate), inplace=True)))
        return F.relu(residual + z * gate, inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _ResidualBlock(24, 24),
            _ResidualBlock(24, 24),
            _ResidualBlock(24, 40, (2, 2)),
            _ResidualBlock(40, 40),
            _ResidualBlock(40, 64, (2, 2)),
            _ResidualBlock(64, 64),
            _ResidualBlock(64, 96, (2, 1)),
            _ResidualBlock(96, 96),
        )
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(192, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _ResidualBlock):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        z = self.blocks(self.stem(x))
        z = z.float().mean(dim=2)
        mean = z.mean(dim=-1)
        std = (z.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        return self.head(self.dropout(torch.cat((mean, std), dim=1)))


class Classifier:
    def __init__(self):
        self.model = None

    def _setup_frontend(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        lo = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
        hi = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
        edges = 700.0 * (
            torch.pow(10.0, torch.linspace(lo, hi, 66, device=d) / 2595.0)
            - 1.0
        )
        frequencies = torch.arange(257, device=d) * (16000.0 / 512.0)
        left = (frequencies[None, :] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - frequencies[None, :]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        self.mel = torch.minimum(left, right).clamp_min_(0.0)
        self.mel /= self.mel.sum(dim=1, keepdim=True).clamp_min(1e-8)
        self.freq_positions = torch.arange(64, device=d)[None, :, None]
        self.time_positions = torch.arange(101, device=d)[None, None, :]

    @torch.no_grad()
    def _features(self, x):
        x = x.float().mul(1.0 / 32768.0)
        x = x - x.mean(dim=1, keepdim=True)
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
        z = torch.matmul(self.mel, power).clamp_min_(1e-10).log_()
        floor = z.amax(dim=(1, 2), keepdim=True) - 18.420680744
        z = torch.maximum(z, floor)
        mean = z.mean(dim=(1, 2), keepdim=True)
        variance = z.var(dim=(1, 2), unbiased=False, keepdim=True)
        return (z - mean) * torch.rsqrt(variance + 1e-5)

    @torch.no_grad()
    def _augment(self, features):
        n = features.shape[0]
        d = features.device
        theta = torch.zeros(n, 2, 3, device=d)
        theta[:, 0, 0].uniform_(0.85, 1.15)
        theta[:, 1, 1].uniform_(0.96, 1.04)
        theta[:, 0, 2].uniform_(-0.16, 0.16)
        theta[:, 1, 2].uniform_(-0.025, 0.025)
        grid = F.affine_grid(
            theta, (n, 1, 64, 101), align_corners=False
        )
        z = F.grid_sample(
            features[:, None].float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[:, 0]

        z = z * torch.empty(n, 1, 1, device=d).uniform_(0.9, 1.1)
        z = z + torch.empty(n, 1, 1, device=d).uniform_(-0.12, 0.12)

        for _ in range(2):
            width = torch.randint(0, 9, (n, 1, 1), device=d)
            start = (
                torch.rand(n, 1, 1, device=d) * (65 - width)
            ).floor()
            mask = (
                (self.freq_positions >= start)
                & (self.freq_positions < start + width)
            )
            z.masked_fill_(mask, 0.0)

            width = torch.randint(0, 13, (n, 1, 1), device=d)
            start = (
                torch.rand(n, 1, 1, device=d) * (102 - width)
            ).floor()
            mask = (
                (self.time_positions >= start)
                & (self.time_positions < start + width)
            )
            z.masked_fill_(mask, 0.0)
        return z[:, None]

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
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self._setup_frontend()
        n = len(X_train)
        labels_np = np.array(y_train, dtype=np.int64, order="C", copy=True)
        classes = int(labels_np.max()) + 1
        labels = torch.as_tensor(labels_np, device=self.device)

        features = torch.empty(
            (n, 64, 101),
            dtype=torch.float16 if use_cuda else torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            for start in range(0, n, 256):
                raw = torch.as_tensor(
                    np.array(
                        X_train[start:start + 256], order="C", copy=True
                    ),
                    device=self.device,
                )
                features[start:start + len(raw)].copy_(self._features(raw))

        model = _Network(classes).to(self.device)
        ema = _Network(classes).to(self.device)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        if use_cuda:
            model.to(memory_format=torch.channels_last)
            ema.to(memory_format=torch.channels_last)

        decay_parameters = []
        other_parameters = []
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {"params": decay_parameters, "weight_decay": 0.008},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.002,
            betas=(0.9, 0.98),
            eps=1e-8,
            foreach=True,
        )

        counts = torch.bincount(labels, minlength=classes).float()
        class_weights = counts.clamp_min(1).rsqrt()
        class_weights /= (
            class_weights * counts
        ).sum() / max(1, n)

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(model.buffers())
        ema_buffers = list(ema.buffers())

        batch_size = 192 if use_cuda else 48
        max_epochs = 150 if use_cuda else 30
        steps_per_epoch = math.ceil(n / batch_size)
        total_steps = max_epochs * steps_per_epoch
        warmup_steps = max(1, 3 * steps_per_epoch)
        train_started = time.monotonic()
        deadline = started + 4100.0
        available = max(1.0, deadline - train_started)
        step = 0
        finished = False
        checked_time = train_started

        model.train()
        for epoch in range(max_epochs):
            permutation = torch.randperm(n, device=self.device)
            for indices in permutation.split(batch_size):
                if step % 8 == 0:
                    checked_time = time.monotonic()
                    if checked_time >= deadline:
                        finished = True
                        break

                wall_progress = (checked_time - train_started) / available
                progress = min(
                    1.0, max(step / max(1, total_steps - 1), wall_progress)
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                learning_rate = (
                    0.000012
                    + 0.001988 * 0.5 * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                z = self._augment(features[indices])
                target = labels[indices]
                m = len(indices)

                mix_probability = 0.65 if progress < 0.85 else 0.25
                if rng.random() < mix_probability and m > 1:
                    lam = float(rng.beta(0.25, 0.25))
                    lam = max(lam, 1.0 - lam)
                    order = torch.randperm(m, device=self.device)
                    z = z.mul(lam).add_(z[order], alpha=1.0 - lam)
                    second_target = target[order]
                else:
                    lam = 1.0
                    second_target = target

                if use_cuda:
                    z = z.contiguous(memory_format=torch.channels_last)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = model(z)
                    first_loss = F.cross_entropy(
                        logits.float(),
                        target,
                        reduction="none",
                        label_smoothing=0.035,
                    )
                    first_weight = class_weights[target]
                    if lam < 1.0:
                        second_loss = F.cross_entropy(
                            logits.float(),
                            second_target,
                            reduction="none",
                            label_smoothing=0.035,
                        )
                        second_weight = class_weights[second_target]
                        loss = (
                            lam * first_weight * first_loss
                            + (1.0 - lam) * second_weight * second_loss
                        ).mean()
                    else:
                        loss = (first_weight * first_loss).mean()

                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0, foreach=True)
                optimizer.step()

                if step % 4 == 0:
                    with torch.no_grad():
                        ema_decay = min(0.98, (step + 1.0) / (step + 20.0))
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - ema_decay
                        )
                        for destination, source in zip(ema_buffers, buffers):
                            destination.copy_(source)

                if step % 128 == 0:
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise FloatingPointError("Non-finite training loss")
                step += 1

            if finished:
                break

        self.model = ema.float().eval()
        del optimizer, model, features
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        result = np.empty(len(X), dtype=np.int64)
        if len(X) == 0:
            return result

        predictions = torch.empty(
            len(X), dtype=torch.int64, device=self.device
        )
        use_cuda = self.device.type == "cuda"

        for i in range(len(X)):
            raw = torch.as_tensor(
                np.array(X[i:i + 1], order="C", copy=True),
                device=self.device,
            )
            z = self._features(raw)[:, None]
            if use_cuda:
                z = z.contiguous(memory_format=torch.channels_last)
            predictions[i] = self.model(z).argmax(dim=1)[0]

        result[:] = predictions.cpu().numpy()
        return result
