import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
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
        gate = z.mean((2, 3), keepdim=True)
        gate = torch.sigmoid(self.se2(F.relu(self.se1(gate), inplace=True)))
        return F.relu(residual + z * gate, inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                1, 32, 5, stride=(2, 1), padding=2, bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _Block(32, 32),
            _Block(32, 32),
            _Block(32, 48, (2, 2)),
            _Block(48, 48),
            _Block(48, 80, (2, 2)),
            _Block(80, 80),
            _Block(80, 128, (2, 1)),
            _Block(128, 128),
        )
        self.dropout = nn.Dropout(0.15)
        self.head = nn.Linear(256, classes)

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
            if isinstance(module, _Block):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        z = self.blocks(self.stem(x)).float().mean(dim=2)
        mean = z.mean(dim=-1)
        std = (z.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        return self.head(self.dropout(torch.cat((mean, std), dim=1)))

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
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700.0 * (
            torch.linspace(
                math.log1p(20.0 / 700.0),
                math.log1p(7600.0 / 700.0),
                66,
                device=d,
            ).exp() - 1.0
        )
        frequencies = torch.arange(257, device=d) * 31.25
        left = (frequencies[None] - edges[:-2, None]) / (
            edges[1:-1] - edges[:-2]
        )[:, None]
        right = (edges[2:, None] - frequencies[None]) / (
            edges[2:] - edges[1:-1]
        )[:, None]
        self.mel = torch.minimum(left, right).clamp_min_(0)
        self.mel /= self.mel.sum(1, keepdim=True).clamp_min(1e-8)
        self.freq_positions = torch.arange(64, device=d)[None, :, None]
        self.time_positions = torch.arange(101, device=d)[None, None, :]

    @torch.no_grad()
    def _features(self, x):
        x = x.float().mul(1.0 / 32768.0)
        x = x - x.mean(1, keepdim=True)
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
        z = torch.maximum(
            z, z.amax(dim=(1, 2), keepdim=True) - 18.420680744
        )
        mean = z.mean(dim=(1, 2), keepdim=True)
        variance = z.var(dim=(1, 2), unbiased=False, keepdim=True)
        return (z - mean) * torch.rsqrt(variance + 1e-5)

    @torch.no_grad()
    def _augment(self, features, strength):
        n = features.shape[0]
        d = self.device
        theta = torch.zeros(n, 2, 3, device=d)
        theta[:, 0, 0].uniform_(
            1.0 - 0.15 * strength, 1.0 + 0.15 * strength
        )
        theta[:, 1, 1].uniform_(
            1.0 - 0.06 * strength, 1.0 + 0.06 * strength
        )
        theta[:, 0, 2].uniform_(-0.18 * strength, 0.18 * strength)
        theta[:, 1, 2].uniform_(-0.025 * strength, 0.025 * strength)
        grid = F.affine_grid(theta, (n, 1, 64, 101), align_corners=False)
        z = F.grid_sample(
            features[:, None].float(),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[:, 0]
        z.mul_(torch.empty(n, 1, 1, device=d).uniform_(0.9, 1.1))
        z.add_(torch.empty(n, 1, 1, device=d).uniform_(-0.10, 0.10))

        max_frequency = max(1, int(8 * strength))
        max_time = max(1, int(12 * strength))
        for _ in range(2):
            width = torch.randint(
                0, max_frequency + 1, (n, 1, 1), device=d
            )
            start = (torch.rand(n, 1, 1, device=d) * (65 - width)).floor()
            z.masked_fill_(
                (self.freq_positions >= start)
                & (self.freq_positions < start + width),
                0.0,
            )
            width = torch.randint(0, max_time + 1, (n, 1, 1), device=d)
            start = (torch.rand(n, 1, 1, device=d) * (102 - width)).floor()
            z.masked_fill_(
                (self.time_positions >= start)
                & (self.time_positions < start + width),
                0.0,
            )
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
        self.model = None

        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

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

        for start in range(0, n, 256):
            raw = torch.as_tensor(
                np.array(X_train[start:start + 256], order="C", copy=True),
                device=self.device,
            )
            features[start:start + len(raw)].copy_(self._features(raw))
        del raw

        model = _Network(classes).to(self.device)
        ema = _Network(classes).to(self.device)
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        if use_cuda:
            model.to(memory_format=torch.channels_last)
            ema.to(memory_format=torch.channels_last)

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(model.buffers())
        ema_buffers = list(ema.buffers())
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [p for p in parameters if p.ndim >= 2],
                    "weight_decay": 0.006,
                },
                {
                    "params": [p for p in parameters if p.ndim < 2],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.0025,
            betas=(0.9, 0.98),
            eps=1e-8,
            foreach=True,
        )

        counts = torch.bincount(labels, minlength=classes).float()
        class_weights = counts.clamp_min(1).pow(-0.25)
        class_weights /= (class_weights * counts).sum() / n

        batch_size = 192 if use_cuda else 48
        max_epochs = 180
        steps_per_epoch = math.ceil(n / batch_size)
        total_steps = max_epochs * steps_per_epoch
        warmup_steps = steps_per_epoch
        if use_cuda:
            torch.cuda.synchronize()
        train_started = time.monotonic()
        deadline = started + 4040.0
        available = max(1.0, deadline - train_started)
        checked_time = train_started
        step = 0
        finished = False
        model.train()

        for epoch in range(max_epochs):
            permutation = torch.randperm(n, device=self.device)
            for indices in permutation.split(batch_size):
                if step % 16 == 0:
                    if use_cuda:
                        torch.cuda.synchronize()
                    checked_time = time.monotonic()
                    if checked_time >= deadline:
                        finished = True
                        break

                progress = min(
                    1.0,
                    max(
                        step / max(1, total_steps - 1),
                        (checked_time - train_started) / available,
                    ),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = (
                    0.00001
                    + 0.00249 * 0.5 * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = lr

                strength = 1.0 - 0.45 * max(0.0, (progress - 0.75) / 0.25)
                z = self._augment(features[indices], strength)
                target = labels[indices]
                m = len(indices)
                mix_probability = 0.55 if progress < 0.8 else 0.15
                if m > 1 and rng.random() < mix_probability:
                    lam = float(rng.beta(0.2, 0.2))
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
                    logits = model(z).float()
                    first_loss = F.cross_entropy(
                        logits,
                        target,
                        reduction="none",
                        label_smoothing=0.02,
                    )
                    loss = lam * class_weights[target] * first_loss
                    if lam < 1.0:
                        second_loss = F.cross_entropy(
                            logits,
                            second_target,
                            reduction="none",
                            label_smoothing=0.02,
                        )
                        loss = loss + (
                            (1.0 - lam)
                            * class_weights[second_target]
                            * second_loss
                        )
                    loss = loss.mean()

                loss.backward()
                nn.utils.clip_grad_norm_(parameters, 5.0, foreach=True)
                optimizer.step()

                if step % 4 == 0:
                    with torch.no_grad():
                        decay = min(0.98, (step + 1.0) / (step + 20.0))
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        for destination, source in zip(ema_buffers, buffers):
                            destination.copy_(source)

                if step % 128 == 0:
                    if not torch.isfinite(loss.detach()).item():
                        raise FloatingPointError("Non-finite training loss")
                step += 1
            if finished:
                break

        if step == 0:
            raise RuntimeError("Training budget exhausted during preprocessing.")

        del optimizer, model, parameters, buffers
        ema.float().eval()

        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        calibration_order = torch.randperm(n, device=self.device)
        calibration_batches = min(96, math.ceil(n / batch_size))
        with torch.no_grad():
            for j in range(calibration_batches):
                indices = calibration_order[j * batch_size:(j + 1) * batch_size]
                z = features[indices].float()[:, None]
                if use_cuda:
                    z = z.contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    ema(z)
                if j % 8 == 7:
                    if use_cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= started + 4150.0:
                        break

        self.model = ema.eval().fuse()
        if use_cuda:
            self.model.to(memory_format=torch.channels_last)
        del features, labels, calibration_order, ema_parameters, ema_buffers
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        with torch.inference_mode():
            raw = torch.zeros((1, 16000), dtype=torch.int16, device=self.device)
            z = self._features(raw)[:, None]
            if use_cuda:
                z = z.contiguous(memory_format=torch.channels_last)
            self.model(z)
            if use_cuda:
                torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Call fit before predict.")
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        use_cuda = self.device.type == "cuda"
        predictions = torch.empty(n, dtype=torch.int64, device=self.device)

        for i in range(n):
            raw = torch.as_tensor(
                np.array(X[i:i + 1], order="C", copy=True),
                device=self.device,
            )
            z = self._features(raw)[:, None]
            if use_cuda:
                z = z.contiguous(memory_format=torch.channels_last)
            predictions[i] = self.model(z).argmax(dim=1)[0]

        return predictions.cpu().numpy()
