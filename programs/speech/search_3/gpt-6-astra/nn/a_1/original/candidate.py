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

    def fuse(self):
        self.conv1 = nn.utils.fusion.fuse_conv_bn_eval(self.conv1, self.bn1)
        self.conv2 = nn.utils.fusion.fuse_conv_bn_eval(self.conv2, self.bn2)
        self.bn1 = nn.Identity()
        self.bn2 = nn.Identity()
        if isinstance(self.skip, nn.Sequential):
            self.skip = nn.utils.fusion.fuse_conv_bn_eval(
                self.skip[0], self.skip[1]
            )


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=(2, 1), padding=1, bias=False),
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
        self.head = nn.Linear(96 * 4 * 2, classes)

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
        z = self.blocks(self.stem(x)).float()
        mean = z.mean(dim=-1)
        std = (z.var(dim=-1, unbiased=False) + 1e-5).sqrt()
        pooled = torch.cat((mean.flatten(1), std.flatten(1)), dim=1)
        return self.head(self.dropout(pooled))

    def fuse(self):
        self.eval()
        self.stem = nn.Sequential(
            nn.utils.fusion.fuse_conv_bn_eval(self.stem[0], self.stem[1]),
            nn.ReLU(inplace=True),
        )
        for block in self.blocks:
            block.fuse()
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
        self.mel /= self.mel.sum(dim=1, keepdim=True).clamp_min(1e-8)
        self.freq_positions = torch.arange(64, device=d)[None, :, None]
        self.time_positions = torch.arange(101, device=d)[None, None, :]

    @torch.no_grad()
    def _features(self, raw):
        x = raw.float().mul_(1.0 / 32768.0)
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
        z = torch.maximum(
            z, z.amax(dim=(1, 2), keepdim=True) - 18.420680744
        )
        variance, mean = torch.var_mean(
            z, dim=(1, 2), unbiased=False, keepdim=True
        )
        return (z - mean) * torch.rsqrt(variance + 1e-5)

    @torch.no_grad()
    def _augment(self, features, progress):
        n = features.shape[0]
        d = features.device
        strength = 1.0 if progress < 0.8 else 0.65
        theta = torch.zeros(n, 2, 3, device=d)
        theta[:, 0, 0].uniform_(0.85, 1.15)
        theta[:, 1, 1].uniform_(0.94, 1.06)
        theta[:, 0, 2].uniform_(-0.18, 0.18)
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

        z.mul_(torch.empty(n, 1, 1, device=d).uniform_(0.9, 1.1))
        z.add_(torch.empty(n, 1, 1, device=d).uniform_(-0.1, 0.1))

        max_frequency_width = int(8 * strength)
        max_time_width = int(12 * strength)
        for _ in range(2):
            width = torch.randint(
                0, max_frequency_width + 1, (n, 1, 1), device=d
            )
            start = (torch.rand(n, 1, 1, device=d) * (65 - width)).floor()
            mask = (
                (self.freq_positions >= start)
                & (self.freq_positions < start + width)
            )
            z.masked_fill_(mask, 0)

            width = torch.randint(
                0, max_time_width + 1, (n, 1, 1), device=d
            )
            start = (torch.rand(n, 1, 1, device=d) * (102 - width)).floor()
            mask = (
                (self.time_positions >= start)
                & (self.time_positions < start + width)
            )
            z.masked_fill_(mask, 0)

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
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self._setup_frontend()
        n = len(X_train)
        labels = torch.as_tensor(
            np.array(y_train, dtype=np.int64, order="C", copy=True),
            device=self.device,
        )
        classes = int(labels.max().item()) + 1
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
        del raw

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
            lr=0.0025,
            betas=(0.9, 0.98),
            eps=1e-8,
            foreach=True,
        )

        counts = torch.bincount(labels, minlength=classes).float()
        class_weights = counts.clamp_min(1).pow(-0.35)
        class_weights /= (class_weights * counts).sum() / n

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(model.buffers())
        ema_buffers = list(ema.buffers())

        batch_size = 256 if use_cuda else 48
        max_epochs = 180 if use_cuda else 30
        steps_per_epoch = math.ceil(n / batch_size)
        total_steps = max_epochs * steps_per_epoch
        warmup_steps = 2 * steps_per_epoch

        if use_cuda:
            torch.cuda.synchronize()
        train_started = time.monotonic()
        train_deadline = started + 4050.0
        available = max(1.0, train_deadline - train_started)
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
                    if checked_time >= train_deadline:
                        finished = True
                        break

                wall_progress = (checked_time - train_started) / available
                progress = min(
                    1.0,
                    max(step / max(1, total_steps - 1), wall_progress),
                )
                warmup = min(1.0, (step + 1) / max(1, warmup_steps))
                lr = (
                    0.000015
                    + 0.002485 * 0.5 * (1.0 + math.cos(math.pi * progress))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = lr

                z = self._augment(features[indices], progress)
                target = labels[indices]
                m = len(indices)
                mix_probability = 0.6 if progress < 0.8 else 0.15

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
                        label_smoothing=0.025,
                    )
                    loss = lam * class_weights[target] * first_loss
                    if lam < 1.0:
                        second_loss = F.cross_entropy(
                            logits,
                            second_target,
                            reduction="none",
                            label_smoothing=0.025,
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
                            if destination.is_floating_point():
                                destination.lerp_(source, 1.0 - decay)
                            else:
                                destination.copy_(source)

                if step % 128 == 0:
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise FloatingPointError("Non-finite training loss")
                step += 1

            if finished:
                break

        del optimizer, model, parameters, buffers
        del decay_parameters, other_parameters
        del z, logits, loss, first_loss

        # Re-estimate running statistics with the averaged network and
        # unmasked training features, matching the inference distribution.
        ema.eval()
        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        calibration_deadline = started + 4160.0
        if time.monotonic() < calibration_deadline - 5.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            calibration_order = torch.randperm(n, device=self.device)
            calibration_batches = 0
            with torch.no_grad():
                for indices in calibration_order[:min(n, 24576)].split(256):
                    if calibration_batches and calibration_batches % 4 == 0:
                        if use_cuda:
                            torch.cuda.synchronize()
                        if time.monotonic() >= calibration_deadline:
                            break
                    z = features[indices, None].float()
                    if use_cuda:
                        z = z.contiguous(memory_format=torch.channels_last)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        ema(z)
                    calibration_batches += 1

        ema.eval()
        self.model = ema.float().fuse()
        del features, labels, ema_parameters, ema_buffers
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Warm up the exact singleton execution path used by predict.
        with torch.inference_mode():
            raw = torch.zeros(
                (1, 16000), dtype=torch.int16, device=self.device
            )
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
        result = np.empty(n, dtype=np.int64)
        if n == 0:
            return result

        use_cuda = self.device.type == "cuda"
        predictions = torch.empty(
            n, dtype=torch.int64, device=self.device
        )

        # Always evaluate individual samples with the same tensor shapes.
        # Transfer chunks only to reduce host-to-device transfer overhead.
        for start in range(0, n, 256):
            raw_chunk = torch.as_tensor(
                np.array(X[start:start + 256], order="C", copy=True),
                device=self.device,
            )
            for offset in range(len(raw_chunk)):
                z = self._features(raw_chunk[offset:offset + 1])[:, None]
                if use_cuda:
                    z = z.contiguous(memory_format=torch.channels_last)
                predictions[start + offset] = self.model(z).argmax(dim=1)[0]

        result[:] = predictions.cpu().numpy()
        return result
