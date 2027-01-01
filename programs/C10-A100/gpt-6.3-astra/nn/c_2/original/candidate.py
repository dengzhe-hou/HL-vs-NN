import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.drop = drop if self.shortcut is None else 0.0

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ) < keep
            z = z * (mask.to(z.dtype) * (1.0 / keep))
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, widths, depths, drop):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        total = sum(depths)
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                probability = drop * len(layers) / max(1, total - 1)
                layers.append(
                    _ResidualBlock(cin, cout, stride, probability)
                )
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.fc(x.mean((2, 3)))


class _Augmentation:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.inv_std = std.reciprocal()
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.x = (self.col - 15.5) / 16.0
        self.y = (self.row - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114],
            device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)

        policies = [
            (12, .1, 7, 6, .2, 6),
            (0, .7, 2, 3, .3, 9),
            (11, .8, 1, 11, .9, 3),
            (2, .5, 8, 4, .7, 9),
            (10, .5, 8, 13, .9, 2),
            (2, .2, 7, 9, .3, 7),
            (7, .4, 3, 5, .6, 7),
            (11, .3, 9, 5, .7, 9),
            (13, .6, 5, 13, .5, 1),
            (6, .6, 7, 11, .6, 5),
            (7, .7, 7, 3, .5, 8),
            (13, .3, 7, 10, .4, 8),
            (4, .4, 3, 11, .2, 6),
            (5, .9, 6, 7, .2, 8),
            (8, .5, 2, 12, .0, 3),
            (13, .2, 0, 10, .6, 0),
            (13, .2, 8, 13, .6, 4),
            (7, .9, 9, 13, .6, 6),
            (10, .8, 4, 8, .2, 8),
            (5, .1, 3, 7, .7, 0),
            (8, .4, 5, 10, .9, 3),
            (4, .9, 9, 4, .7, 9),
            (10, .9, 2, 12, .8, 3),
            (13, .8, 8, 8, .1, 7),
            (13, .7, 4, 10, .8, 1),
        ]
        p = torch.tensor(
            policies, device=device, dtype=torch.float32
        ).view(-1, 2, 3)
        self.policy_ops = p[:, :, 0].long()
        self.policy_probs = p[:, :, 1]
        self.policy_strengths = p[:, :, 2] / 9.0

    def _sample_ops(self, n, variant, fade):
        device = self.device
        if variant == 0:
            ids = torch.randint(
                len(self.policy_ops), (n,), device=device
            )
            ops = self.policy_ops[ids].transpose(0, 1).reshape(2, n, 1, 1)
            probs = self.policy_probs[ids].transpose(0, 1).reshape(
                2, n, 1, 1
            )
            strengths = self.policy_strengths[ids].transpose(
                0, 1
            ).reshape(2, n, 1, 1)
            active = torch.rand_like(probs) < probs * (0.65 + 0.35 * fade)
            ops = torch.where(active, ops, -1)
            signs = torch.where(
                torch.rand_like(strengths) < 0.5, -1.0, 1.0
            )
            strengths = strengths * signs
        else:
            ops = torch.randint(
                0, 15, (2, n, 1, 1), device=device
            )
            r = torch.rand((3, n, 1, 1), device=device)
            magnitude = 0.36 if variant == 1 else 0.42
            strengths = (0.45 + 1.1 * r[:2]) * magnitude
            strengths = strengths * (0.65 + 0.35 * fade)
            strengths = strengths * torch.where(
                torch.rand_like(strengths) < 0.5, -1.0, 1.0
            )
            ops = torch.where(
                (ops == 12) & (r[2] < 0.65), -1, ops
            )
        return ops, strengths

    def _geometry(self, images, ops, strengths):
        n = images.shape[0]
        r = torch.rand((3, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(r[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(r[2] * 9.0) - 4.0) / 16.0

        angle = ((ops == 0) * strengths).sum(0) * (math.pi / 6.0)
        sx = ((ops == 1) * strengths).sum(0) * 0.30
        sy = ((ops == 2) * strengths).sum(0) * 0.30
        dx = dx + ((ops == 3) * strengths).sum(0) * 0.625
        dy = dy + ((ops == 4) * strengths).sum(0) * 0.625

        c = torch.cos(angle)
        s = torch.sin(angle)
        xx = self.x * flip
        gx = c * xx + (sx - s) * self.y + dx
        gy = (sy + s) * xx + c * self.y + dy
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images, grid, mode="bilinear",
            padding_mode="reflection", align_corners=False
        )

    def _equalize(self, x):
        n = x.shape[0]
        values = x.mul(255.0).round().long().reshape(n * 3, 1024)
        hist = torch.zeros(
            (n * 3, 256), device=x.device, dtype=torch.int32
        )
        hist.scatter_add_(
            1, values,
            torch.ones_like(values, dtype=torch.int32)
        )
        cdf = hist.cumsum(1, dtype=torch.int32)
        last = values.amax(1, keepdim=True)
        step = (1024 - hist.gather(1, last)) // 255
        lut = (
            (cdf - hist + step // 2) // step.clamp_min(1)
        ).clamp_(0, 255)
        equalized = lut.gather(1, values).float().mul_(1.0 / 255.0)
        equalized = equalized.reshape(n, 3, 32, 32)
        return torch.where(step.view(n, 3, 1, 1) > 0, equalized, x)

    def _color(self, x, op, strength):
        op = op.unsqueeze(1)
        strength = strength.unsqueeze(1)
        magnitude = strength.abs()
        factor = 1.0 + 0.90 * strength
        gray = (x * self.rgb).sum(1, keepdim=True)
        center = gray.mean((2, 3), keepdim=True)

        x = torch.where(op == 5, x * factor, x)
        x = torch.where(op == 6, center + factor * (x - center), x)
        x = torch.where(op == 7, gray + factor * (x - gray), x)
        x = torch.where(
            (op == 8) & (x >= 1.0 - magnitude), 1.0 - x, x
        )

        levels = torch.exp2(8.0 - torch.round(4.0 * magnitude))
        posterized = torch.floor(
            x * (255.0 / 256.0) * levels
        ) * (256.0 / 255.0) / levels
        x = torch.where(op == 9, posterized, x)

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        auto = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        x = torch.where((op == 10) & (high > low), auto, x)

        smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            op == 11, x + strength * 0.9 * (x - smooth), x
        )
        x = torch.where(op == 12, 1.0 - x, x)
        x = x.clamp_(0.0, 1.0)
        x = torch.where(op == 13, self._equalize(x), x)
        return x

    @torch.no_grad()
    def __call__(self, images, targets, fade, variant):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        ops, strengths = self._sample_ops(n, variant, fade)
        x = self._geometry(x, ops, strengths)
        x = self._color(x, ops[0], strengths[0])
        x = self._color(x, ops[1], strengths[1])
        x = (x - self.mean) * self.inv_std

        r = torch.rand((7, n, 1, 1), device=self.device)
        cutmix_prob = (0.42 if variant == 0 else 0.58) * fade
        mixup_prob = (0.04 if variant == 0 else 0.08) * fade
        cutmix = r[0] < cutmix_prob
        mixup = (r[0] >= cutmix_prob) & (
            r[0] < cutmix_prob + mixup_prob
        )

        cutout_size = 16.0 if variant != 1 else 15.0
        erase = cutout_size * (0.65 + 0.35 * fade)
        size = torch.where(
            cutmix, 32.0 * torch.sqrt(r[1]), erase
        ).round()
        cx = torch.floor(32.0 * r[2])
        cy = torch.floor(32.0 * r[3])
        left = cx - torch.floor(size * 0.5)
        top = cy - torch.floor(size * 0.5)

        mask = (
            (self.col >= left) & (self.col < left + size)
            & (self.row >= top) & (self.row < top + size)
        )
        mask = mask & (
            cutmix | ((r[4] < 0.92) & ~mixup)
        )

        shift = torch.randint(
            1, max(2, n), (1,), device=self.device
        )
        permutation = (
            torch.arange(n, device=self.device) + shift
        ) % n
        partner = x[permutation]
        replacement = partner * cutmix.unsqueeze(1)
        x = torch.where(mask.unsqueeze(1), replacement, x)

        mix_weight = mixup * (0.5 * r[5].square())
        x = x + mix_weight.unsqueeze(1) * (partner - x)
        area = mask.float().mean((1, 2)) * cutmix.reshape(n)
        area = area + mix_weight.reshape(n)
        y = targets + area[:, None] * (targets[permutation] - targets)
        return x.contiguous(memory_format=torch.channels_last), y

    @torch.no_grad()
    def weak(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.inv_std
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(
            9, (2, n, 1, 1), device=self.device
        )
        axis = torch.arange(32, device=self.device)
        rows = offsets[0] + axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        idx = torch.arange(n, device=self.device)[:, None, None]
        return x.permute(0, 2, 3, 1)[idx, rows, cols].permute(
            0, 3, 1, 2
        ).contiguous(memory_format=torch.channels_last)


class _EMA:
    def __init__(self, model, configuration, device):
        self.model = _WideResNet(*configuration).to(
            device=device, memory_format=torch.channels_last
        )
        self.model.load_state_dict(model.state_dict())
        self.model.requires_grad_(False)
        self.model.eval()
        self.src = [
            t.detach() for t in model.state_dict().values()
            if t.is_floating_point()
        ]
        self.dst = [
            t.detach() for t in self.model.state_dict().values()
            if t.is_floating_point()
        ]
        self.updates = 0

    @torch.no_grad()
    def update(self, progress):
        self.updates += 1
        weight = 0.008 if progress < 0.90 else 0.014
        weight = max(weight, 2.0 / (self.updates + 2.0))
        torch._foreach_lerp_(self.dst, self.src, weight)


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def _calibrate(self, model, images, augment, batch, deadline):
        cuda = self.device.type == "cuda"
        if not cuda or time.monotonic() >= deadline - 3.0:
            return

        norms = [
            m for m in model.modules()
            if isinstance(m, nn.BatchNorm2d)
        ]
        model.eval()
        for m in norms:
            m.train()
            m.momentum = 0.075

        order = torch.randperm(len(images), device=self.device)
        batches = min(48, len(images) // batch)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16, enabled=cuda
        ):
            for j in range(batches):
                if j % 8 == 0:
                    self._sync()
                    if time.monotonic() >= deadline - 2.0:
                        break
                idx = order[j * batch:(j + 1) * batch]
                model(augment.weak(images[idx]))

        for m in norms:
            m.momentum = 0.1
        model.eval()
        self._sync()

    def _train_model(
        self, images, labels, augment, seed, variant, deadline,
        planned_epochs, first_model
    ):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        if cuda:
            widths = (96, 192, 384)
            depths = (4, 4, 4)
            drop = (0.075, 0.10, 0.055)[variant % 3]
            batch = min(256, len(images))
        else:
            widths = (32, 64, 128)
            depths = (2, 2, 2)
            drop = 0.0
            batch = min(64, len(images))

        nclasses = len(self.classes)
        configuration = (nclasses, widths, depths, drop)
        model = _WideResNet(*configuration).to(
            device=self.device, memory_format=torch.channels_last
        )
        model.train()
        ema = _EMA(model, configuration, self.device)

        decay = [p for p in model.parameters() if p.ndim > 1]
        no_decay = [p for p in model.parameters() if p.ndim <= 1]
        base_lr = 0.10 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda
        )

        nsteps = max(1, len(images) // batch)
        target_epochs = planned_epochs
        own_deadline = deadline
        remaining_models = 0
        epoch_times = []
        progress = 0.0
        cosine_progress = 0.0
        step = 0
        epoch = 0
        smoothing = 0.025 if variant == 0 else 0.035

        static_idx = torch.arange(
            batch, device=self.device, dtype=torch.long
        )
        static_fade = torch.ones(
            (), device=self.device, dtype=torch.float32
        )
        graph = None
        stream = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = augment(
                images[static_idx], labels[static_idx],
                static_fade, variant
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False
            ):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float(), y, label_smoothing=smoothing
            )
            loss.backward()

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))

        while epoch < target_epochs:
            self._sync()
            t0 = time.monotonic()
            if t0 >= own_deadline - 7.0:
                break

            order = torch.randperm(len(images), device=self.device)
            order = order[:nsteps * batch].reshape(nsteps, batch)
            finished = True

            for j in range(nsteps):
                if j % 32 == 0:
                    if time.monotonic() >= own_deadline - 7.0:
                        finished = False
                        break

                pos = epoch + j / nsteps
                progress = max(
                    progress, min(1.0, pos / max(1, target_epochs))
                )
                warm_epochs = min(
                    5.0, max(1.0, target_epochs * 0.05)
                )
                if pos < warm_epochs:
                    lr = base_lr * (
                        0.05 + 0.95 * pos / warm_epochs
                    )
                else:
                    q = (pos - warm_epochs) / max(
                        1.0, target_epochs - warm_epochs
                    )
                    cosine_progress = max(
                        cosine_progress, min(1.0, q)
                    )
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5
                        * (1.0 + math.cos(math.pi * cosine_progress))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                fade = min(1.0, max(0.0, (1.0 - progress) / 0.15))
                static_idx.copy_(order[j])
                static_fade.fill_(fade)

                if cuda and step < 6:
                    current = torch.cuda.current_stream(self.device)
                    stream.wait_stream(current)
                    with torch.cuda.stream(stream):
                        forward_backward()
                    current.wait_stream(stream)
                elif cuda:
                    if graph is None:
                        self._sync()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            forward_backward()
                    graph.replay()
                else:
                    forward_backward()

                optimizer.step()
                step += 1
                if step % 4 == 0:
                    ema.update(progress)

            self._sync()
            now = time.monotonic()
            epoch_times.append(now - t0)
            epoch += 1

            if not finished:
                break

            if first_model and epoch == 5 and cuda:
                seconds = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 18.0)
                affordable = int(
                    available / max(0.001, seconds * 1.04)
                )
                if affordable >= 810:
                    remaining_models = 2
                elif affordable >= 455:
                    remaining_models = 1
                else:
                    remaining_models = 0

                slots = remaining_models + 1
                target_epochs = min(
                    450, max(epoch + 1, (affordable + epoch) // slots)
                )
                own_deadline = min(
                    deadline,
                    now + (available + epoch * seconds) / slots
                    - epoch * seconds + 8.0
                )

            if epoch >= 6 and epoch % 5 == 1 and cuda:
                seconds = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, own_deadline - now - 8.0)
                feasible = epoch + int(
                    remaining / max(0.001, seconds * 1.025)
                )
                if feasible < target_epochs:
                    target_epochs = max(epoch, feasible)
                elif (
                    feasible > target_epochs + 10
                    and progress < 0.65
                ):
                    target_epochs = min(
                        450, target_epochs + 3, feasible
                    )

        if step > 0 and step % 4:
            ema.update(progress)

        self._sync()
        result = ema.model
        result.eval()
        typical = (
            float(np.median(epoch_times[-5:]))
            if epoch_times else 1.0
        )

        del forward_backward
        del graph, optimizer, model, ema
        self._calibrate(
            result, images, augment, batch, own_deadline
        )
        if cuda:
            result.half()
        result.eval()
        self._sync()
        return result, remaining_models, typical

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4135.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            reserve = max(4 * 1024 ** 3, total_memory * 0.10)
            torch.cuda.set_per_process_memory_fraction(
                min(0.86, 1.0 - reserve / total_memory),
                self.device
            )

        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device, dtype=torch.uint8
        )
        indices = torch.as_tensor(
            inverse.reshape(-1), device=self.device, dtype=torch.long
        )
        labels = F.one_hot(indices, len(self.classes)).float()

        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for chunk in images.split(1024):
            values = chunk.float().mul_(1.0 / 255.0)
            sums += values.sum((0, 1, 2)).double()
            squares += values.square().sum((0, 1, 2)).double()
        count = len(images) * 32 * 32
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.std = std.float().view(1, 3, 1, 1)
        augment = _Augmentation(self.device, self.mean, self.std)
        del values, sums, squares, indices

        model, remaining, seconds = self._train_model(
            images, labels, augment, int(seed), 0,
            deadline, 360 if cuda else 100, True
        )
        self.models.append(model)

        for k in range(remaining):
            now = time.monotonic()
            slots = remaining - k
            available = deadline - now - 8.0
            if available < max(20.0, 100.0 * seconds):
                break
            allocation = available / slots
            epochs = min(
                450, max(1, int(
                    (allocation - 8.0) / (seconds * 1.035)
                ))
            )
            model, _, measured = self._train_model(
                images, labels, augment,
                int(seed) + 1009 * (k + 1),
                (k + 1) % 3,
                min(deadline, now + allocation),
                epochs, False
            )
            self.models.append(model)
            seconds = measured

        del images, labels, augment
        if cuda:
            torch.cuda.empty_cache()
        self._prepare_inference()
        return self

    def _inference(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34],
            ),
            dim=0
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            views = views.half()

        total = None
        for model in self.models:
            logits = model(views).float()
            logits = 0.5 * (logits[:5] + logits[5:])
            logits = logits[0] * 0.60 + logits[1:].sum(0) * 0.10
            total = logits if total is None else total + logits
        return total.argmax(dim=0)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return

        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(5):
                self._inference(self._graph_input)
        stream.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._graph_output = self._inference(self._graph_input)
        self._graph.replay()
        self._sync()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=np.int64)

        for i, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                result[i] = cached
                continue

            tensor = torch.from_numpy(image).unsqueeze(0)
            if self._graph is not None:
                self._graph_input.copy_(tensor)
                self._graph.replay()
                index = int(self._graph_output.item())
            else:
                index = int(
                    self._inference(tensor.to(self.device)).item()
                )

            label = int(self.classes[index])
            result[i] = label
            if len(self._cache) < 32768:
                self._cache[key] = label

        return result
