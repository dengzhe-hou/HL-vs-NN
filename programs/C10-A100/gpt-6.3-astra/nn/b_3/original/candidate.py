import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 8)
        hidden = ((hidden + 15) // 16) * 16
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x):
        z = x.mean((2, 3))
        z = self.expand(F.silu(self.reduce(z)))
        return x * (2.0 * torch.sigmoid(z))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, attention):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.skip = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if stride != 1 or cin != cout else None
        )
        self.attention = _SE(cout) if attention else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.skip is None else self.skip(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        z = self.attention(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep).to(z.dtype)
            z = z * (mask / keep)
        return shortcut + z


class _Network(nn.Module):
    def __init__(self, classes, variant, small=False):
        super().__init__()
        if small:
            widths = (32, 64, 128)
            depths = (2, 2, 2)
            stem = 16
        elif variant % 3 == 0:
            widths = (96, 224, 448)
            depths = (3, 4, 5)
            stem = 32
        elif variant % 3 == 1:
            widths = (112, 224, 448)
            depths = (4, 4, 4)
            stem = 32
        else:
            widths = (96, 192, 448)
            depths = (4, 5, 5)
            stem = 32

        self.stem = nn.Conv2d(3, stem, 3, 1, 1, bias=False)
        blocks = []
        cin = stem
        max_drop = (0.085, 0.055, 0.10)[variant % 3]
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                drop = max_drop * len(blocks) / max(1, sum(depths) - 1)
                attention = (
                    not small
                    and stage >= 1
                    and variant % 3 != 1
                    and (stage == 2 or j % 2 == 1)
                )
                blocks.append(_Block(cin, width, stride, drop, attention))
                cin = width

        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, _SE):
                nn.init.kaiming_normal_(m.reduce.weight, nonlinearity="relu")
                nn.init.zeros_(m.expand.weight)

        nn.init.normal_(self.fc.weight, std=0.01)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.invstd = std.reciprocal()

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.x = (self.col - 15.5) / 16.0
        self.y = (self.row - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

        policies = [
            [13, .1, 7, 6, .2, 6],
            [0, .7, 2, 3, .3, 9],
            [11, .8, 1, 11, .9, 3],
            [2, .5, 8, 4, .7, 9],
            [10, .5, 8, 12, .9, 2],
            [2, .2, 7, 9, .3, 7],
            [7, .4, 3, 5, .6, 7],
            [11, .3, 9, 5, .7, 9],
            [12, .6, 5, 12, .5, 1],
            [6, .6, 7, 11, .6, 5],
            [7, .7, 7, 3, .5, 8],
            [12, .3, 7, 10, .4, 8],
            [4, .4, 3, 11, .2, 6],
            [5, .9, 6, 7, .2, 8],
            [8, .5, 2, 13, .0, 3],
            [12, .2, 0, 10, .6, 0],
            [12, .2, 8, 12, .6, 4],
            [7, .9, 9, 12, .6, 6],
            [10, .8, 4, 8, .2, 8],
            [5, .1, 3, 7, .7, 0],
            [8, .4, 5, 10, .9, 3],
            [4, .9, 9, 4, .7, 9],
            [10, .9, 2, 8, .8, 3],
            [12, .8, 8, 13, .1, 3],
            [4, .7, 9, 10, .9, 1],
        ]
        self.policies = torch.tensor(
            policies, device=device, dtype=torch.float32
        ).view(-1, 2, 3)

    def _operations(self, n, variant, fade):
        rand = torch.rand((8, n, 1, 1), device=self.device)
        ops = torch.randint(0, 16, (2, n, 1, 1), device=self.device)
        ops = torch.where(
            (ops == 13) & (rand[0:2] > .22), 15, ops
        )

        magnitude = (0.36, 0.34, 0.40)[variant % 3]
        strength = magnitude * (0.45 + 1.10 * rand[2:4])

        if variant % 3 != 0:
            choice = torch.randint(
                0, self.policies.shape[0], (n,), device=self.device
            )
            policy = self.policies[choice].transpose(0, 1)
            aa_ops = policy[:, :, 0, None, None].long()
            aa_prob = policy[:, :, 1, None, None]
            aa_strength = policy[:, :, 2, None, None] / 9.0
            aa_ops = torch.where(rand[0:2] < aa_prob, aa_ops, 15)
            use_aa = rand[6] < (0.75 if variant % 3 == 1 else 0.35)
            ops = torch.where(use_aa, aa_ops, ops)
            strength = torch.where(use_aa, aa_strength, strength)

        strength = strength * torch.where(rand[4:6] < .5, -1.0, 1.0)
        strength = strength * (0.72 + 0.28 * fade)
        ops = torch.where(rand[7] < (0.75 + 0.25 * fade), ops, 15)
        return ops, strength

    def _geometry(self, images, ops, strengths):
        n = images.shape[0]
        r = torch.rand((3, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < .5, -1.0, 1.0)
        dx = (torch.floor(9.0 * r[1]) - 4.0) / 16.0
        dy = (torch.floor(9.0 * r[2]) - 4.0) / 16.0

        angle = ((ops == 0) * strengths).sum(0) * (math.pi / 6.0)
        shear_x = ((ops == 1) * strengths).sum(0) * 0.30
        shear_y = ((ops == 2) * strengths).sum(0) * 0.30
        dx = dx + ((ops == 3) * strengths).sum(0) * 0.62
        dy = dy + ((ops == 4) * strengths).sum(0) * 0.62

        c = torch.cos(angle)
        s = torch.sin(angle)
        xx = self.x * flip
        gx = c * xx + (shear_x - s) * self.y + dx
        gy = (shear_y + s) * xx + c * self.y + dy
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False
        )

    def _equalize(self, x):
        n = x.shape[0]
        values = (x * 255.0).round().long().reshape(n, 3, -1)
        hist = torch.zeros(
            (n, 3, 256), device=x.device, dtype=torch.int32
        )
        hist.scatter_add_(2, values, torch.ones_like(values, dtype=torch.int32))
        cumulative = hist.cumsum(2, dtype=torch.int32)
        last = 255 - hist.flip(2).ne(0).int().argmax(2, keepdim=True)
        last_count = hist.gather(2, last)
        step = (1024 - last_count) // 255
        lut = (
            (cumulative - hist + step // 2) // step.clamp_min(1)
        ).clamp_(0, 255)
        result = lut.gather(2, values).float() * (1.0 / 255.0)
        return torch.where(
            step > 0, result, x.reshape(n, 3, -1)
        ).reshape_as(x)

    def _color(self, x, op, strength):
        op = op.unsqueeze(1)
        strength = strength.unsqueeze(1)
        magnitude = strength.abs()
        factor = 1.0 + 0.9 * strength

        gray = (x * self.rgb).sum(1, keepdim=True)
        center = gray.mean((2, 3), keepdim=True)
        x = torch.where(op == 5, x * factor, x)
        x = torch.where(op == 6, center + factor * (x - center), x)
        x = torch.where(op == 7, gray + factor * (x - gray), x)
        x = torch.where(
            (op == 8) & (x >= 1.0 - magnitude), 1.0 - x, x
        )

        levels = torch.exp2(8.0 - torch.round(4.0 * magnitude))
        posterized = torch.floor(x * (255.0 / 256.0) * levels)
        posterized = posterized * (256.0 / 255.0) / levels
        x = torch.where(op == 9, posterized, x)

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        auto = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        x = torch.where((op == 10) & (high > low), auto, x)

        smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(op == 11, x + 0.9 * strength * (x - smooth), x)
        x = x.clamp_(0.0, 1.0)
        x = torch.where(op == 12, self._equalize(x), x)
        return torch.where(op == 13, 1.0 - x, x)

    @torch.no_grad()
    def __call__(self, images, targets, fade, variant):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        ops, strengths = self._operations(n, variant, fade)
        x = self._geometry(x, ops, strengths)
        x = self._color(x, ops[0], strengths[0])
        x = self._color(x, ops[1], strengths[1])
        x = (x - self.mean) * self.invstd

        r = torch.rand((7, n, 1, 1), device=self.device)
        cutmix_prob = (0.54, 0.60, 0.48)[variant % 3] * fade
        mixup_prob = (0.10, 0.06, 0.18)[variant % 3] * fade

        cutmix = r[0] < cutmix_prob
        mixup = (r[0] >= cutmix_prob) & (
            r[0] < cutmix_prob + mixup_prob
        )
        cutout = ~(cutmix | mixup) & (r[4] < 0.92)

        side = torch.floor(32.0 * torch.sqrt(r[1]))
        hole = (16.0, 15.0, 16.0)[variant % 3]
        hole = torch.round(hole * (0.65 + 0.35 * fade))
        side = torch.where(cutmix, side, hole)
        left = torch.floor(32.0 * r[2]) - torch.floor(side * 0.5)
        top = torch.floor(32.0 * r[3]) - torch.floor(side * 0.5)
        mask = (
            (self.col >= left) & (self.col < left + side)
            & (self.row >= top) & (self.row < top + side)
            & (cutmix | cutout)
        )

        other = x.roll(n // 2, dims=0)
        other_y = targets.roll(n // 2, dims=0)
        replacement = other * cutmix.unsqueeze(1)
        x = torch.where(mask.unsqueeze(1), replacement, x)

        mix_weight = 0.5 * r[5].pow(2.8) * mixup
        x = torch.lerp(x, other, mix_weight.unsqueeze(1))
        area = mask.float().mean((1, 2)) * cutmix.flatten()
        weight = area + mix_weight.flatten()
        y = torch.lerp(targets, other_y, weight[:, None])
        return x.contiguous(memory_format=torch.channels_last), y

    @torch.no_grad()
    def weak(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.invstd
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        axis = torch.arange(32, device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = offsets[0] + axis[:, None]
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        idx = torch.arange(n, device=self.device)[:, None, None]
        return x.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)


class _EMA:
    def __init__(self, model, classes, variant, device):
        self.model = _Network(
            classes, variant, small=device.type != "cuda"
        ).to(device=device, memory_format=torch.channels_last)
        self.model.load_state_dict(model.state_dict())
        self.model.requires_grad_(False)
        self.model.eval()

        self.src = [p.detach() for p in model.parameters()]
        self.dst = [p.detach() for p in self.model.parameters()]
        self.src_buffers = [
            b for b in model.buffers() if b.is_floating_point()
        ]
        self.dst_buffers = [
            b for b in self.model.buffers() if b.is_floating_point()
        ]
        self.updates = 0

    @torch.no_grad()
    def update(self):
        self.updates += 1
        weight = max(0.014, 2.0 / (self.updates + 2.0))
        torch._foreach_lerp_(self.dst, self.src, weight)
        torch._foreach_lerp_(self.dst_buffers, self.src_buffers, weight)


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
    def _refresh_bn(self, model, images, augment, batch, deadline):
        if time.monotonic() > deadline - 3.0:
            return

        model.eval()
        layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        for layer in layers:
            layer.train()
            layer.momentum = 0.025

        cuda = self.device.type == "cuda"
        count = min(64 if cuda else 8, max(1, len(images) // batch))
        order = torch.randperm(len(images), device=self.device)

        for j in range(count):
            if j % 8 == 0:
                self._sync()
                if time.monotonic() >= deadline - 2.0:
                    break

            idx = order[j * batch:(j + 1) * batch]
            x = augment.weak(images[idx])
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda
            ):
                model(x)

        model.eval()
        self._sync()

    def _train_model(
        self, images, labels, augment, seed, variant, deadline,
        planned_epochs, first_model
    ):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        nclasses = len(self.classes)
        batch = min(256 if cuda else 64, len(images))
        nsteps = max(1, len(images) // batch)

        model = _Network(nclasses, variant, small=not cuda).to(
            device=self.device, memory_format=torch.channels_last
        )
        model.train()
        ema = _EMA(model, nclasses, variant, self.device)

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        base_lr = (0.19, 0.20, 0.18)[variant % 3] * batch / 256.0
        wd = (5e-4, 5e-4, 4.5e-4)[variant % 3]
        smoothing = (0.025, 0.035, 0.02)[variant % 3]

        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": wd},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        static_idx = torch.empty(batch, dtype=torch.long, device=self.device)
        fade = torch.ones((), device=self.device)
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, y = augment(
                images[static_idx], labels[static_idx], fade, variant
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
                cache_enabled=False,
            ):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float(), y, label_smoothing=smoothing
            )
            loss.backward()
            return loss.detach()

        epoch_times = []
        target_epochs = planned_epochs
        remaining_models = 0
        own_deadline = deadline
        epoch = 0
        step = 0
        progress = 0.0
        last_loss = None
        capture_stream = (
            torch.cuda.current_stream(self.device) if cuda else None
        )

        while epoch < target_epochs:
            self._sync()
            t0 = time.monotonic()
            if t0 >= own_deadline - 5.0:
                break

            order = torch.randperm(len(images), device=self.device)
            order = order[:nsteps * batch].reshape(nsteps, batch)
            finished = True

            for j in range(nsteps):
                if j % 24 == 0:
                    if time.monotonic() >= own_deadline - 5.0:
                        finished = False
                        break

                pos = epoch + j / nsteps
                warmup = min(5.0, max(1.0, target_epochs * 0.05))
                if pos < warmup:
                    lr = base_lr * (0.05 + 0.95 * pos / warmup)
                else:
                    q = (pos - warmup) / max(1.0, target_epochs - warmup)
                    progress = max(progress, min(1.0, q))
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5
                        * (1.0 + math.cos(math.pi * progress))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])
                fade.fill_(min(1.0, max(0.0, (1.0 - progress) / 0.13)))

                if cuda and step == 8:
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture_stream):
                        graph_loss = forward_backward()

                if graph is None:
                    last_loss = forward_backward()
                else:
                    graph.replay()
                    last_loss = graph_loss

                optimizer.step()
                step += 1
                if step % 4 == 0:
                    ema.update()

            self._sync()
            now = time.monotonic()
            epoch_times.append(now - t0)
            epoch += 1

            if not finished:
                break

            if last_loss is not None and epoch % 10 == 0:
                if not torch.isfinite(last_loss).item():
                    raise FloatingPointError("Non-finite training loss")

            if first_model and epoch == 5 and cuda:
                seconds = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 15.0)
                affordable = int(available / max(0.001, seconds * 1.045))

                if affordable >= 1080:
                    remaining_models = 3
                elif affordable >= 735:
                    remaining_models = 2
                elif affordable >= 430:
                    remaining_models = 1
                else:
                    remaining_models = 0

                allocations = remaining_models + 1
                target_epochs = min(
                    440,
                    max(epoch + 1, (affordable + epoch) // allocations)
                )
                own_deadline = min(
                    deadline,
                    now + available / allocations
                    + seconds * epoch * (1.0 - 1.0 / allocations)
                )

            if epoch >= 6 and epoch % 4 == 2:
                seconds = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, own_deadline - now - 6.0)
                feasible = epoch + int(
                    remaining / max(0.001, seconds * 1.025)
                )
                if feasible < target_epochs:
                    target_epochs = max(epoch, feasible)

        if step % 4:
            ema.update()

        result = ema.model
        result.eval()
        typical = float(np.median(epoch_times[-5:])) if epoch_times else 1.0
        self._sync()

        del graph, optimizer, model, ema

        if cuda:
            self._refresh_bn(result, images, augment, batch, own_deadline)
            result.half()

        return result, remaining_models, typical, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.classes = self.classes.astype(np.int64, copy=False)

        if len(self.classes) == 1:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        indices = torch.as_tensor(
            inverse, device=self.device, dtype=torch.long
        )
        labels = F.one_hot(indices, len(self.classes)).float()

        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for chunk in images.split(1024):
            values = chunk.float().mul_(1.0 / 255.0)
            sums += values.sum((0, 1, 2)).double()
            squares += values.square().sum((0, 1, 2)).double()

        count = len(images) * 1024
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.std = std.float().view(1, 3, 1, 1)
        self.invstd = self.std.reciprocal()
        augment = _Augment(self.device, self.mean, self.std)
        del values, sums, squares

        def train_all():
            model, remaining, seconds, epochs = self._train_model(
                images, labels, augment, int(seed), 0, deadline,
                400 if cuda else 30, True
            )
            self.models.append(model)

            for k in range(remaining):
                now = time.monotonic()
                available = deadline - now - 8.0
                slots = remaining - k

                if available < max(20.0, 105.0 * seconds):
                    break

                allocation = available / slots
                planned = min(
                    440, max(1, int(allocation / (seconds * 1.035)))
                )
                model, _, measured, trained = self._train_model(
                    images, labels, augment,
                    int(seed) + 1009 * (k + 1),
                    k + 1,
                    min(deadline, now + allocation),
                    planned, False
                )
                if trained >= min(80, max(1, planned // 2)):
                    self.models.append(model)
                seconds = measured

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                train_all()
            stream.synchronize()
        else:
            train_all()

        del images, labels, indices, augment
        if cuda:
            torch.cuda.empty_cache()

        self._prepare_inference()
        return self

    def _inference(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) * self.invstd
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = torch.cat(
            (
                x,
                padded[:, :, 1:33, 2:34],
                padded[:, :, 3:35, 2:34],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 2:34, 3:35],
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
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
            logits = 0.5 * (logits[:9] + logits[9:])
            logits = (
                logits[0] * 0.56
                + logits[1:5].sum(0) * 0.075
                + logits[5:9].sum(0) * 0.035
            )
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

        if len(self.classes) == 1:
            return np.full(len(images), self.classes[0], dtype=np.int64)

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
                index = int(self._inference(tensor.to(self.device)).item())

            label = int(self.classes[index])
            result[i] = label
            if len(self._cache) < 32768:
                self._cache[key] = label

        return result
