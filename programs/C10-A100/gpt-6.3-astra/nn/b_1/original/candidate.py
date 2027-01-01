import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(32, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        z = x.mean((2, 3))
        z = self.expand(F.silu(self.reduce(z)))
        return x * (2.0 * torch.sigmoid(z))[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, gate):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.gate = _ChannelGate(cout) if gate else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        z = self.gate(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (z.shape[0], 1, 1, 1), device=z.device, dtype=z.dtype
            ).bernoulli_(keep)
            z = z * (mask / keep)
        return shortcut + z


class _Network(nn.Module):
    def __init__(self, classes, width, depth, variant):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        max_drop = (0.035, 0.055, 0.025)[variant % 3]
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(depth):
                stride = 2 if stage and j == 0 else 1
                drop = max_drop * (stage * depth + j) / (3 * depth - 1)
                if j == 0:
                    drop = 0.0
                gate = variant % 3 == 1 and stage >= 1
                layers.append(_Block(cin, cout, stride, drop, gate))
                cin = cout

        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.head(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std

        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.row = axis[None, :, None]
        self.col = axis[None, None, :]
        self.x = (self.col - 15.5) / 16.0
        self.y = (self.row - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 3, 1, 1)

        # Each row specifies two operations, their probabilities and magnitudes.
        policies = [
            (12, .1, 0, 6, .2, 6),
            (0, .7, 2, 3, .3, 9),
            (11, .8, 1, 11, .9, 3),
            (2, .5, 8, 4, .7, 9),
            (10, .5, 0, 13, .9, 0),
            (2, .2, 7, 9, .3, 7),
            (7, .4, 3, 5, .6, 7),
            (11, .3, 9, 5, .7, 9),
            (13, .6, 0, 13, .5, 0),
            (6, .6, 7, 11, .6, 5),
            (7, .7, 7, 3, .5, 8),
            (13, .3, 0, 10, .4, 0),
            (4, .4, 3, 11, .2, 6),
            (5, .9, 6, 7, .2, 8),
            (8, .5, 2, 12, .0, 0),
            (13, .2, 0, 10, .6, 0),
            (13, .2, 0, 13, .6, 0),
            (7, .9, 9, 13, .6, 0),
            (10, .8, 0, 8, .2, 8),
            (5, .1, 3, 7, .7, 0),
            (8, .4, 5, 10, .9, 0),
            (4, .9, 9, 4, .7, 9),
            (10, .9, 0, 8, .8, 3),
            (13, .8, 0, 12, .1, 0),
            (4, .7, 9, 10, .9, 0),
        ]
        self.policies = torch.tensor(
            policies, device=device, dtype=torch.float32
        ).view(-1, 2, 3)

    def _choose(self, n, variant, fade):
        device = self.device
        policy = self.policies[
            torch.randint(len(self.policies), (n,), device=device)
        ].transpose(0, 1)
        policy_ops = policy[:, :, 0].long()
        policy_prob = policy[:, :, 1]
        policy_mag = policy[:, :, 2] / 9.0

        r = torch.rand((7, n), device=device)
        use_policy = r[0] < (0.52 if variant % 3 == 0 else 0.66)
        active = r[1:3] < policy_prob
        policy_ops = torch.where(active, policy_ops, 14)

        random_ops = torch.randint(0, 16, (2, n), device=device)
        random_ops = torch.where(random_ops == 12, 14, random_ops)
        mag = (0.32, 0.36, 0.39)[variant % 3]
        random_mag = mag * (0.45 + 1.05 * r[3:5])

        ops = torch.where(use_policy[None], policy_ops, random_ops)
        magnitude = torch.where(
            use_policy[None], policy_mag, random_mag
        )
        direction = torch.where(r[5:7] < 0.5, -1.0, 1.0)
        magnitude = magnitude * direction * (0.72 + 0.28 * fade)

        return ops[:, :, None, None], magnitude[:, :, None, None]

    def _geometry(self, x, ops, strengths):
        n = x.shape[0]
        r = torch.rand((3, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(r[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(r[2] * 9.0) - 4.0) / 16.0

        angle = ((ops == 0) * strengths).sum(0) * (math.pi / 6.0)
        shear_x = ((ops == 1) * strengths).sum(0) * 0.30
        shear_y = ((ops == 2) * strengths).sum(0) * 0.30
        dx = dx + ((ops == 3) * strengths).sum(0) * 0.55
        dy = dy + ((ops == 4) * strengths).sum(0) * 0.55

        c = torch.cos(angle)
        s = torch.sin(angle)
        xx = self.x * flip
        yy = self.y
        gx = c * xx + (shear_x - s) * yy + dx
        gy = (shear_y + s) * xx + c * yy + dy
        grid = torch.stack((gx, gy), -1)

        return F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False
        )

    def _equalize(self, x):
        n = x.shape[0]
        values = (x * 255.0).round().long().reshape(n * 3, -1)
        histogram = torch.zeros(
            (n * 3, 256), dtype=torch.int32, device=self.device
        )
        histogram.scatter_add_(
            1, values, torch.ones_like(values, dtype=torch.int32)
        )
        cumulative = histogram.cumsum(1, dtype=torch.int32)
        nonzero = histogram > 0
        first = torch.where(nonzero, cumulative, 2048).amin(
            1, keepdim=True
        )
        denominator = (1024 - first).clamp_min(1)
        table = (
            (cumulative - first).float() / denominator.float()
        ).clamp_(0.0, 1.0)
        equalized = table.gather(1, values)
        equalized = torch.where(
            first < 1024, equalized, values.float() / 255.0
        )
        return equalized.view(n, 3, 32, 32)

    def _color(self, x, op, strength):
        op = op[:, None]
        strength = strength[:, None]
        magnitude = strength.abs()
        factor = 1.0 + 0.9 * strength

        gray = (x * self.rgb).sum(1, keepdim=True)
        center = gray.mean((2, 3), keepdim=True)
        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        equalized = self._equalize(x)

        x = torch.where(op == 5, x * factor, x)
        x = torch.where(op == 6, center + (x - center) * factor, x)
        x = torch.where(op == 7, gray + (x - gray) * factor, x)
        x = torch.where(
            (op == 8) & (x >= 1.0 - magnitude), 1.0 - x, x
        )

        levels = torch.exp2(8.0 - torch.round(4.0 * magnitude))
        posterized = torch.floor(x * (255.0 / 256.0) * levels)
        posterized = posterized * (256.0 / 255.0) / levels

        x = torch.where(op == 9, posterized, x)
        x = torch.where(
            (op == 10) & (high > low),
            (x - low) / (high - low).clamp_min(1.0 / 255.0),
            x
        )
        x = torch.where(
            op == 11, x + 0.9 * strength * (x - smooth), x
        )
        x = torch.where(op == 12, 1.0 - x, x)
        x = torch.where(op == 13, equalized, x)
        return x.clamp_(0.0, 1.0)

    @torch.no_grad()
    def __call__(self, images, labels, fade, variant):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        ops, strengths = self._choose(n, variant, fade)
        x = self._geometry(x, ops, strengths)
        x = self._color(x, ops[0], strengths[0])
        x = self._color(x, ops[1], strengths[1])
        x = (x - self.mean) / self.std

        r = torch.rand((7, n, 1, 1), device=self.device)
        probability = (0.43, 0.51, 0.37)[variant % 3] * fade
        cutmix = r[0] < probability
        mixup = (r[0] >= probability) & (
            r[0] < probability + 0.065 * fade
        )

        side = torch.floor(32.0 * torch.sqrt(r[1]))
        cutout = (16.0, 15.0, 17.0)[variant % 3]
        side = torch.where(
            cutmix, side, torch.round(cutout * (0.65 + 0.35 * fade))
        )

        left = torch.floor(32.0 * r[2]) - torch.floor(side * 0.5)
        top = torch.floor(32.0 * r[3]) - torch.floor(side * 0.5)
        mask = (
            (self.col >= left) & (self.col < left + side)
            & (self.row >= top) & (self.row < top + side)
        )
        mask = mask & (
            cutmix | ((r[4] < 0.92) & ~mixup)
        )

        partner_x = x.roll(n // 2, dims=0)
        partner_y = labels.roll(n // 2, dims=0)
        replacement = partner_x * cutmix[:, None]
        mixed = torch.where(mask[:, None], replacement, x)

        a = r[5].clamp_min(1e-6).pow(3.0)
        b = r[6].clamp_min(1e-6).pow(3.0)
        mix_weight = torch.minimum(a, b) / (a + b)
        mix_weight = mix_weight * mixup

        mixed = mixed + mix_weight[:, None] * (partner_x - mixed)
        area = mask.float().mean((1, 2)) * cutmix.reshape(n)
        area = area + mix_weight.reshape(n)
        targets = labels + area[:, None] * (partner_y - labels)

        return mixed.contiguous(memory_format=torch.channels_last), targets


class _Average:
    def __init__(self, model, classes, width, depth, variant, device):
        self.model = _Network(classes, width, depth, variant).to(
            device=device, memory_format=torch.channels_last
        )
        self.model.load_state_dict(model.state_dict())
        self.model.requires_grad_(False)
        self.model.eval()
        self.source = [
            t.detach() for t in model.state_dict().values()
            if t.is_floating_point()
        ]
        self.target = [
            t.detach() for t in self.model.state_dict().values()
            if t.is_floating_point()
        ]
        self.count = 0

    @torch.no_grad()
    def update(self, progress):
        self.count += 1
        rate = 0.016 if progress < 0.75 else 0.011
        rate = max(rate, 2.0 / (self.count + 2.0))
        torch._foreach_lerp_(self.target, self.source, rate)


class _TrainingStep:
    def __init__(self, model, images, labels, augment, batch, variant, cuda):
        self.model = model
        self.images = images
        self.labels = labels
        self.augment = augment
        self.variant = variant
        self.cuda = cuda
        self.device = images.device
        self.indices = torch.arange(batch, device=self.device)
        self.fade = torch.ones((), device=self.device)
        self.smoothing = (0.025, 0.020, 0.030)[variant % 3]
        self.parameters = list(model.parameters())
        self.aug_graph = None
        self.train_graph = None
        self.x = None
        self.y = None
        self.grads = None

    def _augment(self):
        self.x, self.y = self.augment(
            self.images[self.indices],
            self.labels[self.indices],
            self.fade,
            self.variant
        )

    def _backward(self):
        self.model.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.cuda,
            cache_enabled=False
        ):
            logits = self.model(self.x)
        loss = F.cross_entropy(
            logits.float(), self.y, label_smoothing=self.smoothing
        )
        loss.backward()

    def capture(self):
        self.aug_graph = torch.cuda.CUDAGraph()
        self.train_graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream(self.device)
        with torch.cuda.graph(self.aug_graph, stream=stream):
            self._augment()
        self.aug_graph.replay()
        self.model.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.train_graph, stream=stream):
            self._backward()
        self.grads = [p.grad for p in self.parameters]

    def run(self, indices, fade):
        self.indices.copy_(indices)
        self.fade.fill_(fade)
        if self.train_graph is None:
            self._augment()
            self._backward()
            self.grads = [p.grad for p in self.parameters]
        else:
            self.aug_graph.replay()
            self.train_graph.replay()

    @torch.no_grad()
    def sharpness_step(self, rho):
        norms = torch._foreach_norm(self.grads, 2)
        norm = torch.linalg.vector_norm(torch.stack(norms))
        scale = rho / norm.clamp_min(1e-8)
        perturbations = torch._foreach_mul(self.grads, scale)
        torch._foreach_add_(self.parameters, perturbations)

        if self.train_graph is not None:
            self.train_graph.replay()
        else:
            with torch.enable_grad():
                self._backward()
            self.grads = [p.grad for p in self.parameters]

        torch._foreach_sub_(self.parameters, perturbations)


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
    def _refresh_statistics(self, model, images, deadline):
        if time.monotonic() >= deadline - 4.0:
            return

        batch = min(256, len(images))
        count = min(48, len(images) // batch)
        if count < 2:
            return

        norms = [
            m for m in model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        original = [
            (m.running_mean.clone(), m.running_var.clone())
            for m in norms
        ]
        model.eval()
        for m in norms:
            m.train()

        order = torch.randperm(len(images), device=self.device)
        completed = 0
        for j in range(count):
            if j % 8 == 0 and time.monotonic() >= deadline - 3.0:
                break

            for m in norms:
                m.momentum = 1.0 / (j + 1)

            idx = order[j * batch:(j + 1) * batch]
            x = images[idx].permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std
            flip = torch.rand(
                (batch, 1, 1, 1), device=self.device
            ) < 0.5
            x = torch.where(flip, x.flip(3), x)
            x = x.contiguous(memory_format=torch.channels_last)

            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda"
            ):
                model(x)
            completed += 1

        blend = 0.25 if completed >= 16 else 0.75
        for m, (old_mean, old_var) in zip(norms, original):
            m.running_mean.lerp_(old_mean, blend)
            m.running_var.lerp_(old_var, blend)
            m.momentum = 0.1
        model.eval()

    def _train_model(self, images, labels, augment, seed, variant,
                     deadline, planned_epochs, first):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        width = 8 if cuda else 2
        depth = 4 if cuda else 2
        batch = min(256 if cuda else 64, len(images))
        classes = len(self.classes)
        nsteps = max(1, len(images) // batch)

        model = _Network(classes, width, depth, variant).to(
            device=self.device, memory_format=torch.channels_last
        )
        model.train()
        average = _Average(
            model, classes, width, depth, variant, self.device
        )

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)

        base_lr = (0.19, 0.18, 0.20)[variant % 3] * batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr * 0.05,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )
        runner = _TrainingStep(
            model, images, labels, augment, batch, variant, cuda
        )

        epoch_times = []
        own_deadline = deadline
        target = planned_epochs
        remaining_models = 0
        epoch = 0
        step = 0
        schedule_progress = 0.0
        sam_period = 3 if cuda else 0
        warm_epochs = 5.0
        last_progress = 0.0

        while epoch < target:
            self._sync()
            t0 = time.monotonic()
            if t0 >= own_deadline - 5.0:
                break

            order = torch.randperm(len(images), device=self.device)
            order = order[:nsteps * batch].reshape(nsteps, batch)
            finished = True

            for j in range(nsteps):
                if j % 32 == 0:
                    if time.monotonic() >= own_deadline - 5.0:
                        finished = False
                        break

                pos = epoch + j / nsteps
                progress = min(1.0, pos / max(target, 1))
                last_progress = max(last_progress, progress)

                if pos < warm_epochs:
                    lr = base_lr * (0.04 + 0.96 * pos / warm_epochs)
                else:
                    q = (pos - warm_epochs) / max(
                        1.0, target - warm_epochs
                    )
                    schedule_progress = max(
                        schedule_progress, min(1.0, q)
                    )
                    lr = base_lr * (
                        0.0005 + 0.9995 * 0.5
                        * (1.0 + math.cos(math.pi * schedule_progress))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                fade = min(1.0, max(0.0, (1.0 - last_progress) / 0.14))
                if cuda and step == 8:
                    runner.capture()

                runner.run(order[j], fade)

                if (
                    sam_period
                    and step >= 12
                    and step % sam_period == 0
                    and last_progress < 0.96
                ):
                    rho = (0.065, 0.060, 0.075)[variant % 3]
                    rho *= min(1.0, (pos + 0.5) / 5.0)
                    runner.sharpness_step(rho)

                optimizer.step()
                step += 1
                if step % 4 == 0:
                    average.update(last_progress)

            self._sync()
            now = time.monotonic()
            epoch_times.append(now - t0)
            epoch += 1

            if not finished:
                break

            if first and epoch == 5:
                seconds = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 18.0)
                affordable = int(available / max(0.001, seconds * 1.035))

                if affordable >= 825:
                    remaining_models = 2
                elif affordable >= 455:
                    remaining_models = 1
                else:
                    remaining_models = 0

                slots = remaining_models + 1
                if slots == 1:
                    fraction = 1.0
                elif slots == 2:
                    fraction = 0.49
                else:
                    fraction = 0.33

                target = min(
                    450,
                    max(epoch + 1, epoch + int(affordable * fraction))
                )
                own_deadline = min(
                    deadline, now + available * fraction + 5.0
                )

            if epoch >= 6 and epoch % 3 == 0:
                seconds = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, own_deadline - now - 8.0)
                feasible = epoch + int(
                    remaining / max(0.001, seconds * 1.018)
                )
                if feasible < target:
                    target = max(epoch, feasible)

        if step and step % 4:
            average.update(last_progress)

        self._sync()
        result = average.model
        del runner, optimizer, average, model

        self._refresh_statistics(result, images, own_deadline)
        result.eval()
        if cuda:
            result.half()

        typical = (
            float(np.median(epoch_times[-5:])) if epoch_times else 1.0
        )
        self._sync()
        return result, remaining_models, typical

    def _fit_models(self, images, labels, seed, deadline):
        augment = _Augment(self.device, self.mean, self.std)
        model, remaining, seconds = self._train_model(
            images, labels, augment, seed, 0, deadline, 360, True
        )
        self.models.append(model)

        for k in range(remaining):
            now = time.monotonic()
            slots = remaining - k
            available = deadline - now - 8.0
            if available < max(15.0, 95.0 * seconds):
                break

            variant = k + 1
            allocation = available / slots
            slowdown = 1.08 if variant == 1 else 1.0
            epochs = min(
                450, max(1, int(allocation / (seconds * slowdown * 1.025)))
            )
            model, _, measured = self._train_model(
                images, labels, augment,
                int(seed) + 1009 * variant,
                variant,
                min(deadline, now + allocation),
                epochs, False
            )
            self.models.append(model)
            seconds = measured / slowdown

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4130.0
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
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8, device=self.device
        )
        indices = torch.as_tensor(
            inverse, dtype=torch.long, device=self.device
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

        if cuda:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                self._fit_models(images, labels, int(seed), deadline)
            stream.synchronize()
        else:
            self._fit_models(images, labels, int(seed), deadline)

        del images, labels, indices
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
            outputs = model(views).float()
            outputs = 0.5 * (outputs[:5] + outputs[5:])
            logits = outputs[0] * 0.60 + outputs[1:].sum(0) * 0.10
            total = logits if total is None else total + logits

        return total.argmax(dim=0)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return

        torch.backends.cudnn.benchmark = False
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
                index = int(self._inference(tensor.to(self.device)).item())

            label = int(self.classes[index])
            result[i] = label
            if len(self._cache) < 32768:
                self._cache[key] = label

        return result
