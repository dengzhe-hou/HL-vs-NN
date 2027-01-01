import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        z = x.mean((2, 3))
        z = self.expand(F.silu(self.reduce(z)))
        return x * (2.0 * z.sigmoid()).view(x.shape[0], -1, 1, 1)


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, attention=False, drop=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.attention = _SE(cout) if attention else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        z = self.attention(z)
        if self.training and self.drop > 0.0:
            keep = 1.0 - self.drop
            mask = torch.rand(
                (z.shape[0], 1, 1, 1), device=z.device
            ).lt(keep)
            z = z * mask.to(z.dtype) * (1.0 / keep)
        return shortcut + z


class _WideResNet(nn.Module):
    def __init__(self, classes, widths, depths, attention, drop):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        total = sum(depths)
        index = 0
        for stage, (cout, depth) in enumerate(zip(widths, depths)):
            for j in range(depth):
                stride = 2 if stage > 0 and j == 0 else 1
                probability = drop * index / max(1, total - 1)
                layers.append(
                    _WideBlock(
                        cin, cout, stride,
                        attention=attention and stage > 0,
                        drop=probability if j > 0 else 0.0,
                    )
                )
                cin = cout
                index += 1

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
        nn.init.normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        x = self.layers(self.stem(x))
        x = F.silu(self.bn(x), inplace=True)
        return self.fc(x.mean((2, 3)))


class _Augment:
    def __init__(self, device, mean, std, variant):
        self.device = device
        self.mean = mean
        self.std = std
        self.variant = variant
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.x = (self.col - 15.5) / 16.0
        self.y = (self.row - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114],
            device=device, dtype=torch.float32,
        ).view(1, 3, 1, 1)

        self.magnitude = (0.34, 0.39, 0.32)[variant]
        self.cutmix = (0.56, 0.48, 0.62)[variant]
        self.mixup = (0.035, 0.13, 0.04)[variant]
        self.cutout = (16.0, 15.0, 14.0)[variant]

    def _geometry(self, images, ops, strengths):
        n = images.shape[0]
        r = torch.rand((5, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(r[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(r[2] * 9.0) - 4.0) / 16.0

        angle = torch.zeros_like(dx)
        shear_x = torch.zeros_like(dx)
        shear_y = torch.zeros_like(dx)

        for k in range(2):
            op = ops[k]
            strength = strengths[k]
            angle = angle + (op == 0) * strength * (math.pi / 6.0)
            shear_x = shear_x + (op == 1) * strength * 0.30
            shear_y = shear_y + (op == 2) * strength * 0.30
            dx = dx + (op == 3) * strength * 0.55
            dy = dy + (op == 4) * strength * 0.55

        if self.variant == 1:
            scale = torch.where(
                r[3] < 0.30, 0.86 + 0.22 * r[4], 1.0
            )
        else:
            scale = torch.where(
                r[3] < 0.12, 0.89 + 0.16 * r[4], 1.0
            )

        c = torch.cos(angle)
        s = torch.sin(angle)
        xx = self.x * flip * scale
        yy = self.y * scale
        gx = c * xx + (shear_x - s) * yy + dx
        gy = (shear_y + s) * xx + c * yy + dy
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False,
        )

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
        posterized = torch.floor(x * (255.0 / 256.0) * levels)
        posterized = posterized * (256.0 / 255.0) / levels
        x = torch.where(op == 9, posterized, x)

        low = x.amin((2, 3), keepdim=True)
        high = x.amax((2, 3), keepdim=True)
        stretched = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        x = torch.where((op == 10) & (high > low), stretched, x)

        smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            op == 11, x + strength * 0.90 * (x - smooth), x
        )
        if self.variant == 1:
            x = torch.where(op == 12, gray.expand_as(x), x)
        return x.clamp_(0.0, 1.0)

    @torch.no_grad()
    def __call__(self, images, targets, fade):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        ops = torch.randint(0, 15, (2, n, 1, 1), device=self.device)
        rand = torch.rand((4, n, 1, 1), device=self.device)
        strength = (0.55 + 0.90 * rand[:2]) * self.magnitude
        strength = strength * torch.where(rand[2:] < 0.5, -1.0, 1.0)
        strength = strength * (0.70 + 0.30 * fade)

        x = self._geometry(x, ops, strength)
        x = self._color(x, ops[0], strength[0])
        x = self._color(x, ops[1], strength[1])
        x = (x - self.mean) / self.std

        r = torch.rand((7, n, 1, 1), device=self.device)
        cutmix = r[0] < self.cutmix * fade
        mixup = (
            (r[0] >= self.cutmix * fade)
            & (r[0] < (self.cutmix + self.mixup) * fade)
        )

        size = torch.floor(32.0 * torch.sqrt(r[1]))
        cutout_size = self.cutout * (0.60 + 0.40 * fade)
        size = torch.where(cutmix, size, cutout_size).round()
        cx = torch.floor(32.0 * r[2])
        cy = torch.floor(32.0 * r[3])
        left = cx - torch.floor(size * 0.5)
        top = cy - torch.floor(size * 0.5)

        mask = (
            (self.col >= left) & (self.col < left + size)
            & (self.row >= top) & (self.row < top + size)
        )
        mask = mask & (cutmix | ((r[4] < 0.90) & ~mixup))

        other = x.roll(1, dims=0)
        other_targets = targets.roll(1, dims=0)
        replacement = other * cutmix.unsqueeze(1)
        x = torch.where(mask.unsqueeze(1), replacement, x)
        fraction = mask.float().mean((1, 2)) * cutmix.reshape(n)

        alpha = 0.5 * r[5].square() * mixup
        x = torch.lerp(x, other, alpha.unsqueeze(1))
        fraction = fraction + alpha.reshape(n)

        if self.variant == 1:
            noise = (r[6] - 0.5).unsqueeze(1) * 0.08 * fade
            x = x + noise

        y = torch.lerp(targets, other_targets, fraction.unsqueeze(1))
        return x.contiguous(memory_format=torch.channels_last), y


class _EMA:
    def __init__(self, model, config, classes, device):
        self.model = _WideResNet(classes, *config).to(
            device=device, memory_format=torch.channels_last
        )
        self.model.load_state_dict(model.state_dict())
        self.model.requires_grad_(False)
        self.model.eval()
        self.src = [
            value.detach() for value in model.state_dict().values()
            if value.is_floating_point()
        ]
        self.dst = [
            value.detach() for value in self.model.state_dict().values()
            if value.is_floating_point()
        ]
        self.updates = 0

    @torch.no_grad()
    def update(self):
        self.updates += 1
        weight = max(0.012, 2.0 / (self.updates + 2.0))
        torch._foreach_lerp_(self.dst, self.src, weight)


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.models = []
        self.weights = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _configuration(self, variant):
        if self.device.type != "cuda":
            return ((32, 64, 128), (2, 2, 2), False, 0.0)
        if variant == 0:
            return ((128, 256, 512), (4, 4, 4), False, 0.025)
        if variant == 1:
            return ((96, 192, 384), (4, 4, 4), True, 0.045)
        return ((128, 256, 512), (3, 3, 3), False, 0.035)

    def _train_model(self, images, labels, seed, variant, deadline,
                     initial_epochs, first_model):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        config = self._configuration(variant)
        classes = len(self.classes)
        batch = min(256 if cuda else 64, len(images))
        nsteps = max(1, len(images) // batch)
        model = _WideResNet(classes, *config).to(
            device=self.device, memory_format=torch.channels_last
        )
        model.train()
        ema = _EMA(model, config, classes, self.device)
        augment = _Augment(self.device, self.mean, self.std, variant)

        decay = []
        no_decay = []
        for p in model.parameters():
            (decay if p.ndim > 1 else no_decay).append(p)

        base_lr = (0.20, 0.19, 0.20)[variant] * batch / 256.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        smooth = (0.045, 0.035, 0.045)[variant]
        static_idx = torch.arange(
            batch, device=self.device, dtype=torch.long
        )
        fade = torch.ones((), device=self.device, dtype=torch.float32)
        graph = None

        def forward_backward():
            optimizer.zero_grad(set_to_none=True)
            x, target = augment(
                images.index_select(0, static_idx),
                labels.index_select(0, static_idx),
                fade,
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=cuda,
            ):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float(), target, label_smoothing=smooth
            )
            loss.backward()

        epoch_times = []
        target_epochs = initial_epochs
        remaining_models = 0
        own_deadline = deadline
        progress = 0.0
        step = 0
        epoch = 0
        training_stream = None

        if cuda:
            training_stream = torch.cuda.Stream(device=self.device)
            training_stream.wait_stream(torch.cuda.current_stream(self.device))

        def train_epoch(order, current_epoch):
            nonlocal graph, step, progress
            warm_epochs = min(5.0, max(1.0, target_epochs * 0.05))
            fade_value = min(
                1.0, max(0.0, (target_epochs - current_epoch) /
                         max(1.0, 0.14 * target_epochs))
            )
            fade.fill_(fade_value)

            for j in range(nsteps):
                if j % 24 == 0 and time.monotonic() >= own_deadline - 3.0:
                    return False

                pos = current_epoch + j / nsteps
                if pos < warm_epochs:
                    lr = base_lr * (0.05 + 0.95 * pos / warm_epochs)
                else:
                    q = (pos - warm_epochs) / max(
                        1.0, target_epochs - warm_epochs
                    )
                    progress = max(progress, min(1.0, q))
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5
                        * (1.0 + math.cos(math.pi * progress))
                    )

                for group in optimizer.param_groups:
                    group["lr"] = lr

                static_idx.copy_(order[j])

                if cuda and step == 5:
                    optimizer.zero_grad(set_to_none=True)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=training_stream):
                        forward_backward()

                if graph is None:
                    forward_backward()
                else:
                    graph.replay()

                optimizer.step()
                step += 1
                if step % 4 == 0:
                    ema.update()

            return True

        while epoch < target_epochs:
            self._synchronize()
            t0 = time.monotonic()
            if t0 >= own_deadline - 3.0:
                break

            if cuda:
                with torch.cuda.stream(training_stream):
                    order = torch.randperm(
                        len(images), device=self.device
                    )[:nsteps * batch].reshape(nsteps, batch)
                    finished = train_epoch(order, epoch)
                training_stream.synchronize()
            else:
                order = torch.randperm(
                    len(images), device=self.device
                )[:nsteps * batch].reshape(nsteps, batch)
                finished = train_epoch(order, epoch)

            now = time.monotonic()
            epoch_times.append(now - t0)
            epoch += 1
            if not finished:
                break

            if first_model and epoch == 5 and cuda:
                seconds = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 15.0)
                affordable = available / max(0.001, seconds * 1.035)

                if affordable >= 605:
                    remaining_models = 2
                    share = 0.405
                elif affordable >= 318:
                    remaining_models = 1
                    share = 0.585
                else:
                    remaining_models = 0
                    share = 1.0

                target_epochs = min(
                    450, max(epoch + 1, epoch + int(affordable * share))
                )
                own_deadline = min(
                    deadline, now + available * share
                )

            if epoch >= 6 and epoch % 4 == 2:
                seconds = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, own_deadline - now - 4.0)
                feasible = epoch + int(
                    remaining / max(0.001, seconds * 1.025)
                )
                if feasible < target_epochs:
                    target_epochs = max(epoch, feasible)
                elif (
                    cuda and not first_model
                    and epoch <= 18 and feasible > target_epochs + 5
                ):
                    target_epochs = min(450, feasible)

        self._synchronize()
        if step > 0 and step % 4:
            ema.update()
        result = ema.model
        result.eval()
        if cuda:
            result.half()

        typical = float(np.median(epoch_times[-5:])) if epoch_times else 1.0
        optimizer.zero_grad(set_to_none=True)
        del graph, optimizer, model, ema, augment
        return result, remaining_models, typical, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4125.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"

        if cuda:
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self.models = []
        self.weights = []
        self._cache = {}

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

        model, remaining, seconds, trained = self._train_model(
            images, labels, int(seed), 0, deadline,
            360 if cuda else 20, True,
        )
        self.models.append(model)
        self.weights.append(1.0)

        first_seconds = seconds
        first_epochs = trained

        for k in range(remaining):
            now = time.monotonic()
            available = deadline - now - 8.0
            variant = k + 1
            estimated = first_seconds * (0.73 if variant == 1 else 0.78)
            if available < max(20.0, 95.0 * estimated):
                break

            slots = remaining - k
            if slots == 2:
                allocation = available * 0.49
            else:
                allocation = available

            epochs = min(
                450, max(1, int(allocation / (estimated * 1.04)))
            )
            model, _, seconds, trained = self._train_model(
                images, labels,
                int(seed) + 1009 * variant,
                variant, min(deadline, now + allocation),
                epochs, False,
            )

            if trained >= 65:
                self.models.append(model)
                relative = min(
                    1.0, trained / max(1.0, 0.85 * first_epochs)
                )
                self.weights.append(
                    (0.96 if variant == 1 else 0.98) * relative ** 0.5
                )
            else:
                del model

        del images, labels, indices, values, chunk
        if cuda:
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = False

        weight_sum = sum(self.weights)
        self.weights = [w / weight_sum for w in self.weights]
        self._prepare_inference()
        return self

    def _inference(self, image):
        x = image.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        zoom = F.interpolate(
            x[:, :, 1:31, 1:31],
            size=(32, 32),
            mode="bilinear",
            align_corners=False,
        )
        views = torch.cat(
            (
                x,
                padded[:, :, 0:32, 1:33],
                padded[:, :, 2:34, 1:33],
                padded[:, :, 1:33, 0:32],
                padded[:, :, 1:33, 2:34],
                zoom,
            ),
            dim=0,
        )
        views = torch.cat((views, views.flip(3)), dim=0)
        views = views.contiguous(memory_format=torch.channels_last)
        if self.device.type == "cuda":
            views = views.half()

        total = None
        for model, weight in zip(self.models, self.weights):
            logits = model(views).float()
            paired = 0.5 * (logits[:6] + logits[6:])
            center = paired[0] * 0.55
            shifts = paired[1:5].sum(0) * 0.09
            combined = center + shifts + paired[5] * 0.09

            probability = F.softmax(logits / 1.25, dim=1)
            probability = 0.5 * (probability[:6] + probability[6:])
            average = (
                probability[0] * 0.55
                + probability[1:5].sum(0) * 0.09
                + probability[5] * 0.09
            )
            score = 0.70 * combined + 0.375 * average.clamp_min(1e-8).log()
            score = score * weight
            total = score if total is None else total + score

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
        self._synchronize()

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
