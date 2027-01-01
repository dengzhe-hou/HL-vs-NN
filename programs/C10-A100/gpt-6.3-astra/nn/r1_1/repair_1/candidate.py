import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _WideBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )

    def forward(self, x):
        z = F.silu(self.bn1(x), inplace=True)
        shortcut = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.silu(self.bn2(z), inplace=True))
        return z + shortcut


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        layers = []
        cin = 32
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                stride = 2 if stage > 0 and j == 0 else 1
                layers.append(_WideBlock(cin, cout, stride))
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
        return self.fc(x.mean(dim=(2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.std = std
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.x = (self.col - 15.5) / 16.0
        self.y = (self.row - 15.5) / 16.0
        self.rgb = torch.tensor(
            [0.299, 0.587, 0.114], device=device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def _geometry(self, images, ops, strengths):
        n = images.shape[0]
        r = torch.rand((4, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (torch.floor(r[1] * 9.0) - 4.0) / 16.0
        dy = (torch.floor(r[2] * 9.0) - 4.0) / 16.0

        angle = torch.zeros_like(dx)
        shear_x = torch.zeros_like(dx)
        shear_y = torch.zeros_like(dx)

        for k in range(2):
            op = ops[k]
            s = strengths[k]
            angle = angle + (op == 0) * s * (math.pi / 6.0)
            shear_x = shear_x + (op == 1) * s * 0.30
            shear_y = shear_y + (op == 2) * s * 0.30
            dx = dx + (op == 3) * s * 0.60
            dy = dy + (op == 4) * s * 0.60

        c = torch.cos(angle)
        s = torch.sin(angle)
        xx = self.x * flip
        yy = self.y
        gx = c * xx + (shear_x - s) * yy + dx
        gy = (shear_y + s) * xx + c * yy + dy
        grid = torch.stack((gx, gy), dim=-1)
        return F.grid_sample(
            images, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False
        )

    def _color(self, x, op, strength):
        op = op.unsqueeze(1)
        strength = strength.unsqueeze(1)
        magnitude = strength.abs()
        factor = 1.0 + 0.90 * strength

        gray = (x * self.rgb).sum(1, keepdim=True)
        contrast_center = gray.mean((2, 3), keepdim=True)

        x = torch.where(op == 5, x * factor, x)
        x = torch.where(
            op == 6, contrast_center + factor * (x - contrast_center), x
        )
        x = torch.where(op == 7, gray + factor * (x - gray), x)

        threshold = 1.0 - magnitude
        x = torch.where((op == 8) & (x >= threshold), 1.0 - x, x)

        levels = torch.exp2(8.0 - torch.round(4.0 * magnitude))
        posterized = torch.floor(x * 255.0 * (levels / 256.0)) * (
            256.0 / (255.0 * levels)
        )
        x = torch.where(op == 9, posterized, x)

        low = x.amin(dim=(2, 3), keepdim=True)
        high = x.amax(dim=(2, 3), keepdim=True)
        autocontrast = (x - low) / (high - low).clamp_min(1.0 / 255.0)
        x = torch.where((op == 10) & (high > low), autocontrast, x)

        smooth = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        x = torch.where(
            op == 11, x + strength * 0.9 * (x - smooth), x
        )
        return x.clamp_(0.0, 1.0)

    @torch.no_grad()
    def __call__(self, images, targets, progress, variant):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        ops = torch.randint(
            0, 15, (2, n, 1, 1), device=self.device
        )
        rand = torch.rand((4, n, 1, 1), device=self.device)
        magnitude = 0.32 if variant == 0 else 0.38
        strength = (0.55 + 0.90 * rand[:2]) * magnitude
        strength = strength * torch.where(rand[2:] < 0.5, -1.0, 1.0)

        x = self._geometry(x, ops, strength)
        x = self._color(x, ops[0], strength[0])
        x = self._color(x, ops[1], strength[1])
        x = (x - self.mean) / self.std

        fade = min(1.0, max(0.0, (1.0 - progress) / 0.12))
        cutmix_probability = (0.55 if variant == 0 else 0.65) * fade

        r = torch.rand((5, n, 1, 1), device=self.device)
        mix = r[0] < cutmix_probability
        size = torch.floor(32.0 * torch.sqrt(r[1]))
        cutout_size = 16.0 if variant == 0 else 14.0
        size = torch.where(mix, size, cutout_size * (0.65 + 0.35 * fade))
        size = torch.round(size)
        cx = torch.floor(32.0 * r[2])
        cy = torch.floor(32.0 * r[3])
        left = cx - torch.floor(size * 0.5)
        top = cy - torch.floor(size * 0.5)
        right = left + size
        bottom = top + size

        mask = (
            (self.col >= left) & (self.col < right)
            & (self.row >= top) & (self.row < bottom)
        )
        mask = mask & (mix | (r[4] < 0.90))
        permutation = torch.randperm(n, device=self.device)
        replacement = x[permutation] * mix.unsqueeze(1)
        x = torch.where(mask.unsqueeze(1), replacement, x)

        area = mask.float().mean((1, 2)) * mix.view(n)
        y = targets + area.unsqueeze(1) * (targets[permutation] - targets)
        return x.contiguous(memory_format=torch.channels_last), y


class _EMA:
    def __init__(self, model, classes, width, blocks, device):
        self.model = _WideResNet(classes, width, blocks).to(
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
    def update(self):
        self.updates += 1
        weight = max(0.012, 2.0 / (self.updates + 2.0))
        torch._foreach_lerp_(self.dst, self.src, weight)


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.models = []
        self._cache = {}
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _train_model(self, images, labels, augment, seed, variant, deadline,
                     planned_epochs, first_model):
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        width = 8 if cuda else 2
        blocks = 4 if cuda else 2
        batch = min(256 if cuda else 64, len(images))
        nclasses = len(self.classes)

        model = _WideResNet(nclasses, width, blocks).to(
            device=self.device, memory_format=torch.channels_last
        )
        model.train()
        ema = _EMA(model, nclasses, width, blocks, self.device)

        decay = []
        no_decay = []
        for p in model.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        base_lr = 0.1 * batch / 128.0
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

        nsteps = max(1, len(images) // batch)
        epoch_times = []
        target_epochs = planned_epochs
        remaining_models = 0
        schedule_progress = 0.0
        step = 0
        epoch = 0
        own_deadline = deadline
        smooth = 0.055 if variant == 0 else 0.04

        while epoch < target_epochs:
            self._synchronize()
            t0 = time.monotonic()
            if t0 >= own_deadline - 2.0:
                break

            order = torch.randperm(len(images), device=self.device)
            order = order[:nsteps * batch].reshape(nsteps, batch)
            finished = True

            for j in range(nsteps):
                if j % 32 == 0 and time.monotonic() >= own_deadline - 2.0:
                    finished = False
                    break

                pos = epoch + j / nsteps
                warm_epochs = min(5.0, max(1.0, target_epochs * 0.05))
                if pos < warm_epochs:
                    lr = base_lr * (0.05 + 0.95 * pos / warm_epochs)
                else:
                    q = (pos - warm_epochs) / max(
                        1.0, target_epochs - warm_epochs
                    )
                    schedule_progress = max(
                        schedule_progress, min(1.0, q)
                    )
                    lr = base_lr * (
                        0.001 + 0.999 * 0.5
                        * (1.0 + math.cos(math.pi * schedule_progress))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                idx = order[j]
                x, y = augment(
                    images[idx], labels[idx],
                    min(1.0, pos / target_epochs), variant
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = model(x)
                loss = F.cross_entropy(
                    logits.float(), y, label_smoothing=smooth
                )
                loss.backward()
                optimizer.step()
                step += 1
                if step % 4 == 0:
                    ema.update()

            self._synchronize()
            now = time.monotonic()
            epoch_times.append(now - t0)
            epoch += 1

            if not finished:
                break

            if first_model and epoch == 5:
                seconds = float(np.median(epoch_times[1:]))
                available = max(0.0, deadline - now - 12.0)
                affordable = int(available / max(0.001, seconds * 1.045))

                if affordable >= 840:
                    remaining_models = 2
                elif affordable >= 475:
                    remaining_models = 1
                else:
                    remaining_models = 0

                allocations = remaining_models + 1
                target_epochs = min(
                    400,
                    max(epoch + 1, (affordable + epoch) // allocations)
                )
                own_deadline = min(
                    deadline,
                    now + available / allocations + 0.5 * epoch * seconds
                )

            if epoch >= 6 and epoch % 4 == 2:
                seconds = float(np.median(epoch_times[-5:]))
                remaining = max(0.0, own_deadline - now - 3.0)
                feasible = epoch + int(
                    remaining / max(0.001, seconds * 1.025)
                )
                if feasible < target_epochs:
                    target_epochs = max(epoch, feasible)

        if step > 0 and step % 4:
            ema.update()

        result = ema.model
        result.eval()
        if cuda:
            result.half()
        typical = float(np.median(epoch_times[-5:])) if epoch_times else 1.0
        del optimizer, model, ema
        return result, remaining_models, typical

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
            np.ascontiguousarray(X_train), device=self.device,
            dtype=torch.uint8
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
        count = len(images) * 32 * 32
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-6).sqrt()
        self.mean = mean.float().view(1, 3, 1, 1)
        self.std = std.float().view(1, 3, 1, 1)
        augment = _Augment(self.device, self.mean, self.std)

        model, remaining, seconds = self._train_model(
            images, labels, augment, int(seed), 0, deadline, 360, True
        )
        self.models.append(model)

        for k in range(remaining):
            now = time.monotonic()
            slots = remaining - k
            available = deadline - now - 8.0
            if available < max(15.0, 90.0 * seconds):
                break
            allocation = available / slots
            epochs = min(
                400, max(1, int(allocation / (seconds * 1.035)))
            )
            model, _, measured = self._train_model(
                images, labels, augment,
                int(seed) + 1009 * (k + 1),
                (k + 1) % 2,
                min(deadline, now + allocation),
                epochs, False
            )
            self.models.append(model)
            seconds = measured

        del images, labels, indices, augment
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
        self._synchronize()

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
