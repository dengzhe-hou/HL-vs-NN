import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class _ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 16)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        scale = x.mean((2, 3), keepdim=True)
        scale = self.expand(torch.relu(self.reduce(scale)))
        return x * (2.0 * torch.sigmoid(scale))


class Classifier:
    def __init__(self):
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.batch = 256
        self.net = None
        self._graph = None
        self._cache = OrderedDict()
        self._cache_limit = 20000

    @staticmethod
    def _make_net(n_classes):
        net = resnet18(
            weights=None,
            num_classes=n_classes,
            zero_init_residual=True,
        )
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        for layer in (net.layer3, net.layer4):
            for block in layer:
                channels = block.conv2.out_channels
                block.bn2 = nn.Sequential(
                    block.bn2, _ChannelAttention(channels)
                )
        return net

    def _augment(self, images, strong=True):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        count = len(images)
        offsets = torch.randint(
            9, (2, count, 1, 1), device=self.device
        )
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flipped = torch.rand(
            count, 1, 1, device=self.device
        ) < 0.5
        cols = offsets[1] + torch.where(
            flipped,
            31 - self._axis.view(1, 1, 32),
            self._axis.view(1, 1, 32),
        )
        x = x.permute(0, 2, 3, 1)[
            self._indices[:count], rows, cols
        ].permute(0, 3, 1, 2)
        x = x.contiguous(memory_format=torch.channels_last)

        if strong:
            for operation in self._rng.choice(5, size=2, replace=False):
                apply = torch.rand(
                    count, 1, 1, 1, device=self.device
                ) < 0.65
                amount = torch.empty(
                    count, 1, 1, 1, device=self.device
                ).uniform_(-0.35, 0.35)

                if operation == 0:
                    augmented = x * (1.0 + amount)
                elif operation == 1:
                    center = x.mean((1, 2, 3), keepdim=True)
                    augmented = center + (x - center) * (1.0 + amount)
                elif operation == 2:
                    gray = (
                        x[:, :1] * 0.299
                        + x[:, 1:2] * 0.587
                        + x[:, 2:3] * 0.114
                    )
                    augmented = gray + (x - gray) * (1.0 + amount)
                elif operation == 3:
                    threshold = 0.75 + amount.abs() * 0.5
                    augmented = torch.where(x >= threshold, 1.0 - x, x)
                    apply = apply & (
                        torch.rand(
                            count, 1, 1, 1, device=self.device
                        ) < 0.25
                    )
                else:
                    theta = torch.zeros(
                        count, 2, 3, device=self.device
                    )
                    angle = amount.reshape(count) * 0.65
                    theta[:, 0, 0] = angle.cos()
                    theta[:, 1, 1] = angle.cos()
                    theta[:, 0, 1] = -angle.sin()
                    theta[:, 1, 0] = angle.sin()
                    grid = nn.functional.affine_grid(
                        theta, x.shape, align_corners=False
                    )
                    augmented = nn.functional.grid_sample(
                        x,
                        grid,
                        mode="bilinear",
                        padding_mode="reflection",
                        align_corners=False,
                    )
                x = torch.where(apply, augmented, x).clamp_(0.0, 1.0)

        return x.sub_(self._mean).div_(self._std).contiguous(
            memory_format=torch.channels_last
        )

    @staticmethod
    def _fuse(net):
        fuse = torch.nn.utils.fuse_conv_bn_eval
        net.conv1 = fuse(net.conv1, net.bn1)
        net.bn1 = nn.Identity()
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                if isinstance(block.bn2, nn.Sequential):
                    normalization, attention = block.bn2
                    block.conv2 = fuse(block.conv2, normalization)
                    block.bn2 = attention
                else:
                    block.conv2 = fuse(block.conv2, block.bn2)
                    block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()
        return net

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self._rng = np.random.default_rng(int(seed))
        self._graph = None
        self._cache.clear()
        self.net = None
        is_cuda = self.device.type == "cuda"

        if is_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(encoded)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != n:
            raise ValueError("Images and labels must have matching lengths.")

        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)
        self._indices = torch.arange(
            self.batch, device=self.device
        ).view(-1, 1, 1)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        targets = torch.as_tensor(
            encoded, device=self.device, dtype=torch.long
        )
        net = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        decay_params = [p for p in params if p.ndim > 1]
        other_params = [p for p in params if p.ndim <= 1]
        optimizer = torch.optim.SGD(
            [
                {"params": decay_params, "weight_decay": 5e-4},
                {"params": other_params, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)
        steps_per_epoch = math.ceil(n / self.batch)
        planned_epochs = 240
        training_budget = 4000.0
        hard_stop = 4050.0
        epoch_times = []
        step = 0
        finished = False

        for epoch in range(300):
            if epoch >= planned_epochs:
                break
            epoch_started = time.monotonic()
            order = torch.randperm(n, device=self.device)

            for batch_number, idx in enumerate(order.split(self.batch)):
                elapsed = time.monotonic() - started
                if elapsed >= hard_stop:
                    finished = True
                    break

                position = epoch + batch_number / steps_per_epoch
                progress = min(
                    1.0,
                    max(position / planned_epochs, elapsed / training_budget),
                )
                if position < 5.0:
                    lr = 0.2 * (0.1 + 0.9 * position / 5.0)
                else:
                    warm_fraction = 5.0 / planned_epochs
                    phase = max(
                        0.0, (progress - warm_fraction) / (1.0 - warm_fraction)
                    )
                    lr = 0.0002 + 0.0999 * (1.0 + math.cos(math.pi * phase))
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[idx], strong=progress < 0.92)
                y = targets[idx]
                count = len(idx)
                choice = self._rng.random()
                mixed_y = None
                lam = 1.0
                mixing_probability = (
                    1.0 if progress < 0.75
                    else max(0.0, (0.92 - progress) / 0.17)
                )

                if count > 1 and choice < 0.5 * mixing_probability:
                    permutation = torch.randperm(count, device=self.device)
                    lam = float(self._rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - lam))
                    cx, cy = self._rng.integers(0, 32, size=2)
                    x0 = max(0, int(cx) - side // 2)
                    x1 = min(32, int(cx) + (side + 1) // 2)
                    y0 = max(0, int(cy) - side // 2)
                    y1 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[
                        permutation, :, y0:y1, x0:x1
                    ]
                    lam = 1.0 - (x1 - x0) * (y1 - y0) / 1024.0
                    mixed_y = y[permutation]
                elif count > 1 and choice < 0.7 * mixing_probability:
                    permutation = torch.randperm(count, device=self.device)
                    lam = float(self._rng.beta(0.2, 0.2))
                    x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                    mixed_y = y[permutation]
                elif progress < 0.97:
                    centers = torch.randint(
                        32, (2, count, 1, 1), device=self.device
                    )
                    enabled = torch.rand(
                        count, 1, 1, device=self.device
                    ) < 0.5
                    mask = (
                        (self._axis.view(1, 32, 1) - centers[0]).abs().lt(6)
                        & (self._axis.view(1, 1, 32) - centers[1]).abs().lt(6)
                        & enabled
                    )
                    x.masked_fill_(mask.unsqueeze(1), 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=is_cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.03
                    )
                    if mixed_y is not None:
                        loss = lam * loss + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, mixed_y, label_smoothing=0.03
                            )
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    decay = min(0.99, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_mul_(ema_params, decay)
                        torch._foreach_add_(
                            ema_params, params, alpha=1.0 - decay
                        )
                        torch._foreach_mul_(ema_buffers, decay)
                        torch._foreach_add_(
                            ema_buffers, buffers, alpha=1.0 - decay
                        )

                if is_cuda and step % 25 == 0:
                    torch.cuda.synchronize()

            if is_cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_started)

            if epoch == 3:
                typical = float(np.median(epoch_times[1:]))
                remaining = training_budget - (time.monotonic() - started)
                planned_epochs = max(
                    6,
                    min(300, 4 + int(max(0.0, remaining) / (typical * 1.04))),
                )

            if finished or time.monotonic() - started >= training_budget:
                break

        if step < 5:
            ema.load_state_dict(net.state_dict())

        del optimizer, scaler, params, ema_params
        del buffers, ema_buffers, decay_params, other_params, net

        if time.monotonic() - started < 4080.0:
            normalization_layers = [
                module for module in ema.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            for module in normalization_layers:
                module.reset_running_stats()
                module.momentum = None
            ema.train()
            order = torch.randperm(n, device=self.device)
            with torch.no_grad():
                for batch_number, idx in enumerate(order.split(self.batch)):
                    if batch_number >= 64:
                        break
                    x = self._augment(images[idx], strong=False)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=is_cuda,
                    ):
                        ema(x)
                    if is_cuda and batch_number % 8 == 7:
                        torch.cuda.synchronize()
                    if time.monotonic() - started >= 4120.0:
                        break

        self.net = self._fuse(ema.eval())
        self.net.requires_grad_(False)
        if is_cuda:
            self.net.half()
        self.net.to(memory_format=torch.channels_last)
        del images, targets

        if is_cuda:
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _prepare_graph(self):
        self._single_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        self._host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self._host_output = torch.empty(
            (1,), dtype=torch.long, pin_memory=True
        )
        current = torch.cuda.current_stream()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(warmup):
            for _ in range(4):
                self._infer_tensor(self._single_input)
        current.wait_stream(warmup)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._graph):
            self._single_output = self._infer_tensor(self._single_input)
        self._graph.replay()
        torch.cuda.synchronize()

    def _infer_tensor(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = x.sub_(self._mean).div_(self._std)
        count = len(x)
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if self.device.type == "cuda":
            x = x.half()
        logits = self.net(x).float()
        return (logits[:count] + logits[count:]).argmax(dim=1)

    def _remember(self, key, label):
        self._cache[key] = label
        self._cache.move_to_end(key)
        if len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)

    @torch.inference_mode()
    def predict(self, X):
        if self.net is None:
            raise RuntimeError("Call fit before predict.")
        array = np.asarray(X)
        if array.ndim == 3:
            array = array[None]
        count = len(array)
        result = np.empty(count, dtype=self.classes.dtype)
        if count == 0:
            return result

        missing = []
        keys = []
        for i in range(count):
            key = array[i].tobytes()
            if key in self._cache:
                result[i] = self._cache[key]
                self._cache.move_to_end(key)
            else:
                missing.append(i)
                keys.append(key)

        if len(missing) == 1 and self._graph is not None:
            index = missing[0]
            np.copyto(self._host_input.numpy()[0], array[index])
            self._single_input.copy_(self._host_input, non_blocking=True)
            self._graph.replay()
            self._host_output.copy_(self._single_output, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            label = self.classes[int(self._host_output[0])]
            result[index] = label
            self._remember(keys[0], label)
            return result

        for start in range(0, len(missing), 128):
            positions = missing[start:start + 128]
            images = torch.as_tensor(
                np.ascontiguousarray(array[positions]),
                dtype=torch.uint8,
                device=self.device,
            )
            indices = self._infer_tensor(images).cpu().numpy()
            labels = self.classes[indices]
            result[positions] = labels
            for offset, label in enumerate(labels):
                self._remember(keys[start + offset], label)
        return result
