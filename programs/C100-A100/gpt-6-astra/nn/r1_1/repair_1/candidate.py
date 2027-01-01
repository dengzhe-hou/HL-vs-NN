import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False),
                nn.BatchNorm2d(cout),
            )
            if stride != 1 or cin != cout else nn.Identity()
        )

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + self.shortcut(x), inplace=True)


class _ResNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.layers = nn.Sequential(
            _Block(64, 64),
            _Block(64, 64),
            _Block(64, 128, 2),
            _Block(128, 128),
            _Block(128, 256, 2),
            _Block(256, 256),
            _Block(256, 512, 2),
            _Block(512, 512),
        )
        self.fc = nn.Linear(512, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for module in self.modules():
            if isinstance(module, _Block):
                nn.init.zeros_(module.bn2.weight)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = self.layers(x)
        return self.fc(x.mean(dim=(2, 3)))

    def fuse(self):
        self.eval()
        self.conv = torch.nn.utils.fusion.fuse_conv_bn_eval(self.conv, self.bn)
        self.bn = nn.Identity()
        for block in self.layers:
            block.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(block.conv1, block.bn1)
            block.conv2 = torch.nn.utils.fusion.fuse_conv_bn_eval(block.conv2, block.bn2)
            block.bn1 = nn.Identity()
            block.bn2 = nn.Identity()
            if isinstance(block.shortcut, nn.Sequential):
                block.shortcut = torch.nn.utils.fusion.fuse_conv_bn_eval(
                    block.shortcut[0], block.shortcut[1]
                )
        return self


class Classifier:
    def __init__(self):
        default = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(os.getenv("HL_DEVICE", default))
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch = 256
        self.epochs = 300
        self.cache = OrderedDict()
        self.cache_capacity = 20000
        self.graph = None

    def _augment(self, images, strength):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flips = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = offsets[0] + self.axis.view(1, 32, 1)
        columns = offsets[1] + torch.where(
            flips, 31 - self.axis.view(1, 1, 32), self.axis.view(1, 1, 32)
        )
        x = x[torch.arange(n, device=self.device)[:, None, None], rows, columns]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        if strength > 0:
            brightness = 1 + (torch.rand(n, 1, 1, 1, device=self.device) - 0.5) * 0.4
            contrast = 1 + (torch.rand(n, 1, 1, 1, device=self.device) - 0.5) * 0.4
            saturation = 1 + (torch.rand(n, 1, 1, 1, device=self.device) - 0.5) * 0.4
            center = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - center) * contrast + center
            gray = (
                0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            )
            x = ((x - gray) * saturation + gray) * brightness
            x.clamp_(0, 1)

        x = (x - self.mean) / self.std
        if strength > 0 and self.rng.random() < 0.35:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            mask = (
                (self.axis.view(1, 32, 1) - centers[0]).abs() < 4
            ) & (
                (self.axis.view(1, 1, 32) - centers[1]).abs() < 4
            )
            x.masked_fill_(mask[:, None], 0)
        return x

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        if len(labels) == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != len(labels):
            raise ValueError("Images and labels must have equal lengths.")

        self.cache.clear()
        self.graph = None
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.uint8), device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        net = _ResNet(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = _ResNet(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())
        optimizer = torch.optim.SGD(
            parameters, lr=0.2, momentum=0.9, nesterov=True,
            weight_decay=5e-4, foreach=True,
        )

        training_budget = 4040.0
        total_steps = self.epochs * ((len(labels) + self.batch - 1) // self.batch)
        step = 0
        updates = 0
        progress = 0.0
        step_seconds = 0.3
        stop = False

        for epoch in range(self.epochs):
            order = torch.randperm(len(labels), device=self.device)
            for indices in order.split(self.batch):
                tick = time.monotonic()
                elapsed = tick - started
                if elapsed + max(5.0, 2 * step_seconds) >= training_budget:
                    stop = True
                    break

                progress = max(progress, step / total_steps, elapsed / training_budget)
                warmup = min(1.0, (step + 1) / 500.0)
                cosine = 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))
                lr = 0.2 * warmup * (0.002 + 0.998 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = float(lr)

                strong = progress < 0.88
                x = self._augment(images[indices], float(strong))
                y = targets[indices]
                mixed_y = y
                lam = 1.0

                draw = self.rng.random() if strong else 1.0
                if draw < 0.75 and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    mixed_y = y[permutation]
                    if draw < 0.5:
                        sampled = float(self.rng.beta(1.0, 1.0))
                        side = int(32 * np.sqrt(1.0 - sampled))
                        cx, cy = self.rng.integers(0, 32, size=2)
                        x1, x2 = max(0, int(cx) - side // 2), min(32, int(cx) + (side + 1) // 2)
                        y1, y2 = max(0, int(cy) - side // 2), min(32, int(cy) + (side + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[permutation, :, y1:y2, x1:x2]
                        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                    else:
                        lam = float(self.rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16, enabled=cuda
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, mixed_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                step += 1

                if step % 8 == 0:
                    updates += 1
                    decay = min(0.98, (1.0 + updates) / (10.0 + updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(ema_parameters, parameters, 1.0 - decay)
                        for destination, source in zip(ema_buffers, buffers):
                            destination.copy_(source)

                if step % 20 == 0:
                    if cuda:
                        torch.cuda.synchronize(self.device)
                    now = time.monotonic()
                    step_seconds = max(step_seconds * 0.9, now - tick)
            if stop:
                break

        if updates == 0:
            ema.load_state_dict(net.state_dict())
        else:
            with torch.no_grad():
                for destination, source in zip(ema_buffers, buffers):
                    destination.copy_(source)

        del optimizer, parameters, ema_parameters, buffers, ema_buffers
        del net, images, targets
        self.net = ema.fuse().eval()
        self.net.requires_grad_(False)

        if cuda:
            self.net.half()
            self.mean = self.mean.half()
            self.std = self.std.half()
            self._static_image = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            with torch.inference_mode():
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(6):
                        self._graph_output = self._single_forward(self._static_image)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                torch.cuda.synchronize(self.device)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self._graph_output = self._single_forward(self._static_image)
                self.graph.replay()
                torch.cuda.synchronize(self.device)
        return self

    def _single_forward(self, image):
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        x = image.permute(0, 3, 1, 2).to(dtype=dtype).mul_(1.0 / 255.0)
        x = (x - self.mean) / self.std
        x = torch.cat((x, x.flip(3)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        return self.net(x).float().mean(dim=0).argmax()

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            contiguous = np.ascontiguousarray(image)
            key = contiguous.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            tensor = torch.from_numpy(contiguous[None])
            if self.graph is not None:
                self._static_image.copy_(tensor)
                self.graph.replay()
                index = int(self._graph_output.item())
            else:
                index = int(self._single_forward(tensor.to(self.device)).item())
            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_capacity:
                self.cache.popitem(last=False)
        return result
