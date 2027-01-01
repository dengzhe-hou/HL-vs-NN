import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.batch = 256
        self.net = None
        self.cache = OrderedDict()
        self.cache_size = 2048
        self.graph = None

    def _normalize(self, x):
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        return (x.float().mul_(1.0 / 255.0) - self.mean) / self.std

    def _augment(self, images):
        x = images.float().mul_(1.0 / 255.0)
        n = x.shape[0]
        padded = F.pad(x.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1)
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        brightness = 1.0 + 0.3 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        contrast = 1.0 + 0.3 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        saturation = 1.0 + 0.3 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        x = x * brightness
        spatial_mean = x.mean(dim=(2, 3), keepdim=True)
        x = (x - spatial_mean) * contrast + spatial_mean
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = ((x - gray) * saturation + gray).clamp_(0, 1)
        x = (x - self.mean) / self.std

        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        erase = torch.rand(n, 1, 1, device=self.device) < 0.25
        mask = (
            (axis.view(1, 32, 1) - centers[0]).abs() < 4
        ) & (
            (axis.view(1, 1, 32) - centers[1]).abs() < 4
        ) & erase
        return x.masked_fill_(mask.unsqueeze(1), 0)

    def _update_ema(self, parameters, ema, decay):
        torch._foreach_mul_(ema, decay)
        torch._foreach_add_(ema, parameters, alpha=1.0 - decay)

    def _fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1,
            self.net.layer2,
            self.net.layer3,
            self.net.layer4,
        ):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()

    @torch.no_grad()
    def _prepare_inference(self):
        self.net.eval()
        self._fuse()
        self.net.requires_grad_(False)
        if self.device.type != "cuda":
            return

        self.net.half()
        self.static_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.static_input.zero_()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                x = self._normalize(self.static_input).half()
                self.net(x).argmax(dim=1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            x = self._normalize(self.static_input).half()
            self.static_prediction = self.net(x).argmax(dim=1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.graph = None
        self.cache.clear()

        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            dtype=torch.uint8,
            device=self.device,
        )
        targets = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        self.net = resnet18(weights=None, num_classes=len(self.classes))
        self.net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        nn.init.kaiming_normal_(
            self.net.conv1.weight, mode="fan_out", nonlinearity="relu"
        )
        self.net.maxpool = nn.Identity()
        self.net.to(self.device, memory_format=torch.channels_last)
        self.net.train()

        decay_parameters = []
        other_parameters = []
        for p in self.net.parameters():
            if p.ndim > 1:
                decay_parameters.append(p)
            else:
                other_parameters.append(p)
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        parameters = list(self.net.parameters())
        ema = [p.detach().clone() for p in parameters]
        use_amp = self.device.type == "cuda"
        steps_per_epoch = math.ceil(n / self.batch)
        target_epochs = 300
        training_deadline = started + 4080.0
        step = 0
        progress = 0.0
        ema_updates = 0
        stop = False

        for epoch in range(target_epochs):
            if time.monotonic() >= training_deadline:
                break
            order = torch.randperm(n, device=self.device)

            for batch_number, idx in enumerate(order.split(self.batch)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                epoch_position = epoch + batch_number / steps_per_epoch
                progress = max(
                    progress,
                    epoch_position / target_epochs,
                    (now - started) / 4080.0,
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                cosine = 0.5 * (
                    1.0 + math.cos(math.pi * min(1.0, progress))
                )
                lr = 0.2 * warmup * (0.002 + 0.998 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[idx])
                y = targets[idx]
                mixing = float(rng.random())
                lam = 1.0
                mixed_targets = y

                if mixing < 0.6 and len(idx) > 1:
                    permutation = torch.randperm(
                        len(idx), device=self.device
                    )
                    mixed_targets = y[permutation]
                    if mixing < 0.5:
                        sampled_lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - sampled_lam))
                        cx, cy = rng.integers(0, 32, size=2)
                        x1 = max(0, int(cx) - side // 2)
                        x2 = min(32, int(cx) + (side + 1) // 2)
                        y1 = max(0, int(cy) - side // 2)
                        y2 = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    logits = self.net(x)
                    loss = F.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, mixed_targets, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                step += 1

                if step % 5 == 0:
                    ema_updates += 1
                    decay = min(
                        0.975, (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    with torch.no_grad():
                        self._update_ema(parameters, ema, decay)

                if use_amp and step % 20 == 0:
                    torch.cuda.synchronize(self.device)

            if use_amp:
                torch.cuda.synchronize(self.device)
            if stop:
                break

        with torch.no_grad():
            if ema_updates:
                torch._foreach_copy_(parameters, ema)

        del optimizer, ema
        self.net.eval()
        batchnorms = [
            module
            for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        for module in batchnorms:
            module.reset_running_stats()
            module.momentum = None
            module.train()

        calibration_order = torch.randperm(n, device=self.device)
        with torch.no_grad():
            for count, idx in enumerate(calibration_order.split(self.batch)):
                if count >= 100:
                    break
                if count > 0 and time.monotonic() >= started + 4150.0:
                    break
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    self.net(self._normalize(images[idx]))
                if use_amp and count % 10 == 0:
                    torch.cuda.synchronize(self.device)

        self.net.eval()
        del images, targets, calibration_order
        self._prepare_inference()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if len(images) == 1:
            image = np.ascontiguousarray(images)
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                return np.asarray([cached], dtype=self.classes.dtype)

            if self.graph is not None:
                self.static_input.copy_(torch.from_numpy(image))
                self.graph.replay()
                index = int(self.static_prediction.item())
            else:
                tensor = torch.as_tensor(image, device=self.device)
                x = self._normalize(tensor)
                if self.device.type == "cuda":
                    x = x.half()
                index = int(self.net(x).argmax(dim=1).item())

            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(images), self.batch):
            batch = torch.as_tensor(
                np.ascontiguousarray(images[start:start + self.batch]),
                device=self.device,
            )
            x = self._normalize(batch)
            if self.device.type == "cuda":
                x = x.half()
            predictions.append(
                self.net(x).argmax(dim=1).cpu().numpy()
            )
        return self.classes[np.concatenate(predictions)]
