import os
import time
import math
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.net = None
        self._graph = None

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        for module in net.modules():
            if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)
        return net

    def _augment(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        axis = self._axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        index = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[index, rows, cols].permute(0, 3, 1, 2)

        brightness = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        contrast = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        saturation = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        x = x * brightness
        spatial_mean = x.mean(dim=(2, 3), keepdim=True)
        x = (x - spatial_mean) * contrast + spatial_mean
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = ((x - gray) * saturation + gray).clamp_(0.0, 1.0)
        x = (x - self.mean) / self.std

        centers = torch.randint(0, 32, (2, n, 1, 1), device=self.device)
        erase = torch.rand(n, 1, 1, device=self.device) < 0.35
        mask = (
            (axis.view(1, 32, 1) - centers[0]).abs() < 4
        ) & (
            (axis.view(1, 1, 32) - centers[1]).abs() < 4
        ) & erase
        x.masked_fill_(mask.unsqueeze(1), 0.0)
        return x.contiguous(memory_format=torch.channels_last)

    def _normalize(self, images):
        x = images.permute(0, 3, 1, 2).to(dtype=self._inference_dtype)
        x = x.div(255.0)
        return ((x - self._infer_mean) / self._infer_std).contiguous(
            memory_format=torch.channels_last
        )

    @staticmethod
    def _fuse(net):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        net.conv1 = fuse(net.conv1, net.bn1)
        net.bn1 = nn.Identity()
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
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
        return net

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        requested = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested if requested else
            ("cuda" if torch.cuda.is_available() else "cpu")
        )
        cuda = self.device.type == "cuda"
        if cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        X_train = np.asarray(X_train, dtype=np.uint8)
        y_train = np.asarray(y_train).reshape(-1)
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected uint8 NHWC images of shape (N, 32, 32, 3).")
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.classes, encoded = np.unique(y_train, return_inverse=True)
        self._graph = None
        self._constant = len(self.classes) == 1
        if self._constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        )
        targets = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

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

        batch = 256 if cuda else 128
        epochs = 260
        base_lr = 0.2 * batch / 256.0
        decay_parameters = []
        other_parameters = []
        for parameter in net.parameters():
            if parameter.ndim > 1:
                decay_parameters.append(parameter)
            else:
                other_parameters.append(parameter)
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        steps_per_epoch = math.ceil(len(targets) / batch)
        training_budget = 3950.0
        step = 0
        finished = False

        for epoch in range(epochs):
            order = torch.randperm(len(targets), device=self.device)
            for batch_number, indices in enumerate(order.split(batch)):
                elapsed = time.monotonic() - started
                if elapsed >= training_budget:
                    finished = True
                    break

                epoch_position = epoch + batch_number / steps_per_epoch
                progress = min(
                    1.0, max(epoch_position / epochs, elapsed / training_budget)
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                y_other = y
                lam = 1.0
                choice = rng.random()
                mixing_scale = 1.0 if progress < 0.90 else 0.5

                if choice < 0.40 * mixing_scale:
                    permutation = torch.randperm(len(indices), device=self.device)
                    lam = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - lam))
                    cx = int(rng.integers(0, 32))
                    cy = int(rng.integers(0, 32))
                    x0 = max(0, cx - side // 2)
                    x1 = min(32, cx + (side + 1) // 2)
                    y0 = max(0, cy - side // 2)
                    y1 = min(32, cy + (side + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[
                        permutation, :, y0:y1, x0:x1
                    ]
                    lam = 1.0 - ((x1 - x0) * (y1 - y0)) / 1024.0
                    y_other = y[permutation]
                elif choice < 0.55 * mixing_scale:
                    permutation = torch.randperm(len(indices), device=self.device)
                    lam = float(rng.beta(0.2, 0.2))
                    x = x * lam + x[permutation] * (1.0 - lam)
                    y_other = y[permutation]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16 if cuda else torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * nn.functional.cross_entropy(
                            logits, y_other, label_smoothing=0.05
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    with torch.no_grad():
                        decay = min(0.99, (1.0 + step / 5) / (10.0 + step / 5))
                        torch._foreach_mul_(ema_parameters, decay)
                        torch._foreach_add_(
                            ema_parameters, parameters, alpha=1.0 - decay
                        )
                        for destination, source in zip(ema_buffers, buffers):
                            destination.copy_(source)

            if cuda:
                torch.cuda.synchronize(self.device)
            if finished:
                break

        with torch.no_grad():
            for destination, source in zip(ema_buffers, buffers):
                destination.copy_(source)
            if step < 5:
                ema.load_state_dict(net.state_dict())

        del optimizer, scaler, net, parameters, buffers, ema_parameters, ema_buffers
        self.net = ema.eval()

        # Re-estimate the averaged model's normalization statistics on clean images.
        if time.monotonic() - started < 4050.0:
            batchnorms = [
                module for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            for module in batchnorms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            calibration_order = torch.randperm(len(targets), device=self.device)
            with torch.no_grad():
                for indices in calibration_order[:min(len(targets), 15360)].split(256):
                    if time.monotonic() - started >= 4090.0:
                        break
                    x = images[indices].permute(0, 3, 1, 2).float().div_(255.0)
                    x = ((x - self.mean) / self.std).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16 if cuda else torch.bfloat16,
                        enabled=cuda,
                    ):
                        self.net(x)
            self.net.eval()

        del images, targets
        self.net = self._fuse(self.net)
        self._inference_dtype = torch.float16 if cuda else torch.float32
        self.net.to(dtype=self._inference_dtype)
        self._infer_mean = self.mean.to(dtype=self._inference_dtype)
        self._infer_std = self.std.to(dtype=self._inference_dtype)

        if cuda:
            self._static_image = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(4):
                    self.net(self._normalize(self._static_image)).argmax(dim=1)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            self._graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self._graph):
                self._static_prediction = self.net(
                    self._normalize(self._static_image)
                ).argmax(dim=1)
            self._graph.replay()
            torch.cuda.synchronize(self.device)

        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images of shape (N, 32, 32, 3).")
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._constant:
            return np.full(len(X), self.classes[0], dtype=self.classes.dtype)

        # Every image uses the same singleton execution path, regardless of
        # the size or ordering of the caller's batch.
        predictions = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            image = torch.from_numpy(np.ascontiguousarray(X[i:i + 1]))
            if self._graph is not None:
                self._static_image.copy_(image)
                self._graph.replay()
                predictions[i] = int(self._static_prediction.item())
            else:
                image = image.to(device=self.device)
                predictions[i] = int(
                    self.net(self._normalize(image)).argmax(dim=1).item()
                )
        return self.classes[predictions]
