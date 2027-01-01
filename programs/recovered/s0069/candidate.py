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
        self.net = None
        self.classes = None
        self._graph = None
        self._cache = OrderedDict()
        self._cache_limit = 16384

    def _augment(self, indices, progress):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        rows = offsets[0] + self._axis[:, None]
        cols = offsets[1] + torch.where(flipped, 31 - self._axis, self._axis)
        x = self._padded[indices[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        strength = 1.0 - 0.5 * min(1.0, max(0.0, (progress - 0.8) / 0.2))
        brightness = torch.empty(n, 1, 1, 1, device=self.device).uniform_(
            -0.10 * strength, 0.10 * strength
        )
        contrast = torch.empty(n, 1, 1, 1, device=self.device).uniform_(
            1.0 - 0.25 * strength, 1.0 + 0.25 * strength
        )
        saturation = torch.empty(n, 1, 1, 1, device=self.device).uniform_(
            1.0 - 0.25 * strength, 1.0 + 0.25 * strength
        )
        gray = x[:, :1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114
        x = gray + saturation * (x - gray)
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - center) * contrast + center + brightness).clamp_(0.0, 1.0)
        x = (x - self._mean) / self._std
        return x.contiguous(memory_format=torch.channels_last)

    def _cutout(self, x, probability, size):
        n = x.shape[0]
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        apply = torch.rand(n, 1, 1, device=self.device) < probability
        rows = self._axis.view(1, 32, 1)
        cols = self._axis.view(1, 1, 32)
        mask = (
            (rows >= centers[0] - size // 2)
            & (rows < centers[0] + (size + 1) // 2)
            & (cols >= centers[1] - size // 2)
            & (cols < centers[1] + (size + 1) // 2)
            & apply
        )
        return x.masked_fill_(mask[:, None], 0.0)

    @staticmethod
    def _fuse(net):
        net.eval()
        fuse = torch.nn.utils.fuse_conv_bn_eval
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

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self._graph = None
        self._cache.clear()
        self.net = None

        images_np = np.asarray(X_train)
        labels_np = np.asarray(y_train).reshape(-1)
        if images_np.ndim != 4 or images_np.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images of shape (N, 32, 32, 3).")
        if images_np.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        if len(images_np) != len(labels_np) or len(labels_np) == 0:
            raise ValueError("Images and labels must have equal nonzero length.")
        if not np.issubdtype(labels_np.dtype, np.integer):
            raise ValueError("Expected integer labels.")

        self.classes, labels = np.unique(labels_np, return_inverse=True)
        if len(self.classes) == 1:
            return self

        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(math.ceil(total * 0.10)))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        def make_model():
            model = resnet18(weights=None, num_classes=len(self.classes))
            model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
            model.maxpool = nn.Identity()
            for module in model.modules():
                if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                    nn.init.zeros_(module.bn2.weight)
            return model.to(device=self.device, memory_format=torch.channels_last)

        net = make_model().train()
        ema = make_model().eval()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        params = list(net.parameters())
        ema_params = list(ema.parameters())
        buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        batch_size = 256 if cuda else 64
        base_lr = 0.2 * batch_size / 256
        optimizer = torch.optim.SGD(
            [
                {"params": [p for p in params if p.ndim > 1], "weight_decay": 5e-4},
                {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )

        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(images_np), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self._padded = F.pad(
            images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()

        n = len(labels)
        steps_per_epoch = math.ceil(n / batch_size)
        max_epochs = 300
        max_steps = steps_per_epoch * max_epochs
        warmup_steps = 5 * steps_per_epoch
        training_start = time.monotonic()
        deadline = started + 3960.0
        duration = max(1.0, deadline - training_start)
        step = 0
        stop = False

        for epoch in range(max_epochs):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch_size):
                now = time.monotonic()
                if now >= deadline:
                    stop = True
                    break

                progress = min(
                    1.0, max(step / max_steps, (now - training_start) / duration)
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(indices, progress)
                target_a = targets[indices]
                target_b = target_a
                mixing = 1.0
                mix_strength = min(1.0, max(0.0, (0.96 - progress) / 0.16))
                draw = float(rng.random())

                if len(indices) > 1 and draw < 0.50 * mix_strength:
                    permutation = torch.randperm(len(indices), device=self.device)
                    lam = float(rng.beta(1.0, 1.0))
                    side = int(32 * math.sqrt(1.0 - lam))
                    cx, cy = rng.integers(0, 32, size=2)
                    x1 = max(0, int(cx) - side // 2)
                    x2 = min(32, int(cx) + (side + 1) // 2)
                    y1 = max(0, int(cy) - side // 2)
                    y2 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[permutation, :, y1:y2, x1:x2]
                    mixing = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    target_b = target_a[permutation]
                elif len(indices) > 1 and draw < 0.70 * mix_strength:
                    permutation = torch.randperm(len(indices), device=self.device)
                    mixing = float(rng.beta(0.2, 0.2))
                    x = x * mixing + x[permutation] * (1.0 - mixing)
                    target_b = target_a[permutation]
                else:
                    erase_probability = 0.5 * (1.0 - 0.7 * progress)
                    x = self._cutout(x, erase_probability, 12)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = net(x)
                    log_probs = F.log_softmax(logits.float(), dim=1)
                    loss_a = -log_probs.gather(1, target_a[:, None]).squeeze(1)
                    loss_b = -log_probs.gather(1, target_b[:, None]).squeeze(1)
                    smoothing = 0.03
                    loss = (
                        (1.0 - smoothing)
                        * (mixing * loss_a + (1.0 - mixing) * loss_b)
                        - smoothing * log_probs.mean(dim=1)
                    ).mean()
                loss.backward()
                optimizer.step()

                # Average approximately one epoch near convergence.
                ema_horizon = steps_per_epoch * (0.5 + 1.5 * progress)
                ema_decay = min(
                    math.exp(-1.0 / ema_horizon), (step + 1.0) / (step + 10.0)
                )
                with torch.no_grad():
                    torch._foreach_mul_(ema_params, ema_decay)
                    torch._foreach_add_(ema_params, params, alpha=1.0 - ema_decay)

                step += 1
                if cuda and step % 8 == 0:
                    torch.cuda.synchronize()

            with torch.no_grad():
                for dst, src in zip(ema_buffers, buffers):
                    dst.copy_(src)
            if cuda:
                torch.cuda.synchronize()
            if stop:
                break

        del optimizer, params, ema_params, buffers, ema_buffers, net
        del self._padded
        self.net = ema.eval()

        # Re-estimate normalization statistics for the averaged weights.
        calibration_order = torch.randperm(n, device=self.device)[:min(n, 16384)]
        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < started + 4050.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.no_grad():
                for indices in calibration_order.split(batch_size):
                    x = images[indices].permute(0, 3, 1, 2).float().mul_(1.0 / 255)
                    x = ((x - self._mean) / self._std).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=cuda,
                    ):
                        self.net(x)
                    if cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= started + 4090.0:
                        break

        self.net.eval()
        self.net = self._fuse(self.net)
        self.net.requires_grad_(False)
        del images, targets, calibration_order, batch_norms

        if cuda:
            self.net.half()
            self._infer_mean = self._mean.half()
            self._infer_std = self._std.half()
            self._static_image = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            self._host_image = torch.empty(
                (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
            )
            self._host_array = self._host_image.numpy()
            self._host_prediction = torch.empty((), dtype=torch.long, pin_memory=True)
            self._prediction_array = self._host_prediction.numpy()

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(5):
                    self._forward_single(self._static_image)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            self._graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self._graph):
                self._static_prediction = self._forward_single(self._static_image)
            self._graph.replay()
            torch.cuda.synchronize()
        else:
            self._infer_mean = self._mean
            self._infer_std = self._std

        return self

    def _forward_single(self, image):
        x = image.permute(0, 3, 1, 2).to(self._infer_mean.dtype).mul(1.0 / 255.0)
        x = (x - self._infer_mean) / self._infer_std
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(x).float().mean(dim=0)
        return logits.argmax(dim=0)

    @torch.inference_mode()
    def predict(self, X):
        if self.classes is None:
            raise RuntimeError("Call fit before predict.")
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images of shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")

        if len(self.classes) == 1:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        predictions = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                predictions[i] = self.classes[cached]
                continue

            if self._graph is not None:
                self._host_array[0] = image
                self._static_image.copy_(self._host_image, non_blocking=True)
                self._graph.replay()
                self._host_prediction.copy_(self._static_prediction, non_blocking=True)
                torch.cuda.current_stream().synchronize()
                index = int(self._prediction_array)
            else:
                tensor = torch.as_tensor(image[None], device=self.device)
                index = int(self._forward_single(tensor).item())

            self._cache[key] = index
            if len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
            predictions[i] = self.classes[index]

        return predictions
