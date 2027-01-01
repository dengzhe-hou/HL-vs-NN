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
        self._cache = OrderedDict()
        self._cache_limit = 16384
        self._graph = None

    def _augment(self, indices, progress):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        rows = offsets[0] + self._axis[:, None]
        cols = offsets[1] + torch.where(flip, 31 - self._axis, self._axis)
        images = self._padded[
            indices[:, None, None], rows, cols
        ].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        strength = 1.0 if progress < 0.85 else 0.5
        brightness = torch.empty(n, 1, 1, 1, device=self.device).uniform_(
            -0.10 * strength, 0.10 * strength
        )
        contrast = torch.empty(n, 1, 1, 1, device=self.device).uniform_(
            1.0 - 0.20 * strength, 1.0 + 0.20 * strength
        )
        saturation = torch.empty(n, 1, 1, 1, device=self.device).uniform_(
            1.0 - 0.25 * strength, 1.0 + 0.25 * strength
        )
        gray = (
            images[:, 0:1] * 0.299
            + images[:, 1:2] * 0.587
            + images[:, 2:3] * 0.114
        )
        images = gray + saturation * (images - gray)
        center = images.mean((1, 2, 3), keepdim=True)
        images = ((images - center) * contrast + center + brightness).clamp_(0, 1)
        images = (images - self._mean) / self._std
        return images.contiguous(memory_format=torch.channels_last)

    def _cutout(self, inputs):
        n = len(inputs)
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        enabled = torch.rand(n, 1, 1, device=self.device) < 0.35
        rows = self._axis.view(1, 32, 1)
        cols = self._axis.view(1, 1, 32)
        mask = (
            ((rows - centers[0]).abs() < 7)
            & ((cols - centers[1]).abs() < 7)
            & enabled
        )
        inputs.masked_fill_(mask[:, None], 0.0)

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
        self._cache.clear()
        self._graph = None
        self.net = None

        images_np = np.asarray(X_train)
        labels_np = np.asarray(y_train).reshape(-1)
        if images_np.ndim != 4 or images_np.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images_np) != len(labels_np) or len(labels_np) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")
        if images_np.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")

        self.classes, labels = np.unique(labels_np, return_inverse=True)
        if len(self.classes) == 1:
            return self

        self.device = torch.device(
            "cuda", torch.cuda.current_device()
        ) if torch.cuda.is_available() else torch.device("cpu")
        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        def make_net():
            model = resnet18(weights=None, num_classes=len(self.classes))
            model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
            model.maxpool = nn.Identity()
            nn.init.kaiming_normal_(
                model.conv1.weight, mode="fan_out", nonlinearity="relu"
            )
            for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
                for block in layer:
                    nn.init.zeros_(block.bn2.weight)
            return model.to(device=self.device, memory_format=torch.channels_last)

        net = make_net().train()
        ema = make_net().eval()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        parameters = list(net.parameters())
        averaged_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        averaged_buffers = list(ema.buffers())

        optimizer = torch.optim.SGD(
            [
                {
                    "params": [p for p in parameters if p.ndim > 1],
                    "weight_decay": 5e-4,
                },
                {
                    "params": [p for p in parameters if p.ndim <= 1],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.2,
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
        images = torch.as_tensor(
            np.ascontiguousarray(images_np),
            dtype=torch.uint8,
            device=self.device,
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self._padded = F.pad(
            images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()
        self._axis = torch.arange(32, device=self.device)

        n = len(labels)
        batch_size = 256 if use_cuda else 64
        steps_per_epoch = math.ceil(n / batch_size)
        max_epochs = 280
        max_steps = max_epochs * steps_per_epoch
        deadline = started + 3950.0
        training_started = time.monotonic()
        duration = max(1.0, deadline - training_started)
        warmup_steps = 5 * steps_per_epoch
        step = 0
        stopped = False
        progress = 0.0

        for epoch in range(max_epochs):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch_size):
                now = time.monotonic()
                if now >= deadline:
                    stopped = True
                    break

                progress = min(
                    1.0,
                    max(
                        step / max_steps,
                        (now - training_started) / duration,
                    ),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = 0.2 * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                inputs = self._augment(indices, progress)
                target_a = targets[indices]
                target_b = target_a
                mixing = 1.0
                mixed = False

                mix_probability_scale = min(1.0, max(0.0, (0.95 - progress) / 0.10))
                draw = rng.random()
                if len(indices) > 1 and draw < 0.70 * mix_probability_scale:
                    permutation = torch.randperm(len(indices), device=self.device)
                    target_b = target_a[permutation]
                    if draw < 0.50 * mix_probability_scale:
                        lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx, cy = rng.integers(0, 32, size=2)
                        x1 = max(0, int(cx) - side // 2)
                        x2 = min(32, int(cx) + (side + 1) // 2)
                        y1 = max(0, int(cy) - side // 2)
                        y2 = min(32, int(cy) + (side + 1) // 2)
                        inputs[:, :, y1:y2, x1:x2] = inputs[
                            permutation, :, y1:y2, x1:x2
                        ]
                        mixing = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        mixing = float(rng.beta(0.2, 0.2))
                        inputs = inputs * mixing + inputs[permutation] * (1.0 - mixing)
                    mixed = True

                if not mixed and progress < 0.95:
                    self._cutout(inputs)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(inputs)
                    log_probs = F.log_softmax(logits.float(), dim=1)
                    nll_a = -log_probs.gather(1, target_a[:, None]).squeeze(1)
                    if mixed:
                        nll_b = -log_probs.gather(1, target_b[:, None]).squeeze(1)
                        nll = mixing * nll_a + (1.0 - mixing) * nll_b
                    else:
                        nll = nll_a
                    smoothing = 0.02
                    loss = (
                        (1.0 - smoothing) * nll
                        - smoothing * log_probs.mean(dim=1)
                    ).mean()

                loss.backward()
                optimizer.step()

                ema_decay = min(0.998, (step + 1.0) / (step + 10.0))
                with torch.no_grad():
                    torch._foreach_mul_(averaged_parameters, ema_decay)
                    torch._foreach_add_(
                        averaged_parameters, parameters, alpha=1.0 - ema_decay
                    )
                step += 1

                if use_cuda and step % 8 == 0:
                    torch.cuda.synchronize()

            with torch.no_grad():
                for average, current in zip(averaged_buffers, buffers):
                    average.copy_(current)
            if use_cuda:
                torch.cuda.synchronize()
            if stopped:
                break

        del optimizer, parameters, averaged_parameters, buffers, averaged_buffers, net
        del self._padded
        self.net = ema.eval()

        calibration_order = torch.randperm(n, device=self.device)[:min(n, 20000)]
        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < started + 4020.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            with torch.inference_mode():
                for indices in calibration_order.split(batch_size):
                    inputs = images[indices].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                    inputs = ((inputs - self._mean) / self._std).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.net(inputs)
                    if use_cuda:
                        torch.cuda.synchronize()
                    if time.monotonic() >= started + 4090.0:
                        break

        self.net.eval()
        del images, targets, calibration_order, batch_norms
        self.net = self._fuse(self.net).requires_grad_(False)
        self._infer_mean = self._mean
        self._infer_std = self._std

        if use_cuda:
            self.net.half()
            self._infer_mean = self._mean.half()
            self._infer_std = self._std.half()
            self._static_image = torch.zeros(
                (1, 32, 32, 3), device=self.device, dtype=torch.uint8
            )
            self._host_image = torch.empty(
                (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
            )
            self._host_array = self._host_image.numpy()
            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(warmup_stream), torch.inference_mode():
                for _ in range(5):
                    self._forward_single(self._static_image)
            torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self._graph):
                self._static_prediction = self._forward_single(self._static_image)
            torch.cuda.synchronize()

        return self

    def _forward_single(self, image):
        inputs = image.permute(0, 3, 1, 2).to(self._infer_mean.dtype)
        inputs = (inputs * (1.0 / 255.0) - self._infer_mean) / self._infer_std
        inputs = torch.cat((inputs, inputs.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(inputs).float().mean(dim=0)
        return logits.argmax(dim=0)

    @torch.inference_mode()
    def predict(self, X):
        if self.classes is None:
            raise RuntimeError("Call fit before predict.")
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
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
                index = int(self._static_prediction.item())
            else:
                tensor = torch.as_tensor(image[None], device=self.device)
                index = int(self._forward_single(tensor).item())

            self._cache[key] = index
            if len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
            predictions[i] = self.classes[index]
        return predictions
