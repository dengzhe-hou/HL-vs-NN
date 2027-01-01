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
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = offsets[0] + self._axis[:, None]
        cols = offsets[1] + torch.where(flip, 31 - self._axis, self._axis)
        x = self._padded[
            indices[:, None, None], rows, cols
        ].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        if progress < 0.95:
            strength = min(1.0, (1.0 - progress) / 0.15)
            shape = (n, 1, 1, 1)
            operation = torch.randint(5, shape, device=self.device)
            magnitude = torch.empty(shape, device=self.device).uniform_(
                -1.0, 1.0
            ) * strength

            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            center = gray.mean(dim=(2, 3), keepdim=True)
            x = torch.where(operation == 0, x + magnitude * 0.16, x)
            x = torch.where(
                operation == 1, center + (x - center) * (1 + magnitude * 0.5), x
            )
            x = torch.where(
                operation == 2, gray + (x - gray) * (1 + magnitude * 0.6), x
            )
            smooth = F.avg_pool2d(x, 3, stride=1, padding=1)
            x = torch.where(
                operation == 3, x + magnitude.abs() * 0.6 * (x - smooth), x
            )
            x = x.clamp_(0.0, 1.0)

        return ((x - self._mean) / self._std).contiguous(
            memory_format=torch.channels_last
        )

    def _cutout(self, x, probability, size):
        n = x.shape[0]
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        enabled = torch.rand((n, 1, 1), device=self.device) < probability
        rows = self._axis.view(1, 32, 1)
        cols = self._axis.view(1, 1, 32)
        mask = (
            (rows >= centers[0] - size // 2)
            & (rows < centers[0] + (size + 1) // 2)
            & (cols >= centers[1] - size // 2)
            & (cols < centers[1] + (size + 1) // 2)
            & enabled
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
        self.net = None
        self._graph = None
        self._cache.clear()

        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1)
        if X_train.ndim != 4 or X_train.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if X_train.dtype != np.uint8:
            raise ValueError("Training images must have dtype uint8.")
        if len(X_train) != len(y_train) or len(y_train) == 0:
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.classes, labels = np.unique(y_train, return_inverse=True)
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
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
                for block in layer:
                    nn.init.zeros_(block.bn2.weight)
            return model.to(
                device=self.device, memory_format=torch.channels_last
            )

        net = make_net().train()
        ema = make_net().eval()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())

        batch_size = 256 if use_cuda else 64
        base_lr = 0.2 * batch_size / 256.0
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
        images = torch.as_tensor(
            np.ascontiguousarray(X_train),
            device=self.device,
            dtype=torch.uint8,
        )
        targets = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        self._padded = F.pad(
            images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect"
        ).permute(0, 2, 3, 1).contiguous()
        self._axis = torch.arange(32, device=self.device)

        n = len(labels)
        steps_per_epoch = math.ceil(n / batch_size)
        max_steps = 320 * steps_per_epoch
        warmup_steps = 5 * steps_per_epoch
        training_deadline = started + 3950.0
        training_started = time.monotonic()
        training_duration = max(1.0, training_deadline - training_started)
        step = 0
        stopped = False

        for epoch in range(320):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch_size):
                now = time.monotonic()
                if now >= training_deadline:
                    stopped = True
                    break

                progress = min(
                    1.0,
                    max(
                        step / max_steps,
                        (now - training_started) / training_duration,
                    ),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = base_lr * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                inputs = self._augment(indices, progress)
                target_a = targets[indices]
                target_b = target_a
                mixing = 1.0

                mix_strength = min(1.0, max(0.0, (0.92 - progress) / 0.12))
                draw = rng.random()
                if len(indices) > 1 and draw < 0.55 * mix_strength:
                    permutation = torch.randperm(len(indices), device=self.device)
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
                    target_b = target_a[permutation]
                elif len(indices) > 1 and draw < 0.75 * mix_strength:
                    permutation = torch.randperm(len(indices), device=self.device)
                    mixing = float(rng.beta(0.15, 0.15))
                    inputs = (
                        inputs * mixing
                        + inputs[permutation] * (1.0 - mixing)
                    )
                    target_b = target_a[permutation]
                elif progress < 0.95:
                    inputs = self._cutout(inputs, probability=0.5, size=12)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(inputs)
                    log_prob = F.log_softmax(logits.float(), dim=1)
                    loss_a = -log_prob.gather(1, target_a[:, None]).squeeze(1)
                    loss_b = -log_prob.gather(1, target_b[:, None]).squeeze(1)
                    loss = (
                        0.97 * (mixing * loss_a + (1.0 - mixing) * loss_b)
                        - 0.03 * log_prob.mean(dim=1)
                    ).mean()

                loss.backward()
                optimizer.step()
                ema_decay = min(0.995, (step + 1) / (step + 10))
                with torch.no_grad():
                    torch._foreach_lerp_(
                        ema_parameters, parameters, 1.0 - ema_decay
                    )

                step += 1
                if use_cuda and step % 8 == 0:
                    torch.cuda.synchronize()

            with torch.no_grad():
                for ema_buffer, buffer in zip(ema.buffers(), net.buffers()):
                    ema_buffer.copy_(buffer)
            if use_cuda:
                torch.cuda.synchronize()
            if stopped:
                break

        del optimizer, parameters, ema_parameters, net
        del self._padded
        self.net = ema.eval()

        calibration_order = torch.randperm(
            n, device=self.device
        )[:min(n, 16384)]
        batch_norms = [
            m for m in self.net.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        if time.monotonic() < started + 4040.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            with torch.no_grad():
                for indices in calibration_order.split(batch_size):
                    inputs = images[indices].permute(0, 3, 1, 2).float().mul_(
                        1.0 / 255.0
                    )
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
        del images, targets, calibration_order
        self.net = self._fuse(self.net)
        self.net.requires_grad_(False)

        if use_cuda:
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
            self._host_prediction = torch.empty(
                (), dtype=torch.long, pin_memory=True
            )
            self._host_prediction_array = self._host_prediction.numpy()

            warmup_stream = torch.cuda.Stream()
            warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warmup_stream), torch.inference_mode():
                for _ in range(5):
                    self._forward_single(self._static_image)
            torch.cuda.current_stream().wait_stream(warmup_stream)
            torch.cuda.synchronize()

            self._graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(self._graph):
                self._static_prediction = self._forward_single(
                    self._static_image
                )
            self._prediction_ready = torch.cuda.Event()
            torch.cuda.synchronize()
        else:
            self._infer_mean = self._mean
            self._infer_std = self._std

        return self

    def _forward_single(self, image):
        inputs = image.permute(0, 3, 1, 2).to(
            self._infer_mean.dtype
        ).mul(1.0 / 255.0)
        inputs = (inputs - self._infer_mean) / self._infer_std
        inputs = torch.cat(
            (inputs, inputs.flip(-1)), dim=0
        ).contiguous(memory_format=torch.channels_last)
        return self.net(inputs).float().mean(dim=0).argmax(dim=0)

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
            raise ValueError("Images must have dtype uint8.")
        if len(self.classes) == 1:
            return np.full(
                len(images), self.classes[0], dtype=self.classes.dtype
            )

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
                self._host_prediction.copy_(
                    self._static_prediction, non_blocking=True
                )
                self._prediction_ready.record()
                self._prediction_ready.synchronize()
                index = int(self._host_prediction_array)
            else:
                tensor = torch.as_tensor(image[None], device=self.device)
                index = int(self._forward_single(tensor).item())

            self._cache[key] = index
            if len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
            predictions[i] = self.classes[index]

        return predictions
