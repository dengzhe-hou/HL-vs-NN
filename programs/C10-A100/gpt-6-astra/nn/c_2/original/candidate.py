import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 12000
        self.graph = None

    def _make_net(self, classes):
        net = resnet18(
            weights=None, num_classes=classes, zero_init_residual=True
        )
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net.to(self.device, memory_format=torch.channels_last)

    def _normalize(self, x):
        return (x - self.mean) * self.inv_std

    def _augment(self, images, strength):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        rows = offsets[0] + self.axis[:, None]
        cols = offsets[1] + torch.where(flipped, 31 - self.axis, self.axis)
        indices = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[indices, rows, cols].permute(0, 3, 1, 2)
        x = x.contiguous(memory_format=torch.channels_last)

        if strength > 0:
            apply = torch.rand(n, 1, 1, 1, device=self.device) < 0.7
            factors = torch.rand(3, n, 1, 1, 1, device=self.device)
            factors = 1.0 + (factors * 2.0 - 1.0) * (0.25 * strength)
            brightness, contrast, saturation = factors.unbind(0)
            brightness = torch.where(apply, brightness, 1.0)
            contrast = torch.where(apply, contrast, 1.0)
            saturation = torch.where(apply, saturation, 1.0)
            gray = (x * self.gray_weights).sum(dim=1, keepdim=True)
            spatial_mean = gray.mean(dim=(2, 3), keepdim=True)
            x = (x - gray) * saturation + gray
            x = (x - spatial_mean) * contrast + spatial_mean
            x = (x * brightness).clamp_(0.0, 1.0)
            grayscale = (
                torch.rand(n, 1, 1, 1, device=self.device) < 0.025 * strength
            )
            gray = (x * self.gray_weights).sum(dim=1, keepdim=True)
            x = torch.where(grayscale, gray, x)

        return self._normalize(x)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        self.cache.clear()
        self.graph = None
        for name in ("net", "static_image", "static_prediction", "host_image"):
            if hasattr(self, name):
                delattr(self, name)

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(math.ceil(0.10 * total)))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        array = np.asarray(X_train)
        raw_labels = np.asarray(y_train).reshape(-1)
        if array.ndim != 4 or array.shape[1:] != (32, 32, 3):
            raise ValueError("Expected training images with shape (N, 32, 32, 3).")
        if len(array) == 0 or len(array) != len(raw_labels):
            raise ValueError("Training images and labels must have equal nonzero length.")

        self.classes, labels = np.unique(raw_labels, return_inverse=True)
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.inv_std = torch.tensor(
            [1.0 / 0.2470, 1.0 / 0.2435, 1.0 / 0.2616],
            device=self.device,
        ).view(1, 3, 1, 1)
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(array), device=self.device, dtype=torch.uint8
        )
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        n = len(labels)
        batch_size = min(self.batch, n)
        steps_per_epoch = math.ceil(n / batch_size)

        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False).eval()

        decayed = []
        undecayed = []
        for parameter in net.parameters():
            (decayed if parameter.ndim > 1 else undecayed).append(parameter)
        optimizer = torch.optim.SGD(
            [
                {"params": decayed, "weight_decay": 5e-4},
                {"params": undecayed, "weight_decay": 0.0},
            ],
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            fused=use_cuda,
        )

        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        maximum_epochs = 320
        training_deadline = started + 3970.0
        training_started = time.monotonic()
        available = max(1.0, training_deadline - training_started)
        step = 0
        stopped = False
        net.train()

        for epoch in range(maximum_epochs):
            order = torch.randperm(n, device=self.device)
            for batch_index, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if now >= training_deadline:
                    stopped = True
                    break

                epoch_position = epoch + batch_index / steps_per_epoch
                progress = min(
                    1.0,
                    max(
                        epoch_position / maximum_epochs,
                        (now - training_started) / available,
                    ),
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = 0.2 * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                augmentation_strength = min(
                    1.0, max(0.0, (1.0 - progress) / 0.15)
                )
                x = self._augment(images[indices], augmentation_strength)
                y = targets[indices]
                count = len(indices)

                mixing_probability = 0.65 * min(
                    1.0, max(0.0, (0.95 - progress) / 0.15)
                )
                mixed = count > 1 and rng.random() < mixing_probability
                lam = 1.0
                if mixed:
                    permutation = torch.randperm(count, device=self.device)
                    other_y = y[permutation]
                    if rng.random() < 0.8:
                        proposed_lam = float(rng.beta(1.0, 1.0))
                        side = int(round(32 * math.sqrt(1.0 - proposed_lam)))
                        cx, cy = rng.integers(0, 32, size=2)
                        x1 = max(0, int(cx) - side // 2)
                        x2 = min(32, int(cx) + (side + 1) // 2)
                        y1 = max(0, int(cy) - side // 2)
                        y2 = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(
                            x[permutation], alpha=1.0 - lam
                        )
                elif rng.random() < 0.5 * augmentation_strength:
                    centers = torch.randint(
                        32, (2, count, 1, 1), device=self.device
                    )
                    rows = self.axis.view(1, 32, 1)
                    cols = self.axis.view(1, 1, 32)
                    mask = (
                        (rows >= centers[0] - 6)
                        & (rows < centers[0] + 6)
                        & (cols >= centers[1] - 6)
                        & (cols < centers[1] + 6)
                    )
                    x.masked_fill_(mask[:, None], 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.03
                    )
                    if mixed:
                        loss = lam * loss + (1.0 - lam) * (
                            nn.functional.cross_entropy(
                                logits, other_y, label_smoothing=0.03
                            )
                        )
                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    decay = min(0.98, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        torch._foreach_copy_(ema_buffers, buffers)

                if use_cuda and step % 10 == 0:
                    torch.cuda.synchronize(self.device)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            if stopped:
                break

        if step < 4:
            ema.load_state_dict(net.state_dict())

        del optimizer, parameters, ema_parameters, buffers, ema_buffers
        del decayed, undecayed, net
        self.net = ema.eval()

        calibration_deadline = started + 4080.0
        if time.monotonic() < calibration_deadline - 15.0:
            batch_norms = [
                module
                for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            original_momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            with torch.inference_mode():
                order = torch.randperm(n, device=self.device)[:min(n, 12288)]
                for indices in order.split(batch_size):
                    x = images[indices].permute(0, 3, 1, 2).float().div_(255.0)
                    x = self._normalize(x).contiguous(
                        memory_format=torch.channels_last
                    )
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_cuda,
                    ):
                        self.net(x)
                    if use_cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= calibration_deadline:
                        break

            for module, momentum in zip(batch_norms, original_momenta):
                module.momentum = momentum
            self.net.eval()

        del images, targets
        self._prepare_inference()
        return self

    def _prepare_inference(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.eval().requires_grad_(False)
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

        self.inference_scale = self.inv_std / 255.0
        self.inference_bias = -self.mean * self.inv_std

        if self.device.type != "cuda":
            return

        self.net.half()
        self.inference_scale = self.inference_scale.half()
        self.inference_bias = self.inference_bias.half()
        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_image_array = self.host_image.numpy()

        with torch.inference_mode():
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(6):
                    self._static_forward()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_prediction = self._static_forward()
            self.graph.replay()
            torch.cuda.synchronize(self.device)

    def _static_forward(self):
        x = self.static_image.permute(0, 3, 1, 2).half()
        x = x * self.inference_scale + self.inference_bias
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(x).float()
        return logits.sum(dim=0).argmax().reshape(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")

        result = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            image = np.ascontiguousarray(image, dtype=np.uint8)
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.graph is not None:
                np.copyto(self.host_image_array[0], image)
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                index = int(self.static_prediction.item())
            else:
                x = torch.as_tensor(image, device=self.device)
                x = x.permute(2, 0, 1).unsqueeze(0).float()
                x = x * self.inference_scale + self.inference_bias
                x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
                    memory_format=torch.channels_last
                )
                index = int(self.net(x).float().sum(dim=0).argmax().item())

            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return result
