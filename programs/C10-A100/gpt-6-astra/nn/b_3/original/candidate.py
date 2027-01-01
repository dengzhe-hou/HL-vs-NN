import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 12000
        self.graph = None

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        net.maxpool = nn.Identity()
        return net.to(self.device, memory_format=torch.channels_last)

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def _augment(self, images, color=True):
        n = len(images)
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flips = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flips, 31 - self.axis, self.axis)
        indices = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

        if color:
            active = (
                torch.rand(n, 1, 1, 1, device=self.device) < 0.35
            ).float()
            brightness = 1.0 + active * (
                torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
            )
            contrast = 1.0 + active * (
                torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
            )
            saturation = 1.0 + active * (
                torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
            )
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            x = gray + saturation * (x - gray)
            center = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - center) * contrast + center) * brightness
            x.clamp_(0.0, 1.0)

        return self._normalize(x)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        training_deadline = started + 3980.0
        calibration_deadline = started + 4090.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(math.ceil(total * 0.10)))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_array = np.asarray(X_train)
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if train_array.shape != (n, 32, 32, 3):
            raise ValueError("Expected training images with shape (N, 32, 32, 3).")
        if train_array.dtype != np.uint8:
            raise ValueError("Expected uint8 training images.")

        images = torch.as_tensor(
            np.ascontiguousarray(train_array),
            device=self.device,
            dtype=torch.uint8,
        )
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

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
            lr=0.2,
            momentum=0.9,
            nesterov=True,
            fused=use_cuda,
        )
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        batch_size = min(self.batch, n)
        steps_per_epoch = math.ceil(n / batch_size)
        maximum_epochs = 360
        step = 0
        stop = False
        training_started = time.monotonic()
        available_time = max(1.0, training_deadline - training_started)
        net.train()

        for epoch in range(maximum_epochs):
            order = torch.randperm(n, device=self.device)
            for batch_index, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                epoch_position = epoch + batch_index / steps_per_epoch
                progress = min(
                    1.0,
                    max(
                        epoch_position / maximum_epochs,
                        (now - training_started) / available_time,
                    ),
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = 0.2 * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices], color=progress < 0.92)
                y = targets[indices]
                count = len(indices)

                augmentation_strength = min(
                    1.0, max(0.0, (0.96 - progress) / 0.14)
                )
                mix_draw = rng.random()
                mixed = count > 1 and mix_draw < 0.65 * augmentation_strength
                lam = 1.0

                if mixed:
                    permutation = torch.randperm(count, device=self.device)
                    other_y = y[permutation]
                    if mix_draw < 0.50 * augmentation_strength:
                        lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx, cy = rng.integers(0, 32, size=2)
                        left = max(0, int(cx) - side // 2)
                        right = min(32, int(cx) + (side + 1) // 2)
                        top = max(0, int(cy) - side // 2)
                        bottom = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1.0 - (
                            (right - left) * (bottom - top) / 1024.0
                        )
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)
                elif augmentation_strength > 0.0:
                    centers = torch.randint(
                        32, (2, count, 1, 1), device=self.device
                    )
                    active = (
                        torch.rand(count, 1, 1, device=self.device)
                        < 0.65 * augmentation_strength
                    )
                    rows = self.axis.view(1, 32, 1)
                    cols = self.axis.view(1, 1, 32)
                    mask = (
                        active
                        & (rows >= centers[0] - 6)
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
                    log_probabilities = nn.functional.log_softmax(
                        logits.float(), dim=1
                    )
                    first_loss = -log_probabilities.gather(
                        1, y[:, None]
                    ).squeeze(1)
                    if mixed:
                        second_loss = -log_probabilities.gather(
                            1, other_y[:, None]
                        ).squeeze(1)
                        classification_loss = (
                            lam * first_loss + (1.0 - lam) * second_loss
                        )
                    else:
                        classification_loss = first_loss
                    smoothing = 0.03
                    loss = (
                        (1.0 - smoothing) * classification_loss.mean()
                        - smoothing * log_probabilities.mean()
                    )

                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    decay = min(0.99, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            ema_buffers, buffers, 1.0 - decay
                        )

                if use_cuda and step % 10 == 0:
                    torch.cuda.synchronize(self.device)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            if stop:
                break

        if step < 4:
            ema.load_state_dict(net.state_dict())

        optimizer.zero_grad(set_to_none=True)
        del optimizer, net, parameters, ema_parameters, buffers, ema_buffers
        del decay_parameters, other_parameters
        self.net = ema.eval()

        if time.monotonic() < calibration_deadline - 15.0:
            batch_norms = [
                module
                for module in self.net.modules()
                if isinstance(module, nn.BatchNorm2d)
            ]
            momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            with torch.inference_mode():
                order = torch.randperm(n, device=self.device)
                for indices in order[:min(n, 20000)].split(batch_size):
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

            for module, momentum in zip(batch_norms, momenta):
                module.momentum = momentum
            self.net.eval()

        del images, targets
        self._prepare_inference()
        return self

    def _prepare_inference(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.eval()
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

        if self.device.type != "cuda":
            return

        self.net.half()
        self.inference_mean = self.mean.half()
        self.inference_std = self.std.half()
        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_prediction = torch.empty(
            (1,), dtype=torch.int64, pin_memory=True
        )

        with torch.inference_mode():
            warmup_stream = torch.cuda.Stream(device=self.device)
            current_stream = torch.cuda.current_stream(self.device)
            warmup_stream.wait_stream(current_stream)
            with torch.cuda.stream(warmup_stream):
                for _ in range(4):
                    self._static_forward()
            current_stream.wait_stream(warmup_stream)
            torch.cuda.synchronize(self.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_prediction = self._static_forward()
            self.graph.replay()
            torch.cuda.synchronize(self.device)

    def _static_forward(self):
        x = self.static_image.permute(0, 3, 1, 2).half().mul(1.0 / 255.0)
        x = (x - self.inference_mean) / self.inference_std
        x = torch.cat((x, x.flip(-1)), dim=0)
        logits = self.net(x.contiguous(memory_format=torch.channels_last))
        return logits.float().mean(dim=0).argmax().reshape(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")

        result = np.empty(len(images), dtype=self.classes.dtype)
        for i, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            if self.graph is not None:
                np.copyto(self.host_image.numpy()[0], image)
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                self.host_prediction.copy_(
                    self.static_prediction, non_blocking=True
                )
                torch.cuda.current_stream(self.device).synchronize()
                index = int(self.host_prediction[0])
            else:
                x = torch.as_tensor(image, device=self.device)
                x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
                x = self._normalize(x)
                x = torch.cat((x, x.flip(-1)), dim=0)
                logits = self.net(
                    x.contiguous(memory_format=torch.channels_last)
                )
                index = int(logits.float().mean(dim=0).argmax().item())

            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return result
