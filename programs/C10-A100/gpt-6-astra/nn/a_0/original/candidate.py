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

    def _augment(self, images, strength):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flipped, 31 - self.axis, self.axis)
        indices = torch.arange(n, device=self.device)[:, None, None]
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

        if strength > 0:
            active = (
                torch.rand(n, 1, 1, 1, device=self.device) < 0.65
            ).float()
            amount = 0.20 * strength * active
            brightness = 1 + (
                2 * torch.rand(n, 1, 1, 1, device=self.device) - 1
            ) * amount
            contrast = 1 + (
                2 * torch.rand(n, 1, 1, 1, device=self.device) - 1
            ) * amount
            saturation = 1 + (
                2 * torch.rand(n, 1, 1, 1, device=self.device) - 1
            ) * amount

            gray = (x * self.gray_weights).sum(dim=1, keepdim=True)
            x = gray + saturation * (x - gray)
            center = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - center) * contrast + center) * brightness
            x.clamp_(0, 1)

        return self._normalize(x)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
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
            reserve = max(4 * 1024**3, int(math.ceil(0.10 * total)))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != n:
            raise ValueError("Training images and labels must have equal lengths.")

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()

        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=0.2,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            fused=use_cuda,
        )
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]

        batch_size = min(self.batch, n)
        steps_per_epoch = math.ceil(n / batch_size)
        maximum_epochs = 400
        training_budget = 3970.0
        training_deadline = started + training_budget
        step = 0
        stop = False
        progress = 0.0
        net.train()

        for epoch in range(maximum_epochs):
            order = torch.randperm(n, device=self.device)
            for batch_index, indices in enumerate(order.split(batch_size)):
                elapsed = time.monotonic() - started
                if elapsed >= training_budget:
                    stop = True
                    break

                epoch_position = epoch + batch_index / steps_per_epoch
                progress = min(
                    1.0,
                    max(
                        epoch_position / maximum_epochs,
                        elapsed / training_budget,
                    ),
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = 0.2 * warmup * (
                    0.001 + 0.999 * 0.5 * (1 + math.cos(math.pi * progress))
                )
                optimizer.param_groups[0]["lr"] = lr

                strength = min(1.0, max(0.0, (0.98 - progress) / 0.18))
                x = self._augment(images[indices], strength)
                y = targets[indices]
                count = len(indices)
                mixed = count > 1 and rng.random() < 0.65 * strength
                lam = 1.0

                if mixed:
                    permutation = torch.randperm(count, device=self.device)
                    other_y = y[permutation]

                    if rng.random() < 0.8:
                        lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1 - lam))
                        cx, cy = rng.integers(0, 32, size=2)
                        left = max(0, int(cx) - side // 2)
                        right = min(32, int(cx) + (side + 1) // 2)
                        top = max(0, int(cy) - side // 2)
                        bottom = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1 - ((right - left) * (bottom - top)) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1 - lam)

                elif rng.random() < 0.55 * strength:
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
                    x.masked_fill_(mask[:, None], 0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    if mixed:
                        loss = (
                            lam * nn.functional.cross_entropy(logits, y)
                            + (1 - lam)
                            * nn.functional.cross_entropy(logits, other_y)
                        )
                    else:
                        loss = nn.functional.cross_entropy(
                            logits, y, label_smoothing=0.03
                        )
                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    decay = min(0.994, (1 + step) / (10 + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1 - decay
                        )
                        torch._foreach_lerp_(ema_buffers, buffers, 1 - decay)

                if use_cuda and step % 10 == 0:
                    torch.cuda.synchronize(self.device)
                if time.monotonic() >= training_deadline:
                    stop = True
                    break

            if use_cuda:
                torch.cuda.synchronize(self.device)
            if stop:
                break

        if step < 4:
            ema.load_state_dict(net.state_dict())

        del optimizer, net, parameters, ema_parameters, buffers, ema_buffers
        self.net = ema.eval()

        calibration_deadline = started + 4090.0
        if time.monotonic() < calibration_deadline - 10:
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
                    x = images[indices].permute(0, 3, 1, 2).float().div_(255)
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
        self.net.eval()
        self.net.requires_grad_(False)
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

        use_cuda = self.device.type == "cuda"
        self.inference_dtype = torch.float16 if use_cuda else torch.float32
        self.net.to(dtype=self.inference_dtype)
        self.inference_mean = self.mean.to(dtype=self.inference_dtype)
        self.inference_std = self.std.to(dtype=self.inference_dtype)

        if not use_cuda:
            return

        self.static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_image = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )

        with torch.inference_mode():
            warmup_stream = torch.cuda.Stream(device=self.device)
            warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(warmup_stream):
                for _ in range(4):
                    self._static_forward()
            torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
            torch.cuda.synchronize(self.device)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_prediction = self._static_forward()
            self.graph.replay()
            torch.cuda.synchronize(self.device)

    def _image_prediction(self, images):
        x = images.permute(0, 3, 1, 2).to(
            dtype=self.inference_dtype
        ).mul_(1.0 / 255.0)
        x = (x - self.inference_mean) / self.inference_std
        padded = nn.functional.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = [
            x,
            padded[:, :, 0:32, 0:32],
            padded[:, :, 0:32, 4:36],
            padded[:, :, 4:36, 0:32],
            padded[:, :, 4:36, 4:36],
        ]
        views = torch.cat(
            [view for crop in crops for view in (crop, crop.flip(-1))],
            dim=0,
        ).contiguous(memory_format=torch.channels_last)
        logits = self.net(views).float().reshape(5, 2, -1)
        scores = logits[0].mean(dim=0) * 0.5
        scores = scores + logits[1:].mean(dim=(0, 1)) * 0.5
        return scores.argmax().reshape(1)

    def _static_forward(self):
        return self._image_prediction(self.static_image)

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
                self.host_image[0].copy_(torch.from_numpy(image))
                self.static_image.copy_(self.host_image, non_blocking=True)
                self.graph.replay()
                index = int(self.static_prediction.item())
            else:
                tensor = torch.as_tensor(
                    image, dtype=torch.uint8, device=self.device
                ).unsqueeze(0)
                index = int(self._image_prediction(tensor).item())

            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return result
