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

    def _augment(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - self._axis.view(1, 1, 32),
            self._axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        brightness = 1.0 + 0.24 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        contrast = 1.0 + 0.30 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        saturation = 1.0 + 0.30 * (
            torch.rand(n, 1, 1, 1, device=self.device) - 0.5
        )
        x.mul_(brightness)
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - center) * contrast + center
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = (x - gray) * saturation + gray
        x.clamp_(0.0, 1.0)
        x.sub_(self._mean).div_(self._std)
        return x

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        requested = os.getenv("HL_DEVICE")
        self.device = torch.device(
            requested if requested else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )
        cuda = self.device.type == "cuda"
        if cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            free, total = torch.cuda.mem_get_info(self.device)
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            usable = min(total - reserve, free - reserve)
            if usable <= 0:
                raise RuntimeError("Insufficient GPU memory after required reserve.")
            torch.cuda.set_per_process_memory_fraction(
                min(0.90, usable / total), self.device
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
            device=self.device
        )
        targets = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")

        self._mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        def make_net():
            net = resnet18(weights=None, num_classes=len(self.classes))
            net.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            net.maxpool = nn.Identity()
            for module in net.modules():
                if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                    nn.init.zeros_(module.bn2.weight)
            return net.to(
                device=self.device, memory_format=torch.channels_last
            )

        net = make_net().train()
        ema = make_net().eval()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())

        batch_size = 256 if cuda else 128
        epochs = 240
        steps_per_epoch = (n + batch_size - 1) // batch_size
        planned_steps = epochs * steps_per_epoch
        base_lr = 0.15 * batch_size / 256.0
        optimizer = torch.optim.SGD(
            parameters,
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=5e-4,
            foreach=True
        )

        training_deadline = started + 4030.0
        training_start = time.monotonic()
        time_budget = max(1.0, training_deadline - training_start)
        step = 0
        finished = False

        for epoch in range(epochs):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch_size):
                now = time.monotonic()
                if now >= training_deadline:
                    finished = True
                    break

                progress = min(
                    1.0,
                    max(step / planned_steps,
                        (now - training_start) / time_budget)
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                lr = base_lr * warmup * (0.002 + 0.998 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                m = len(indices)
                other_y = y
                weight = 1.0
                choice = rng.random()

                if progress < 0.92 and m > 1 and choice < 0.65:
                    permutation = torch.randperm(m, device=self.device)
                    other_y = y[permutation]
                    if choice < 0.50:
                        proposed = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - proposed))
                        cx = int(rng.integers(32))
                        cy = int(rng.integers(32))
                        x1 = max(0, cx - side // 2)
                        x2 = min(32, cx + (side + 1) // 2)
                        y1 = max(0, cy - side // 2)
                        y2 = min(32, cy + (side + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        weight = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        weight = float(rng.beta(0.2, 0.2))
                        x = x * weight + x[permutation] * (1.0 - weight)
                elif progress < 0.92 and rng.random() < 0.5:
                    cy = torch.randint(
                        32, (m, 1, 1), device=self.device
                    )
                    cx = torch.randint(
                        32, (m, 1, 1), device=self.device
                    )
                    mask = (
                        (self._axis.view(1, 32, 1) - cy).abs() < 4
                    ) & (
                        (self._axis.view(1, 1, 32) - cx).abs() < 4
                    )
                    x.masked_fill_(mask.unsqueeze(1), 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda
                ):
                    logits = net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if weight != 1.0:
                        loss = weight * loss + (
                            1.0 - weight
                        ) * nn.functional.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    decay = min(0.995, (step + 1.0) / (step + 10.0))
                    torch._foreach_lerp_(
                        ema_parameters, parameters, 1.0 - decay
                    )
                    for average, current in zip(ema_buffers, buffers):
                        average.copy_(current)

                step += 1
                if cuda and step % 16 == 0:
                    torch.cuda.synchronize(self.device)

            if cuda:
                torch.cuda.synchronize(self.device)
            if finished:
                break

        self.net = ema.eval()
        del optimizer, net, parameters, ema_parameters, buffers, ema_buffers
        del images, targets

        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2,
            self.net.layer3, self.net.layer4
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

        self._graph = None
        if cuda:
            self.net.half()
            self._inference_mean = self._mean.half()
            self._inference_std = self._std.half()
            self._static_image = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            self._host_image = torch.empty(
                (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
            )
            self._host_array = self._host_image.numpy()

            torch.backends.cudnn.benchmark = False
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream), torch.inference_mode():
                for _ in range(3):
                    self._static_prediction = self._infer_one(
                        self._static_image
                    )
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)

            self._graph = torch.cuda.CUDAGraph()
            with torch.inference_mode():
                with torch.cuda.graph(self._graph):
                    self._static_prediction = self._infer_one(
                        self._static_image
                    )
            self._graph.replay()
            torch.cuda.synchronize(self.device)
        else:
            self._inference_mean = self._mean
            self._inference_std = self._std
        return self

    def _infer_one(self, image):
        dtype = next(self.net.parameters()).dtype
        x = image.permute(0, 3, 1, 2).to(dtype=dtype)
        x = (
            x.div(255.0) - self._inference_mean
        ) / self._inference_std
        x = torch.cat((x, x.flip(-1)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float().mean(dim=0)
        return logits.argmax()

    @torch.inference_mode()
    def predict(self, X):
        if self.net is None:
            raise RuntimeError("Call fit before predict.")
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(len(images)):
            if self._graph is not None:
                np.copyto(self._host_array[0], images[i])
                self._static_image.copy_(
                    self._host_image, non_blocking=True
                )
                self._graph.replay()
                index = int(self._static_prediction.item())
            else:
                image = torch.as_tensor(
                    np.ascontiguousarray(images[i:i + 1]),
                    dtype=torch.uint8,
                    device=self.device
                )
                index = int(self._infer_one(image).item())
            result[i] = self.classes[index]
        return result
