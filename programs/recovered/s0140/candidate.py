import os
import time
import math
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
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 16000
        self.net = None
        self.graph = None

    def _make_net(self, classes):
        net = resnet18(weights=None, num_classes=classes)
        net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        for block in list(net.layer1) + list(net.layer2) + list(net.layer3) + list(net.layer4):
            nn.init.zeros_(block.bn2.weight)
        return net.to(self.device, memory_format=torch.channels_last)

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def _augment(self, images, color=True):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        columns = offsets[1] + torch.where(
            flip, 31 - self.axis.view(1, 1, 32), self.axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[indices, rows, columns].permute(0, 3, 1, 2)

        if color:
            active = (torch.rand(n, 1, 1, 1, device=self.device) < 0.6).float()
            brightness = 1.0 + active * (
                torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
            )
            contrast = 1.0 + active * (
                torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
            )
            saturation = 1.0 + active * (
                torch.rand(n, 1, 1, 1, device=self.device) * 0.4 - 0.2
            )
            x = x * brightness
            center = x.mean((1, 2, 3), keepdim=True)
            x = (x - center) * contrast + center
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            x = ((x - gray) * saturation + gray).clamp_(0.0, 1.0)

        return self._normalize(x).contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def _update_ema(self, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )
        for destination, source in zip(self.ema.buffers(), self.net.buffers()):
            destination.copy_(source)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        training_deadline = started + 4020.0
        finishing_deadline = started + 4150.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None
        self.classes, labels = np.unique(np.asarray(y_train), return_inverse=True)
        if len(self.classes) == 1:
            self.net = None
            return self

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total_memory * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total_memory - reserve) / total_memory, self.device
            )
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
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.net = self._make_net(len(self.classes))
        self.ema = self._make_net(len(self.classes))
        self.ema.load_state_dict(self.net.state_dict())
        self.ema.requires_grad_(False).eval()
        self.train_parameters = list(self.net.parameters())
        self.ema_parameters = list(self.ema.parameters())

        batch_size = self.batch if use_cuda else 128
        steps_per_epoch = math.ceil(len(labels) / batch_size)
        base_lr = 0.1 * batch_size / 128.0
        optimizer = torch.optim.SGD(
            self.net.parameters(),
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            weight_decay=5e-4,
            foreach=True,
        )
        amp_dtype = torch.bfloat16 if use_cuda else torch.float32
        planned_epochs = 320
        epoch_times = []
        step = 0
        stop = False
        self.net.train()

        for epoch in range(320):
            epoch_started = time.monotonic()
            if epoch_started >= training_deadline:
                break

            if epoch == 3:
                seconds_per_epoch = sum(epoch_times[1:]) / len(epoch_times[1:])
                remaining_epochs = int(
                    max(0.0, training_deadline - epoch_started - 20.0)
                    / max(seconds_per_epoch, 0.01)
                )
                planned_epochs = min(320, max(epoch + 1, epoch + remaining_epochs))

            if epoch >= planned_epochs:
                break

            order = torch.randperm(len(labels), device=self.device)
            for batch_number, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if now >= training_deadline:
                    stop = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                progress = max(
                    fractional_epoch / planned_epochs,
                    (now - started) / 4020.0,
                )
                progress = min(progress, 1.0)
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                optimizer.param_groups[0]["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                n = x.shape[0]
                mix_probability = 0.8 if progress < 0.90 else 0.35
                mixed = rng.random() < mix_probability
                lam = 1.0
                other_y = y

                if mixed:
                    permutation = torch.randperm(n, device=self.device)
                    other_y = y[permutation]
                    if rng.random() < 0.6:
                        lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx = int(rng.integers(32))
                        cy = int(rng.integers(32))
                        left = max(0, cx - side // 2)
                        right = min(32, cx + (side + 1) // 2)
                        top = max(0, cy - side // 2)
                        bottom = min(32, cy + (side + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1.0 - ((right - left) * (bottom - top)) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)
                elif rng.random() < 0.25:
                    side = int(rng.integers(6, 13))
                    left = int(rng.integers(33 - side))
                    top = int(rng.integers(33 - side))
                    x[:, :, top:top + side, left:left + side] = 0.0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=use_cuda,
                ):
                    logits = self.net(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if mixed:
                        loss = lam * loss + (1.0 - lam) * nn.functional.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    decay = min(0.98, (1.0 + step) / (10.0 + step))
                    self._update_ema(decay)

            if use_cuda:
                torch.cuda.synchronize(self.device)
            epoch_times.append(time.monotonic() - epoch_started)
            if stop:
                break

        if step < 4:
            self.ema.load_state_dict(self.net.state_dict())

        self.net = self.ema
        del self.ema
        del self.train_parameters
        del self.ema_parameters
        del optimizer

        self.net.eval()
        batch_norms = [
            module for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < finishing_deadline - 30.0:
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()
            calibration_order = torch.randperm(len(labels), device=self.device)
            with torch.no_grad():
                for indices in calibration_order[:16384].split(batch_size):
                    if time.monotonic() >= finishing_deadline - 20.0:
                        break
                    x = images[indices].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                    x = self._normalize(x).contiguous(memory_format=torch.channels_last)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=amp_dtype,
                        enabled=use_cuda,
                    ):
                        self.net(x)
            self.net.eval()

        del images
        del targets
        self._prepare_inference()
        return self

    @torch.inference_mode()
    def _prepare_inference(self):
        self.net.eval().float()
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4
        ):
            for block in layer:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample = nn.Sequential(
                        fuse(block.downsample[0], block.downsample[1])
                    )

        self.net.requires_grad_(False)
        self.inference_dtype = (
            torch.float16 if self.device.type == "cuda" else torch.float32
        )
        self.net.to(dtype=self.inference_dtype, memory_format=torch.channels_last)
        self.inference_mean = self.mean.to(dtype=self.inference_dtype)
        self.inference_std = self.std.to(dtype=self.inference_dtype)

        if self.device.type == "cuda":
            self.graph_input = torch.zeros(
                (1, 32, 32, 3), dtype=torch.uint8, device=self.device
            )
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self._forward_single(self.graph_input)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.graph_output = self._forward_single(self.graph_input)
            self.graph.replay()
            torch.cuda.synchronize(self.device)

    def _forward_single(self, image):
        x = image.permute(0, 3, 1, 2).to(dtype=self.inference_dtype)
        x = x * (1.0 / 255.0)
        x = (x - self.inference_mean) / self.inference_std
        x = x.contiguous(memory_format=torch.channels_last)
        return self.net(x).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        if len(self.classes) == 1:
            result.fill(self.classes[0])
            return result

        for i in range(len(images)):
            image = np.ascontiguousarray(images[i], dtype=np.uint8)
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                result[i] = cached
                self.cache.move_to_end(key)
                continue

            image_tensor = torch.from_numpy(image[None])
            if self.graph is not None:
                self.graph_input.copy_(image_tensor)
                self.graph.replay()
                index = int(self.graph_output.item())
            else:
                index = int(
                    self._forward_single(image_tensor.to(self.device)).item()
                )
            label = self.classes[index]
            result[i] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)
        return result
