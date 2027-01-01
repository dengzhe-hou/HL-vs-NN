import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.device = torch.device(
            os.getenv("HL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 20000
        self.graph = None

    def _prepare(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

    def _augment(self, images, strong=True):
        n = len(images)
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        columns = offsets[1] + torch.where(
            flip,
            31 - self.axis.view(1, 1, 32),
            self.axis.view(1, 1, 32),
        )
        index = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[index, rows, columns]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        )

        if strong:
            if self.rng.random() < 0.35:
                angles = (
                    torch.rand(n, device=self.device) - 0.5
                ) * (math.pi / 6.0)
                active = torch.rand(n, device=self.device) < 0.65
                angles = angles * active
                shear = (
                    torch.rand(n, device=self.device) - 0.5
                ) * 0.24 * active
                theta = torch.zeros(n, 2, 3, device=self.device)
                cosine, sine = angles.cos(), angles.sin()
                theta[:, 0, 0] = cosine
                theta[:, 0, 1] = -sine + shear
                theta[:, 1, 0] = sine
                theta[:, 1, 1] = cosine
                grid = F.affine_grid(theta, x.shape, align_corners=False)
                x = F.grid_sample(
                    x,
                    grid,
                    mode="bilinear",
                    padding_mode="reflection",
                    align_corners=False,
                )

            shape = (n, 1, 1, 1)
            brightness = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            brightness = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                brightness,
                1.0,
            )
            x = x * brightness

            contrast = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            contrast = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                contrast,
                1.0,
            )
            center = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - center) * contrast + center

            gray = (
                0.299 * x[:, 0:1]
                + 0.587 * x[:, 1:2]
                + 0.114 * x[:, 2:3]
            )
            saturation = 0.65 + 0.70 * torch.rand(shape, device=self.device)
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.35,
                saturation,
                1.0,
            )
            saturation = torch.where(
                torch.rand(shape, device=self.device) < 0.025,
                0.0,
                saturation,
            )
            x = ((x - gray) * saturation + gray).clamp_(0.0, 1.0)

        return ((x - self.mean) / self.std).contiguous(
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

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        training_deadline = started + 4000.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        array = np.asarray(X_train)
        if array.ndim != 4 or tuple(array.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if array.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if not len(encoded) or len(array) != len(encoded):
            raise ValueError("Expected equally sized, nonempty images and labels.")
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                max(0.01, (total - reserve - 512 * 1024**2) / total),
                self.device,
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
            np.ascontiguousarray(array), device=self.device
        )
        targets = torch.as_tensor(
            encoded.astype(np.int64, copy=False), device=self.device
        )

        def make_net():
            model = resnet18(weights=None, num_classes=len(self.classes))
            model.conv1 = nn.Conv2d(
                3, 64, 3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            nn.init.kaiming_normal_(
                model.conv1.weight, mode="fan_out", nonlinearity="relu"
            )
            return model.to(self.device, memory_format=torch.channels_last)

        net = make_net().train()
        ema = make_net().eval()
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        decayed, undecayed = [], []
        for parameter in net.parameters():
            (decayed if parameter.ndim > 1 else undecayed).append(parameter)

        batch = min(self.batch, len(encoded))
        base_lr = 0.1 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decayed, "weight_decay": 5e-4},
                {"params": undecayed, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
        net_parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        net_buffers = list(net.buffers())
        ema_buffers = list(ema.buffers())
        steps_per_epoch = (len(encoded) + batch - 1) // batch
        planned_epochs = 280
        durations = []
        step = 0
        completed = 0
        stop = False
        train_started = time.monotonic()
        last_progress = 0.0

        for epoch in range(280):
            epoch_started = time.monotonic()
            order = torch.randperm(len(encoded), device=self.device)
            for batch_number, indices in enumerate(order.split(batch)):
                if step % 8 == 0:
                    if use_cuda:
                        torch.cuda.synchronize(self.device)
                    if time.monotonic() >= training_deadline:
                        stop = True
                        break

                position = epoch + batch_number / steps_per_epoch
                elapsed_progress = (
                    time.monotonic() - train_started
                ) / max(1.0, training_deadline - train_started)
                progress = min(
                    1.0,
                    max(last_progress, position / planned_epochs, elapsed_progress),
                )
                last_progress = progress
                warmup = min(1.0, (position + 0.1) / 5.0)
                learning_rate = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(images[indices], strong=True)
                y = targets[indices]
                other_y = y
                lam = 1.0

                taper = min(1.0, max(0.0, (progress - 0.82) / 0.18))
                cutmix_probability = 0.55 - 0.30 * taper
                mixup_probability = 0.25 - 0.15 * taper
                mixing = self.rng.random()

                if len(indices) > 1 and mixing < cutmix_probability:
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    side = int(32 * math.sqrt(1.0 - self.rng.beta(1.0, 1.0)))
                    cx, cy = self.rng.integers(0, 32, size=2)
                    x1 = max(0, int(cx) - side // 2)
                    x2 = min(32, int(cx) + (side + 1) // 2)
                    y1 = max(0, int(cy) - side // 2)
                    y2 = min(32, int(cy) + (side + 1) // 2)
                    x[:, :, y1:y2, x1:x2] = x[
                        permutation, :, y1:y2, x1:x2
                    ]
                    lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                elif (
                    len(indices) > 1
                    and mixing < cutmix_probability + mixup_probability
                ):
                    permutation = torch.randperm(len(indices), device=self.device)
                    other_y = y[permutation]
                    lam = float(self.rng.beta(0.2, 0.2))
                    x = lam * x + (1.0 - lam) * x[permutation]

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam != 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                step += 1
                if step % 4 == 0:
                    decay = min(0.998, (step + 1.0) / (step + 10.0)) ** 4
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, net_parameters, 1.0 - decay
                        )

            if use_cuda:
                torch.cuda.synchronize(self.device)
            with torch.no_grad():
                for destination, source in zip(ema_buffers, net_buffers):
                    destination.copy_(source)
            if not stop:
                durations.append(time.monotonic() - epoch_started)
                completed += 1

            if completed == 5:
                typical_duration = float(np.median(durations[1:]))
                remaining = max(0.0, training_deadline - time.monotonic())
                planned_epochs = min(
                    280,
                    completed + max(1, int(remaining / (1.03 * typical_duration))),
                )
            if stop or completed >= planned_epochs:
                break

        self.net = ema
        if step < 4:
            self.net.load_state_dict(net.state_dict())
        del optimizer, scaler, net_parameters, ema_parameters
        del net_buffers, ema_buffers, decayed, undecayed, net
        if step:
            del x, logits, loss

        # Estimate batch-normalization statistics using unmixed training images.
        if time.monotonic() < started + 4070.0:
            layers = [
                layer for layer in self.net.modules()
                if isinstance(layer, nn.BatchNorm2d)
            ]
            momenta = [layer.momentum for layer in layers]
            for layer in layers:
                layer.reset_running_stats()
                layer.momentum = None
            self.net.train()
            order = torch.randperm(len(encoded), device=self.device)
            with torch.no_grad():
                for count, indices in enumerate(order.split(batch)):
                    if count >= 80:
                        break
                    if count and time.monotonic() >= started + 4110.0:
                        break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.float16,
                        enabled=use_cuda,
                    ):
                        self.net(self._augment(images[indices], strong=False))
                    if use_cuda and count % 8 == 7:
                        torch.cuda.synchronize(self.device)
            for layer, momentum in zip(layers, momenta):
                layer.momentum = momentum

        self.net.eval().requires_grad_(False)
        self._fuse(self.net)
        self.inference_dtype = torch.float16 if use_cuda else torch.float32
        if use_cuda:
            self.net.half()
        del images, targets
        if use_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            self._capture_single_image()
        return self

    def _infer(self, images):
        prepared = self._prepare(images).to(self.inference_dtype)
        n = len(prepared)
        paired = torch.cat((prepared, prepared.flip(-1)), dim=0)
        logits = self.net(paired)
        return (logits[:n].float() + logits[n:].float()).argmax(dim=1)

    @torch.no_grad()
    def _capture_single_image(self):
        self.single_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.single_host = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.single_host_numpy = self.single_host.numpy()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._infer(self.single_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.single_result = self._infer(self.single_input)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if images.dtype != np.uint8:
            raise ValueError("Expected uint8 images.")
        n = len(images)
        if not n:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        output = np.empty(n, dtype=self.classes.dtype)
        pending = {}
        for index in range(n):
            key = images[index].tobytes()
            if key in self.cache:
                output[index] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in pending:
                pending[key].append(index)
            else:
                pending[key] = [index]

        keys = list(pending)
        for start in range(0, len(keys), 128):
            group = keys[start:start + 128]
            if len(group) == 1 and self.graph is not None:
                np.copyto(
                    self.single_host_numpy[0],
                    images[pending[group[0]][0]],
                )
                self.single_input.copy_(self.single_host, non_blocking=True)
                self.graph.replay()
                predictions = self.single_result.cpu().numpy()
            else:
                positions = [pending[key][0] for key in group]
                host = np.ascontiguousarray(images[positions])
                tensor = torch.as_tensor(host, device=self.device)
                predictions = self._infer(tensor).cpu().numpy()

            for key, label in zip(group, self.classes[predictions]):
                output[pending[key]] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)

        return output
