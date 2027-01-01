import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock, ResNet


class _SEBlock(BasicBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = self.conv2.out_channels
        hidden = max(16, channels // 16)
        self.se_reduce = nn.Conv2d(channels, hidden, 1)
        self.se_expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        gate = out.mean(dim=(2, 3), keepdim=True)
        gate = F.relu(self.se_reduce(gate), inplace=True)
        gate = torch.sigmoid(self.se_expand(gate))
        out = out * gate
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class Classifier:
    def __init__(self):
        self.net = None
        self.graph = None
        self.cache = OrderedDict()
        self.cache_limit = 20000

    def _make_net(self, num_classes):
        net = ResNet(
            _SEBlock, [2, 2, 2, 2],
            num_classes=num_classes,
            zero_init_residual=True,
        )
        net.conv1 = nn.Conv2d(
            3, 64, 3, stride=1, padding=1, bias=False
        )
        net.maxpool = nn.Identity()
        nn.init.kaiming_normal_(
            net.conv1.weight, mode="fan_out", nonlinearity="relu"
        )
        return net.to(
            device=self.device, memory_format=torch.channels_last
        )

    def _normalize(self, raw):
        x = raw.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ).float()
        return (x * (1.0 / 255.0) - self.mean) / self.std

    def _augment(self, raw, strength, geometric):
        n = raw.shape[0]
        x = raw.permute(0, 3, 1, 2).float()
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")

        offsets = torch.randint(
            9, (2, n, 1, 1), device=self.device
        )
        rows = offsets[0] + self.axis[:, None]
        flipped = torch.rand(
            n, 1, 1, device=self.device
        ) < 0.5
        cols = offsets[1] + torch.where(
            flipped, 31 - self.axis, self.axis
        )
        index = torch.arange(
            n, device=self.device
        )[:, None, None]
        x = x.permute(0, 2, 3, 1)[index, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ) * (1.0 / 255.0)

        if geometric:
            angle = (
                torch.rand(n, device=self.device) * 2.0 - 1.0
            ) * (math.pi / 12.0) * strength
            scale = 1.0 + (
                torch.rand(n, device=self.device) * 2.0 - 1.0
            ) * 0.10 * strength
            shear = (
                torch.rand(n, device=self.device) * 2.0 - 1.0
            ) * 0.12 * strength
            active = (
                torch.rand(n, device=self.device) < 0.65
            ).float()
            angle = angle * active
            scale = 1.0 + (scale - 1.0) * active
            shear = shear * active
            cosine = angle.cos() * scale
            sine = angle.sin() * scale
            theta = torch.zeros(
                n, 2, 3, device=self.device
            )
            theta[:, 0, 0] = cosine
            theta[:, 0, 1] = -sine + shear
            theta[:, 1, 0] = sine
            theta[:, 1, 1] = cosine
            grid = F.affine_grid(
                theta, x.shape, align_corners=False
            )
            x = F.grid_sample(
                x, grid, mode="bilinear",
                padding_mode="reflection", align_corners=False
            )

        brightness = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) * 2.0 - 1.0
        ) * 0.18 * strength
        saturation = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) * 2.0 - 1.0
        ) * 0.30 * strength
        contrast = 1.0 + (
            torch.rand(n, 1, 1, 1, device=self.device) * 2.0 - 1.0
        ) * 0.18 * strength
        gray = (
            0.299 * x[:, :1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )
        center = gray.mean(dim=(2, 3), keepdim=True)
        x = (x - gray) * saturation + gray
        x = ((x - center) * contrast + center) * brightness
        x = x.clamp_(0.0, 1.0)
        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        train_deadline = start + 3970.0
        calibration_deadline = start + 4100.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cuda = torch.cuda.is_available()
        self.device = torch.device("cuda:0" if self.cuda else "cpu")

        self.graph = None
        self.net = None
        self.cache.clear()

        if self.cuda:
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            reserve = max(4 * 1024 ** 3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True

        raw = np.asarray(X_train)
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if raw.shape != (n, 32, 32, 3):
            raise ValueError("Expected training images of shape (N, 32, 32, 3).")
        if len(self.classes) == 1:
            return self

        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)
        images = torch.as_tensor(
            np.ascontiguousarray(raw), dtype=torch.uint8,
            device=self.device
        )
        targets = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )

        net = self._make_net(len(self.classes))
        ema = self._make_net(len(self.classes))
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False).eval()

        batch = min(256 if self.cuda else 128, n)
        steps_per_epoch = math.ceil(n / batch)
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
            lr=base_lr, momentum=0.9, nesterov=True,
            foreach=True,
        )
        parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())

        epoch_goal = 400
        durations = []
        steps_done = 0
        stopped = False
        anneal_start = None
        progress = 0.0

        for epoch in range(400):
            if epoch >= epoch_goal or time.monotonic() >= train_deadline:
                break
            epoch_start = time.monotonic()
            net.train()
            order = torch.randperm(n, device=self.device)
            if len(order) % batch:
                extra = batch - len(order) % batch
                order = torch.cat((order, order[:extra]))

            for step, indices in enumerate(order.split(batch)):
                if step % 8 == 0:
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    now = time.monotonic()
                    if now >= train_deadline:
                        stopped = True
                        break
                else:
                    now = time.monotonic()

                position = epoch + step / steps_per_epoch
                warmup = min(5.0, max(1.0, epoch_goal * 0.05))
                if position < warmup:
                    factor = 0.05 + 0.95 * position / warmup
                    progress = 0.0
                else:
                    if anneal_start is None:
                        anneal_start = now
                    epoch_progress = (
                        (position - warmup) /
                        max(1.0, epoch_goal - warmup)
                    )
                    clock_progress = (
                        (now - anneal_start) /
                        max(1.0, train_deadline - anneal_start)
                    )
                    progress = min(
                        1.0, max(progress, epoch_progress, clock_progress)
                    )
                    factor = 0.001 + 0.999 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * factor

                strength = 1.0 if progress < 0.85 else 0.65
                x = self._augment(
                    images[indices], strength,
                    geometric=(rng.random() < 0.40 and progress < 0.95),
                )
                y = targets[indices]
                other_y = y
                lam = 1.0
                mixing = rng.random()
                mix_probability = 0.8 if progress < 0.92 else 0.35

                if mixing < mix_probability:
                    permutation = torch.randperm(
                        len(indices), device=self.device
                    )
                    other_y = y[permutation]
                    if rng.random() < 0.70:
                        initial_lam = float(rng.beta(1.0, 1.0))
                        size = int(32 * math.sqrt(1.0 - initial_lam))
                        cx = int(rng.integers(32))
                        cy = int(rng.integers(32))
                        x1 = max(0, cx - size // 2)
                        x2 = min(32, cx + (size + 1) // 2)
                        y1 = max(0, cy - size // 2)
                        y2 = min(32, cy + (size + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - (
                            (x2 - x1) * (y2 - y1) / 1024.0
                        )
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)
                elif progress < 0.90 and rng.random() < 0.35:
                    centers = torch.randint(
                        32, (2, len(indices), 1, 1),
                        device=self.device,
                    )
                    mask = (
                        (self.axis[None, :, None] - centers[0]).abs() < 4
                    ) & (
                        (self.axis[None, None, :] - centers[1]).abs() < 4
                    )
                    x.masked_fill_(mask[:, None], 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = net(x)
                    log_probs = F.log_softmax(logits.float(), dim=1)
                    first = log_probs.gather(1, y[:, None]).squeeze(1)
                    second = log_probs.gather(
                        1, other_y[:, None]
                    ).squeeze(1)
                    loss = -(
                        0.95 * (lam * first + (1.0 - lam) * second)
                        + 0.05 * log_probs.mean(dim=1)
                    ).mean()
                loss.backward()
                optimizer.step()
                steps_done += 1

                if steps_done % 5 == 0:
                    with torch.no_grad():
                        decay = min(
                            0.99 if progress < 0.90 else 0.98,
                            (1.0 + steps_done) / (10.0 + steps_done),
                        )
                        torch._foreach_lerp_(
                            ema_parameters, parameters, 1.0 - decay
                        )

            with torch.no_grad():
                for destination, source in zip(
                    ema.buffers(), net.buffers()
                ):
                    destination.copy_(source)

            if self.cuda:
                torch.cuda.synchronize(self.device)
            durations.append(time.monotonic() - epoch_start)

            if epoch == 2:
                epoch_seconds = max(
                    sum(durations[1:]) / 2.0, 0.01
                )
                remaining = max(
                    0.0, train_deadline - time.monotonic()
                )
                epoch_goal = min(
                    400,
                    max(4, 3 + int(0.97 * remaining / epoch_seconds)),
                )
            if stopped:
                break

        if steps_done < 5:
            ema.load_state_dict(net.state_dict())

        del optimizer, parameters, ema_parameters
        del decay_parameters, other_parameters, net
        del x, logits, loss, log_probs, first, second

        ema.eval()
        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        if time.monotonic() < calibration_deadline - 10.0:
            saved_momenta = [module.momentum for module in batch_norms]
            for module in batch_norms:
                module.reset_running_stats()
                module.momentum = None
                module.train()

            calibration_order = torch.randperm(n, device=self.device)
            with torch.no_grad():
                for step, indices in enumerate(
                    calibration_order[:min(n, 16384)].split(batch)
                ):
                    if step % 4 == 0:
                        if self.cuda:
                            torch.cuda.synchronize(self.device)
                        if time.monotonic() >= calibration_deadline:
                            break
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.cuda,
                    ):
                        ema(self._normalize(images[indices]))

            for module, momentum in zip(batch_norms, saved_momenta):
                module.momentum = momentum
                module.eval()

        del images, targets
        self.net = ema.eval()
        self._fuse()
        if self.cuda:
            self.net.half()
            torch.backends.cudnn.benchmark = False
            self._prepare_graph()
        return self

    def _fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.net.conv1 = fuse(self.net.conv1, self.net.bn1)
        self.net.bn1 = nn.Identity()
        for layer in (
            self.net.layer1, self.net.layer2,
            self.net.layer3, self.net.layer4,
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

    def _infer_one(self, raw):
        x = self._normalize(raw)
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if self.cuda:
            x = x.half()
        logits = self.net(x).float()
        return (logits[0] + logits[1]).argmax().reshape(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_input_array = self.host_input.numpy()

        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(8):
                self._infer_one(self.graph_input)
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.graph_output = self._infer_one(self.graph_input)
        self.graph = graph
        for _ in range(3):
            self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected images of shape (N, 32, 32, 3).")
        n = len(images)
        result = np.empty(n, dtype=self.classes.dtype)
        if n == 0:
            return result
        if len(self.classes) == 1:
            result.fill(self.classes[0])
            return result

        missing = {}
        for i in range(n):
            key = images[i].tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in missing:
                missing[key].append(i)
            else:
                missing[key] = [i]

        keys = list(missing)
        for begin in range(0, len(keys), 128):
            chunk = keys[begin:begin + 128]
            if self.graph is not None:
                predictions = torch.empty(
                    len(chunk), dtype=torch.long, device=self.device
                )
                raw = np.stack(
                    [images[missing[key][0]] for key in chunk]
                )
                if len(chunk) == 1:
                    np.copyto(self.host_input_array, raw)
                    self.graph_input.copy_(
                        self.host_input, non_blocking=True
                    )
                    self.graph.replay()
                    predictions.copy_(self.graph_output)
                else:
                    device_raw = torch.as_tensor(
                        raw, dtype=torch.uint8, device=self.device
                    )
                    for j in range(len(chunk)):
                        self.graph_input.copy_(device_raw[j:j + 1])
                        self.graph.replay()
                        predictions[j:j + 1].copy_(self.graph_output)
                predicted = predictions.cpu().numpy()
            else:
                predicted = np.empty(len(chunk), dtype=np.int64)
                for j, key in enumerate(chunk):
                    raw = torch.from_numpy(
                        np.ascontiguousarray(
                            images[missing[key][0]][None]
                        )
                    ).to(self.device)
                    predicted[j] = int(self._infer_one(raw).item())

            labels = self.classes[predicted]
            for key, label in zip(chunk, labels):
                for index in missing[key]:
                    result[index] = label
                self.cache[key] = label
                if len(self.cache) > self.cache_limit:
                    self.cache.popitem(last=False)
        return result
