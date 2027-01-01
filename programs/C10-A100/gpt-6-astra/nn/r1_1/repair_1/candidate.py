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
        self.cache_limit = 20000
        self.graph = None

    def _make_model(self, classes):
        model = resnet18(weights=None, num_classes=classes)
        model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        model.maxpool = nn.Identity()
        for block in model.modules():
            if hasattr(block, "bn2") and isinstance(block.bn2, nn.BatchNorm2d):
                nn.init.zeros_(block.bn2.weight)
        return model.to(self.device, memory_format=torch.channels_last)

    def _augment(self, raw):
        x = raw.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        n = x.shape[0]
        padded = nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offset[0] + axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offset[1] + torch.where(flip, 31 - axis, axis)
        indices = torch.arange(n, device=self.device)[:, None, None]
        x = padded.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2)

        if self.strong:
            shape = (n, 1, 1, 1)
            brightness = 1.0 + 0.3 * (
                torch.rand(shape, device=self.device) - 0.5
            )
            contrast = 1.0 + 0.3 * (
                torch.rand(shape, device=self.device) - 0.5
            )
            saturation = 1.0 + 0.3 * (
                torch.rand(shape, device=self.device) - 0.5
            )
            gray = (
                x[:, 0:1] * 0.299
                + x[:, 1:2] * 0.587
                + x[:, 2:3] * 0.114
            )
            x = gray + saturation * (x - gray)
            center = x.mean((1, 2, 3), keepdim=True)
            x = ((x - center) * contrast + center) * brightness
            x.clamp_(0.0, 1.0)

        return ((x - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )

    @torch.no_grad()
    def _update_ema(self, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )

    @torch.no_grad()
    def _copy_buffers(self, source, target):
        for original, averaged in zip(source.buffers(), target.buffers()):
            averaged.copy_(original)

    @torch.no_grad()
    def _recalibrate(self, images, deadline):
        self.net.train()
        batch_norms = [
            module
            for module in self.net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]
        old_momenta = [module.momentum for module in batch_norms]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None

        order = torch.randperm(len(images), device=self.device)
        count = min(len(images), 16384)
        for begin in range(0, count, self.batch):
            if begin and time.monotonic() >= deadline:
                break
            raw = images[order[begin:min(begin + self.batch, count)]]
            x = raw.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
            x = ((x - self.mean) / self.std).contiguous(
                memory_format=torch.channels_last
            )
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                self.net(x)

        for module, momentum in zip(batch_norms, old_momenta):
            module.momentum = momentum
        self.net.eval()

    def _fuse(self):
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

    def _inference_indices(self, raw):
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        x = raw.permute(0, 3, 1, 2).to(dtype=dtype)
        x = x.mul(1.0 / 255.0)
        x = (x - self.inference_mean) / self.inference_std
        n = x.shape[0]
        x = torch.cat((x, x.flip(-1)), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        logits = self.net(x).float()
        return (logits[:n] + logits[n:]).argmax(dim=1)

    @torch.no_grad()
    def _prepare_inference(self):
        self.net.eval()
        self._fuse()
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.net.to(dtype=dtype, memory_format=torch.channels_last)
        self.inference_mean = self.mean.to(dtype=dtype)
        self.inference_std = self.std.to(dtype=dtype)

        if self.device.type != "cuda":
            return

        torch.backends.cudnn.benchmark = False
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._inference_indices(self.graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_output = self._inference_indices(self.graph_input)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        train_deadline = started + 4050.0
        calibration_deadline = started + 4110.0

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024**3, int(total * 0.10))
            torch.cuda.set_per_process_memory_fraction(
                (total - reserve) / total, device=self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.benchmark_limit = 3
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        X_train = np.asarray(X_train, dtype=np.uint8)
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        if X_train.shape != (len(labels), 32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")
        if not len(labels):
            raise ValueError("The training set must not be empty.")

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).reshape(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).reshape(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device
        )
        targets = torch.as_tensor(
            labels, dtype=torch.long, device=self.device
        )
        model = self._make_model(len(self.classes))
        ema = self._make_model(len(self.classes))
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        self.train_parameters = list(model.parameters())
        self.ema_parameters = list(ema.parameters())

        decay_parameters = []
        other_parameters = []
        for parameter in model.parameters():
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
            foreach=True,
        )
        scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda"
        )
        steps_per_epoch = math.ceil(len(labels) / self.batch)
        planned_epochs = 300
        epoch_durations = []
        global_step = 0
        stop = False
        model.train()

        for epoch in range(planned_epochs):
            if epoch >= planned_epochs or time.monotonic() >= train_deadline:
                break
            epoch_started = time.monotonic()
            self.strong = epoch < int(planned_epochs * 0.88)
            order = torch.randperm(len(labels), device=self.device)

            for batch_number, indices in enumerate(order.split(self.batch)):
                if time.monotonic() >= train_deadline:
                    stop = True
                    break

                position = epoch + batch_number / steps_per_epoch
                warmup = min(5.0, max(1.0, planned_epochs * 0.05))
                if position < warmup:
                    learning_rate = 0.2 * (0.1 + 0.9 * position / warmup)
                else:
                    progress = min(
                        1.0,
                        (position - warmup)
                        / max(1.0, planned_epochs - warmup),
                    )
                    learning_rate = 0.0002 + 0.1998 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate

                x = self._augment(images[indices])
                y = targets[indices]
                paired_y = y
                coefficient = 1.0
                choice = self.rng.random()

                if self.strong and len(indices) > 1 and choice < 0.70:
                    permutation = torch.randperm(
                        len(indices), device=self.device
                    )
                    paired_y = y[permutation]
                    if choice < 0.50:
                        coefficient = float(self.rng.beta(1.0, 1.0))
                        side = math.sqrt(1.0 - coefficient)
                        width = int(32 * side)
                        height = int(32 * side)
                        center_x = int(self.rng.integers(32))
                        center_y = int(self.rng.integers(32))
                        left = max(0, center_x - width // 2)
                        right = min(32, center_x + (width + 1) // 2)
                        top = max(0, center_y - height // 2)
                        bottom = min(32, center_y + (height + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        coefficient = 1.0 - (
                            (right - left) * (bottom - top) / 1024.0
                        )
                    else:
                        coefficient = float(self.rng.beta(0.2, 0.2))
                        x = (
                            coefficient * x
                            + (1.0 - coefficient) * x[permutation]
                        )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.device.type == "cuda",
                ):
                    logits = model(x)
                    loss = nn.functional.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if coefficient != 1.0:
                        other_loss = nn.functional.cross_entropy(
                            logits, paired_y, label_smoothing=0.05
                        )
                        loss = (
                            coefficient * loss
                            + (1.0 - coefficient) * other_loss
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                global_step += 1
                ema_decay = min(
                    0.999,
                    (1.0 + global_step) / (10.0 + global_step),
                )
                self._update_ema(ema_decay)

            self._copy_buffers(model, ema)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            epoch_durations.append(time.monotonic() - epoch_started)

            if stop:
                break

            if epoch == 4:
                seconds_per_epoch = float(np.median(epoch_durations[1:]))
                remaining = max(0.0, train_deadline - time.monotonic())
                affordable = int(remaining * 0.94 / seconds_per_epoch)
                planned_epochs = min(300, epoch + 1 + affordable)
                planned_epochs = max(epoch + 2, planned_epochs)

        self.net = ema
        del optimizer, scaler, model
        del self.train_parameters, self.ema_parameters
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        if time.monotonic() < calibration_deadline - 5.0:
            self._recalibrate(images, calibration_deadline)
        self.net.eval()
        del images, targets
        self._prepare_inference()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")
        result = np.empty(len(images), dtype=self.classes.dtype)
        missing_images = []
        missing_keys = []
        missing_positions = []
        pending = {}

        for position, image in enumerate(images):
            key = image.tobytes()
            cached = self.cache.get(key)
            if cached is not None:
                result[position] = cached
                self.cache.move_to_end(key)
            elif key in pending:
                missing_positions[pending[key]].append(position)
            else:
                pending[key] = len(missing_images)
                missing_images.append(image)
                missing_keys.append(key)
                missing_positions.append([position])

        if not missing_images:
            return result

        if len(missing_images) == 1 and self.graph is not None:
            raw = np.ascontiguousarray(missing_images[0][None])
            self.graph_input.copy_(torch.from_numpy(raw))
            self.graph.replay()
            predictions = np.array(
                [self.graph_output.item()], dtype=np.int64
            )
        else:
            outputs = []
            for begin in range(0, len(missing_images), 128):
                raw = np.stack(missing_images[begin:begin + 128])
                tensor = torch.as_tensor(raw, device=self.device)
                outputs.append(self._inference_indices(tensor).cpu().numpy())
            predictions = np.concatenate(outputs)

        for key, positions, prediction in zip(
            missing_keys, missing_positions, predictions
        ):
            label = self.classes[int(prediction)]
            result[positions] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)

        return result
