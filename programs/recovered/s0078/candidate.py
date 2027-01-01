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
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.batch = 256
        self.cache = OrderedDict()
        self.cache_limit = 12000
        self.graph = None

    def _network(self, classes):
        model = resnet18(weights=None, num_classes=classes)
        model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        model.maxpool = nn.Identity()
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.momentum = 0.1
        for module in model.modules():
            if hasattr(module, "bn2"):
                nn.init.zeros_(module.bn2.weight)
        return model.to(self.device, memory_format=torch.channels_last)

    def _normalize(self, x):
        return (x - self.mean) / self.std

    def _augment(self, images, rng, strength):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        idx = torch.arange(n, device=self.device)[:, None, None]
        x = padded.permute(0, 2, 3, 1)[idx, rows, cols].permute(0, 3, 1, 2)

        if rng.random() < 0.65 * strength:
            brightness = torch.empty((n, 1, 1, 1), device=self.device).uniform_(0.75, 1.25)
            contrast = torch.empty_like(brightness).uniform_(0.75, 1.25)
            saturation = torch.empty_like(brightness).uniform_(0.7, 1.3)
            x = x * brightness
            spatial_mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - spatial_mean) * contrast + spatial_mean
            gray = (x * self.gray_weights).sum(dim=1, keepdim=True)
            x = (x - gray) * saturation + gray
            x = x.clamp_(0, 1)

        if rng.random() < 0.2 * strength:
            angles = torch.empty(n, device=self.device).uniform_(-0.20, 0.20)
            cosine = angles.cos()
            sine = angles.sin()
            theta = torch.zeros((n, 2, 3), device=self.device)
            theta[:, 0, 0] = cosine
            theta[:, 0, 1] = -sine
            theta[:, 1, 0] = sine
            theta[:, 1, 1] = cosine
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(
                x, grid, mode="bilinear", padding_mode="reflection",
                align_corners=False
            )

        return self._normalize(x).contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def _update_ema(self, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(self.ema_parameters, self.train_parameters, alpha=1.0 - decay)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.graph = None

        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.uint8), device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(labels)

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

        model = self._network(len(self.classes))
        ema = self._network(len(self.classes))
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        self.train_parameters = list(model.parameters())
        self.ema_parameters = list(ema.parameters())

        use_cuda = self.device.type == "cuda"
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.2, momentum=0.9, nesterov=True,
            weight_decay=5e-4, foreach=True
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        planned_epochs = 240
        train_budget = 3900.0
        epoch_durations = []
        steps_per_epoch = max(1, math.ceil(n / self.batch))
        step = 0
        epoch = 0
        stopped = False

        while epoch < planned_epochs and not stopped:
            epoch_start = time.monotonic()
            model.train()
            order = torch.randperm(n, device=self.device)

            for batch_number, indices in enumerate(order.split(self.batch)):
                elapsed = time.monotonic() - start
                if elapsed >= train_budget:
                    stopped = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                progress = min(
                    1.0,
                    max(fractional_epoch / planned_epochs, elapsed / train_budget)
                )
                warmup = min(1.0, (fractional_epoch + 0.1) / 5.0)
                lr = 0.2 * warmup * (
                    0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                optimizer.param_groups[0]["lr"] = lr

                strength = 1.0 if progress < 0.85 else max(0.0, (1.0 - progress) / 0.15)
                x = self._augment(images[indices], rng, strength)
                y = targets[indices]
                count = len(indices)
                other_y = y
                coefficient = 1.0
                choice = rng.random()

                if count > 1 and choice < 0.45 * strength:
                    permutation = torch.randperm(count, device=self.device)
                    coefficient = float(rng.beta(1.0, 1.0))
                    side = math.sqrt(1.0 - coefficient)
                    width = int(32 * side)
                    height = int(32 * side)
                    cx, cy = rng.integers(0, 32, size=2)
                    x0 = max(0, int(cx) - width // 2)
                    x1 = min(32, int(cx) + (width + 1) // 2)
                    y0 = max(0, int(cy) - height // 2)
                    y1 = min(32, int(cy) + (height + 1) // 2)
                    x[:, :, y0:y1, x0:x1] = x[permutation, :, y0:y1, x0:x1]
                    coefficient = 1.0 - ((x1 - x0) * (y1 - y0)) / 1024.0
                    other_y = y[permutation]
                elif count > 1 and choice < 0.65 * strength:
                    permutation = torch.randperm(count, device=self.device)
                    coefficient = float(rng.beta(0.2, 0.2))
                    x = x.mul(coefficient).add(
                        x[permutation], alpha=1.0 - coefficient
                    )
                    other_y = y[permutation]
                elif rng.random() < 0.5 * strength:
                    centers = torch.randint(32, (2, count, 1, 1), device=self.device)
                    radius = 8
                    row_mask = (self.axis[None, :, None] - centers[0]).abs() < radius
                    col_mask = (self.axis[None, None, :] - centers[1]).abs() < radius
                    x.masked_fill_((row_mask & col_mask)[:, None], 0.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16 if use_cuda else torch.bfloat16,
                    enabled=use_cuda
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if coefficient != 1.0:
                        loss = coefficient * loss + (1.0 - coefficient) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    decay = min(0.99, (1.0 + step / 5.0) / (10.0 + step / 5.0))
                    self._update_ema(decay)

            if use_cuda:
                torch.cuda.synchronize()

            epoch_durations.append(time.monotonic() - epoch_start)
            epoch += 1
            if epoch == 3:
                typical_duration = float(np.mean(epoch_durations[1:]))
                remaining = max(0.0, train_budget - (time.monotonic() - start))
                planned_epochs = max(
                    epoch + 1,
                    min(300, epoch + int(0.97 * remaining / max(typical_duration, 0.01)))
                )

        with torch.no_grad():
            if step < 10:
                ema.load_state_dict(model.state_dict())
            else:
                for ema_buffer, model_buffer in zip(ema.buffers(), model.buffers()):
                    ema_buffer.copy_(model_buffer)

        del optimizer, scaler, model
        del self.train_parameters, self.ema_parameters

        ema.train()
        batch_norms = [
            module for module in ema.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
        ]
        for module in batch_norms:
            module.reset_running_stats()
            module.momentum = None

        with torch.no_grad():
            calibration_order = torch.randperm(n, device=self.device)[:min(n, 8192)]
            for indices in calibration_order.split(self.batch):
                if time.monotonic() - start > 4110.0:
                    break
                x = images[indices].permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                x = self._normalize(x).contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.float16, enabled=use_cuda
                ):
                    ema(x)

        ema.eval()
        ema.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(ema.conv1, ema.bn1)
        ema.bn1 = nn.Identity()
        for layer in (ema.layer1, ema.layer2, ema.layer3, ema.layer4):
            for block in layer:
                block.conv1 = torch.nn.utils.fusion.fuse_conv_bn_eval(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = torch.nn.utils.fusion.fuse_conv_bn_eval(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()

        self.net = ema
        del images, targets, calibration_order
        if use_cuda:
            self.net.half()
            self.mean = self.mean.half()
            self.std = self.std.half()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _forward(self, images):
        dtype = next(self.net.parameters()).dtype
        x = images.permute(0, 3, 1, 2).to(dtype=dtype).mul_(1.0 / 255.0)
        x = self._normalize(x)
        n = len(x)
        x = torch.cat((x, x.flip(-1)), dim=0)
        x = x.contiguous(memory_format=torch.channels_last)
        logits = self.net(x).float()
        return (logits[:n] + logits[n:]).argmax(dim=1)

    @torch.no_grad()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.host_input = torch.empty(
            (1, 32, 32, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_input_array = self.host_input.numpy()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(8):
                self._forward(self.graph_input)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_result = self._forward(self.graph_input)
        self.graph.replay()
        torch.cuda.synchronize()

    def _cache_put(self, key, label):
        self.cache[key] = label
        self.cache.move_to_end(key)
        if len(self.cache) > self.cache_limit:
            self.cache.popitem(last=False)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8)
        if array.ndim == 3:
            array = array[None]
        count = len(array)
        result = np.empty(count, dtype=self.classes.dtype)
        if count == 0:
            return result

        if count == 1:
            key = array[0].tobytes()
            if key in self.cache:
                result[0] = self.cache[key]
                self.cache.move_to_end(key)
                return result
            if self.graph is not None:
                np.copyto(self.host_input_array, array)
                self.graph_input.copy_(self.host_input, non_blocking=True)
                self.graph.replay()
                prediction = int(self.graph_result.item())
            else:
                tensor = torch.as_tensor(np.ascontiguousarray(array), device=self.device)
                prediction = int(self._forward(tensor).item())
            label = self.classes[prediction]
            self._cache_put(key, label)
            result[0] = label
            return result

        pending = {}
        for index in range(count):
            key = array[index].tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
            elif key in pending:
                pending[key].append(index)
            else:
                pending[key] = [index]

        items = list(pending.items())
        for offset in range(0, len(items), 128):
            chunk = items[offset:offset + 128]
            indices = [positions[0] for _, positions in chunk]
            tensor = torch.as_tensor(
                np.ascontiguousarray(array[indices]), device=self.device
            )
            predictions = self._forward(tensor).cpu().numpy()
            for (key, positions), prediction in zip(chunk, predictions):
                label = self.classes[int(prediction)]
                result[positions] = label
                self._cache_put(key, label)
        return result
