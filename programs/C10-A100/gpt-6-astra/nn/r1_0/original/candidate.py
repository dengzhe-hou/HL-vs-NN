import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.net = None
        self._cache = OrderedDict()
        self._graph = None

    @staticmethod
    def _make_net(num_classes):
        net = resnet18(weights=None, num_classes=num_classes)
        net.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        net.maxpool = nn.Identity()
        for module in net.modules():
            if hasattr(module, "bn2") and isinstance(module.bn2, nn.BatchNorm2d):
                nn.init.zeros_(module.bn2.weight)
        return net

    def _augment(self, padded, indices, rng, progress):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self._axis.view(1, 32, 1)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        columns = offsets[1] + torch.where(
            flip,
            31 - self._axis.view(1, 1, 32),
            self._axis.view(1, 1, 32),
        )
        images = padded[indices[:, None, None], rows, columns]
        images = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

        if rng.random() < 0.35:
            brightness = torch.empty(
                (n, 1, 1, 1), device=self.device
            ).uniform_(0.85, 1.15)
            contrast = torch.empty(
                (n, 1, 1, 1), device=self.device
            ).uniform_(0.85, 1.15)
            center = images.mean(dim=(1, 2, 3), keepdim=True)
            images = ((images - center) * contrast + center) * brightness
            images.clamp_(0.0, 1.0)

        images.sub_(self._mean).div_(self._std)

        if rng.random() < (0.5 if progress < 0.9 else 0.25):
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            keep = (
                (self._axis.view(1, 32, 1) - centers[0]).abs() >= 4
            ) | (
                (self._axis.view(1, 1, 32) - centers[1]).abs() >= 4
            )
            images.mul_(keep[:, None])

        return images.contiguous(memory_format=torch.channels_last)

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
        return net

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))

        self._cache.clear()
        self._graph = None
        self.net = None
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        use_cuda = self.device.type == "cuda"

        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            reserve = max(4 * 1024**3, int(0.10 * total_memory))
            torch.cuda.set_per_process_memory_fraction(
                (total_memory - reserve) / total_memory, self.device
            )
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.benchmark_limit = 8
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        labels_array = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels_array, return_inverse=True)
        count = len(encoded)
        if count == 0:
            raise ValueError("Training data must contain at least one image.")
        if len(X_train) != count:
            raise ValueError("Image and label counts differ.")
        if len(self.classes) == 1:
            return self

        self._mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self._axis = torch.arange(32, device=self.device)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")

        reflect = torch.tensor(
            list(range(4, 0, -1)) + list(range(32)) + list(range(30, 26, -1)),
            device=self.device,
        )
        padded = images[:, reflect[:, None], reflect[None, :], :].contiguous()
        targets = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        del images, reflect

        net = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        ema = self._make_net(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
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

        batch_size = 256 if use_cuda else 128
        base_lr = 0.2 * batch_size / 256
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )

        source_parameters = list(net.parameters())
        ema_parameters = list(ema.parameters())
        source_buffers = [
            value for value in net.buffers() if value.is_floating_point()
        ]
        ema_buffers = [
            value for value in ema.buffers() if value.is_floating_point()
        ]

        epochs = 240
        steps_per_epoch = math.ceil(count / batch_size)
        total_steps = epochs * steps_per_epoch
        warmup_steps = min(5 * steps_per_epoch, max(1, total_steps // 20))
        training_budget = 3970.0
        deadline = started + training_budget
        step = 0
        updates = 0
        progress = 0.0
        step_seconds = 0.1
        last_sync_time = time.monotonic()
        last_sync_step = 0
        net.train()

        for epoch in range(epochs):
            order = torch.randperm(count, device=self.device)
            for indices in order.split(batch_size):
                now = time.monotonic()
                if now + max(3.0, 3.0 * step_seconds) >= deadline:
                    break

                progress = min(
                    1.0,
                    max(step / total_steps, (now - started) / training_budget),
                )
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = base_lr * warmup * (
                    0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                inputs = self._augment(padded, indices, rng, progress)
                first_targets = targets[indices]
                second_targets = None
                mix_weight = 1.0
                choice = rng.random()

                if progress < 0.9 and len(indices) > 1 and choice < 0.6:
                    permutation = torch.randperm(
                        len(indices), device=self.device
                    )
                    second_targets = first_targets[permutation]

                    if choice < 0.5:
                        lam = rng.beta(1.0, 1.0)
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx = int(rng.integers(32))
                        cy = int(rng.integers(32))
                        x1 = max(0, cx - side // 2)
                        x2 = min(32, cx + (side + 1) // 2)
                        y1 = max(0, cy - side // 2)
                        y2 = min(32, cy + (side + 1) // 2)
                        inputs[:, :, y1:y2, x1:x2] = inputs[
                            permutation, :, y1:y2, x1:x2
                        ]
                        mix_weight = 1.0 - ((x2 - x1) * (y2 - y1)) / 1024.0
                    else:
                        mix_weight = float(rng.beta(0.2, 0.2))
                        inputs = (
                            inputs * mix_weight
                            + inputs[permutation] * (1.0 - mix_weight)
                        )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=use_cuda,
                ):
                    logits = net(inputs)
                    loss = nn.functional.cross_entropy(
                        logits, first_targets, label_smoothing=0.05
                    )
                    if second_targets is not None:
                        loss = mix_weight * loss + (
                            1.0 - mix_weight
                        ) * nn.functional.cross_entropy(
                            logits, second_targets, label_smoothing=0.05
                        )

                loss.backward()
                optimizer.step()
                step += 1

                if step % 4 == 0:
                    updates += 1
                    decay = min(0.996, (1.0 + updates) / (10.0 + updates))
                    with torch.no_grad():
                        torch._foreach_lerp_(
                            ema_parameters, source_parameters, 1.0 - decay
                        )
                        torch._foreach_lerp_(
                            ema_buffers, source_buffers, 1.0 - decay
                        )

                if step % 20 == 0:
                    if use_cuda:
                        torch.cuda.synchronize(self.device)
                    sync_time = time.monotonic()
                    step_seconds = (sync_time - last_sync_time) / max(
                        1, step - last_sync_step
                    )
                    last_sync_time = sync_time
                    last_sync_step = step

            if use_cuda:
                torch.cuda.synchronize(self.device)
            if time.monotonic() + max(3.0, 3.0 * step_seconds) >= deadline:
                break

        if updates == 0:
            ema.load_state_dict(net.state_dict())

        ema.eval()
        self.net = self._fuse(ema)
        self._inference_dtype = torch.float16 if use_cuda else torch.float32
        self.net.to(dtype=self._inference_dtype)
        self._inference_mean = self._mean.to(dtype=self._inference_dtype)
        self._inference_std = self._std.to(dtype=self._inference_dtype)

        del optimizer, net, padded, targets
        del source_parameters, ema_parameters, source_buffers, ema_buffers
        del decay_parameters, other_parameters

        if use_cuda:
            self._prepare_graph()

        return self

    def _normalize_inference(self, images):
        images = images.permute(0, 3, 1, 2).to(dtype=self._inference_dtype)
        images = images.contiguous(memory_format=torch.channels_last)
        return images.mul_(1.0 / 255.0).sub_(
            self._inference_mean
        ).div_(self._inference_std)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._static_image = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup_stream):
            for _ in range(8):
                self.net(self._normalize_inference(self._static_image)).argmax(1)
        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(self.device)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._static_prediction = self.net(
                self._normalize_inference(self._static_image)
            ).argmax(1)
        self._graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if images.ndim != 4 or tuple(images.shape[1:]) != (32, 32, 3):
            raise ValueError("Expected NHWC images of shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if len(self.classes) == 1:
            return np.full(len(images), self.classes[0], dtype=self.classes.dtype)

        if len(images) == 1:
            key = images.tobytes()
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return np.asarray([cached], dtype=self.classes.dtype)

            cpu_image = torch.from_numpy(
                np.array(images, dtype=np.uint8, order="C", copy=True)
            )
            if self._graph is not None:
                self._static_image.copy_(cpu_image)
                self._graph.replay()
                index = int(self._static_prediction.item())
            else:
                tensor = cpu_image.to(self.device)
                index = int(
                    self.net(self._normalize_inference(tensor)).argmax(1).item()
                )
            label = self.classes[index]
            self._cache[key] = label
            if len(self._cache) > 4096:
                self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        predictions = []
        for start in range(0, len(images), 128):
            tensor = torch.as_tensor(
                np.array(
                    images[start:start + 128],
                    dtype=np.uint8,
                    order="C",
                    copy=True,
                ),
                device=self.device,
            )
            indices = self.net(
                self._normalize_inference(tensor)
            ).argmax(1).cpu().numpy()
            predictions.append(self.classes[indices])
        return np.concatenate(predictions)
