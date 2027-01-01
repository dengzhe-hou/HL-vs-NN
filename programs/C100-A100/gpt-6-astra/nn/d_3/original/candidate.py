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
        self.batch = 256
        self.epochs = 240
        self.cache = OrderedDict()
        self.cache_limit = 16000

    def _augment(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        n = x.shape[0]
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        shape = (n, 1, 1, 1)
        brightness = 1.0 + 0.3 * (
            2.0 * torch.rand(shape, device=self.device) - 1.0
        )
        contrast = 1.0 + 0.3 * (
            2.0 * torch.rand(shape, device=self.device) - 1.0
        )
        saturation = 1.0 + 0.3 * (
            2.0 * torch.rand(shape, device=self.device) - 1.0
        )
        x = x * brightness
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - center) * contrast + center
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = ((x - gray) * saturation + gray).clamp_(0.0, 1.0)
        x = (x - self.mean) / self.std
        return x.contiguous(memory_format=torch.channels_last)

    @torch.no_grad()
    def _update_ema(self, decay):
        torch._foreach_mul_(self.ema_parameters, decay)
        torch._foreach_add_(
            self.ema_parameters, self.train_parameters, alpha=1.0 - decay
        )
        for destination, source in zip(
            self.ema.buffers(), self.net.buffers()
        ):
            destination.copy_(source)

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(0.88)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        self.cache.clear()
        self.graph = None
        self.mean = torch.tensor(
            [0.5071, 0.4867, 0.4408], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2675, 0.2565, 0.2761], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        def make_network():
            model = resnet18(
                weights=None, num_classes=len(self.classes),
                zero_init_residual=True
            )
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            nn.init.kaiming_normal_(
                model.conv1.weight, mode="fan_out", nonlinearity="relu"
            )
            model.maxpool = nn.Identity()
            return model.to(
                self.device, memory_format=torch.channels_last
            )

        self.net = make_network()
        self.ema = make_network()
        self.ema.load_state_dict(self.net.state_dict())
        self.ema.requires_grad_(False)
        self.ema.eval()
        self.train_parameters = list(self.net.parameters())
        self.ema_parameters = list(self.ema.parameters())

        decay_parameters = []
        other_parameters = []
        for parameter in self.net.parameters():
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
        scaler = torch.amp.GradScaler("cuda", enabled=self.cuda)
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8,
            device=self.device
        )
        targets = torch.as_tensor(
            encoded, dtype=torch.long, device=self.device
        )
        n = len(encoded)
        steps_per_epoch = math.ceil(n / self.batch)
        total_steps = self.epochs * steps_per_epoch
        warmup_steps = max(1, 5 * steps_per_epoch)
        step = 0
        ema_updates = 0
        progress = 0.0
        self.net.train()

        for epoch in range(self.epochs):
            order = torch.randperm(n, device=self.device)
            for indices in order.split(self.batch):
                if step % 10 == 0:
                    now = time.monotonic()
                    if now >= deadline:
                        break
                    progress = max(
                        progress,
                        step / max(1, total_steps),
                        (now - started) / 3980.0,
                    )
                p = min(progress, 1.0)
                warmup = min(1.0, (step + 1) / warmup_steps)
                lr = (
                    0.0002
                    + 0.5 * (0.2 - 0.0002)
                    * (1.0 + math.cos(math.pi * p))
                ) * warmup
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                size = len(indices)
                mix_probability = 1.0 if p < 0.85 else max(
                    0.0, (0.97 - p) / 0.12
                )
                choice = self.rng.random()
                lam = 1.0
                paired_y = y

                if size > 1 and choice < 0.75 * mix_probability:
                    permutation = torch.randperm(size, device=self.device)
                    paired_y = y[permutation]
                    if choice < 0.5 * mix_probability:
                        lam = float(self.rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx, cy = self.rng.integers(0, 32, size=2)
                        x1 = max(0, int(cx) - side // 2)
                        x2 = min(32, int(cx) + (side + 1) // 2)
                        y1 = max(0, int(cy) - side // 2)
                        y2 = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        lam = float(self.rng.beta(0.2, 0.2))
                        x = (
                            x * lam + x[permutation] * (1.0 - lam)
                        )
                elif self.rng.random() < 0.25:
                    side = int(self.rng.integers(6, 13))
                    top = int(self.rng.integers(0, 33 - side))
                    left = int(self.rng.integers(0, 33 - side))
                    x[:, :, top:top + side, left:left + side] = 0.0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.cuda,
                ):
                    logits = self.net(x)
                    loss = F.cross_entropy(
                        logits, y, label_smoothing=0.05
                    )
                    if lam < 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, paired_y, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 4 == 0:
                    ema_updates += 1
                    decay = min(
                        0.98, (1.0 + ema_updates) / (10.0 + ema_updates)
                    )
                    self._update_ema(decay)

            if self.cuda:
                torch.cuda.synchronize()
            if time.monotonic() >= deadline:
                break

        if step % 4:
            self._update_ema(0.98 if ema_updates else 0.0)

        self.net = self.ema.eval()
        del self.ema
        del self.train_parameters, self.ema_parameters
        del optimizer, scaler, images, targets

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

        self.net.requires_grad_(False)
        if self.cuda:
            self.net.half()
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                x = self._preprocess(self.graph_input)
                self.net(x).argmax(dim=1)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            x = self._preprocess(self.graph_input)
            self.graph_output = self.net(x).argmax(dim=1)
        self.graph.replay()
        torch.cuda.synchronize()

    def _preprocess(self, images):
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        return x.to(
            dtype=torch.float16 if self.cuda else torch.float32,
            memory_format=torch.channels_last,
        )

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8)
        if images.ndim == 3:
            images = images[None]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for index, image in enumerate(images):
            image = np.ascontiguousarray(image)
            key = image.tobytes()
            if key in self.cache:
                result[index] = self.cache[key]
                self.cache.move_to_end(key)
                continue

            tensor = torch.from_numpy(image).unsqueeze(0)
            if self.graph is not None:
                self.graph_input.copy_(tensor)
                self.graph.replay()
                class_index = int(self.graph_output.item())
            else:
                tensor = tensor.to(self.device)
                logits = self.net(self._preprocess(tensor))
                class_index = int(logits.argmax(dim=1).item())

            label = self.classes[class_index]
            result[index] = label
            self.cache[key] = label
            if len(self.cache) > self.cache_limit:
                self.cache.popitem(last=False)
        return result
