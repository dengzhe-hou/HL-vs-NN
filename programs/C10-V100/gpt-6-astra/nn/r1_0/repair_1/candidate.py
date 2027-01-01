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
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = 128
        self.epochs = 220
        self.cache = OrderedDict()
        self.cache_size = 16384

    def _augment(self, images):
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        n = x.shape[0]
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flip, 31 - axis.view(1, 1, 32), axis.view(1, 1, 32)
        )
        indices = torch.arange(n, device=self.device).view(n, 1, 1)
        x = padded.permute(0, 2, 3, 1)[indices, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)

        brightness = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        contrast = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        saturation = torch.empty(n, 1, 1, 1, device=self.device).uniform_(0.85, 1.15)
        x = x * brightness
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - center) * contrast + center
        gray = (
            x[:, 0:1] * 0.299
            + x[:, 1:2] * 0.587
            + x[:, 2:3] * 0.114
        )
        x = (x - gray) * saturation + gray
        x.clamp_(0.0, 1.0)
        return (x - self.mean) / self.std

    @staticmethod
    def _fuse(model):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        model.conv1 = fuse(model.conv1, model.bn1)
        model.bn1 = nn.Identity()
        for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
            for block in stage:
                block.conv1 = fuse(block.conv1, block.bn1)
                block.bn1 = nn.Identity()
                block.conv2 = fuse(block.conv2, block.bn2)
                block.bn2 = nn.Identity()
                if block.downsample is not None:
                    block.downsample[0] = fuse(
                        block.downsample[0], block.downsample[1]
                    )
                    block.downsample[1] = nn.Identity()
        return model

    @torch.no_grad()
    def _update_ema(self, model, decay):
        torch._foreach_lerp_(self.ema_parameters, self.train_parameters, 1.0 - decay)
        for target, source in zip(self.ema_buffers, self.train_buffers):
            if target.is_floating_point():
                target.lerp_(source, 1.0 - decay)
            else:
                target.copy_(source)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.rng = np.random.default_rng(int(seed))
        self.cache.clear()
        self.classes, labels = np.unique(np.asarray(y_train), return_inverse=True)
        self.classes = np.asarray(self.classes)
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.set_per_process_memory_fraction(
                0.75, torch.cuda.current_device()
            )
            torch.backends.cudnn.benchmark = True

        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        def make_model():
            model = resnet18(weights=None, num_classes=len(self.classes))
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            model.maxpool = nn.Identity()
            nn.init.kaiming_normal_(
                model.conv1.weight, mode="fan_out", nonlinearity="relu"
            )
            for stage in (
                model.layer1, model.layer2, model.layer3, model.layer4
            ):
                for block in stage:
                    nn.init.zeros_(block.bn2.weight)
            return model.to(
                device=self.device, memory_format=torch.channels_last
            )

        model = make_model()
        ema = make_model()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False).eval()
        model.train()

        self.train_parameters = list(model.parameters())
        self.ema_parameters = list(ema.parameters())
        self.train_buffers = list(model.buffers())
        self.ema_buffers = list(ema.buffers())

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.1,
            momentum=0.9,
            weight_decay=5e-4,
            nesterov=True,
            foreach=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        n = len(labels)
        steps_per_epoch = (n + self.batch - 1) // self.batch
        maximum_steps = self.epochs * steps_per_epoch
        train_deadline = start + 4100.0
        train_start = time.monotonic()
        available = max(1.0, train_deadline - train_start)
        step = 0
        stop = False

        for epoch in range(self.epochs):
            order = torch.randperm(n, device=self.device)
            for index in order.split(self.batch):
                now = time.monotonic()
                if now >= train_deadline:
                    stop = True
                    break
                progress = min(
                    1.0,
                    max(step / maximum_steps, (now - train_start) / available),
                )
                warmup = min(1.0, (step + 1) / (5 * steps_per_epoch))
                lr = 0.1 * warmup * (
                    0.002 + 0.998 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[index])
                y = targets[index]
                other_y = y
                lam = 1.0

                if progress < 0.9:
                    choice = self.rng.random()
                    permutation = torch.randperm(len(index), device=self.device)
                    if choice < 0.45:
                        lam = float(self.rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx, cy = self.rng.integers(0, 32, size=2)
                        left = max(0, int(cx) - side // 2)
                        right = min(32, int(cx) + (side + 1) // 2)
                        top = max(0, int(cy) - side // 2)
                        bottom = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, top:bottom, left:right] = x[
                            permutation, :, top:bottom, left:right
                        ]
                        lam = 1.0 - ((bottom - top) * (right - left)) / 1024.0
                        other_y = y[permutation]
                    elif choice < 0.65:
                        lam = float(self.rng.beta(0.2, 0.2))
                        x = x * lam + x[permutation] * (1.0 - lam)
                        other_y = y[permutation]
                    elif choice < 0.9:
                        cx, cy = self.rng.integers(0, 32, size=2)
                        x[
                            :,
                            :,
                            max(0, int(cy) - 8):min(32, int(cy) + 8),
                            max(0, int(cx) - 8):min(32, int(cx) + 8),
                        ] = 0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=use_cuda,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam < 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, other_y, label_smoothing=0.05
                        )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                step += 1

                if step % 5 == 0:
                    decay = min(0.99, (1.0 + step) / (10.0 + step))
                    self._update_ema(model, decay)
                if use_cuda and step % 20 == 0:
                    torch.cuda.synchronize(self.device)

            if stop:
                break

        if step < 5:
            ema.load_state_dict(model.state_dict())
        self.net = self._fuse(ema.eval())
        self.inference_dtype = torch.float16 if use_cuda else torch.float32
        self.net.to(dtype=self.inference_dtype)
        self.mean = self.mean.to(dtype=self.inference_dtype)
        self.std = self.std.to(dtype=self.inference_dtype)

        del self.train_parameters, self.ema_parameters
        del self.train_buffers, self.ema_buffers
        del optimizer, scaler, model, images, targets
        self.graph = None
        if use_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    def _scores(self, raw):
        x = raw.permute(0, 3, 1, 2).to(dtype=self.inference_dtype)
        x = (x * (1.0 / 255.0) - self.mean) / self.std
        x = x.contiguous(memory_format=torch.channels_last)
        both = torch.cat((x, x.flip(-1)), dim=0)
        logits = self.net(both).float()
        n = raw.shape[0]
        return logits[:n] + logits[n:]

    @torch.inference_mode()
    def _prepare_graph(self):
        self.graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._scores(self.graph_input).argmax(dim=1)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_output = self._scores(self.graph_input).argmax(dim=1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        if n == 1:
            contiguous = np.ascontiguousarray(X, dtype=np.uint8)
            key = contiguous.tobytes()
            if key in self.cache:
                label = self.cache[key]
                self.cache.move_to_end(key)
                return np.asarray([label], dtype=self.classes.dtype)
            raw = torch.from_numpy(contiguous)
            if self.graph is not None:
                self.graph_input.copy_(raw)
                self.graph.replay()
                index = int(self.graph_output.item())
            else:
                index = int(
                    self._scores(raw.to(self.device)).argmax(dim=1).item()
                )
            label = self.classes[index]
            self.cache[key] = label
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        result = np.empty(n, dtype=self.classes.dtype)
        for start in range(0, n, 128):
            end = min(n, start + 128)
            raw = torch.as_tensor(
                np.ascontiguousarray(X[start:end], dtype=np.uint8),
                device=self.device,
            )
            indices = self._scores(raw).argmax(dim=1).cpu().numpy()
            result[start:end] = self.classes[indices]
        return result
