import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, incoming, width, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(incoming, width, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        if stride == 1 and incoming == width:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride),
                nn.Conv2d(incoming, width, 1, bias=False),
                nn.BatchNorm2d(width),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        layers = []
        incoming = 48
        for width, count in ((80, 2), (160, 3), (320, 2)):
            for j in range(count):
                layers.append(_Block(incoming, width, 2 if j == 0 else 1))
                incoming = width
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(incoming, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.fc(self.layers(self.stem(x)).mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices, strength):
        device = padded.device
        n = indices.numel()
        rows = self.axis.view(1, 32, 1)
        cols = self.axis.view(1, 1, 32)
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        flip = torch.rand((n, 1, 1), device=device) < 0.5
        x = padded[
            indices[:, None, None],
            rows + offsets[0],
            torch.where(flip, 31 - cols, cols) + offsets[1],
        ].to(self.train_dtype)
        x = (x - self.mean) * self.invstd
        contrast = torch.rand((n, 1, 1, 1), device=device, dtype=x.dtype)
        shift = torch.rand((n, 1, 1, 3), device=device, dtype=x.dtype)
        x = x * (1 + (contrast - 0.5) * 0.35) + (shift - 0.5) * 0.32
        centers = torch.randint(32, (2, n, 1, 1), device=device)
        size = 1 + int(5 * strength)
        erase = ((rows - centers[0]).abs() < size) & ((cols - centers[1]).abs() < size)
        return x.masked_fill_(erase[..., None], 0).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.graph = None
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        self.train_dtype = torch.bfloat16 if gpu else torch.float32
        if gpu:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([125.3, 123.0, 113.9], device=self.device, dtype=self.train_dtype)
        self.invstd = torch.tensor([1 / 63.0, 1 / 62.1, 1 / 66.7], device=self.device,
                                   dtype=self.train_dtype)

        def make_network():
            return _Network(len(self.classes)).to(device=self.device, memory_format=torch.channels_last)

        model = make_network().train()
        self.net = make_network().eval().requires_grad_(False)
        self.net.load_state_dict(model.state_dict())
        weights = [p for p in model.parameters() if p.ndim > 1]
        biases = [p for p in model.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.15, momentum=0.9, nesterov=True, foreach=True,
        )
        ema = list(self.net.parameters())
        params = list(model.parameters())
        buffers = [b for b in model.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in self.net.buffers() if b.is_floating_point()]
        batch = 256
        steps = 0
        batches = math.ceil(len(labels) / batch)
        max_steps = 220 * batches
        budget = 4160.0
        training_start = time.monotonic()
        remaining = max(1, budget - (training_start - start))
        elapsed = 0.0
        finished = False
        while not finished:
            order = torch.randperm(len(labels), device=self.device)
            for idx in order.split(batch):
                progress = max(steps / max_steps, elapsed / remaining)
                warmup = 0.045
                if progress < warmup:
                    scale = 0.04 + 0.96 * progress / warmup
                else:
                    phase = min(1.0, (progress - warmup) / (1 - warmup))
                    scale = 0.004 + 0.996 * (1 + math.cos(math.pi * phase)) * 0.5
                for group in optimizer.param_groups:
                    group["lr"] = 0.15 * scale
                strength = min(1.0, max(0.25, (1 - progress) / 0.15))
                x = self._augment(padded, idx, strength)
                y = targets[idx]
                mix = 0.0
                if len(idx) > 1 and rng.random() < 0.32 * strength:
                    size = int(32 * math.sqrt(rng.uniform(0.08, 0.85)))
                    r, c = rng.integers(0, 32, size=2)
                    r0, r1 = max(0, r - size // 2), min(32, r + (size + 1) // 2)
                    c0, c1 = max(0, c - size // 2), min(32, c + (size + 1) // 2)
                    patch = x[:, :, r0:r1, c0:c1]
                    patch.copy_(patch.roll(1, 0))
                    mix = (r1 - r0) * (c1 - c0) / 1024.0

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.train_dtype, enabled=gpu):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.035)
                    if mix:
                        loss = loss * (1 - mix) + mix * F.cross_entropy(
                            logits, y.roll(1), label_smoothing=0.035
                        )
                loss.backward()
                optimizer.step()
                steps += 1
                if steps == 1 or steps % 5 == 0:
                    with torch.no_grad():
                        alpha = min(1.0, max(5 / (1.25 * batches), 5 / steps))
                        torch._foreach_lerp_(ema, params, alpha)
                        torch._foreach_lerp_(ema_buffers, buffers, alpha)

                if steps % 10 == 0 or steps == max_steps:
                    if gpu:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - training_start
                    if elapsed >= remaining or steps >= max_steps:
                        finished = True
                        break

        del optimizer, model, padded, params, buffers, weights, biases
        self.predict_dtype = torch.float16 if gpu else torch.float32
        self.net.to(dtype=self.predict_dtype)
        self.mean = self.mean.float().to(self.predict_dtype)
        self.invstd = self.invstd.float().to(self.predict_dtype)
        if gpu:
            with torch.inference_mode():
                self.static_image = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._classify(self.static_image)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.static_result = self._classify(self.static_image)
        return self

    def _classify(self, images):
        x = ((images.to(self.predict_dtype) - self.mean) * self.invstd).permute(0, 3, 1, 2)
        views = torch.cat((x, x.flip((3,))), dim=0).contiguous(memory_format=torch.channels_last)
        left, right = self.net(views).float().chunk(2, dim=0)
        return (left + right).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(images) == 1 and self.graph is not None:
            self.static_image.copy_(torch.from_numpy(np.ascontiguousarray(images)), non_blocking=True)
            self.graph.replay()
            return self.classes[self.static_result.cpu().numpy()]
        result = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 128):
            chunk = torch.as_tensor(np.ascontiguousarray(images[i:i + 128]), device=self.device)
            result[i:i + len(chunk)] = self.classes[self._classify(chunk).cpu().numpy()]
        return result
