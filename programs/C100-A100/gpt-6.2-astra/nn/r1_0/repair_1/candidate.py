import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ConvBN(nn.Sequential):
    def __init__(self, inputs, outputs, kernel=3):
        super().__init__(
            nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(outputs, momentum=0.1),
        )


class _Stage(nn.Module):
    def __init__(self, inputs, outputs, residual=False):
        super().__init__()
        self.entry = _ConvBN(inputs, outputs)
        self.body = _ConvBN(outputs, outputs)
        self.extra = _ConvBN(outputs, outputs) if residual else None

    def forward(self, x):
        x = F.gelu(F.max_pool2d(self.entry(x), 2), approximate="tanh")
        y = self.body(x)
        if self.extra is not None:
            y = self.extra(F.gelu(y, approximate="tanh"))
        return F.gelu(x + y, approximate="tanh")


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.whiten = nn.Conv2d(3, 48, 3, padding=1, bias=True)
        self.stages = nn.Sequential(
            _Stage(48, 64),
            _Stage(64, 192, residual=True),
            _Stage(192, 384, residual=True),
        )
        self.head = nn.Linear(384, classes)

    def forward(self, x):
        x = F.gelu(self.whiten(x), approximate="tanh")
        x = self.stages(x)
        x = 0.5 * (x.mean(dim=(2, 3)) + x.amax(dim=(2, 3)))
        return self.head(x)


class Classifier:
    def _initialize_filters(self, images, mean, scale):
        chosen = images[torch.randperm(len(images), device=self.device)[:512]]
        chosen = ((chosen.float() - mean) * scale).permute(0, 3, 1, 2)
        patches = F.unfold(chosen, 3, stride=2).transpose(1, 2).reshape(-1, 27)
        patches -= patches.mean(0)
        covariance = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(covariance)
        filters = (vectors[:, -24:].T * (values[-24:] + 0.02).rsqrt()[:, None])
        filters = torch.cat((filters, -filters)).reshape(48, 3, 3, 3)
        with torch.no_grad():
            self.net.whiten.weight.copy_(filters)
            self.net.whiten.bias.zero_()
        self.net.whiten.weight.requires_grad_(False)

    def _augment(self, padded, indices, strength):
        n = indices.numel()
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + axis[:, None]
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(flipped, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols]
        if strength > 0:
            gains = torch.empty(n, 1, 1, 3, device=self.device, dtype=x.dtype)
            x.mul_(gains.uniform_(1 - 0.16 * strength, 1 + 0.16 * strength))
            shift = torch.empty(n, 1, 1, 1, device=self.device, dtype=x.dtype)
            x.add_(shift.uniform_(-0.20 * strength, 0.20 * strength))
        return x

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        torch.backends.cudnn.benchmark = False
        self.graph = None
        self.classes, inverse = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.axis = torch.arange(32, device=self.device)
        sample = raw[torch.randperm(len(raw), device=self.device)[:4096]].float()
        variance, mean = torch.var_mean(sample, dim=(0, 1, 2), unbiased=False)
        scale = variance.clamp_min(1).rsqrt()
        del sample
        self.mean = mean
        self.scale = scale
        self.net = _Network(len(self.classes)).to(
            device=self.device, memory_format=torch.channels_last
        )
        self._initialize_filters(raw, mean, scale)
        storage_type = torch.float16 if gpu else torch.float32
        padded = torch.empty((len(raw), 40, 40, 3), dtype=storage_type, device=self.device)
        for i in range(0, len(raw), 1024):
            part = ((raw[i:i + 1024].float() - mean) * scale).permute(0, 3, 1, 2)
            padded[i:i + len(part)] = F.pad(part, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
        del raw, part
        weights = []
        biases = []
        for p in self.net.parameters():
            if p.requires_grad:
                (weights if p.ndim > 1 else biases).append(p)
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.12, momentum=0.9, nesterov=True, foreach=True,
        )
        params = weights + biases
        moving = [p.detach().clone() for p in params]
        batch = 256
        steps = math.ceil(len(labels) / batch)
        target_epochs = 160
        budget = 4140.0
        epoch_cost = None
        step = 0
        progress = 0.0
        self.net.train()
        for epoch in range(target_epochs):
            epoch_start = time.monotonic()
            remaining = budget - (epoch_start - start)
            if remaining < 2 or progress >= 1:
                break
            available_epochs = target_epochs - epoch
            if epoch_cost is not None:
                available_epochs = min(available_epochs, max(0.02, remaining / epoch_cost))
            increment = (1 - progress) / (steps * available_epochs)
            order = torch.randperm(len(labels), device=self.device)
            for indices in order.split(batch):
                if step % 16 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    if time.monotonic() - start >= budget:
                        break
                progress = min(1.0, progress + increment)
                warm = min(1.0, (step + 1) / (3 * steps), progress / 0.025)
                lr = 0.16 * (0.03 + 0.97 * warm) * (
                    0.006 + 0.994 * (1 + math.cos(math.pi * progress)) * 0.5
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                strength = min(1.0, (1 - progress) / 0.12)
                x = self._augment(padded, indices, strength)
                target = labels[indices]
                fraction = 0.0
                if len(indices) > 1 and rng.random() < 0.35 * strength:
                    size = int(32 * math.sqrt(rng.beta(1.2, 1.2)))
                    cy, cx = rng.integers(32, size=2)
                    y0, y1 = max(0, cy - size // 2), min(32, cy + (size + 1) // 2)
                    x0, x1 = max(0, cx - size // 2), min(32, cx + (size + 1) // 2)
                    tile = x[:, y0:y1, x0:x1]
                    tile.copy_(tile.roll(1, dims=0))
                    fraction = (y1 - y0) * (x1 - x0) / 1024
                elif rng.random() < 0.75 * strength:
                    corners = torch.randint(25, (2, len(indices), 1, 1), device=self.device)
                    dy = self.axis[:, None] - corners[0]
                    dx = self.axis - corners[1]
                    mask = (dy >= 0) & (dy < 8) & (dx >= 0) & (dx < 8)
                    x.masked_fill_(mask.unsqueeze(-1), 0)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = self.net(x.permute(0, 3, 1, 2))
                    loss = F.cross_entropy(logits, target, label_smoothing=0.04)
                    if fraction:
                        other = F.cross_entropy(logits, target.roll(1), label_smoothing=0.04)
                        loss = loss.lerp(other, fraction)
                loss.backward()
                optimizer.step()
                step += 1
                if step % 5 == 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(moving, params, max(0.022, 5 / max(5, step)))
                if progress >= 1:
                    break
            if gpu:
                torch.cuda.synchronize()
            elapsed = time.monotonic() - epoch_start
            epoch_cost = elapsed if epoch_cost is None else 0.65 * epoch_cost + 0.35 * elapsed

        self.net.eval()
        with torch.no_grad():
            if step >= 5:
                torch._foreach_copy_(params, moving)
            for layer in list(self.net.modules()):
                if isinstance(layer, _ConvBN):
                    layer[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(layer[0], layer[1])
                    layer[1] = nn.Identity()
        self.dtype = storage_type
        self.net.to(dtype=self.dtype, memory_format=torch.channels_last)
        if gpu:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._classify(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._classify(self.single)
        return self

    def _classify(self, raw):
        x = ((raw.float() - self.mean) * self.scale).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        a, b = self.net(x).float().chunk(2)
        return (a + b).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        raw = torch.from_numpy(np.ascontiguousarray(X)).reshape(-1, 32, 32, 3)
        if len(raw) == 1 and self.graph is not None:
            self.single.copy_(raw)
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]

        indices = torch.empty(len(raw), dtype=torch.long, device=self.device)
        for start in range(0, len(raw), 128):
            chunk = raw[start:start + 128].to(self.device)
            for offset in range(len(chunk)):
                image = chunk[offset:offset + 1]
                if self.graph is not None:
                    self.single.copy_(image)
                    self.graph.replay()
                    prediction = self.single_result
                else:
                    prediction = self._classify(image)
                index = start + offset
                indices[index:index + 1].copy_(prediction)
        return self.classes[indices.cpu().numpy()]
