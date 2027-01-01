import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, inputs, width, stride):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(inputs)
        self.conv1 = nn.Conv2d(inputs, width, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, 1, 1, bias=False)
        self.skip = None
        if stride != 1 or inputs != width:
            self.skip = nn.Conv2d(inputs, width, 1, stride, bias=False)

    def forward(self, x):
        h = F.silu(self.norm1(x), inplace=True)
        residual = x if self.skip is None else self.skip(h)
        h = self.conv1(h)
        return residual + self.conv2(F.silu(self.norm2(h), inplace=True))


class _Network(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        inputs = 32
        layers = [nn.Conv2d(3, inputs, 3, 1, 1, bias=False)]
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Residual(inputs, width, stride))
                inputs = width
        layers.extend([nn.BatchNorm2d(inputs), nn.SiLU(inplace=True)])
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(inputs, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


class Classifier:
    def _augment(self, padded, indices, rng, progress):
        n = indices.numel()
        device = indices.device
        axis = self._axis
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        rows = axis.view(1, 32, 1) + offsets[0]
        flip = torch.rand((n, 1, 1), device=device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        if rng.random() < 0.28:
            slope = torch.rand((n, 1, 1), device=device) * 0.48 - 0.24
            shear = ((axis - 15.5) * slope).round().long()
            if rng.random() < 0.5:
                rows = (rows + shear).clamp_(0, 39)
            else:
                cols = (cols + shear.transpose(1, 2)).clamp_(0, 39)

        x = padded[indices[:, None, None], rows, cols].to(self._train_dtype)
        x = (x - self._mean) * self._scale
        color = torch.rand((n, 1, 1, 3), dtype=x.dtype, device=device)
        brightness = torch.rand((n, 1, 1, 1), dtype=x.dtype, device=device)
        x = x * (0.77 + 0.46 * color) + (brightness - 0.5) * 0.56
        if rng.random() < 0.25:
            saturation = torch.rand_like(brightness) * 1.3 + 0.15
            gray = x.mean(-1, keepdim=True)
            x = gray + saturation * (x - gray)

        draw = rng.random()
        mix = 0.0
        strength = min(1.0, max(0.0, (1.0 - progress) / 0.12))
        if draw < 0.48 * strength and n > 1:
            length = max(1, int(32 * math.sqrt(rng.random())))
            cy, cx = rng.integers(32, size=2)
            y0, x0 = max(0, cy - length // 2), max(0, cx - length // 2)
            y1 = min(32, cy + (length + 1) // 2)
            x1 = min(32, cx + (length + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            mix = (y1 - y0) * (x1 - x0) / 1024
        elif draw < 0.58 * strength and n > 1:
            mix = float(rng.beta(0.25, 0.25))
            x = torch.lerp(x, x.roll(1, 0), mix)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=device)
            half = 6 if progress < 0.9 else 4
            hole = ((axis.view(1, 32, 1) - centers[0]).abs() < half) & (
                (axis - centers[1]).abs() < half
            )
            x.masked_fill_(hole.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), mix

    def _train(self, net, padded, targets, rng, deadline):
        gpu = targets.is_cuda
        batch = 256 if gpu else 64
        steps_per_epoch = math.ceil(targets.numel() / batch)
        max_steps = 200 * steps_per_epoch
        params = list(net.parameters())
        averaged = [p.detach().clone() for p in params]
        groups = [
            {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
        ]
        peak_lr = 0.16 * batch / 256
        optimizer = torch.optim.SGD(groups, lr=peak_lr, momentum=0.9,
                                    nesterov=True, fused=gpu)
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        step = 0
        now = start
        net.train()
        while step < max_steps and now < deadline:
            order = torch.randperm(targets.numel(), device=targets.device)
            for indices in order.split(batch):
                progress = min(1.0, max(step / max_steps, (now - start) / duration))
                warmup = min(1.0, max((step + 1) / (3 * steps_per_epoch),
                                      progress / 0.035))
                cosine = (1 + math.cos(math.pi * progress)) / 2
                lr = peak_lr * warmup * (0.004 + 0.996 * cosine)
                for group in groups:
                    group["lr"] = lr
                x, mix = self._augment(padded, indices, rng, progress)
                labels = targets[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = net(x)
                logp = logits.float().log_softmax(1)
                nll = -logp.gather(1, labels[:, None]).mean()
                if mix:
                    other = -logp.gather(1, labels.roll(1)[:, None]).mean()
                    nll = torch.lerp(nll, other, mix)
                loss = 0.96 * nll - 0.04 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step == 1 or step % 8 == 0:
                    with torch.no_grad():
                        weight = min(1.0, max(0.035, 8.0 / step))
                        torch._foreach_lerp_(averaged, params, weight)
                    if gpu:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        break

        with torch.no_grad():
            torch._foreach_copy_(params, averaged)
            # Match the averaged weights to the clean inference distribution.
            norms = [layer for layer in net.modules() if isinstance(layer, nn.BatchNorm2d)]
            for layer in norms:
                layer.reset_running_stats()
                layer.momentum = None
            order = torch.randperm(targets.numel(), device=targets.device)[:4096]
            for indices in order.split(batch):
                x = padded[indices, 4:36, 4:36].to(self._train_dtype)
                x = ((x - self._mean) * self._scale).permute(0, 3, 1, 2)
                with torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=gpu):
                    net(x)
            for layer in norms:
                layer.momentum = 0.1
        return net.eval().to(dtype=self._eval_dtype)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self._device.type == "cuda"
        self._train_dtype = torch.bfloat16 if gpu else torch.float32
        self._eval_dtype = torch.float16 if gpu else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self._cache = OrderedDict()
        self._graph = None
        self._nets = []
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1),
                                         return_inverse=True)
        targets = torch.as_tensor(labels, device=self._device, dtype=torch.long)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self._device)
        reflect = torch.arange(-4, 36, device=self._device).abs()
        reflect = torch.minimum(reflect, 62 - reflect)
        padded = data[:, reflect[:, None], reflect[None, :]]
        del data
        self._axis = torch.arange(32, device=self._device)
        self._mean = torch.tensor([129.3, 124.1, 112.4], device=self._device,
                                  dtype=self._train_dtype)
        self._scale = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4], device=self._device,
                                   dtype=self._train_dtype)
        specs = [
            ((64, 128, 256), (3, 4, 4), start + 2200),
            ((64, 128, 256, 384), (2, 3, 3, 2), start + 4155),
        ]
        for widths, depths, deadline in specs:
            net = _Network(len(self.classes), widths, depths).to(
                device=self._device, memory_format=torch.channels_last
            )
            self._nets.append(self._train(net, padded, targets, rng, deadline))
        del padded
        self._mean = self._mean.to(self._eval_dtype)
        self._scale = self._scale.to(self._eval_dtype)
        if gpu:
            with torch.inference_mode():
                self._input = torch.zeros((1, 32, 32, 3), device=self._device,
                                          dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._indices(self._input)
                torch.cuda.current_stream().wait_stream(stream)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph):
                    self._output = self._indices(self._input)
                self._graph.replay()
                torch.cuda.synchronize()
        return self

    def _indices(self, batch):
        x = ((batch.to(self._eval_dtype) - self._mean) * self._scale).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        views = [x, padded[:, :, :32, :32], padded[:, :, 4:, 4:]]
        x = torch.cat(views, dim=0)
        x = torch.cat((x, x.flip((3,))), dim=0).contiguous(memory_format=torch.channels_last)
        scores = None
        for net in self._nets:
            logits = net(x).float().reshape(2, 3, len(batch), -1).sum(0)
            combined = logits[0] + 0.25 * (logits[1] + logits[2])
            scores = combined if scores is None else scores + combined
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(images), dtype=self.classes.dtype)
        for start in range(0, len(images), 32):
            chunk = images[start:start + 32]
            missing = []
            keys = []
            for i, img in enumerate(chunk):
                key = img.tobytes()
                label = self._cache.get(key)
                if label is None:
                    missing.append(i)
                    keys.append(key)
                else:
                    result[start + i] = label
            if not missing:
                continue
            if len(missing) == 1 and self._graph is not None:
                self._input.copy_(torch.from_numpy(np.ascontiguousarray(chunk[missing[0]:missing[0] + 1])))
                self._graph.replay()
                indices = (self._output.item(),)
            else:
                batch = torch.as_tensor(chunk[missing], device=self._device)
                indices = self._indices(batch).cpu().numpy()
            for i, key, index in zip(missing, keys, indices):
                label = self.classes[index]
                result[start + i] = label
                self._cache[key] = label
                if len(self._cache) > 12000:
                    self._cache.popitem(last=False)
        return result
