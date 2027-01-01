import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _ConvBN(nn.Sequential):
    def __init__(self, inputs, outputs, kernel, stride=1, padding=0):
        super().__init__(
            nn.Conv2d(inputs, outputs, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(outputs, momentum=0.12),
        )


class _Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = _ConvBN(width, width, 3, padding=1)
        self.second = _ConvBN(width, width, 3, padding=1)

    def forward(self, x):
        h = F.relu(self.first(x), inplace=True)
        return F.relu(self.second(h) + x, inplace=True)


class _Stage(nn.Module):
    def __init__(self, inputs, outputs, depth):
        super().__init__()
        self.down = _ConvBN(inputs, outputs, 3, stride=2, padding=1)
        self.shortcut = _ConvBN(inputs, outputs, 1)
        self.refine = _ConvBN(outputs, outputs, 3, padding=1)
        self.blocks = nn.Sequential(*[_Residual(outputs) for _ in range(depth)])

    def forward(self, x):
        skip = self.shortcut(F.avg_pool2d(x, 2))
        h = self.refine(F.relu(self.down(x), inplace=True))
        return self.blocks(F.relu(h + skip, inplace=True))


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = _ConvBN(3, 48, 3, padding=1)
        self.stages = nn.Sequential(
            _Stage(48, 96, 1),
            _Stage(96, 192, 2),
            _Stage(192, 384, 1),
        )
        self.fc = nn.Linear(384, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
        for module in self.modules():
            if isinstance(module, _Residual):
                nn.init.constant_(module.second[1].weight, 0.5)

    def forward(self, x):
        x = self.stages(F.relu(self.stem(x), inplace=True))
        return self.fc(x.mean((2, 3)) + 0.25 * x.amax((2, 3)))


class Classifier:
    def _normalize(self, raw):
        return (raw.to(self.dtype) - self.mean) * self.inv_std

    def _augment(self, padded, indices, rng, progress):
        size = len(indices)
        offsets = torch.randint(9, (2, size, 1, 1), device=self.device)
        flip = torch.rand((size, 1, 1), device=self.device) < 0.5
        rows = self.axis[:, None] + offsets[0]
        cols = torch.where(flip, 31 - self.axis, self.axis) + offsets[1]
        x = self._normalize(padded[indices[:, None, None], rows, cols])
        shape = (size, 1, 1, 3)
        gain = torch.empty(shape, device=self.device, dtype=self.dtype).uniform_(0.82, 1.18)
        shift = torch.empty_like(gain).uniform_(-0.22, 0.22)
        x.mul_(gain).add_(shift)

        strength = min(1.0, max(0.2, (1.0 - progress) / 0.12))
        choice = rng.random()
        lam = 1.0
        if choice < 0.44 * strength:
            side = max(1, round(32 * math.sqrt(rng.beta(1.0, 1.4))))
            top, left = rng.integers(0, 33 - side, size=2)
            patch = x[:, top:top + side, left:left + side]
            patch.copy_(patch.roll(1, dims=0))
            lam -= side * side / 1024
        elif choice < 0.54 * strength:
            lam = float(rng.beta(0.22, 0.22))
            x.lerp_(x.roll(1, dims=0), 1.0 - lam)
        else:
            center = torch.randint(32, (2, size, 1, 1), device=self.device)
            radius = 5 if progress < 0.9 else 3
            mask = ((rows - offsets[0] - center[0]).abs() < radius) & (
                (self.axis - center[1]).abs() < radius
            )
            x.masked_fill_(mask.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.graph = None
        self.cache = OrderedDict()
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True

        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.inv_std = torch.tensor(
            [1 / 68.2, 1 / 65.4, 1 / 70.4], device=self.device, dtype=self.dtype
        )

        net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        weights = [p for p in net.parameters() if p.ndim > 1]
        biases = [p for p in net.parameters() if p.ndim == 1]
        optimizer = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": biases}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda,
        )
        live = [p.detach() for p in net.parameters()]
        average = list(ema.parameters())
        live_stats = [b for b in net.buffers() if b.is_floating_point()]
        avg_stats = [b for b in ema.buffers() if b.is_floating_point()]

        batch = 256 if cuda else 64
        steps_per_epoch = math.ceil(len(labels) / batch)
        max_epochs = 240
        train_start = time.monotonic()
        deadline = start + 4140
        step = 0
        done = False
        progress = 0.0
        for epoch in range(max_epochs):
            order = torch.randperm(len(labels), device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        done = True
                        break
                    progress = max(
                        step / (max_epochs * steps_per_epoch),
                        (now - train_start) / max(1.0, deadline - train_start),
                    )
                    warm = min(1.0, (step + 1) / (3 * steps_per_epoch) + progress / 0.06)
                    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                    lr = 0.10 * (batch / 128) * (0.06 + 0.94 * warm) * (0.008 + 0.992 * cosine)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(padded, idx, rng, progress)
                y = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x).float()
                    logp = F.log_softmax(logits, dim=1)
                    nll = -logp.gather(1, y[:, None]).mean()
                    if lam < 1.0:
                        other = -logp.gather(1, y.roll(1)[:, None]).mean()
                        nll = lam * nll + (1.0 - lam) * other
                    loss = 0.965 * nll - 0.035 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    alpha = max(8 / (step + 7), min(1.0, 8 / (2 * steps_per_epoch)))
                    torch._foreach_lerp_(average, live, alpha)
                    torch._foreach_lerp_(avg_stats, live_stats, alpha)
            if done:
                break

        self.net = ema.eval().to(dtype=self.dtype)
        del optimizer, net, padded, weights, biases, live, live_stats
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros(
                    (1, 32, 32, 3), device=self.device, dtype=torch.uint8
                )
                warm_stream = torch.cuda.Stream()
                warm_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm_stream):
                    for _ in range(3):
                        self._infer(self.input_buffer)
                torch.cuda.current_stream().wait_stream(warm_stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.graph_result = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw).permute(0, 3, 1, 2)
        p = F.pad(x, (2, 2, 2, 2), mode="reflect")
        a = p[:, :, :32, :32]
        b = p[:, :, 4:, 4:]
        views = torch.cat((x, x.flip((3,)), a, b, a.flip((3,)), b.flip((3,))))
        logits = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        center, mirror, ul, lr, ul_flip, lr_flip = logits.chunk(6)
        return (2 * (center + mirror) + ul + lr + ul_flip + lr_flip).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.ascontiguousarray(np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3))
        result = np.empty(len(images), dtype=self.classes.dtype)
        missing = {}
        for i, image in enumerate(images):
            key = image.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.setdefault(key, []).append(i)
        entries = list(missing.items())
        for start in range(0, len(entries), 128):
            group = entries[start:start + 128]
            if len(group) == 1:
                first = group[0][1][0]
                host = torch.from_numpy(images[first:first + 1])
            else:
                host = torch.from_numpy(images[[positions[0] for _, positions in group]])
            if self.graph is None:
                indices = torch.cat([self._infer(row) for row in host.to(self.device).split(1)])
            elif len(group) == 1:
                self.input_buffer.copy_(host)
                self.graph.replay()
                indices = self.graph_result
            else:
                device_images = host.to(self.device)
                indices = torch.empty(len(group), device=self.device, dtype=torch.long)
                for j in range(len(group)):
                    self.input_buffer.copy_(device_images[j:j + 1])
                    self.graph.replay()
                    indices[j:j + 1].copy_(self.graph_result)
            for (key, positions), value in zip(group, self.classes[indices.cpu().numpy()]):
                result[positions] = value
                self.cache[key] = value
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
        return result
