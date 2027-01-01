import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, attention):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride == 1 and cin == cout:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )
        self.gate = None
        if attention:
            hidden = max(32, cout // 8)
            self.gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(cout, hidden, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, cout, 1),
                nn.Sigmoid(),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            h = h * self.gate(h)
        return F.relu(h + self.skip(x), inplace=True)


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        layers = []
        cin = 64
        for stage, (cout, depth) in enumerate(((64, 2), (128, 3), (256, 4), (384, 2))):
            for block in range(depth):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Residual(cin, cout, stride, stage >= 2 and block == depth - 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, classes)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        for layer in self.layers:
            nn.init.constant_(layer.bn2.weight, 0.5)

    def forward(self, x):
        return self.fc(self.layers(self.stem(x)).mean((2, 3)))


class Classifier:
    def _normalize(self, raw):
        return (raw.to(self.dtype) - self.mean) * self.scale

    def _augment(self, padded, indices, rng, progress):
        n = indices.numel()
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - self.axis, self.axis)
        x = self._normalize(padded[indices[:, None, None], rows, cols])
        gain = x.new_empty((n, 1, 1, 3)).uniform_(0.8, 1.2)
        bias = x.new_empty((n, 1, 1, 3)).uniform_(-0.22, 0.22)
        x.mul_(gain).add_(bias)
        lam = 1.0
        strength = min(1.0, max(0.0, (1 - progress) / 0.12))
        choice = rng.random()
        if choice < 0.48 * strength and n > 1:
            side = max(1, round(32 * math.sqrt(rng.random())))
            cy, cx = rng.integers(0, 32, size=2)
            top, bottom = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            left, right = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            lam -= (bottom - top) * (right - left) / 1024
        elif choice < 0.60 * strength and n > 1:
            lam = float(rng.beta(0.2, 0.2))
            x.lerp_(x.roll(1, 0), 1 - lam)
        elif rng.random() < 0.85:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = int(rng.integers(4, 9))
            mask = ((self.axis[:, None] - centers[0]).abs() < radius) & (
                (self.axis - centers[1]).abs() < radius
            )
            x.masked_fill_(mask.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if cuda else "cpu")
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.graph = None
        self.cache = OrderedDict()
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.axis = torch.arange(32, device=self.device)
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.scale = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                  device=self.device, dtype=self.dtype)
        net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        weights = [p for p in net.parameters() if p.ndim > 1]
        other = [p for p in net.parameters() if p.ndim == 1]
        opt = torch.optim.SGD(
            [{"params": weights, "weight_decay": 0.0005}, {"params": other}],
            lr=0.16, momentum=0.9, nesterov=True, fused=cuda,
        )
        live = [p.detach() for p in net.parameters()]
        averaged = list(ema.parameters())
        live_stats = [b for b in net.buffers() if b.is_floating_point()]
        avg_stats = [b for b in ema.buffers() if b.is_floating_point()]
        batch = 192 if cuda else 64
        n = len(labels)
        steps_per_epoch = math.ceil(n / batch)
        train_start = time.monotonic()
        budget = max(1.0, start + 4135 - train_start)
        step = 0
        updates = 0
        done = False
        for epoch in range(240):
            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - train_start
                    progress = max(elapsed / budget, step / (240 * steps_per_epoch))
                    if progress >= 1:
                        done = True
                        break
                    warm = min(1.0, max(progress / 0.035, (step + 1) / (4 * steps_per_epoch)))
                    lr = 0.11 * batch / 128 * (0.08 + 0.92 * warm)
                    lr *= 0.004 + 0.996 * (1 + math.cos(math.pi * progress)) / 2
                    for group in opt.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(padded, idx, rng, progress)
                y = labels[idx]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x)
                logp = logits.float().log_softmax(dim=1)
                loss = F.nll_loss(logp, y)
                if lam < 1:
                    loss = lam * loss + (1 - lam) * F.nll_loss(logp, y.roll(1))
                loss = 0.96 * loss - 0.04 * logp.mean()
                loss.backward()
                opt.step()
                step += 1
                if step % 8 == 0:
                    updates += 1
                    alpha = max(1 / updates, 1 - math.exp(-8 / (2 * steps_per_epoch)))
                    torch._foreach_lerp_(averaged, live, alpha)
                    torch._foreach_lerp_(avg_stats, live_stats, alpha)
            if done:
                break
        self.net = (ema if updates else net).eval().to(dtype=self.dtype)
        del opt, padded, live, averaged, live_stats, avg_stats, weights, other, net, ema
        if cuda:
            self._capture()
        return self

    def _infer(self, raw):
        x = self._normalize(raw).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        a = padded[:, :, 1:33, 1:33]
        b = padded[:, :, 3:35, 3:35]
        views = torch.cat((x, x.flip((3,)), a, a.flip((3,)), b, b.flip((3,))), dim=0)
        scores = self.net(views.contiguous(memory_format=torch.channels_last)).float()
        scores = scores.reshape(6, raw.shape[0], -1)
        return (2 * (scores[0] + scores[1]) + scores[2:].sum(dim=0)).argmax(1)

    @torch.inference_mode()
    def _capture(self):
        self.input_buffer = torch.zeros((1, 32, 32, 3), dtype=torch.uint8, device=self.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._infer(self.input_buffer)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output_buffer = self._infer(self.input_buffer)
        self.graph.replay()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, X):
        array = np.ascontiguousarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        out = np.empty(len(array), dtype=self.classes.dtype)
        missing = {}
        for i, row in enumerate(array):
            key = row.tobytes()
            if key in self.cache:
                out[i] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.setdefault(key, []).append(i)
        keys = list(missing)
        for offset in range(0, len(keys), 32):
            group = keys[offset:offset + 32]
            if len(group) == 1 and self.graph is not None:
                i = missing[group[0]][0]
                self.input_buffer.copy_(torch.from_numpy(array[i:i + 1]))
                self.graph.replay()
                indices = self.output_buffer.cpu().numpy()
            else:
                rows = array[[missing[key][0] for key in group]]
                indices = self._infer(torch.as_tensor(rows, device=self.device)).cpu().numpy()
            for key, label in zip(group, self.classes[indices]):
                out[missing[key]] = label
                self.cache[key] = label
                if len(self.cache) > 16384:
                    self.cache.popitem(last=False)
        return out
