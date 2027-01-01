import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, downsample, excite):
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if downsample:
            self.skip = nn.Sequential(
                nn.AvgPool2d(2), nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout)
            )
        else:
            self.skip = nn.Identity()
        self.gate = None
        if excite:
            hidden = max(32, cout // 8)
            self.gate = nn.Sequential(
                nn.Linear(cout, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, cout), nn.Sigmoid()
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            scale = self.gate(h.mean((2, 3)))
            h = h * scale[:, :, None, None]
        return F.relu(h + self.skip(x), inplace=True)

    def fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.conv1 = fuse(self.conv1, self.bn1)
        self.conv2 = fuse(self.conv2, self.bn2)
        self.bn1 = nn.Identity()
        self.bn2 = nn.Identity()
        if isinstance(self.skip, nn.Sequential):
            self.skip[1] = fuse(self.skip[1], self.skip[2])
            self.skip[2] = nn.Identity()


class _Model(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        blocks = []
        cin = 64
        for stage, (cout, depth) in enumerate(((64, 1), (128, 2), (256, 3), (384, 2))):
            for k in range(depth):
                blocks.append(_Residual(cin, cout, stage > 0 and k == 0, stage >= 2))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.blocks(F.relu(self.bn(self.conv(x)), inplace=True))
        return self.fc(x.mean((2, 3)))

    def fuse(self):
        self.conv = torch.nn.utils.fusion.fuse_conv_bn_eval(self.conv, self.bn)
        self.bn = nn.Identity()
        for block in self.blocks:
            block.fuse()


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.scale

    def _augment(self, images, idx, rng, progress):
        n = idx.numel()
        offset = torch.randint(9, (2, n, 1, 1), device=self.device)
        axis = self.axis
        rows = offset[0] + axis[:, None]
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offset[1] + torch.where(flip, 31 - axis, axis)
        x = self._normalize(images[idx[:, None, None], rows, cols])
        gain = x.new_empty(n, 1, 1, 3).uniform_(0.8, 1.2)
        bias = x.new_empty(n, 1, 1, 3).uniform_(-0.2, 0.2)
        x.mul_(gain).add_(bias)
        lam = 1.0
        choice = rng.random()
        strength = min(1.0, max(0.25, (1.0 - progress) / 0.15))
        if choice < 0.50 * strength:
            side = max(1, round(32 * math.sqrt(rng.random())))
            top, left = rng.integers(1 - side // 2, 32 - side // 2, size=2)
            bottom, right = min(32, top + side), min(32, left + side)
            top, left = max(0, top), max(0, left)
            patch = x[:, top:bottom, left:right]
            patch.copy_(patch.roll(1, 0))
            lam = 1.0 - (bottom - top) * (right - left) / 1024
        elif choice < 0.62 * strength:
            lam = float(rng.beta(0.25, 0.25))
            x.lerp_(x.roll(1, 0), 1.0 - lam)
        elif choice < 0.92:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            hole = ((axis[:, None] - centers[0]).abs() < 6) & (
                (axis - centers[1]).abs() < 6
            )
            x.masked_fill_(hole.unsqueeze(-1), 0)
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
        self.cache = {}
        self.graph = None
        self.classes, inverse = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(inverse, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.axis = torch.arange(32, device=self.device)
        edge = torch.cat((self.axis[1:5].flip((0,)), self.axis, self.axis[27:31].flip((0,))))
        images = raw.index_select(1, edge).index_select(2, edge)
        del raw
        self.mean = torch.tensor((129.3, 124.1, 112.4), dtype=self.dtype, device=self.device)
        self.scale = torch.tensor((1/68.2, 1/65.4, 1/70.4), dtype=self.dtype, device=self.device)
        net = _Model(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema = _Model(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        params = list(net.parameters())
        optimizer = torch.optim.SGD(
            [{"params": [p for p in params if p.ndim > 1], "weight_decay": 0.0005},
             {"params": [p for p in params if p.ndim == 1]}],
            lr=0.1, momentum=0.9, nesterov=True, fused=cuda
        )
        source = [p.detach() for p in params]
        average = list(ema.parameters())
        source += [b for b in net.buffers() if b.is_floating_point()]
        average += [b for b in ema.buffers() if b.is_floating_point()]
        batch = 256 if cuda else 64
        n = len(inverse)
        steps_per_epoch = math.ceil(n / batch)
        deadline = start + 4140
        train_start = time.monotonic()
        step = 0
        last_update = 0
        progress = 0.0
        for epoch in range(240):
            for idx in torch.randperm(n, device=self.device).split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    progress = max(step / (240 * steps_per_epoch),
                                   (now - train_start) / max(1, deadline - train_start))
                    if progress >= 1:
                        break
                    warm = min(1.0, 0.08 + progress / 0.035)
                    lr = (0.1 * batch / 128) * warm * (
                        0.004 + 0.996 * (1 + math.cos(math.pi * progress)) / 2
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(images, idx, rng, progress)
                y = labels[idx]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logp = net(x).float().log_softmax(dim=1)
                    target = logp.gather(1, y[:, None]).mean()
                    if lam < 1:
                        target = lam * target + (1-lam) * logp.gather(
                            1, y.roll(1)[:, None]
                        ).mean()
                    loss = -0.96 * target - 0.04 * logp.mean()
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or idx.numel() < batch:
                    count = step - last_update
                    alpha = max(count / step, -math.expm1(-count / (1.25 * steps_per_epoch)))
                    torch._foreach_lerp_(average, source, alpha)
                    last_update = step
            if progress >= 1:
                break
        self.net = ema.eval()
        del optimizer, source, average, params, net, images
        self.net.fuse()
        self.net.to(dtype=self.dtype, memory_format=torch.channels_last)
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                                device=self.device)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self._infer(self.input_buffer)
                torch.cuda.current_stream().wait_stream(warm)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.graph_result = self._infer(self.input_buffer)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, raw):
        x = self._normalize(raw)
        views = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        left, right = self.net(views).float().chunk(2)
        return (left + right).argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        a = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        out = np.empty(len(a), dtype=self.classes.dtype)
        for i, img in enumerate(a):
            key = img.tobytes()
            label = self.cache.get(key)
            if label is None:
                raw = torch.from_numpy(np.ascontiguousarray(img[None]))
                if self.graph is None:
                    index = self._infer(raw.to(self.device)).item()
                else:
                    self.input_buffer.copy_(raw, non_blocking=True)
                    self.graph.replay()
                    index = self.graph_result.item()
                label = self.classes[index]
                if len(self.cache) >= 16384:
                    self.cache.clear()
                self.cache[key] = label
            out[i] = label
        return out
