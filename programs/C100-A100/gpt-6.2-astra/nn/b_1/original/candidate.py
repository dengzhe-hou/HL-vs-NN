import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, cin, cout, stride, squeeze):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if cin == cout and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.AvgPool2d(stride, stride),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )
        self.gate = None
        if squeeze:
            hidden = max(32, cout // 8)
            self.gate = nn.Sequential(
                nn.Conv2d(cout, hidden, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, cout, 1),
                nn.Sigmoid(),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        if self.gate is not None:
            h = h * self.gate(h.mean((2, 3), keepdim=True))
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
    def __init__(self, classes, member):
        super().__init__()
        widths = (64, 128, 256, 384) if member == 0 else (64, 160, 256, 384)
        depths = (2, 2, 3, 2) if member == 0 else (2, 2, 2, 2)
        self.conv = nn.Conv2d(3, widths[0], 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(widths[0])
        blocks = []
        cin = widths[0]
        for stage, (width, depth) in enumerate(zip(widths, depths)):
            for i in range(depth):
                stride = 2 if stage and i == 0 else 1
                blocks.append(_Residual(cin, width, stride, stage >= 2 and member == 0))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        for block in blocks:
            nn.init.constant_(block.bn2.weight, 0.5)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        return self.fc(self.blocks(x).mean((2, 3)))

    def fuse(self):
        self.eval()
        self.conv = torch.nn.utils.fusion.fuse_conv_bn_eval(self.conv, self.bn)
        self.bn = nn.Identity()
        for block in self.blocks:
            block.fuse()
        return self


class Classifier:
    def _normalize(self, x):
        return (x.to(self.dtype) - self.mean) * self.scale

    def _augment(self, padded, indices, rng, member):
        n = indices.numel()
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = offsets[0] + axis.view(1, 32, 1)
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = self._normalize(padded[indices[:, None, None], rows, cols])
        shape = (n, 1, 1, 3)
        gain = x.new_empty(shape).uniform_(0.82, 1.18)
        bias = x.new_empty(shape).uniform_(-0.20, 0.20)
        x.mul_(gain).add_(bias)
        choice = rng.random()
        lam = 1.0
        if choice < (0.48 if member == 0 else 0.36):
            side = round(32 * math.sqrt(rng.random()))
            cy, cx = rng.integers(32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1]
            patch.copy_(patch.roll(1, 0))
            lam -= (y1 - y0) * (x1 - x0) / 1024
        elif choice > 0.92:
            lam = float(rng.beta(0.3, 0.3))
            x.lerp_(x.roll(1, 0), 1 - lam)
        else:
            centers = torch.randint(32, (2, n, 1, 1), device=self.device)
            radius = 6 if member == 0 else 7
            hole = ((axis.view(1, 32, 1) - centers[0]).abs() < radius) & (
                (axis - centers[1]).abs() < radius
            )
            x.masked_fill_(hole.unsqueeze(-1), 0)
        return x.permute(0, 3, 1, 2), lam

    def _train_model(self, padded, labels, rng, member, deadline):
        cuda = self.device.type == "cuda"
        batch = 256 if cuda else 64
        classes = len(self.classes)
        net = _Model(classes, member).to(self.device, memory_format=torch.channels_last)
        avg = _Model(classes, member).to(self.device, memory_format=torch.channels_last)
        avg.load_state_dict(net.state_dict())
        avg.requires_grad_(False)
        current = [p.detach() for p in net.parameters()]
        averaged = list(avg.parameters())
        current += [b for b in net.buffers() if b.is_floating_point()]
        averaged += [b for b in avg.buffers() if b.is_floating_point()]
        optimizer = torch.optim.SGD(
            [
                {"params": [p for p in net.parameters() if p.ndim > 1],
                 "weight_decay": 0.0005},
                {"params": [p for p in net.parameters() if p.ndim == 1]},
            ],
            lr=0.2, momentum=0.9, nesterov=True, fused=cuda,
        )
        n = len(labels)
        steps = math.ceil(n / batch)
        max_steps = 200 * steps
        start = time.monotonic()
        duration = max(1.0, deadline - start)
        step = 0
        last_avg = 0
        while step < max_steps:
            order = torch.randperm(n, device=self.device)
            for indices in order.split(batch):
                if step % 8 == 0:
                    if cuda:
                        torch.cuda.synchronize()
                    now = time.monotonic()
                    if now >= deadline:
                        return avg.fuse().to(dtype=self.dtype)
                    progress = max((now - start) / duration, step / max_steps)
                    warm = min(1.0, max((step + 1) / (4 * steps), progress / 0.045))
                    cosine = (1 + math.cos(math.pi * progress)) / 2
                    lr = (batch / 128) * 0.10 * (0.06 + 0.94 * warm) * (0.008 + 0.992 * cosine)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                x, lam = self._augment(padded, indices, rng, member)
                y = labels[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=self.dtype, enabled=cuda):
                    logits = net(x)
                    target = F.one_hot(y, num_classes=classes).float()
                    if lam < 1:
                        target.lerp_(target.roll(1, 0), 1 - lam)
                    target.mul_(0.965).add_(0.035 / classes)
                    loss = F.cross_entropy(logits, target)
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == max_steps:
                    interval = step - last_avg
                    alpha = max(interval / step, 1 - math.exp(-interval / (1.4 * steps)))
                    torch._foreach_lerp_(averaged, current, alpha)
                    last_avg = step
        return avg.fuse().to(dtype=self.dtype)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        seed = int(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if cuda else torch.float32
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        self.classes, targets = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(targets, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(raw.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del raw
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device, dtype=self.dtype)
        self.scale = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4],
                                  device=self.device, dtype=self.dtype)
        self.axis = torch.arange(32, device=self.device)
        self.models = []
        self.graph = None
        for member, deadline in enumerate((start + 2210, start + 4140)):
            rng = np.random.default_rng(seed + 3571 * member)
            model = self._train_model(padded, labels, rng, member, deadline)
            self.models.append(model)
        del padded, labels
        if cuda:
            with torch.inference_mode():
                self.input_buffer = torch.zeros((1, 32, 32, 3), device=self.device,
                                                dtype=torch.uint8)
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
        x = self._normalize(raw).permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        shifted = (padded[:, :, :32, :32], padded[:, :, 4:, 4:])
        crops = torch.cat((x, shifted[0], shifted[1]), dim=0)
        views = torch.cat((crops, crops.flip((3,))), dim=0).contiguous(
            memory_format=torch.channels_last
        )
        scores = None
        for model in self.models:
            logits = model(views).float().reshape(2, 3, len(raw), len(self.classes))
            normal, first, second = logits.sum(0).unbind(0)
            votes = normal + 0.35 * (first + second)
            scores = votes if scores is None else scores + votes
        return scores.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        array = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(array) == 0:
            return self.classes[:0].copy()
        if self.graph is not None and len(array) == 1:
            self.input_buffer.copy_(torch.from_numpy(np.ascontiguousarray(array)))
            self.graph.replay()
            return self.classes[self.graph_result.cpu().numpy()]
        results = []
        for start in range(0, len(array), 32):
            chunk = np.ascontiguousarray(array[start:start + 32])
            inputs = torch.as_tensor(chunk, device=self.device)
            if self.graph is None:
                results.append(self._infer(inputs))
            else:
                result = torch.empty(len(chunk), dtype=torch.long, device=self.device)
                for i in range(len(chunk)):
                    self.input_buffer.copy_(inputs[i:i + 1])
                    self.graph.replay()
                    result[i:i + 1].copy_(self.graph_result)
                results.append(result)
        return self.classes[torch.cat(results).cpu().numpy()]
