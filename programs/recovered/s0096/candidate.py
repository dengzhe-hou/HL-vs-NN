import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        nn.init.constant_(self.bn2.weight, 0.2)

    def forward(self, x):
        h = F.gelu(self.bn1(self.conv1(x)), approximate="tanh")
        return F.gelu(x + self.bn2(self.conv2(h)), approximate="tanh")


class _Stage(nn.Sequential):
    def __init__(self, inputs, width, blocks):
        super().__init__(
            nn.Conv2d(inputs, width, 3, padding=1, bias=False),
            nn.MaxPool2d(2),
            nn.BatchNorm2d(width),
            nn.GELU(approximate="tanh"),
            *[_Block(width) for _ in range(blocks)]
        )


class _Network(nn.Module):
    def __init__(self, classes, widths, blocks):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 2, bias=True)
        self.stem_bn = nn.BatchNorm2d(48)
        self.stages = nn.Sequential(
            _Stage(48, widths[0], blocks[0]),
            _Stage(widths[0], widths[1], blocks[1]),
            _Stage(widths[1], widths[2], blocks[2])
        )
        self.fc = nn.Linear(widths[2], classes)

    def forward(self, x):
        x = self.stem(F.pad(x, (0, 1, 0, 1), mode="replicate"))
        x = F.gelu(self.stem_bn(x), approximate="tanh")
        x = self.stages(x)
        return self.fc(0.65 * x.mean((2, 3)) + 0.35 * x.amax((2, 3)))


class Classifier:
    @torch.no_grad()
    def _whitening(self, data):
        sample = data[:min(len(data), 2048), ::2, ::2].float()
        patches = F.unfold(sample.permute(0, 3, 1, 2), 2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12) / 127.5 - 1
        patches = patches - patches.mean(dim=0)
        values, vectors = torch.linalg.eigh(patches.T @ patches / len(patches))
        filters = (vectors.T / (values.clamp_min(0) + 0.003).sqrt()[:, None])
        flipped = filters.reshape(12, 3, 2, 2).flip((-1,))
        filters = filters.reshape_as(flipped)
        return torch.cat((filters, -filters, flipped, -flipped))

    def _augment(self, padded, ids, cutout):
        n = len(ids)
        dev = ids.device
        axis = self.axis
        shift = torch.randint(9, (2, n, 1, 1), device=dev)
        rows = axis[:, None] + shift[0]
        cols = torch.where(torch.rand(n, 1, 1, device=dev) < 0.5,
                           axis, 31 - axis) + shift[1]
        x = padded[ids[:, None, None], rows, cols].to(self.dtype)
        x = x.mul_(1 / 127.5).sub_(1)
        gain = torch.empty(n, 1, 1, 3, device=dev, dtype=self.dtype)
        gain.uniform_(0.85, 1.15)
        bias = torch.empty_like(gain).uniform_(-0.10, 0.10)
        x.mul_(gain).add_(bias)
        if cutout:
            center = torch.randint(32, (2, n, 1, 1), device=dev)
            mask = ((axis[:, None] - center[0]).abs() < 5) & (
                (axis - center[1]).abs() < 5)
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda = self.device.type == "cuda"
        self.dtype = torch.float16 if self.cuda else torch.float32
        if self.cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1),
                                          return_inverse=True)
        y = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        data = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        filters = self._whitening(data)
        padded = F.pad(data.permute(0, 3, 1, 2), (4, 4, 4, 4),
                       mode="reflect").permute(0, 2, 3, 1).contiguous()
        del data
        self.axis = torch.arange(32, device=self.device)
        self.models = []
        self.graph = None
        batch = 256 if self.cuda else 64
        configs = [((64, 160, 320), (1, 1, 1)),
                   ((64, 192, 320), (1, 2, 1))]
        for member, (widths, blocks) in enumerate(configs):
            deadline = start + (2020 if member == 0 else 4150)
            if time.monotonic() >= deadline - 10:
                break
            net = _Network(len(self.classes), widths, blocks).to(
                device=self.device, memory_format=torch.channels_last)
            with torch.no_grad():
                net.stem.weight.copy_(filters)
            ema = _Network(len(self.classes), widths, blocks).to(
                device=self.device, memory_format=torch.channels_last)
            ema.load_state_dict(net.state_dict())
            ema.requires_grad_(False)
            averaged = list(ema.parameters())
            current = [p.detach() for p in net.parameters()]
            buffers = [b for b in net.buffers() if b.is_floating_point()]
            ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]
            weights, affine = [], []
            for name, p in net.named_parameters():
                if name.startswith("stem."):
                    continue
                (weights if p.ndim > 1 else affine).append(p)
            optimizer = torch.optim.SGD(
                [{"params": weights, "weight_decay": 0.0004},
                 {"params": affine},
                 {"params": list(net.stem.parameters())}],
                lr=0.1, momentum=0.9, nesterov=True, foreach=True)
            begun = time.monotonic()
            step = 0
            epoch = 0
            progress = 0.0
            while progress < 1 and time.monotonic() < deadline:
                order = torch.randperm(len(y), device=self.device)
                for ids in order.split(batch):
                    if step % 8 == 0:
                        if self.cuda:
                            torch.cuda.synchronize()
                        elapsed = time.monotonic() - begun
                        progress = max(elapsed / max(1, deadline - begun),
                                       step / (180 * math.ceil(len(y) / batch)))
                        if progress >= 1:
                            break
                    rate = 0.14 * min(1.0, 0.06 + progress / 0.045)
                    rate *= 0.008 + 0.992 * (1 + math.cos(math.pi * progress)) / 2
                    for group, factor in zip(optimizer.param_groups, (1, 1, 0.025)):
                        group["lr"] = rate * factor
                    x = self._augment(padded, ids, rng.random() < 0.75)
                    target = y[ids]
                    lam = 1.0
                    if progress < 0.92 and rng.random() < 0.30:
                        side = int(32 * math.sqrt(1 - rng.beta(1.2, 1.2)))
                        cy, cx = rng.integers(0, 32, size=2)
                        top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                        bottom = min(32, cy + (side + 1) // 2)
                        right = min(32, cx + (side + 1) // 2)
                        region = x[:, :, top:bottom, left:right]
                        region.copy_(region.roll(1, dims=0))
                        lam -= (bottom - top) * (right - left) / 1024
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                        enabled=self.cuda):
                        logits = net(x)
                        loss = F.cross_entropy(logits.float(), target,
                                               label_smoothing=0.035)
                        if lam < 1:
                            other = F.cross_entropy(logits.float(), target.roll(1),
                                                    label_smoothing=0.035)
                            loss = lam * loss + (1 - lam) * other
                    loss.backward()
                    optimizer.step()
                    step += 1
                    if step % 4 == 0 or step == 1:
                        blend = max(0.018, 4 / (step + 3))
                        torch._foreach_lerp_(averaged, current, blend)
                        torch._foreach_lerp_(ema_buffers, buffers, blend)
                epoch += 1
            self.models.append(ema.eval().to(dtype=self.dtype))
            del optimizer, net, averaged, current, weights, affine, buffers
        if self.cuda:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), dtype=torch.uint8,
                                          device=self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._indices(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._indices(self.single)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _indices(self, raw):
        x = raw.to(self.dtype).mul_(1 / 127.5).sub_(1)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        scores = self.models[0](x).float()
        for model in self.models[1:]:
            scores.add_(model(x).float())
        a, b = scores.chunk(2, dim=0)
        return (a + b).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        raw = np.asarray(X).reshape(-1, 32, 32, 3)
        if len(raw) == 0:
            return self.classes[:0].copy()
        if len(raw) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(raw)))
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]
        outputs = []
        for i in range(0, len(raw), 128):
            tensor = torch.as_tensor(np.ascontiguousarray(raw[i:i + 128]),
                                     device=self.device)
            outputs.append(self._indices(tensor).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
