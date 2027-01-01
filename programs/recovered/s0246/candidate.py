import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width, residual):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.extra = nn.Conv2d(width, width, 3, padding=1, bias=False) if residual else None
        self.bn3 = nn.BatchNorm2d(width) if residual else None

    def forward(self, x):
        x = F.gelu(self.bn1(F.max_pool2d(self.down(x), 2)), approximate="tanh")
        y = F.gelu(self.bn2(self.conv(x)), approximate="tanh")
        if self.extra is not None:
            y = F.gelu(x + self.bn3(self.extra(y)), approximate="tanh")
        return y


class _Network(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.white = nn.Conv2d(3, 24, 2)
        self.blocks = nn.Sequential(
            _Stage(24, 64, False),
            _Stage(64, 192, True),
            _Stage(192, 384, True),
        )
        self.linear = nn.Linear(384, classes, bias=False)

    def forward(self, x):
        x = self.blocks(F.gelu(self.white(x), approximate="tanh"))
        return self.linear(x.amax(dim=(2, 3)))


class Classifier:
    def _augment(self, data, indices, cut):
        n = indices.numel()
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + axis.view(1, 32, 1)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = data[indices[:, None, None], rows, cols]
        gains = torch.empty((n, 1, 1, 3), device=self.device).uniform_(0.85, 1.15)
        shifts = torch.empty_like(gains).uniform_(-0.15, 0.15)
        x = x * gains.to(x.dtype) + shifts.to(x.dtype)
        if cut:
            origin = torch.randint(33 - cut, (2, n, 1, 1), device=self.device)
            dy = axis.view(1, 32, 1) - origin[0]
            dx = axis - origin[1]
            keep = (dy < 0) | (dx < 0) | (dy >= cut) | (dx >= cut)
            x = x * keep.unsqueeze(-1)
        return x.permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        stop = start + 4160
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.dtype = torch.float16 if gpu else torch.float32
        self.axis = torch.arange(32, device=self.device)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        n = len(raw)
        sample = raw[torch.randperm(n, device=self.device)[:2048]].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2), unbiased=False).clamp_min(1).reciprocal()
        sample = ((sample - self.mean) * self.scale).permute(0, 3, 1, 2)
        patches = F.unfold(sample[:512], 2).transpose(1, 2).reshape(-1, 12)
        covariance = patches.T @ patches / len(patches)
        values, vectors = torch.linalg.eigh(covariance)
        filters = (vectors.T * (values.clamp_min(0) + 0.005).rsqrt()[:, None]).reshape(12, 3, 2, 2)
        filters = torch.cat([filters, -filters])
        data = torch.empty((n, 40, 40, 3), device=self.device, dtype=self.dtype)
        for i in range(0, n, 512):
            x = ((raw[i:i + 512].float() - self.mean) * self.scale).permute(0, 3, 1, 2)
            data[i:i + 512] = F.pad(x, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
        del raw, sample, patches, x
        self.models = []
        self.graph = None
        batch = min(256, n)
        members = 2 if gpu else 1
        for member in range(members):
            now = time.monotonic()
            deadline = now + (stop - now) / (members - member)
            if self.models and deadline - now < 60:
                break
            net = _Network(len(self.classes)).to(self.device, memory_format=torch.channels_last)
            with torch.no_grad():
                net.white.weight.copy_(filters)
                net.white.bias.zero_()
            net.white.weight.requires_grad_(False)
            decay = [p for p in net.parameters() if p.requires_grad and p.ndim > 1]
            plain = [p for p in net.parameters() if p.requires_grad and p.ndim == 1]
            opt = torch.optim.SGD(
                [{"params": decay, "weight_decay": 0.0005}, {"params": plain}],
                lr=0.05, momentum=0.9, nesterov=True, foreach=True
            )
            scaler = torch.amp.GradScaler("cuda", enabled=gpu, init_scale=256)
            steps = math.ceil(n / batch)
            epochs = 100
            epoch_times = []
            averaged = None
            finished = 0
            for epoch in range(100):
                t0 = time.monotonic()
                if epoch_times:
                    duration = max(epoch_times[-1], float(np.median(epoch_times[-4:])))
                    remaining = int((deadline - t0 - 2) / max(duration, 0.01))
                    if remaining < 1:
                        break
                    epochs = min(epochs, epoch + remaining)
                if epoch >= epochs:
                    break
                order = torch.randperm(n, device=self.device)
                for step, ids in enumerate(order.split(batch)):
                    progress = (epoch + step / steps) / epochs
                    warm = min(0.08, 4 / epochs)
                    if progress < warm:
                        factor = 0.12 + 0.88 * progress / warm
                    else:
                        factor = 0.012 + 0.988 * (1 + math.cos(math.pi * (progress - warm) / (1 - warm))) / 2
                    for group in opt.param_groups:
                        group["lr"] = 0.07 * factor
                    x = self._augment(data, ids, 8 if member == 0 else 10)
                    y = targets[ids]
                    mix = 1.0
                    if progress < 0.88 and rng.random() < 0.20:
                        mix = float(rng.beta(0.3, 0.3))
                        mix = max(mix, 1 - mix)
                        x = torch.lerp(x.roll(1, 0), x, mix)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.float16, enabled=gpu):
                        logits = net(x)
                        loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                        if mix < 1:
                            loss = mix * loss + (1 - mix) * F.cross_entropy(
                                logits, y.roll(1), label_smoothing=0.04
                            )
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    if step % 16 == 15:
                        if gpu:
                            torch.cuda.synchronize()
                        if time.monotonic() >= deadline - 2:
                            break
                if gpu:
                    torch.cuda.synchronize()
                epoch_times.append(time.monotonic() - t0)
                if (epoch + 1) / epochs >= 0.83:
                    with torch.no_grad():
                        finished += 1
                        if averaged is None:
                            averaged = {k: v.clone() for k, v in net.state_dict().items()
                                        if v.is_floating_point()}
                        else:
                            for k, v in net.state_dict().items():
                                if k in averaged:
                                    averaged[k].lerp_(v, 1 / finished)
                if time.monotonic() >= deadline - 2:
                    break
            if averaged is not None:
                net.load_state_dict(averaged, strict=False)
            self.models.append(net.eval().requires_grad_(False).to(dtype=self.dtype))
            del averaged, opt, scaler, logits, loss
        del data
        if gpu:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), device=self.device, dtype=torch.uint8)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._infer(self.single)
        return self

    def _infer(self, raw):
        x = ((raw.float() - self.mean) * self.scale).to(self.dtype)
        both = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        score = self.models[0](both).float()
        for model in self.models[1:]:
            score = score + model(both).float()
        a, b = score.chunk(2)
        return (a + b).argmax(dim=1)

    @torch.inference_mode()
    def predict(self, X):
        raw = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        if len(raw) == 0:
            return self.classes[:0].copy()
        if len(raw) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(raw)))
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]
        result = []
        for start in range(0, len(raw), 128):
            x = torch.as_tensor(np.ascontiguousarray(raw[start:start + 128]), device=self.device)
            result.append(self._infer(x).cpu().numpy())
        return self.classes[np.concatenate(result)]
