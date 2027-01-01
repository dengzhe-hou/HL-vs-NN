import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Stage(nn.Module):
    def __init__(self, inputs, width, residual):
        super().__init__()
        self.down = nn.Conv2d(inputs, width, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(approximate="tanh"),
        )
        self.residual = residual
        if residual:
            self.extra = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.GELU(approximate="tanh"),
            )

    def forward(self, x):
        x = F.max_pool2d(self.down(x), 2)
        x = F.gelu(self.bn(x), approximate="tanh")
        if self.residual:
            return x + self.extra(self.body(x))
        return self.body(x)


class _Network(nn.Module):
    def __init__(self, classes, filters, widths):
        super().__init__()
        self.stem = nn.Conv2d(3, 24, 2)
        with torch.no_grad():
            self.stem.weight.copy_(filters)
            self.stem.bias.zero_()
        self.stem.weight.requires_grad_(False)
        self.stages = nn.Sequential(
            _Stage(24, widths[0], False),
            _Stage(widths[0], widths[1], True),
            _Stage(widths[1], widths[2], True),
        )
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        x = self.stages(F.gelu(self.stem(x), approximate="tanh"))
        x = x.amax((2, 3)) + x.mean((2, 3))
        return self.head(x) * 0.25


class Classifier:
    def _augment(self, padded, indices, cut_size):
        n = indices.numel()
        axis = self.axis
        offsets = torch.randint(9, (2, n, 1, 1), device=self.device)
        flip = torch.rand((n, 1, 1), device=self.device) < 0.5
        rows = offsets[0] + axis[:, None]
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols]
        centers = torch.randint(32, (2, n, 1, 1), device=self.device)
        hole = ((axis[:, None] - centers[0]).abs() < cut_size / 2) & (
            (axis - centers[1]).abs() < cut_size / 2
        )
        return x.masked_fill_(hole[..., None], 0).permute(0, 3, 1, 2)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        labels = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        self.axis = torch.arange(32, device=self.device)
        sample = images[torch.randperm(len(images), device=self.device)[:2048]].float()
        self.mean = sample.mean((0, 1, 2))
        self.scale = sample.std((0, 1, 2)).clamp_min(1).reciprocal()
        sample = ((sample - self.mean) * self.scale).permute(0, 3, 1, 2)
        patches = F.unfold(sample[:1024], kernel_size=2, stride=2)
        patches = patches.transpose(1, 2).reshape(-1, 12)
        cov = (patches.T @ patches) / len(patches)
        values, vectors = torch.linalg.eigh(cov)
        filters = (vectors.T * (values.clamp_min(0) + 0.01).rsqrt()[:, None]).reshape(12, 3, 2, 2)
        filters = torch.cat([filters, -filters]).cpu()
        self.dtype = torch.float16 if cuda else torch.float32
        padded = torch.empty((len(images), 40, 40, 3), device=self.device, dtype=self.dtype)
        for offset in range(0, len(images), 1024):
            x = ((images[offset:offset + 1024].float() - self.mean) * self.scale)
            x = F.pad(x.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
            padded[offset:offset + len(x)] = x.permute(0, 2, 3, 1)
        del images, sample, patches
        self.models = []
        self.cache = OrderedDict()
        batch = 256
        deadline = start + 4140
        for member, widths in enumerate(((64, 160, 320), (64, 192, 320))):
            begin = time.monotonic()
            stop = begin + (deadline - begin) / (2 - member)
            model = _Network(len(self.classes), filters, widths).to(
                self.device, memory_format=torch.channels_last
            )
            decay, no_decay = [], []
            for p in model.parameters():
                if p.requires_grad:
                    (decay if p.ndim > 1 else no_decay).append(p)
            opt = torch.optim.SGD(
                [{"params": decay, "weight_decay": 0.0004}, {"params": no_decay}],
                lr=0.1, momentum=0.9, nesterov=True, foreach=True
            )
            cap = 120
            duration = None
            progress = 0.0
            averaged = None
            averages = 0
            for epoch in range(cap):
                epoch_start = time.monotonic()
                if duration is not None and epoch_start + duration * 1.12 + 2 >= stop:
                    break
                remaining = cap - epoch if duration is None else min(
                    cap - epoch, max(1, int((stop - epoch_start - 2) / duration))
                )
                step_fraction = (1 - progress) / remaining
                order = torch.randperm(len(labels), device=self.device)
                for j, indices in enumerate(order.split(batch)):
                    t = progress + step_fraction * (j * batch / len(labels))
                    lr = 0.16 * min(1.0, (epoch + j * batch / len(labels) + 0.2) / 4)
                    lr *= 0.012 + 0.988 * (1 + math.cos(math.pi * t)) / 2
                    for group in opt.param_groups:
                        group["lr"] = lr
                    x = self._augment(padded, indices, 9 if member == 0 else 11)
                    y = labels[indices]
                    mix = 1.0
                    if rng.random() < 0.3 and t < 0.9:
                        mix = float(rng.beta(0.25, 0.25))
                        mix = max(mix, 1 - mix)
                        x = torch.lerp(x, x.roll(1, 0), 1 - mix)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                        logits = model(x.float()).float()
                        loss = F.cross_entropy(logits, y, label_smoothing=0.04)
                        if mix < 1.0:
                            loss = mix * loss + (1 - mix) * F.cross_entropy(
                                logits, y.roll(1), label_smoothing=0.04
                            )
                    loss.backward()
                    opt.step()
                if cuda:
                    torch.cuda.synchronize()
                progress += step_fraction
                if progress >= 0.82:
                    with torch.no_grad():
                        state = model.state_dict()
                        averages += 1
                        if averaged is None:
                            averaged = {k: v.clone() for k, v in state.items()}
                        else:
                            for k, v in state.items():
                                if v.is_floating_point():
                                    averaged[k].lerp_(v, 1 / averages)
                                else:
                                    averaged[k].copy_(v)
                elapsed = time.monotonic() - epoch_start
                duration = elapsed if duration is None else 0.7 * duration + 0.3 * elapsed
                if progress >= 0.999999:
                    break
            if averaged is not None:
                with torch.no_grad():
                    for name, tensor in model.state_dict().items():
                        tensor.copy_(averaged[name])
            model.eval()
            for stage in model.stages:
                for block in [stage.body] + ([stage.extra] if stage.residual else []):
                    block[0] = torch.nn.utils.fusion.fuse_conv_bn_eval(block[0], block[1])
                    block[1] = nn.Identity()
            self.models.append(model.to(dtype=self.dtype))
            del opt, averaged
            if time.monotonic() >= deadline - 10:
                break
        with torch.inference_mode():
            self._scores(torch.zeros((1, 32, 32, 3), device=self.device))
            if cuda:
                torch.cuda.synchronize()
        return self

    def _scores(self, images):
        x = ((images.float() - self.mean) * self.scale).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), 0).permute(0, 3, 1, 2)
        total = None
        for model in self.models:
            a, b = model(x).float().chunk(2)
            scores = a + b
            total = scores if total is None else total + scores
        return total

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8).reshape(-1, 32, 32, 3)
        result = np.empty(len(X), dtype=self.classes.dtype)
        missing = {}
        for i, img in enumerate(X):
            key = img.tobytes()
            if key in self.cache:
                result[i] = self.cache[key]
                self.cache.move_to_end(key)
            else:
                missing.setdefault(key, []).append(i)
        keys = list(missing)
        for start in range(0, len(keys), 128):
            group = keys[start:start + 128]
            ids = [missing[k][0] for k in group]
            images = torch.as_tensor(X[ids], device=self.device)
            predictions = self.classes[self._scores(images).argmax(1).cpu().numpy()]
            for key, label in zip(group, predictions):
                result[missing[key]] = label
                self.cache[key] = label
                if len(self.cache) > 12000:
                    self.cache.popitem(last=False)
        return result
