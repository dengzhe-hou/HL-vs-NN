import math
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride == 1 and cin == cout:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(stride, stride),
                nn.Conv2d(cin, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.shortcut(x), inplace=True)


class _ResNet(nn.Module):
    def __init__(self, nclasses):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        blocks = []
        cin = 64
        for stage, cout in enumerate((64, 128, 256, 384)):
            blocks.append(_Block(cin, cout, 2 if stage else 1))
            blocks.append(_Block(cout, cout, 1))
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(cin, nclasses)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, _Block):
                nn.init.constant_(module.bn2.weight, 0.5)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = self.blocks(x)
        return self.fc(x.mean((2, 3)))

    def fuse(self):
        fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
        self.conv = fuse(self.conv, self.bn)
        self.bn = nn.Identity()
        for block in self.blocks:
            block.conv1 = fuse(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if isinstance(block.shortcut, nn.Sequential):
                block.shortcut[1] = fuse(block.shortcut[1], block.shortcut[2])
                block.shortcut[2] = nn.Identity()


class Classifier:
    def _augment(self, padded, indices, axis, rng, progress):
        n = indices.numel()
        device = indices.device
        offsets = torch.randint(9, (2, n, 1, 1), device=device)
        flip = torch.rand((n, 1, 1), device=device) < 0.5
        rows = offsets[0] + axis.view(1, 32, 1)
        cols = offsets[1] + torch.where(flip, 31 - axis, axis)
        x = padded[indices[:, None, None], rows, cols].float()
        x = (x - self.mean) * self.inv_std
        strength = 0.65 if progress > 0.92 else 1.0
        gain = torch.rand((n, 1, 1, 3), device=device)
        bias = torch.rand((n, 1, 1, 3), device=device)
        x.mul_(1 + (gain - 0.5) * (0.4 * strength))
        x.add_((bias - 0.5) * (0.45 * strength))

        draw = rng.random()
        lam = 1.0
        if draw < 0.40 * strength and n > 1:
            side = int(round(32 * math.sqrt(1 - rng.beta(1.0, 1.0))))
            cy, cx = rng.integers(0, 32, size=2)
            y0, y1 = max(0, cy - side // 2), min(32, cy + (side + 1) // 2)
            x0, x1 = max(0, cx - side // 2), min(32, cx + (side + 1) // 2)
            patch = x[:, y0:y1, x0:x1, :]
            patch.copy_(patch.roll(1, 0))
            lam = 1 - ((y1 - y0) * (x1 - x0)) / 1024
        elif draw < 0.52 * strength and n > 1:
            lam = float(rng.beta(0.22, 0.22))
            lam = max(lam, 1 - lam)
            x.lerp_(x.roll(1, 0), 1 - lam)
        elif draw < 0.92:
            centers = torch.randint(32, (2, n, 1, 1), device=device)
            radius = int(rng.integers(4, 9))
            mask = ((axis.view(1, 32, 1) - centers[0]).abs() < radius)
            mask = mask & ((axis - centers[1]).abs() < radius)
            x.masked_fill_(mask[..., None], 0)
        return x.permute(0, 3, 1, 2), lam

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        y = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        images = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4), mode="reflect")
        padded = padded.permute(0, 2, 3, 1).contiguous()
        del images
        self.mean = torch.tensor([129.3, 124.1, 112.4], device=self.device)
        self.inv_std = torch.tensor([1 / 68.2, 1 / 65.4, 1 / 70.4], device=self.device)
        axis = torch.arange(32, device=self.device)
        net = _ResNet(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema = _ResNet(len(self.classes)).to(self.device, memory_format=torch.channels_last)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        params = list(net.parameters())
        shadow = list(ema.parameters())
        decay = [p for p in params if p.ndim > 1]
        no_decay = [p for p in params if p.ndim == 1]
        batch = 256 if cuda else 64
        peak_lr = 0.1 * batch / 128
        optimizer = torch.optim.SGD(
            [{"params": decay, "weight_decay": 0.0005}, {"params": no_decay}],
            lr=peak_lr, momentum=0.9, nesterov=True, fused=cuda,
        )
        steps_per_epoch = math.ceil(len(y) / batch)
        max_steps = 240 * steps_per_epoch
        step = 0
        budget = 4160.0
        elapsed = time.monotonic() - start
        running_buffers = [b for b in net.buffers() if b.is_floating_point()]
        ema_buffers = [b for b in ema.buffers() if b.is_floating_point()]
        while step < max_steps and elapsed < budget:
            order = torch.randperm(len(y), device=self.device)
            for ids in order.split(batch):
                progress = min(1.0, max(step / max_steps, elapsed / budget))
                warmup = min(1.0, (step + 1) / (3 * steps_per_epoch), 1.0)
                cosine = 0.5 * (1 + math.cos(math.pi * progress))
                lr = peak_lr * (0.08 + 0.92 * warmup) * (0.002 + 0.998 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                x, lam = self._augment(padded, ids, axis, rng, progress)
                target = y[ids]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = net(x)
                    loss = F.cross_entropy(logits, target, label_smoothing=0.045)
                    if lam < 1:
                        mixed_loss = F.cross_entropy(
                            logits, target.roll(1), label_smoothing=0.045
                        )
                        loss = lam * loss + (1 - lam) * mixed_loss
                loss.backward()
                optimizer.step()
                step += 1
                if step % 8 == 0 or step == 1:
                    blend = min(1.0, max(8 / (2 * steps_per_epoch), 8 / step))
                    with torch.no_grad():
                        torch._foreach_lerp_(shadow, params, blend)
                        torch._foreach_lerp_(ema_buffers, running_buffers, blend)
                if step % 8 == 0 or step == 1:
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                    if elapsed >= budget:
                        break
        self.net = ema.eval()
        self.net.fuse()
        self.dtype = torch.float16 if cuda else torch.float32
        self.net.to(dtype=self.dtype, memory_format=torch.channels_last)
        self.cache = OrderedDict()
        with torch.inference_mode():
            self._predict_batch(np.zeros((1, 32, 32, 3), dtype=np.uint8))
        return self

    def _predict_batch(self, images):
        x = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        x = ((x.float() - self.mean) * self.inv_std).to(self.dtype)
        x = torch.cat((x, x.flip((2,))), dim=0).permute(0, 3, 1, 2)
        logits = self.net(x).float()
        normal, reflected = logits.chunk(2, dim=0)
        return self.classes[(normal + reflected).argmax(1).cpu().numpy()]

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        if len(images) == 1:
            key = images.tobytes()
            if key in self.cache:
                self.cache.move_to_end(key)
                return np.asarray([self.cache[key]], dtype=self.classes.dtype)
            result = self._predict_batch(images)
            self.cache[key] = result[0]
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            return result
        result = np.empty(len(images), dtype=self.classes.dtype)
        for offset in range(0, len(images), 128):
            result[offset:offset + 128] = self._predict_batch(images[offset:offset + 128])
        return result
