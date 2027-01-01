import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Residual(nn.Module):
    def __init__(self, inputs, width, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, width, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.skip = nn.Identity() if stride == 1 else nn.Sequential(
            nn.AvgPool2d(2), nn.Conv2d(inputs, width, 1, bias=False),
            nn.BatchNorm2d(width)
        )

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        return F.relu(self.bn2(self.conv2(h)) + self.skip(x), inplace=True)


class _Net(nn.Module):
    def __init__(self, classes, widths, depths):
        super().__init__()
        width = widths[0]
        layers = [nn.Conv2d(3, width, 3, padding=1, bias=False),
                  nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
        for stage, (outputs, depth) in enumerate(zip(widths, depths)):
            for block in range(depth):
                stride = 2 if stage and block == 0 else 1
                layers.append(_Residual(width, outputs, stride))
                width = outputs
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(width, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, _Residual):
                nn.init.constant_(m.bn2.weight, 0.5)

    def forward(self, x):
        return self.head(self.layers(x).mean((2, 3)))


class Classifier:
    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = self.device.type == "cuda"
        if gpu:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1),
                                          return_inverse=True)
        imgs = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device)
        labels = torch.as_tensor(encoded, dtype=torch.long, device=self.device)
        self.mean = imgs.new_tensor([0.5071, 0.4867, 0.4408], dtype=torch.float32)
        self.scale = imgs.new_tensor([1 / 0.2675, 1 / 0.2565, 1 / 0.2761],
                                     dtype=torch.float32)
        n = len(labels)
        batch = min(256 if gpu else 48, n)
        axis = torch.arange(32, device=self.device)
        rows = axis.view(1, 32, 1)
        cols = axis.view(1, 1, 32)
        shape = (batch, 1, 1)
        self.models = []
        self.graph = None
        configs = [((64, 128, 256, 384), (2, 2, 2, 2), 2180),
                   ((64, 128, 256, 512), (1, 2, 3, 1), 4140)]
        for member, (widths, depths, end) in enumerate(configs):
            net = _Net(len(self.classes), widths, depths).to(
                device=self.device, memory_format=torch.channels_last)
            groups = [{"params": [p for p in net.parameters() if p.ndim > 1],
                       "weight_decay": 0.0005},
                      {"params": [p for p in net.parameters() if p.ndim == 1]}]
            opt = torch.optim.SGD(groups, lr=0.1, momentum=0.9, nesterov=True,
                                  fused=gpu)
            deadline = started + end
            train_start = time.monotonic()
            duration = max(1.0, deadline - train_start)
            steps = math.ceil(n / batch)
            max_steps = 210 * steps
            iteration = 0
            average = None
            order = None
            progress = 0.0
            while iteration < max_steps:
                step = iteration % steps
                if iteration % 8 == 0:
                    if gpu:
                        torch.cuda.synchronize()
                    progress = max((time.monotonic() - train_start) / duration,
                                   iteration / max_steps)
                    if progress >= 1.0:
                        break
                if step == 0:
                    order = torch.randperm(n, device=self.device)
                    if n % batch:
                        order = torch.cat((order, order[:batch - n % batch]))
                ids = order[step * batch:(step + 1) * batch]
                if progress < 0.045:
                    factor = 0.06 + 0.94 * progress / 0.045
                else:
                    factor = 0.003 + 0.997 * (
                        1 + math.cos(math.pi * (progress - 0.045) / 0.955)
                    ) / 2
                for group in opt.param_groups:
                    group["lr"] = 0.1 * batch / 128 * factor

                offsets = torch.randint(-4, 5, (2,) + shape, device=self.device)
                r = (rows + offsets[0]).abs()
                flip = torch.rand(shape, device=self.device) < 0.5
                c = (torch.where(flip, 31 - cols, cols) + offsets[1]).abs()
                x = imgs[ids[:, None, None], torch.minimum(r, 62 - r),
                         torch.minimum(c, 62 - c)].float().mul_(1 / 255)
                x.sub_(self.mean).mul_(self.scale)
                color = torch.rand((2, batch, 1, 1, 3), device=self.device)
                x.mul_(color[0] * 0.36 + 0.82).add_(color[1] * 0.48 - 0.24)
                y = labels[ids]
                weight = 1.0
                strength = min(1.0, (1 - progress) / 0.16)
                mode = rng.random()
                cut_prob = 0.48 if member == 0 else 0.35
                if mode < strength * cut_prob:
                    side = int(32 * math.sqrt(rng.random()))
                    cy, cx = rng.integers(32, size=2)
                    top, left = max(0, cy - side // 2), max(0, cx - side // 2)
                    bottom = min(32, cy + (side + 1) // 2)
                    right = min(32, cx + (side + 1) // 2)
                    patch = x[:, top:bottom, left:right]
                    patch.copy_(patch.roll(1, 0))
                    weight -= (bottom - top) * (right - left) / 1024
                elif mode < strength * (cut_prob + 0.13):
                    weight = float(rng.beta(0.25, 0.25))
                    x.lerp_(x.roll(1, 0), 1 - weight)
                else:
                    centers = torch.randint(32, (2,) + shape, device=self.device)
                    radius = 6 + member
                    mask = ((rows - centers[0]).abs() < radius) & (
                        (cols - centers[1]).abs() < radius)
                    x.masked_fill_(mask[..., None], 0)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=gpu):
                    logits = net(x.permute(0, 3, 1, 2))
                logp = logits.float().log_softmax(1)
                loss = F.nll_loss(logp, y)
                if weight < 1:
                    loss = weight * loss + (1 - weight) * F.nll_loss(logp, y.roll(1))
                loss = 0.965 * loss - 0.035 * logp.mean()
                loss.backward()
                opt.step()
                iteration += 1
                if progress >= 0.76 and iteration % max(1, steps // 2) == 0:
                    with torch.no_grad():
                        state = net.state_dict()
                        if average is None:
                            average = {k: v.clone() for k, v in state.items()
                                       if v.is_floating_point()}
                        else:
                            for k, v in average.items():
                                v.lerp_(state[k], 0.16)
            if average is not None:
                net.load_state_dict(average, strict=False)
            del opt, groups, average
            net.zero_grad(set_to_none=True)
            net.eval().requires_grad_(False)
            self.models.append(net.half() if gpu else net)

        if gpu:
            with torch.inference_mode():
                self.single = torch.zeros((1, 32, 32, 3), device=self.device,
                                          dtype=torch.uint8)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        self._infer(self.single)
                torch.cuda.current_stream().wait_stream(warm)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.single_result = self._infer(self.single)
                self.graph.replay()
                torch.cuda.synchronize()
        return self

    def _infer(self, images):
        x = (images.float() * (1 / 255) - self.mean) * self.scale
        x = x.permute(0, 3, 1, 2)
        if x.is_cuda:
            x = x.half()
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        score = None
        for index, net in enumerate(self.models):
            left = 0 if index == 0 else 4
            shifted = torch.cat((padded[:, :, :32, left:left + 32],
                                 padded[:, :, 4:, 4 - left:36 - left]), 0)
            views = torch.cat((x, x.flip((3,)), shifted, shifted.flip((3,))), 0)
            pred = net(views.contiguous(memory_format=torch.channels_last)).float()
            a, b, c, d, e, f = pred.chunk(6)
            vote = (a + b) * 0.3 + (c + d + e + f) * 0.1
            score = vote if score is None else score + vote
        return score.argmax(1)

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X).reshape(-1, 32, 32, 3)
        if len(images) == 1 and self.graph is not None:
            self.single.copy_(torch.from_numpy(np.ascontiguousarray(images)))
            self.graph.replay()
            return self.classes[self.single_result.cpu().numpy()]
        out = np.empty(len(images), dtype=self.classes.dtype)
        for i in range(0, len(images), 48):
            batch = torch.as_tensor(np.ascontiguousarray(images[i:i + 48]),
                                    device=self.device)
            out[i:i + len(batch)] = self.classes[self._infer(batch).cpu().numpy()]
        return out
