import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, cin, cout, stride, drop, use_se):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin, momentum=0.1)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout, momentum=0.1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.shortcut = (
            nn.Conv2d(cin, cout, 1, stride, bias=False)
            if cin != cout or stride != 1 else None
        )
        self.se = _SE(cout) if use_se else nn.Identity()
        self.drop = drop

    def forward(self, x):
        z = F.relu(self.bn1(x), inplace=True)
        residual = x if self.shortcut is None else self.shortcut(z)
        z = self.conv1(z)
        z = self.conv2(F.relu(self.bn2(z), inplace=True))
        z = self.se(z)
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (z.shape[0], 1, 1, 1), device=z.device, dtype=z.dtype
            ).bernoulli_(keep)
            z = z * (mask / keep)
        return residual + z


class _WideResNet(nn.Module):
    def __init__(self, classes, width=8, blocks=4, drop=0.1):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        layers = []
        cin = 16
        for stage, cout in enumerate((16 * width, 32 * width, 64 * width)):
            for j in range(blocks):
                index = stage * blocks + j
                layers.append(
                    _Block(
                        cin,
                        cout,
                        2 if stage > 0 and j == 0 else 1,
                        drop * index / (3 * blocks - 1),
                        stage >= 1,
                    )
                )
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.fc = nn.Linear(cin, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.fc.weight, 0.0, 0.01)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = F.relu(self.bn(x), inplace=True)
        return self.fc(x.mean(dim=(2, 3)))


class _Augment:
    def __init__(self, device, mean, std):
        self.device = device
        self.mean = mean
        self.invstd = std.reciprocal()
        axis = torch.arange(32, device=device, dtype=torch.float32)
        self.xx = axis.view(1, 1, 32)
        self.yy = axis.view(1, 32, 1)
        self.xc = self.xx - 15.5
        self.yc = self.yy - 15.5
        self.gray_weights = torch.tensor(
            [0.299, 0.587, 0.114], device=device
        ).view(1, 1, 1, 3)

    def spatial(self, images, strength):
        n = images.shape[0]
        r = torch.rand((12, n, 1, 1), device=self.device)
        flip = torch.where(r[0] < 0.5, -1.0, 1.0)
        dx = (r[1] * 9).floor() - 4.0
        dy = (r[2] * 9).floor() - 4.0

        op = (r[3] * 10).floor()
        sign = torch.where(r[4] < 0.5, -1.0, 1.0)
        magnitude = strength * (0.4 + 0.6 * r[5]) * sign
        angle = (op < 2).float() * magnitude * 0.32
        sx = (op == 2).float() * magnitude * 0.20
        sy = (op == 3).float() * magnitude * 0.20
        dx = dx + (op == 4).float() * magnitude * 5.0
        dy = dy + (op == 5).float() * magnitude * 5.0
        scale = 1.0 + (op == 6).float() * magnitude * 0.12

        c = torch.cos(angle) * scale
        s = torch.sin(angle) * scale
        gx = (c * flip) * self.xc + (sx - s) * self.yc + dx
        gy = ((s + sy) * flip) * self.xc + c * self.yc + dy
        grid = torch.stack((gx, gy), dim=-1) * (1.0 / 16.0)

        x = images.permute(0, 3, 1, 2).float()
        x = F.grid_sample(
            x, grid, mode="bilinear", padding_mode="reflection",
            align_corners=False
        )
        return x.permute(0, 2, 3, 1).mul_(1.0 / 255.0)

    def color(self, x, strength):
        n = x.shape[0]
        r = torch.rand((8, n, 1, 1, 1), device=self.device)
        op = (r[0] * 16).floor()
        sign = torch.where(r[1] < 0.5, -1.0, 1.0)
        m = strength * sign * (0.45 + 0.55 * r[2])
        gray = (x * self.gray_weights).sum(dim=3, keepdim=True)
        avg = gray.mean(dim=(1, 2), keepdim=True)

        brightness = (op < 2).float() * (0.42 * m)
        contrast = ((op >= 2) & (op < 4)).float() * (0.55 * m)
        saturation = ((op >= 4) & (op < 6)).float() * (0.65 * m)

        y = x * (1.0 + brightness + contrast + saturation)
        y = y - avg * contrast - gray * saturation

        lo = x.amin(dim=(1, 2), keepdim=True)
        hi = x.amax(dim=(1, 2), keepdim=True)
        auto = (x - lo) / (hi - lo).clamp_min(0.04)
        y = torch.where(op == 6, auto, y)

        threshold = 1.0 - strength * (0.15 + 0.35 * r[3])
        y = torch.where((op == 7) & (x > threshold), 1.0 - x, y)

        levels = torch.where(r[4] < 0.5, 16.0, 32.0)
        poster = torch.floor(x * levels).clamp_min_(0.0) / levels
        y = torch.where(op == 8, poster, y)

        blurred = F.avg_pool2d(
            x.permute(0, 3, 1, 2), 3, stride=1,
            padding=1, count_include_pad=False
        ).permute(0, 2, 3, 1)
        y = torch.where(
            (op == 9) | (op == 10), x + m * 0.8 * (x - blurred), y
        )
        y = torch.where((op == 11) & (r[5] < 0.5), gray, y)

        factor = 1.0 + (r[6] - 0.5) * 0.22 * strength
        offset = (r[7] - 0.5) * 0.07 * strength
        return (y * factor + offset).clamp_(0.0, 1.0)

    def __call__(self, images, targets, rng, strength, mix_probability):
        x = self.spatial(images, strength)
        x = self.color(x, strength)
        x = (x - self.mean) * self.invstd
        n = x.shape[0]
        u = rng.random()

        if u < mix_probability:
            lam = rng.beta(1.0, 1.0)
            side = max(1, int(32 * math.sqrt(1.0 - lam)))
            cx = int(rng.integers(0, 32))
            cy = int(rng.integers(0, 32))
            x0 = max(0, cx - side // 2)
            y0 = max(0, cy - side // 2)
            x1 = min(32, cx + (side + 1) // 2)
            y1 = min(32, cy + (side + 1) // 2)
            perm = torch.randperm(n, device=self.device)
            x[:, y0:y1, x0:x1, :] = x[perm, y0:y1, x0:x1, :]
            area = ((x1 - x0) * (y1 - y0)) / 1024.0
            targets = targets.lerp(targets[perm], area)
        elif u < mix_probability + 0.10 * strength:
            lam = rng.beta(0.25, 0.25)
            lam = min(lam, 1.0 - lam)
            perm = torch.randperm(n, device=self.device)
            x = x.lerp(x[perm], lam)
            targets = targets.lerp(targets[perm], lam)
        else:
            centers = torch.randint(
                0, 32, (2, n, 1, 1), device=self.device
            )
            radius = max(3, round(8 * strength))
            erase = (
                ((self.xx - centers[0]).abs() < radius)
                & ((self.yy - centers[1]).abs() < radius)
            )
            x = x.masked_fill_(erase.unsqueeze(-1), 0.0)

        return x.permute(0, 3, 1, 2).contiguous(
            memory_format=torch.channels_last
        ), targets


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = 256
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _make_model(self, width, blocks, drop):
        return _WideResNet(
            len(self.classes), width=width, blocks=blocks, drop=drop
        ).to(device=self.device, memory_format=torch.channels_last)

    def _train_model(
        self, images, labels, seed, deadline, width, blocks,
        max_epochs, first_model
    ):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        cuda = self.device.type == "cuda"
        batch = min(self.batch, len(images))
        steps = max(1, len(images) // batch)
        net = self._make_model(width, blocks, 0.10)
        ema = self._make_model(width, blocks, 0.0)
        ema.load_state_dict(net.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        net.train()

        decay = []
        no_decay = []
        for p in net.parameters():
            if p.ndim > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        peak_lr = 0.1 * batch / 128.0
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": 5e-4},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=peak_lr,
            momentum=0.9,
            nesterov=True,
            fused=cuda,
        )

        source = [v.detach() for v in net.state_dict().values()
                  if v.is_floating_point()]
        averaged = [v for v in ema.state_dict().values()
                    if v.is_floating_point()]
        aug = _Augment(self.device, self.mean, self.std)
        epoch_times = []
        epoch = 0
        total_steps = 0
        progress = 0.0
        horizon = max_epochs
        model_start = time.monotonic()
        model_deadline = deadline
        planned_second = False

        while epoch < horizon:
            now = time.monotonic()
            if now >= model_deadline - 3.0:
                break

            epoch_start = now
            if epoch_times:
                recent = epoch_times[-8:]
                estimate = float(np.median(recent))
                if epoch >= 3:
                    available = max(0.0, model_deadline - now - 5.0)
                    remaining = max(1, int(available / (estimate * 1.025)))
                    horizon = min(max_epochs, epoch + remaining)

            if first_model and epoch == 4:
                estimate = float(np.median(epoch_times[1:]))
                available = deadline - model_start
                possible = available / max(estimate * 1.04, 0.001)
                if possible >= 490:
                    planned_second = True
                    model_deadline = model_start + available * 0.535
                    max_epochs = min(350, int(possible * 0.53))
                    horizon = max_epochs

            remaining_epochs = max(1, horizon - epoch)
            phase_step = (1.0 - progress) / remaining_epochs
            phase_mid = min(1.0, progress + 0.5 * phase_step)
            tail = max(0.0, min(1.0, (phase_mid - 0.88) / 0.12))
            strength = 1.0 - 0.48 * tail
            mix_probability = 0.50 * (1.0 - 0.88 * tail)

            order = torch.randperm(len(images), device=self.device)
            order = order[:steps * batch].view(steps, batch)
            stop = False

            for j in range(steps):
                if j % 32 == 0 and j > 0:
                    self._sync()
                    if time.monotonic() >= model_deadline - 2.0:
                        stop = True
                        break

                fraction = progress + phase_step * (j / steps)
                warmup = min(1.0, (total_steps + 1) / (5.0 * steps))
                cosine = 0.5 + 0.5 * math.cos(math.pi * fraction)
                lr = peak_lr * warmup * (0.002 + 0.998 * cosine)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                idx = order[j]
                x, y = aug(
                    images[idx], labels[idx], rng, strength, mix_probability
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=cuda,
                ):
                    logits = net(x)
                    loss = F.cross_entropy(logits.float(), y)
                loss.backward()
                optimizer.step()
                total_steps += 1

                if total_steps % 4 == 0:
                    with torch.no_grad():
                        smoothing = min(
                            0.996,
                            (1.0 + total_steps) / (25.0 + total_steps),
                        )
                        torch._foreach_lerp_(
                            averaged, source, 1.0 - smoothing ** 4
                        )

            self._sync()
            elapsed = time.monotonic() - epoch_start
            epoch_times.append(elapsed)
            epoch += 1
            progress = min(1.0, progress + phase_step)
            if stop or progress >= 1.0 - 1e-10:
                break

        if total_steps < 4:
            ema.load_state_dict(net.state_dict())
        ema.eval()
        return ema, planned_second, epoch

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4120.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self.models = []
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device,
            dtype=torch.uint8
        )
        targets = torch.as_tensor(
            inverse.reshape(-1), device=self.device, dtype=torch.long
        )

        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        squares = torch.zeros_like(sums)
        for chunk in images.split(2048):
            z = chunk.float().mul_(1.0 / 255.0)
            sums += z.sum(dim=(0, 1, 2), dtype=torch.float64)
            squares += z.square().sum(dim=(0, 1, 2), dtype=torch.float64)
        count = images.shape[0] * 32 * 32
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(1e-8).sqrt()
        self.mean = mean.float().view(1, 1, 1, 3)
        self.std = std.float().view(1, 1, 1, 3)
        self.invstd = self.std.reciprocal()

        labels = F.one_hot(targets, num_classes=len(self.classes)).float()
        labels.mul_(0.95).add_(0.05 / len(self.classes))

        if not cuda:
            self.batch = min(128, len(images))

        model, second, epochs = self._train_model(
            images, labels, int(seed), deadline,
            width=8 if cuda else 2,
            blocks=4 if cuda else 2,
            max_epochs=380 if cuda else 100,
            first_model=cuda,
        )
        self.models.append(model)

        if second and epochs >= 100 and deadline - time.monotonic() > 300:
            model2, _, _ = self._train_model(
                images, labels, int(seed) + 104729, deadline,
                width=8, blocks=4, max_epochs=340, first_model=False,
            )
            self.models.append(model2)

        del images, targets, labels
        if cuda:
            torch.backends.cudnn.benchmark = False
            torch.cuda.empty_cache()
        for model in self.models:
            model.eval()
            model.requires_grad_(False)

        self._prepare_inference()
        return self

    def _views(self, images):
        x = (images.float().mul_(1.0 / 255.0) - self.mean) * self.invstd
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
        crops = torch.stack(
            (
                x,
                padded[:, :, 0:32, 2:34],
                padded[:, :, 4:36, 2:34],
                padded[:, :, 2:34, 0:32],
                padded[:, :, 2:34, 4:36],
            ),
            dim=1,
        )
        crops = torch.cat((crops, crops.flip(-1)), dim=1)
        return crops.reshape(-1, 3, 32, 32).contiguous(
            memory_format=torch.channels_last
        )

    def _infer(self, images):
        n = images.shape[0]
        views = self._views(images)
        scores = None
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            for model in self.models:
                logits = model(views).float().reshape(n, 10, -1)
                center = logits[:, 0] + logits[:, 5]
                shifted = logits[:, 1:5].sum(dim=1) + logits[:, 6:10].sum(dim=1)
                prediction = center * 0.25 + shifted * 0.0625
                scores = prediction if scores is None else scores + prediction
        return scores.argmax(dim=1)

    @torch.inference_mode()
    def _prepare_inference(self):
        if self.device.type != "cuda":
            return
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), device=self.device, dtype=torch.uint8
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(4):
                self._infer(self._graph_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self._sync()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._graph_output = self._infer(self._graph_input)
        self._graph = graph
        self._graph.replay()
        self._sync()

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.uint8)
        if X.ndim == 3:
            X = X[None]
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if self._graph is not None:
            host = torch.from_numpy(np.ascontiguousarray(X))
            if n == 1:
                self._graph_input.copy_(host)
                self._graph.replay()
                return self.classes[self._graph_output.cpu().numpy()]
            results = torch.empty(n, dtype=torch.long, device=self.device)
            for start in range(0, n, 512):
                chunk = host[start:start + 512].to(self.device)
                for j in range(len(chunk)):
                    self._graph_input.copy_(chunk[j:j + 1])
                    self._graph.replay()
                    results[start + j:start + j + 1].copy_(self._graph_output)
            return self.classes[results.cpu().numpy()]

        outputs = []
        for i in range(n):
            image = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 1]), device=self.device
            )
            outputs.append(self._infer(image).cpu().numpy())
        return self.classes[np.concatenate(outputs)]
