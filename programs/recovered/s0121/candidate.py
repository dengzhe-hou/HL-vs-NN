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
        s = x.mean((2, 3))
        s = self.fc2(F.silu(self.fc1(s))).sigmoid()
        return x * s[:, :, None, None]


class _Block(nn.Module):
    def __init__(self, channels, drop, se, activation):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = _SE(channels) if se else nn.Identity()
        self.act = activation()
        self.drop = drop

    def forward(self, x):
        r = self.act(self.bn1(self.conv1(x)))
        r = self.se(self.bn2(self.conv2(r)))
        if self.training and self.drop > 0:
            keep = 1.0 - self.drop
            mask = torch.empty(
                (r.shape[0], 1, 1, 1), device=r.device, dtype=r.dtype
            ).bernoulli_(keep)
            r = r * (mask / keep)
        return self.act(x + r)


class _Network(nn.Module):
    def __init__(self, classes, variant):
        super().__init__()
        if variant == 0:
            widths = (128, 256, 512)
            depths = (2, 3, 2)
            stem_depth = 0
            activation = nn.GELU
            max_drop = 0.07
            se = True
        elif variant == 1:
            widths = (128, 256, 512)
            depths = (2, 3, 3)
            stem_depth = 1
            activation = nn.SiLU
            max_drop = 0.09
            se = True
        else:
            widths = (128, 256, 512)
            depths = (3, 3, 2)
            stem_depth = 0
            activation = nn.GELU
            max_drop = 0.08
            se = False

        layers = [
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            activation(),
        ]
        for _ in range(stem_depth):
            layers.append(_Block(64, 0.0, False, activation))

        previous = 64
        index = 0
        total = sum(depths)
        for width, depth in zip(widths, depths):
            layers.extend([
                nn.Conv2d(previous, width, 3, padding=1, bias=False),
                nn.MaxPool2d(2),
                nn.BatchNorm2d(width),
                activation(),
            ])
            for _ in range(depth):
                index += 1
                layers.append(
                    _Block(width, max_drop * index / total, se, activation)
                )
            previous = width

        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(previous, classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

        for module in self.modules():
            if isinstance(module, _Block):
                nn.init.constant_(module.bn2.weight, 0.7)

    def forward(self, x):
        x = self.features(x)
        return self.head(x.mean((2, 3)))


def _policy_table(seed):
    policies = [
        (("invert", .1, 0), ("contrast", .2, 6)),
        (("rotate", .7, 2), ("tx", .3, 9)),
        (("sharp", .8, 1), ("sharp", .9, 3)),
        (("sy", .5, 8), ("ty", .7, 9)),
        (("auto", .5, 0), ("equal", .9, 0)),
        (("sy", .2, 7), ("poster", .3, 7)),
        (("color", .4, 3), ("bright", .6, 7)),
        (("sharp", .3, 9), ("bright", .7, 9)),
        (("equal", .6, 0), ("equal", .5, 0)),
        (("contrast", .6, 7), ("sharp", .6, 5)),
        (("color", .7, 7), ("tx", .5, 8)),
        (("equal", .3, 0), ("auto", .4, 0)),
        (("ty", .4, 3), ("sharp", .2, 6)),
        (("bright", .9, 6), ("color", .2, 8)),
        (("solar", .5, 2), ("invert", 0., 0)),
        (("equal", .2, 0), ("auto", .6, 0)),
        (("equal", .2, 0), ("equal", .6, 0)),
        (("color", .9, 9), ("equal", .6, 0)),
        (("auto", .8, 0), ("solar", .2, 8)),
        (("bright", .1, 3), ("color", .7, 0)),
        (("solar", .4, 5), ("auto", .9, 0)),
        (("ty", .9, 9), ("ty", .7, 9)),
        (("auto", .9, 0), ("equal", .8, 0)),
        (("sharp", .8, 4), ("solar", .2, 8)),
        (("equal", .7, 0), ("invert", .1, 0)),
    ]
    rng = np.random.default_rng(seed)
    size = 16384
    table = np.zeros((size, 14), dtype=np.float32)
    table[:, 0] = 1
    table[:, 4] = 1
    table[:, 7:11] = 1
    table[:, 11] = 256
    table[:, 12] = 1

    for i in range(1, size):
        p = table[i]
        for name, probability, magnitude in policies[rng.integers(len(policies))]:
            if rng.random() >= probability:
                continue
            signed = magnitude / 9.0 * (1 if rng.random() < .5 else -1)
            if name == "rotate":
                angle = signed * math.pi / 6
                p[0] = math.cos(angle)
                p[1] = -math.sin(angle)
                p[3] = math.sin(angle)
                p[4] = math.cos(angle)
            elif name == "tx":
                p[2] += signed * 10
            elif name == "ty":
                p[5] += signed * 10
            elif name == "sy":
                p[3] += signed * .3
            elif name == "auto":
                if p[6] == 0:
                    p[6] = 1
            elif name == "equal":
                p[6] = 2
            elif name == "bright":
                p[7] *= 1 + .9 * signed
            elif name == "color":
                p[8] *= 1 + .9 * signed
            elif name == "contrast":
                p[9] *= 1 + .9 * signed
            elif name == "sharp":
                p[10] *= 1 + .9 * signed
            elif name == "solar":
                p[11] = round(255 * (1 - magnitude / 9.0))
            elif name == "poster":
                p[12] = 2 ** round(4 * magnitude / 9.0)
            elif name == "invert":
                p[13] = 1
    return table


class _Augment:
    def __init__(self, images, seed):
        self.device = images.device
        self.n = len(images)
        self.policy = torch.as_tensor(
            _policy_table(seed), device=self.device
        )
        self.bank = torch.empty(
            (3, self.n, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        self.bank[0].copy_(images)
        bins = torch.arange(256, device=self.device).view(1, 1, 256)
        for start in range(0, self.n, 1024):
            stop = min(self.n, start + 1024)
            x = images[start:stop].reshape(-1, 1024, 3).transpose(1, 2)
            lo = x.amin(2, keepdim=True).float()
            hi = x.amax(2, keepdim=True).float()
            auto = torch.where(
                hi > lo,
                (x.float() - lo) * (255.0 / (hi - lo).clamp_min(1)),
                x.float(),
            )
            self.bank[1, start:stop].copy_(
                auto.round().clamp_(0, 255).byte().transpose(1, 2).reshape(
                    -1, 32, 32, 3
                )
            )
            indices = x.long()
            hist = torch.zeros(
                (len(x), 3, 256), device=self.device, dtype=torch.int32
            )
            hist.scatter_add_(
                2, indices, torch.ones_like(indices, dtype=torch.int32)
            )
            last = torch.where(hist > 0, bins, 0).amax(2, keepdim=True)
            step = (1024 - hist.gather(2, last)) // 255
            cumulative = hist.cumsum(2, dtype=torch.int32) - hist
            lut = (cumulative + step // 2) // step.clamp_min(1)
            lut = torch.where(step > 0, lut, bins).clamp_(0, 255).byte()
            equal = lut.gather(2, indices)
            self.bank[2, start:stop].copy_(
                equal.transpose(1, 2).reshape(-1, 32, 32, 3)
            )

        self.bank = self.bank.view(-1, 3)
        axis = torch.arange(32, device=self.device)
        self.row = axis.view(1, 32, 1)
        self.col = axis.view(1, 1, 32)
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 1, 1, 3) * 255
        self.invstd = 1 / (
            torch.tensor(
                [0.2470, 0.2435, 0.2616], device=self.device
            ).view(1, 1, 1, 3) * 255
        )
        self.luma = torch.tensor(
            [.299, .587, .114], device=self.device
        ).view(1, 1, 1, 3)

    def __call__(self, indices, strength, cutout, use_mix):
        b = len(indices)
        device = self.device
        offsets = torch.randint(9, (2, b, 1, 1), device=device) - 4
        flip = torch.rand((b, 1, 1), device=device) < .5
        rows = self.row + offsets[0]
        cols = torch.where(flip, 31 - self.col, self.col) + offsets[1]
        rows = 31 - (31 - rows.abs()).abs()
        cols = 31 - (31 - cols.abs()).abs()

        if strength > 0:
            choice = torch.randint(len(self.policy), (b,), device=device)
            active = torch.rand(b, device=device) < strength
            p = self.policy[torch.where(active, choice, 0)]
            coeff = p[:, :6].view(b, 6, 1, 1)
            x = cols.float() - 15.5
            y = rows.float() - 15.5
            sx = (coeff[:, 0] * x + coeff[:, 1] * y + coeff[:, 2] + 15.5).round().long()
            sy = (coeff[:, 3] * x + coeff[:, 4] * y + coeff[:, 5] + 15.5).round().long()
            valid = (sx >= 0) & (sx < 32) & (sy >= 0) & (sy < 32)
            source = indices + self.n * p[:, 6].long()
            address = (
                source[:, None, None] * 1024
                + sy.clamp_(0, 31) * 32
                + sx.clamp_(0, 31)
            )
            img = self.bank[address].float()
            img = torch.where(valid[..., None], img, 128.0)
            factors = p[:, 7:].view(b, 7, 1, 1, 1)
            smooth = F.avg_pool2d(
                img.permute(0, 3, 1, 2), 3, stride=1, padding=1,
                count_include_pad=False,
            ).permute(0, 2, 3, 1)
            img = img + (img - smooth) * ((factors[:, 3] - 1) * .7)
            gray = (img * self.luma).sum(3, keepdim=True)
            img = gray + factors[:, 1] * (img - gray)
            center = gray.mean((1, 2), keepdim=True)
            img = (center + factors[:, 2] * (img - center)) * factors[:, 0]
            img = img.clamp_(0, 255)
            img = torch.where(img >= factors[:, 4], 255.0 - img, img)
            img = torch.floor(img / factors[:, 5]) * factors[:, 5]
            img = torch.where(factors[:, 6] > 0, 255.0 - img, img)
        else:
            address = indices[:, None, None] * 1024 + rows * 32 + cols
            img = self.bank[address].float()

        img = (img - self.mean) * self.invstd
        mix_info = None
        if use_mix:
            permutation = torch.randperm(b, device=device)
            side = (torch.rand((b, 1, 1), device=device).sqrt() * 32).round().long()
            centers = torch.randint(32, (2, b, 1, 1), device=device)
            top = centers[0] - side // 2
            left = centers[1] - side // 2
            mask = (
                (self.row >= top) & (self.row < top + side)
                & (self.col >= left) & (self.col < left + side)
            )
            fraction = mask.float().mean((1, 2))
            img = torch.where(mask[..., None], img[permutation], img)
            mix_info = (permutation, fraction)
        elif cutout > 0:
            centers = torch.randint(32, (2, b, 1, 1), device=device)
            top = centers[0] - cutout // 2
            left = centers[1] - cutout // 2
            mask = (
                (self.row >= top) & (self.row < top + cutout)
                & (self.col >= left) & (self.col < left + cutout)
            )
            img.masked_fill_(mask[..., None], 0)

        return img.permute(0, 3, 1, 2), mix_info


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = []
        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self._weights = []

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _train_model(self, augmentation, labels, variant, seed, deadline,
                     target_epochs, initial_epoch_time):
        device = self.device
        cuda = device.type == "cuda"
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed + 7919)
        network = _Network(len(self.classes), variant).to(
            device=device, memory_format=torch.channels_last
        )
        ema = _Network(len(self.classes), variant).to(
            device=device, memory_format=torch.channels_last
        )
        ema.load_state_dict(network.state_dict())
        ema.requires_grad_(False)
        ema.eval()
        network.train()

        decay = []
        no_decay = []
        for parameter in network.parameters():
            if parameter.ndim > 1:
                decay.append(parameter)
            else:
                no_decay.append(parameter)

        batch_size = 256 if cuda else 64
        base_lr = .16 if cuda else .05
        weight_decay = .0005 if variant != 1 else .00045
        optimizer = torch.optim.SGD(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=.9,
            nesterov=True,
            fused=cuda,
        )
        source = [
            value.detach() for value in network.state_dict().values()
            if value.is_floating_point()
        ]
        average = [
            value for value in ema.state_dict().values()
            if value.is_floating_point()
        ]

        count = len(labels)
        steps = (count + batch_size - 1) // batch_size
        epoch_times = []
        estimated_time = initial_epoch_time
        planned = target_epochs
        best_progress = 0.0
        total_steps = 0
        finished = 0
        mix_probability = (.27, .36, .18)[variant]
        smoothing = (.075, .06, .085)[variant]
        cutout_size = (16, 14, 16)[variant]
        warmup = min(7, max(2, target_epochs // 20))
        amp_dtype = torch.bfloat16 if cuda else torch.float32
        if cuda and not torch.cuda.is_bf16_supported():
            amp_dtype = torch.float16
        scaler = torch.amp.GradScaler(
            "cuda", enabled=cuda and amp_dtype == torch.float16
        )

        self._sync()
        for epoch in range(target_epochs):
            epoch_start = time.monotonic()
            remaining = deadline - epoch_start
            if remaining <= 2:
                break

            if len(epoch_times) >= 2:
                recent = epoch_times[-8:]
                estimated_time = float(np.median(recent))
                affordable = max(
                    1, int((remaining - 2) / (estimated_time * 1.025))
                )
                if epoch < 12 or affordable < planned - epoch:
                    planned = min(target_epochs, epoch + affordable)
            elif estimated_time is not None:
                planned = min(
                    target_epochs,
                    epoch + max(1, int(remaining / (estimated_time * 1.04))),
                )

            if epoch >= planned:
                break

            order = torch.randperm(count, device=device)
            regularization_progress = epoch / max(1, planned - 1)
            fade = min(1.0, max(0.0, (1.0 - regularization_progress) / .12))
            strength = (.85 if variant != 1 else .95) * (.25 + .75 * fade)
            cutout = int(round(cutout_size * (.4 + .6 * fade)))
            mix_choices = rng.random(steps) < mix_probability * fade
            interrupted = False

            for step, indices in enumerate(order.split(batch_size)):
                if len(indices) < 2:
                    continue
                if step % 40 == 0 and time.monotonic() >= deadline - 1:
                    interrupted = True
                    break
                position = epoch + step / steps
                if position < warmup:
                    lr = base_lr * (.08 + .92 * position / warmup)
                else:
                    progress = (position - warmup) / max(1, planned - warmup)
                    progress = min(1.0, max(best_progress, progress))
                    best_progress = progress
                    lr = base_lr * (
                        .001 + .999 * .5 * (1 + math.cos(math.pi * progress))
                    )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                inputs, mix_info = augmentation(
                    indices, strength, cutout, bool(mix_choices[step])
                )
                targets = labels[indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=cuda
                ):
                    logits = network(inputs)
                    if mix_info is None:
                        loss = F.cross_entropy(
                            logits, targets, label_smoothing=smoothing
                        )
                    else:
                        permutation, fraction = mix_info
                        log_probs = F.log_softmax(logits.float(), dim=1)
                        a = -log_probs.gather(1, targets[:, None]).squeeze(1)
                        b = -log_probs.gather(
                            1, targets[permutation, None]
                        ).squeeze(1)
                        loss = (
                            (1 - smoothing) * torch.lerp(a, b, fraction)
                            - smoothing * log_probs.mean(1)
                        ).mean()

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_steps += 1

                if total_steps % 4 == 0:
                    update = max(.022, 4.0 / (total_steps + 4))
                    with torch.no_grad():
                        torch._foreach_lerp_(average, source, update)

            self._sync()
            elapsed = time.monotonic() - epoch_start
            if interrupted:
                break
            finished += 1
            if epoch > 0:
                epoch_times.append(elapsed)
            elif estimated_time is None:
                estimated_time = elapsed

            if finished >= planned:
                break

        if total_steps < 4:
            ema.load_state_dict(network.state_dict())

        ema.eval()
        if cuda:
            ema.half()
        epoch_time = (
            float(np.median(epoch_times[-10:]))
            if epoch_times else max(.01, estimated_time or 1.0)
        )
        return ema, finished, epoch_time

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4135.0
        seed = int(seed)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self._graph = None
        self._graph_input = None
        self._graph_output = None
        self.models = []
        self._weights = []
        self.classes, inverse = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        labels = torch.as_tensor(
            inverse.reshape(-1), dtype=torch.long, device=self.device
        )
        augmentation = _Augment(images, seed + 137)
        del images

        epoch_time = None
        for variant in range(3):
            remaining = deadline - time.monotonic()
            if variant == 0:
                target_epochs = 260
                estimate = None
            else:
                estimate = epoch_time * (1.24 if variant == 1 else .85)
                affordable = int((remaining - 8) / (estimate * 1.08))
                if affordable < 115:
                    break
                target_epochs = min(250, affordable)

            model, epochs, epoch_time = self._train_model(
                augmentation, labels, variant, seed + variant * 10007,
                deadline, target_epochs, estimate
            )
            if variant == 0 or epochs >= 85:
                self.models.append(model)
                self._weights.append(
                    1.0 if variant == 0 else min(1.0, epochs / 210.0)
                )
            else:
                del model
                break
            if time.monotonic() >= deadline - 10:
                break

        del augmentation, labels
        self._weights = [
            weight / sum(self._weights) for weight in self._weights
        ]
        self._mean = torch.tensor(
            [.4914, .4822, .4465], device=self.device
        ).view(1, 1, 1, 3) * 255
        self._invstd = 1 / (
            torch.tensor(
                [.2470, .2435, .2616], device=self.device
            ).view(1, 1, 1, 3) * 255
        )
        self._tta_weights = torch.tensor(
            [.275, .275, .05625, .05625, .05625,
             .05625, .05625, .05625, .05625, .05625],
            dtype=torch.float32, device=self.device,
        ).view(10, 1, 1)

        if cuda:
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def _infer(self, images):
        x = (images.float() - self._mean) * self._invstd
        x = x.permute(0, 3, 1, 2)
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        views = [
            x,
            x.flip(3),
        ]
        for top, left in ((0, 1), (2, 1), (1, 0), (1, 2)):
            translated = padded[:, :, top:top + 32, left:left + 32]
            views.extend((translated, translated.flip(3)))
        augmented = torch.cat(views, dim=0).contiguous(
            memory_format=torch.channels_last
        )
        if self.device.type == "cuda":
            augmented = augmented.half()
        combined = None
        for model, weight in zip(self.models, self._weights):
            logits = model(augmented).float().reshape(
                10, images.shape[0], len(self.classes)
            )
            logits = (logits * self._tta_weights).sum(0)
            logits = logits * weight
            combined = logits if combined is None else combined + logits
        return combined.argmax(1)

    @torch.inference_mode()
    def _prepare_graph(self):
        self._graph_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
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
        array = np.asarray(X, dtype=np.uint8)
        if array.ndim == 3:
            array = array[None]
        if len(array) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self._graph is not None and len(array) == 1:
            self._graph_input.copy_(
                torch.from_numpy(np.ascontiguousarray(array))
            )
            self._graph.replay()
            return self.classes[self._graph_output.cpu().numpy()]

        predictions = []
        for start in range(0, len(array), 64):
            batch = torch.as_tensor(
                np.ascontiguousarray(array[start:start + 64]),
                device=self.device,
                dtype=torch.uint8,
            )
            predictions.append(self._infer(batch))
        return self.classes[torch.cat(predictions).cpu().numpy()]
