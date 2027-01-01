import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class Classifier:
    def __init__(self):
        self.net = None

    def _augment(self, images):
        n = images.shape[0]
        x = images.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (2, n, 1, 1), device=self.device)
        rows = offsets[0] + self.axis.view(1, 32, 1)
        flipped = torch.rand(n, 1, 1, device=self.device) < 0.5
        cols = offsets[1] + torch.where(
            flipped, 31 - self.axis.view(1, 1, 32),
            self.axis.view(1, 1, 32)
        )
        index = torch.arange(n, device=self.device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[index, rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        x = (x - self.mean) / self.std

        centers = torch.randint(0, 32, (2, n, 1, 1), device=self.device)
        apply = torch.rand(n, 1, 1, device=self.device) < 0.35
        mask = (
            (torch.abs(self.axis.view(1, 32, 1) - centers[0]) < 4)
            & (torch.abs(self.axis.view(1, 1, 32) - centers[1]) < 4)
            & apply
        )
        return x.masked_fill_(mask.unsqueeze(1), 0.0)

    @staticmethod
    def _fuse_batchnorm(module):
        for child in list(module.children()):
            Classifier._fuse_batchnorm(child)
        for conv_name, bn_name in (
            ("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3")
        ):
            conv = module._modules.get(conv_name)
            bn = module._modules.get(bn_name)
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                module._modules[conv_name] = nn.utils.fuse_conv_bn_eval(conv, bn)
                module._modules[bn_name] = nn.Identity()
        if isinstance(module, nn.Sequential):
            for j in range(len(module) - 1):
                if isinstance(module[j], nn.Conv2d) and isinstance(
                    module[j + 1], nn.BatchNorm2d
                ):
                    module[j] = nn.utils.fuse_conv_bn_eval(
                        module[j], module[j + 1]
                    )
                    module[j + 1] = nn.Identity()

    def fit(self, X_train, y_train, seed):
        started = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.cuda = self.device.type == "cuda"

        if self.cuda:
            torch.cuda.manual_seed_all(int(seed))
            total = torch.cuda.get_device_properties(self.device).total_memory
            reserve = max(4 * 1024 ** 3, int(0.10 * total))
            fraction = max(0.1, (total - reserve) / total - 0.015)
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must contain at least one image.")
        self.constant = len(self.classes) == 1
        if self.constant:
            return self

        images = torch.as_tensor(
            np.ascontiguousarray(X_train), dtype=torch.uint8, device=self.device
        )
        targets = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        self.mean = torch.tensor(
            [0.4914, 0.4822, 0.4465], device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.2470, 0.2435, 0.2616], device=self.device
        ).view(1, 3, 1, 1)
        self.axis = torch.arange(32, device=self.device)

        def make_model():
            model = resnet18(
                weights=None, num_classes=len(self.classes), zero_init_residual=True
            )
            model.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            nn.init.kaiming_normal_(
                model.conv1.weight, mode="fan_out", nonlinearity="relu"
            )
            model.maxpool = nn.Identity()
            return model.to(
                device=self.device, memory_format=torch.channels_last
            )

        model = make_model().train()
        ema = make_model().eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

        parameters = list(model.parameters())
        ema_parameters = list(ema.parameters())
        buffers = list(model.buffers())
        ema_buffers = list(ema.buffers())
        float_buffers = [
            b for b in buffers if b.is_floating_point()
        ]
        ema_float_buffers = [
            b for b in ema_buffers if b.is_floating_point()
        ]
        integer_buffers = [
            (a, b) for a, b in zip(ema_buffers, buffers)
            if not b.is_floating_point()
        ]

        decay_parameters = [p for p in parameters if p.ndim > 1]
        other_parameters = [p for p in parameters if p.ndim <= 1]
        batch_size = 256 if self.cuda else 128
        base_lr = 0.2 * batch_size / 256
        optimizer = torch.optim.SGD(
            [
                {"params": decay_parameters, "weight_decay": 5e-4},
                {"params": other_parameters, "weight_decay": 0.0},
            ],
            lr=base_lr,
            momentum=0.9,
            nesterov=True,
            foreach=True,
        )

        train_deadline = started + 4020.0
        planned_epochs = 300
        steps_per_epoch = math.ceil(n / batch_size)
        epoch_times = []
        step = 0
        stopped = False

        for epoch in range(planned_epochs):
            epoch_started = time.monotonic()
            if epoch_started >= train_deadline - 3.0:
                break
            order = torch.randperm(n, device=self.device)

            for batch_number, indices in enumerate(order.split(batch_size)):
                now = time.monotonic()
                if now >= train_deadline - 3.0:
                    stopped = True
                    break

                fractional_epoch = epoch + batch_number / steps_per_epoch
                progress = max(
                    fractional_epoch / planned_epochs,
                    (now - started) / 4020.0,
                )
                progress = min(1.0, progress)
                warmup = min(1.0, (fractional_epoch + 0.1) / 5.0)
                lr = base_lr * warmup * (
                    0.001 + 0.999 * 0.5 * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = self._augment(images[indices])
                y = targets[indices]
                mixed_y = y
                lam = 1.0
                choice = rng.random()

                if progress < 0.88 and choice < 0.7 and len(indices) > 1:
                    permutation = torch.randperm(len(indices), device=self.device)
                    mixed_y = y[permutation]
                    if choice < 0.5:
                        lam = float(rng.beta(1.0, 1.0))
                        side = int(32 * math.sqrt(1.0 - lam))
                        cx, cy = rng.integers(0, 32, size=2)
                        x1 = max(0, int(cx) - side // 2)
                        x2 = min(32, int(cx) + (side + 1) // 2)
                        y1 = max(0, int(cy) - side // 2)
                        y2 = min(32, int(cy) + (side + 1) // 2)
                        x[:, :, y1:y2, x1:x2] = x[
                            permutation, :, y1:y2, x1:x2
                        ]
                        lam = 1.0 - (x2 - x1) * (y2 - y1) / 1024.0
                    else:
                        lam = float(rng.beta(0.2, 0.2))
                        x = x.mul(lam).add_(x[permutation], alpha=1.0 - lam)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.cuda,
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.05)
                    if lam < 1.0:
                        loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                            logits, mixed_y, label_smoothing=0.05
                        )
                loss.backward()
                optimizer.step()
                step += 1

                with torch.no_grad():
                    decay = min(0.999, (1.0 + step) / (10.0 + step))
                    torch._foreach_lerp_(
                        ema_parameters, parameters, 1.0 - decay
                    )
                    torch._foreach_lerp_(
                        ema_float_buffers, float_buffers, 1.0 - decay
                    )
                    for destination, source in integer_buffers:
                        destination.copy_(source)

            if self.cuda:
                torch.cuda.synchronize()
            epoch_times.append(time.monotonic() - epoch_started)

            if stopped:
                break
            if epoch == 4:
                seconds_per_epoch = float(np.mean(epoch_times[1:]))
                available = max(0.0, train_deadline - time.monotonic())
                additional = int(0.95 * available / max(seconds_per_epoch, 0.001))
                planned_epochs = min(300, max(epoch + 2, epoch + 1 + additional))
            if epoch + 1 >= planned_epochs:
                break

        ema.eval()
        self._fuse_batchnorm(ema)
        self.inference_dtype = torch.float16 if self.cuda else torch.float32
        ema = ema.to(dtype=self.inference_dtype)
        self.inference_mean = self.mean.to(dtype=self.inference_dtype)
        self.inference_std = self.std.to(dtype=self.inference_dtype)

        del optimizer, model, parameters, ema_parameters
        del buffers, ema_buffers, float_buffers, ema_float_buffers
        del integer_buffers, decay_parameters, other_parameters
        del images, targets

        if self.cuda:
            torch.backends.cudnn.benchmark = False

        example = torch.zeros(
            2, 3, 32, 32, device=self.device, dtype=self.inference_dtype
        ).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            self.net = torch.jit.freeze(
                torch.jit.trace(ema, example, check_trace=False).eval()
            )
            for _ in range(3):
                self.net(example)
            if self.cuda:
                torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.constant:
            return np.full(n, self.classes[0], dtype=self.classes.dtype)

        predictions = np.empty(n, dtype=np.int64)
        for start in range(0, n, 128):
            stop = min(start + 128, n)
            x = torch.as_tensor(
                np.ascontiguousarray(images[start:stop]),
                device=self.device,
                dtype=torch.uint8,
            )
            x = x.permute(0, 3, 1, 2).to(dtype=self.inference_dtype)
            x = x.mul_(1.0 / 255.0)
            x = (x - self.inference_mean) / self.inference_std
            augmented = torch.cat((x, x.flip(-1)), dim=0)
            augmented = augmented.contiguous(memory_format=torch.channels_last)
            logits = self.net(augmented).float()
            count = stop - start
            averaged = logits[:count] + logits[count:]
            predictions[start:stop] = averaged.argmax(dim=1).cpu().numpy()
        return self.classes[predictions]
