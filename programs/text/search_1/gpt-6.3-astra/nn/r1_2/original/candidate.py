import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer


_LENGTH = 80
_SUBWORDS = 12
_INFER_BATCH = 64

_TRANSLATE = str.maketrans({
    **{c: " " for c in "!\"#&'()*+,-./:;<=>?@[\\]^_`{|}~\t\n\r"},
    **{c: "0" for c in "0123456789"},
    "$": " dollar ",
    "%": " percent ",
    "£": " pound ",
    "€": " euro ",
    "’": " ",
    "‘": " ",
    "“": " ",
    "”": " ",
    "–": " ",
    "—": " ",
    "…": " ",
    "\xa0": " ",
})


def _tokenize(text):
    s = str(text)
    for a, b in (
        ("&amp;", " and "),
        ("&quot;", " "),
        ("&#39;", "'"),
        ("#39;", "'"),
        ("&lt;", " "),
        ("&gt;", " "),
        ("&apos;", "'"),
        ("U.S.", "US"),
        ("U.K.", "UK"),
        ("u.s.", "us"),
        ("u.k.", "uk"),
        ("U.N.", "UN"),
        ("U.S.A.", "USA"),
    ):
        s = s.replace(a, b)
    words = s.translate(_TRANSLATE).split()
    if not words:
        words = ["unknown"]
    return words


def _case(word):
    if word.isdigit():
        return 4
    if word.isupper():
        return 3
    if word[0].isupper():
        return 2
    return 1


def _pieces(word):
    w = "^" + word + "$"
    if len(word) <= 2:
        return (w,)
    parts = [w[:4], w[-4:], w[:5], w[-5:]]
    n = len(w) - 2
    if n <= 8:
        parts.extend(w[i:i + 3] for i in range(n))
    else:
        parts.extend(w[(i * (n - 1)) // 7:(i * (n - 1)) // 7 + 3]
                     for i in range(8))
    return tuple(dict.fromkeys(parts))


class _SparseFeatures:
    def __init__(self):
        self.word = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.97,
            max_features=650000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
        )
        self.char = CountVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=False,
            binary=True,
            min_df=2,
            max_features=240000,
            dtype=np.float32,
        )
        self.char_tfidf = TfidfTransformer(
            sublinear_tf=True, norm="l2"
        )

    def _characters(self, texts, fit):
        vocab = {}
        indices = []
        indptr = [0]
        data = []
        for text in texts:
            counts = Counter(text.split())
            for w, c in counts.items():
                j = vocab.setdefault(w, len(vocab))
                indices.append(j)
                data.append(c)
            indptr.append(len(indices))
        bow = sp.csr_matrix(
            (np.asarray(data, dtype=np.float32),
             np.asarray(indices, dtype=np.int32),
             np.asarray(indptr, dtype=np.int32)),
            shape=(len(texts), len(vocab)),
        )
        del indices, indptr, data
        words = list(vocab)
        if fit:
            table = self.char.fit_transform(words)
        else:
            table = self.char.transform(words)
        x = (bow @ table).tocsr()
        x.sort_indices()
        if fit:
            return self.char_tfidf.fit_transform(x)
        return self.char_tfidf.transform(x)

    def transform(self, texts, fit=False):
        if fit:
            a = self.word.fit_transform(texts)
        else:
            a = self.word.transform(texts)
        b = self._characters(texts, fit)
        a.data *= np.float32(0.83)
        b.data *= np.float32(0.557763)
        x = sp.hstack((a, b), format="csr", dtype=np.float32)
        x.sort_indices()
        return x


def _cuda_sparse(x, device):
    x = x.tocsr()
    x.sort_indices()
    return torch.sparse_csr_tensor(
        torch.as_tensor(x.indptr, dtype=torch.int32, device=device),
        torch.as_tensor(x.indices, dtype=torch.int32, device=device),
        torch.as_tensor(x.data, dtype=torch.float32, device=device),
        size=x.shape,
        device=device,
    )


class _LinearNetwork(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, 4))

    def forward(self, x):
        return torch.sparse.mm(x, self.weight) - 0.55


def _fit_linear(x, y, device, deadline):
    a = _cuda_sparse(x, device)
    at = _cuda_sparse(x.transpose().tocsr(), device)
    target = F.one_hot(y, 4).float().mul_(2).sub_(1)
    net = _LinearNetwork(x.shape[1]).to(device)
    optimizer = torch.optim.LBFGS(
        net.parameters(),
        lr=1.0,
        max_iter=12,
        history_size=12,
        tolerance_grad=1e-6,
        tolerance_change=1e-8,
    )
    strength = 2.0

    @torch.no_grad()
    def closure():
        scores = net(a)
        violation = (1.0 - target * scores).clamp_min_(0)
        loss = 0.5 * net.weight.square().sum()
        loss = loss + strength * violation.square().sum()
        grad = torch.sparse.mm(at, violation * target)
        grad.mul_(-2.0 * strength).add_(net.weight)
        net.weight.grad = grad
        return loss

    for _ in range(9):
        optimizer.step(closure)
        if time.monotonic() >= deadline:
            break
    return net.weight.detach().cpu().numpy().copy()


class _ContextNetwork(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.input = nn.Embedding(size, dim, padding_idx=0)
        self.output = nn.Embedding(size, dim, padding_idx=0)
        nn.init.normal_(self.input.weight, std=0.045)
        nn.init.zeros_(self.output.weight)
        with torch.no_grad():
            self.input.weight[0].zero_()

    def forward(self, center, positive, negative):
        h = self.input(center)
        p = self.output(positive)
        n = self.output(negative)
        pos_score = torch.bmm(p, h.unsqueeze(-1)).squeeze(-1)
        neg_score = torch.bmm(n, h.unsqueeze(-1)).squeeze(-1)
        mask = positive.ne(0)
        pos_loss = (F.softplus(-pos_score) * mask).sum(1)
        pos_loss = pos_loss / mask.sum(1).clamp_min(1)
        neg_loss = F.softplus(neg_score).mean(1)
        return (pos_loss + 5.0 * neg_loss).sum()


def _learn_context(ids, size, device, deadline):
    dim = 128
    net = _ContextNetwork(size, dim).to(device)
    optimizer = torch.optim.Adagrad(
        net.parameters(), lr=0.105, initial_accumulator_value=0.1
    )
    freq = torch.bincount(ids.flatten(), minlength=size).float()
    freq[:2] = 0
    distribution = freq.pow(0.75)
    if float(distribution.sum()) == 0:
        return torch.zeros(size, dim, device=device)
    negative_pool = torch.multinomial(
        distribution, 1048576, replacement=True
    )
    probability = freq / freq.sum()
    keep = (0.00015 / probability.clamp_min(1e-12)).sqrt()
    keep = (keep + keep.square()).clamp_max_(1.0)
    keep[:2] = 0
    offsets = torch.tensor(
        [-4, -3, -2, -1, 1, 2, 3, 4],
        device=device, dtype=torch.long
    )
    rows = torch.arange(len(ids), device=device).unsqueeze(1).expand_as(ids)
    batch = 4096 if device.type == "cuda" else 1024
    epochs = 12 if device.type == "cuda" else 2
    for epoch in range(epochs):
        select = torch.rand(ids.shape, device=device) < keep[ids]
        words = ids[select]
        doc = rows[select]
        count = len(words)
        if count < 2:
            break
        order = torch.randperm(count, device=device)
        optimizer.param_groups[0]["lr"] = 0.105 * (
            1.0 - 0.65 * epoch / epochs
        )
        for step, ix in enumerate(order.split(batch)):
            neighbors = ix[:, None] + offsets[None, :]
            neighbors.clamp_(0, count - 1)
            same = doc[neighbors].eq(doc[ix, None])
            same &= neighbors.ne(ix[:, None])
            positive = words[neighbors].masked_fill(~same, 0)
            negative = negative_pool[torch.randint(
                len(negative_pool), (len(ix), 12), device=device
            )]
            optimizer.zero_grad(set_to_none=True)
            loss = net(words[ix], positive, negative)
            loss.backward()
            optimizer.step()
            if step % 100 == 0 and time.monotonic() >= deadline:
                break
        if time.monotonic() >= deadline:
            break
    with torch.no_grad():
        a = net.input.weight.detach()
        b = net.output.weight.detach()
        a = F.normalize(a, dim=1)
        b = F.normalize(b, dim=1)
        h = a + 0.65 * b
        h = h - h[2:].mean(0, keepdim=True) if size > 2 else h
        h = F.normalize(h, dim=1) * math.sqrt(dim)
        h[:2].zero_()
        return h.contiguous()


class _ConvBlock(nn.Module):
    def __init__(self, width, kernel, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width, width * 2, kernel,
            padding=(kernel // 2) * dilation,
            dilation=dilation,
        )
        self.out = nn.Linear(width, width)
        self.drop = nn.Dropout(0.15)

    def forward(self, x, valid):
        h = self.norm(x) * valid
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        a, b = h.chunk(2, dim=-1)
        h = F.gelu(a) * torch.sigmoid(b)
        return (x + self.drop(self.out(h))) * valid


class _NewsNetwork(nn.Module):
    def __init__(self, nwords, npieces, kind):
        super().__init__()
        self.kind = kind
        self.word = nn.Embedding(nwords, 128, padding_idx=0)
        self.piece = nn.EmbeddingBag(
            npieces, 64, mode="sum", padding_idx=0
        )
        self.case = nn.Embedding(5, 8, padding_idx=0)
        self.position = nn.Embedding(_LENGTH, 8)
        self.register_buffer("positions", torch.arange(_LENGTH))
        self.word_drop = nn.Dropout(0.22)
        self.context_drop = nn.Dropout(0.18)
        self.piece_drop = nn.Dropout(0.20)
        width = 192
        self.project = nn.Sequential(
            nn.Linear(336, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.14),
        )
        if kind == 0:
            self.blocks = nn.ModuleList([
                _ConvBlock(width, 3, 1),
                _ConvBlock(width, 3, 1),
                _ConvBlock(width, 3, 2),
            ])
        elif kind == 1:
            self.rnn = nn.GRU(
                width, width // 2,
                batch_first=True, bidirectional=True
            )
            self.rnn_out = nn.Linear(width, width)
            self.rnn_drop = nn.Dropout(0.18)
        else:
            self.blocks = nn.ModuleList([
                nn.TransformerEncoderLayer(
                    width, 4, 384, dropout=0.16,
                    activation="gelu", batch_first=True,
                    norm_first=True,
                )
                for _ in range(2)
            ])
            self.positional = nn.Parameter(
                torch.randn(1, _LENGTH, width) * 0.035
            )
        self.norm = nn.LayerNorm(width)
        self.attention = nn.Sequential(
            nn.Linear(width, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(width * 3),
            nn.Dropout(0.32),
            nn.Linear(width * 3, 192),
            nn.GELU(),
            nn.Dropout(0.24),
            nn.Linear(192, 4),
        )
        nn.init.normal_(self.word.weight, std=0.28)
        nn.init.normal_(self.piece.weight, std=0.23)
        nn.init.normal_(self.case.weight, std=0.18)
        nn.init.normal_(self.position.weight, std=0.12)
        with torch.no_grad():
            self.word.weight[0].zero_()
            self.piece.weight[0].zero_()
            self.case.weight[0].zero_()

    def forward(self, x, pieces, context):
        ids, surface, casing = x.unbind(-1)
        pad = ids.eq(0)
        valid = (~pad).unsqueeze(-1)
        if self.training:
            drop = torch.rand(ids.shape, device=ids.device) < 0.08
            dropped = ids.masked_fill(drop & ~pad, 1)
        else:
            dropped = ids
        w = self.word_drop(self.word(dropped))
        c = self.context_drop(F.embedding(ids, context))
        pids = pieces[surface].reshape(-1, _SUBWORDS)
        p = self.piece(pids)
        denom = pids.ne(0).sum(1, keepdim=True).clamp_min(1).sqrt()
        p = self.piece_drop(p / denom)
        p = p.reshape(ids.shape[0], ids.shape[1], -1)
        case = self.case(casing)
        pos = self.position(self.positions[:ids.shape[1]])
        pos = pos.unsqueeze(0).expand(ids.shape[0], -1, -1)
        h = torch.cat((w, c * 0.35, p, case, pos), dim=-1)
        h = self.project(h) * valid
        if self.kind == 0:
            for block in self.blocks:
                h = block(h, valid)
        elif self.kind == 1:
            r, _ = self.rnn(h)
            h = h + self.rnn_drop(self.rnn_out(r))
        else:
            h = h + self.positional[:, :h.shape[1]]
            for block in self.blocks:
                h = block(h, src_key_padding_mask=pad)
        h = self.norm(h)
        count = valid.sum(1).clamp_min(1)
        mean = (h * valid).sum(1) / count
        maximum = h.masked_fill(~valid, -1e4).amax(1)
        att = self.attention(h).squeeze(-1).masked_fill(pad, -1e4)
        att = torch.softmax(att.float(), dim=1).to(h.dtype)
        pooled = torch.bmm(att.unsqueeze(1), h).squeeze(1)
        return self.head(torch.cat((mean, maximum, pooled), dim=-1))


def _calibrate(logits, labels):
    z = torch.as_tensor(np.stack(logits, axis=1), dtype=torch.float64)
    z = z - z.mean(2, keepdim=True)
    scales = z.square().mean((0, 2)).sqrt().clamp_min(1e-5)
    z = z / scales[None, :, None]
    labels = torch.as_tensor(labels, dtype=torch.long)
    raw = torch.zeros(z.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [raw, bias], lr=0.8, max_iter=85,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        weights = F.softplus(raw)
        pred = (z * weights[None, :, None]).sum(1) + bias
        loss = F.cross_entropy(pred, labels)
        loss = loss + 0.00045 * weights.square().sum()
        loss = loss + 0.003 * bias.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        weights = (F.softplus(raw) / scales).numpy()
        return weights, bias.numpy().copy()


class Classifier:
    def __init__(self):
        self.models = []

    def _make_dictionary(self, tokens):
        counts = Counter()
        for words in tokens:
            counts.update(w.lower() for w in words)
        self.vocab = {
            w: i + 2
            for i, (w, count) in enumerate(
                (item for item in counts.most_common(120000)
                 if item[1] >= 2)
            )
        }
        pc = Counter()
        for w in counts:
            pc.update(_pieces(w))
        self.piece_vocab = {
            p: i + 1
            for i, (p, count) in enumerate(
                (item for item in pc.most_common(85000)
                 if item[1] >= 2)
            )
        }

    def _encode(self, tokens):
        surfaces = {}
        x = np.zeros((len(tokens), _LENGTH, 3), dtype=np.int64)
        for i, words in enumerate(tokens):
            for j, word in enumerate(words[:_LENGTH]):
                w = word.lower()
                s = surfaces.setdefault(w, len(surfaces) + 1)
                x[i, j, 0] = self.vocab.get(w, 1)
                x[i, j, 1] = s
                x[i, j, 2] = _case(word)
        pieces = np.zeros(
            (len(surfaces) + 1, _SUBWORDS), dtype=np.int64
        )
        for word, i in surfaces.items():
            for j, p in enumerate(_pieces(word)):
                pieces[i, j] = self.piece_vocab.get(p, 0)
        return (
            torch.as_tensor(x, device=self.device),
            torch.as_tensor(pieces, device=self.device),
        )

    def _new_model(self, kind):
        return _NewsNetwork(
            len(self.vocab) + 2,
            len(self.piece_vocab) + 1,
            kind,
        ).to(self.device)

    @torch.inference_mode()
    def _network_logits(self, model, x, pieces):
        model.eval()
        result = []
        for part in x.split(_INFER_BATCH):
            n = len(part)
            if n < _INFER_BATCH:
                filler = part[:1].expand(_INFER_BATCH - n, -1, -1)
                part = torch.cat((part, filler), dim=0)
            logits = model(part, pieces, self.context)
            result.append(logits[:n].float())
        return torch.cat(result, dim=0).cpu().numpy()

    def _train_network(self, kind, x, pieces, y, indices, validation,
                       deadline, epochs=8):
        net = self._new_model(kind)
        embedding_params = [
            net.word.weight,
            net.piece.weight,
            net.case.weight,
            net.position.weight,
        ]
        embedding_ids = {id(p) for p in embedding_params}
        other = [p for p in net.parameters() if id(p) not in embedding_ids]
        opt = torch.optim.AdamW(
            [
                {"params": embedding_params, "lr": 0.0048,
                 "weight_decay": 0.006},
                {"params": other, "lr": 0.0017,
                 "weight_decay": 0.025},
            ],
            betas=(0.9, 0.98),
            eps=1e-8,
            fused=self.device.type == "cuda",
        )
        batch = 256 if self.device.type == "cuda" else 96
        steps_per_epoch = math.ceil(len(indices) / batch)
        total = max(1, steps_per_epoch * epochs)
        warm = max(1, int(0.45 * steps_per_epoch))
        snapshots = []
        early = min(3, epochs)
        stopped = False
        for epoch in range(epochs):
            net.train()
            order = indices[torch.randperm(len(indices), device=self.device)]
            for j, idx in enumerate(order.split(batch)):
                t = epoch * steps_per_epoch + j
                if t < warm:
                    factor = 0.12 + 0.88 * (t + 1) / warm
                else:
                    progress = (t - warm) / max(1, total - warm)
                    factor = 0.10 + 0.90 * (
                        0.5 + 0.5 * math.cos(math.pi * progress)
                    )
                opt.param_groups[0]["lr"] = factor * 0.0048
                opt.param_groups[1]["lr"] = factor * (
                    0.00135 if kind == 2 else 0.0017
                )
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda" and kind != 1,
                ):
                    output = net(x[idx], pieces, self.context)
                    loss = F.cross_entropy(
                        output.float(), y[idx], label_smoothing=0.025
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                if j % 80 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break
            if epoch + 1 in (early, epochs) or stopped:
                net.eval()
                if validation is not None:
                    result = self._network_logits(
                        net, x[validation], pieces
                    )
                elif epoch + 1 == epochs or stopped:
                    result = net
                else:
                    result = self._new_model(kind)
                    result.load_state_dict(net.state_dict())
                    result.eval()
                snapshots.append(result)
            if stopped:
                break
        return snapshots

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.cuda.set_per_process_memory_fraction(0.89)
        self.models = []
        self.bias = np.zeros(4, dtype=np.float64)
        tokens = [_tokenize(t) for t in X_train]
        texts = [" ".join(w.lower() for w in words) for words in tokens]
        self._make_dictionary(tokens)
        x, pieces = self._encode(tokens)
        del tokens
        y_np = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
        n = len(y)
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(n)
        nv = min(8000, max(1, n // 12))
        val_np = perm[:nv]
        train_np = perm[nv:]
        val = torch.as_tensor(val_np, device=self.device)
        train = torch.as_tensor(train_np, device=self.device)
        full = torch.arange(n, device=self.device)

        self.sparse = _SparseFeatures()
        sx = self.sparse.transform(texts, fit=True)
        del texts
        self.linear = _fit_linear(
            sx, y, self.device, min(deadline, start + 490.0)
        )
        self.linear_weight = 1.0
        if time.monotonic() >= deadline - 100:
            return self

        self.context = _learn_context(
            x[:, :, 0].contiguous(),
            len(self.vocab) + 2,
            self.device,
            min(deadline - 100, time.monotonic() + 610.0),
        )
        validation_logits = []
        keys = []
        if len(train_np) > 0 and time.monotonic() < deadline - 180:
            valid_linear = _fit_linear(
                sx[train_np], y[train], self.device,
                min(deadline - 120, time.monotonic() + 270.0),
            )
            validation_logits.append(
                np.asarray(sx[val_np] @ valid_linear) - 0.55
            )
            keys.append((-1, 0))
            del valid_linear
        del sx
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        kinds = (0, 1, 2)
        measured = {}
        if validation_logits:
            calibration_deadline = min(
                deadline - 180,
                time.monotonic() + (deadline - time.monotonic()) * 0.31,
            )
            for kind in kinds:
                if time.monotonic() >= calibration_deadline - 15:
                    break
                before = time.monotonic()
                outputs = self._train_network(
                    kind, x, pieces, y, train, val,
                    calibration_deadline,
                )
                measured[kind] = time.monotonic() - before
                for stage, output in enumerate(outputs):
                    validation_logits.append(output)
                    keys.append((kind, stage))
                if len(outputs) < 2:
                    break

        calibrated = {}
        if len(validation_logits) > 1:
            coefs, self.bias = _calibrate(
                validation_logits, y_np[val_np]
            )
            calibrated = dict(zip(keys, coefs.tolist()))
            self.linear_weight = calibrated[(-1, 0)]
        else:
            self.linear_weight = 2.0
        del validation_logits
        collected = {}
        rounds = 3 if self.device.type == "cuda" else 1
        for repeat in range(rounds):
            for kind in kinds:
                now = time.monotonic()
                estimate = measured.get(kind, 35.0) * 1.10
                if now + max(15.0, estimate) >= deadline:
                    continue
                before = time.monotonic()
                outputs = self._train_network(
                    kind, x, pieces, y, full, None, deadline
                )
                measured[kind] = time.monotonic() - before
                for stage, model in enumerate(outputs):
                    model.eval()
                    model.requires_grad_(False)
                    collected.setdefault((kind, stage), []).append(model)
                if time.monotonic() >= deadline:
                    break
            if time.monotonic() >= deadline:
                break

        for key, models in collected.items():
            if key in calibrated:
                weight = calibrated[key]
            elif calibrated:
                learned = [
                    v for k, v in calibrated.items() if k[0] != -1
                ]
                weight = float(np.mean(learned)) if learned else 0.15
            else:
                weight = 0.22 if key[1] == 0 else 0.18
            for model in models:
                self.models.append((model, weight / len(models)))
        if not self.models:
            self.linear_weight = 1.0
            self.bias = np.zeros(4, dtype=np.float64)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        answers = []
        for start in range(0, len(X), 2048):
            tokens = [_tokenize(t) for t in X[start:start + 2048]]
            texts = [" ".join(w.lower() for w in words) for words in tokens]
            sx = self.sparse.transform(texts)
            scores = np.asarray(sx @ self.linear, dtype=np.float64)
            scores -= 0.55
            scores *= self.linear_weight
            scores += self.bias
            if self.models:
                x, pieces = self._encode(tokens)
                for model, weight in self.models:
                    logits = self._network_logits(model, x, pieces)
                    scores += logits.astype(np.float64) * weight
            answers.append(np.argmax(scores, axis=1).astype(np.int64))
        return np.concatenate(answers)
