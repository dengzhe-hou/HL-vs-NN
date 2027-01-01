import math
import time
from collections import Counter

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer


_LENGTH = 88
_SUBWORDS = 14
_INFER_BATCH = 32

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

_DIGITS = str.maketrans({c: "0" for c in "0123456789"})

_PUNCT = "!\"#&'()*+,-./:;<=>?@[\\]^_`{|}~$%£€’‘“”–—…"

_RAW_TRANSLATE = str.maketrans({
    **{c: " " + c + " " for c in _PUNCT},
    **{c: "0" for c in "0123456789"},
})

_REPLACEMENTS = (
    ("&amp;", " and "),
    ("&quot;", " "),
    ("&#39;", "'"),
    ("#39;", "'"),
    ("&lt;", " "),
    ("&gt;", " "),
    ("&apos;", "'"),
    ("U.S.A.", "USA"),
    ("U.S.", "US"),
    ("U.K.", "UK"),
    ("u.s.", "us"),
    ("u.k.", "uk"),
    ("U.N.", "UN"),
)


def _clean(text):
    s = str(text)
    for a, b in _REPLACEMENTS:
        s = s.replace(a, b)
    return s


def _tokenize(text):
    return _clean(text).translate(_TRANSLATE).split() or ["unknown"]


def _raw_tokens(text):
    return _clean(text).translate(_RAW_TRANSLATE).split() or ["unknown"]


def _case(word):
    if word in _PUNCT and len(word) == 1:
        return 5
    if word.isdigit():
        return 4
    if word.isupper():
        return 3
    if word[0].isupper():
        return 2
    return 1


def _pieces(word):
    w = "^" + word + "$"
    n = len(word)
    if n <= 2:
        return (w,)
    parts = [w[:4], w[-4:], w[:5], w[-5:], w[:3], w[-3:]]
    if n <= 8:
        parts.extend(w[i:i + 3] for i in range(n))
    else:
        parts.extend(
            w[(i * (n - 1)) // 7:(i * (n - 1)) // 7 + 3]
            for i in range(8)
        )
    return tuple(dict.fromkeys(parts))


def _surface_text(text):
    return " ".join(str(text).translate(_DIGITS).split())


def _style_text(text):
    words = _raw_tokens(text)
    out = []
    shapes = []
    for i, w in enumerate(words):
        case = _case(w)
        if case == 5:
            token = w
            shape = w
        elif case == 4:
            token = w[:8]
            shape = "D" + str(min(6, len(w)))
        elif case == 3:
            token = w
            shape = "A"
        elif case == 2:
            token = w
            shape = "T"
        else:
            token = w.lower()
            shape = "l"
        out.append(token)
        shapes.append(shape)
    features = []
    for i, shape in enumerate(shapes):
        if i < 18:
            features.append("P" + str(i) + "_" + shape)
        if i >= 2 and (
            shape not in ("l", "T") or shapes[i - 1] not in ("l", "T")
        ):
            features.append("S" + "".join(shapes[i - 2:i + 1]))
        if i < 15 and (
            shape == "(" or shape == ")" or shape == "-" or shape == ":"
        ):
            if i:
                features.append("B" + shape + out[i - 1].lower())
            if i + 1 < len(out):
                features.append("A" + shape + out[i + 1].lower())
    return " ".join(out + ["__STYLE__"] + features)


def _normalize_csr(x):
    x = x.tocsr()
    x.sort_indices()
    return x


class _SparseFeatures:
    def __init__(self):
        self.word = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=680000,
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
            max_features=250000,
            dtype=np.float32,
        )
        self.char_tfidf = TfidfTransformer(
            sublinear_tf=True, norm="l2"
        )
        self.style = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.98,
            max_features=390000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
        )
        self.rawchar = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            lowercase=False,
            min_df=4,
            max_features=470000,
            sublinear_tf=True,
            dtype=np.float32,
            norm="l2",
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
        x = _normalize_csr(bow @ table)
        if fit:
            return _normalize_csr(self.char_tfidf.fit_transform(x))
        return _normalize_csr(self.char_tfidf.transform(x))

    def words(self, texts, fit=False):
        if fit:
            return _normalize_csr(self.word.fit_transform(texts))
        return _normalize_csr(self.word.transform(texts))

    def lexical(self, texts, words, fit=False):
        chars = self._characters(texts, fit)
        return _normalize_csr(sp.hstack(
            (words * np.float32(0.82), chars * np.float32(0.572364)),
            format="csr", dtype=np.float32,
        ))

    def styles(self, texts, fit=False):
        if fit:
            return _normalize_csr(self.style.fit_transform(texts))
        return _normalize_csr(self.style.transform(texts))

    def character_view(self, texts, style, fit=False):
        if fit:
            chars = self.rawchar.fit_transform(texts)
        else:
            chars = self.rawchar.transform(texts)
        return _normalize_csr(sp.hstack(
            (style * np.float32(0.62), chars * np.float32(0.784602)),
            format="csr", dtype=np.float32,
        ))

    def kernel_view(self, words, style):
        return _normalize_csr(sp.hstack(
            (words * np.float32(0.8660254),
             style * np.float32(0.5)),
            format="csr", dtype=np.float32,
        ))


def _cuda_sparse(x, device):
    x = _normalize_csr(x)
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


def _fit_linear(x, y, device, deadline, strength=2.0):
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

    previous = None
    for _ in range(9):
        value = float(optimizer.step(closure))
        if previous is not None and abs(previous - value) < 1e-6 * max(value, 1):
            break
        previous = value
        if time.monotonic() >= deadline:
            break
    return net.weight.detach().cpu().numpy().copy()


def _kernel_transform(x):
    return x * (0.50 + x * (0.38 + 0.12 * x))


@torch.no_grad()
def _build_gram(x, device, deadline):
    n, width = x.shape
    freq = np.bincount(x.indices, minlength=width)
    common = np.flatnonzero(freq >= 350)
    if len(common) > 6144:
        common = np.argsort(freq)[-6144:]
    is_common = np.zeros(width, dtype=bool)
    is_common[common] = True
    rare = np.flatnonzero(~is_common)
    dense = torch.as_tensor(
        x[:, common].toarray(), dtype=torch.float16, device=device
    )
    tail = _normalize_csr(x[:, rare])
    inverted = tail.tocsc()
    inverted.sort_indices()
    posting_offsets = torch.as_tensor(
        inverted.indptr, dtype=torch.long, device=device
    )
    posting_rows = torch.as_tensor(
        inverted.indices, dtype=torch.long, device=device
    )
    posting_values = torch.as_tensor(
        inverted.data, dtype=torch.float32, device=device
    )
    tail_indices = torch.as_tensor(
        tail.indices, dtype=torch.long, device=device
    )
    tail_values = torch.as_tensor(
        tail.data, dtype=torch.float32, device=device
    )
    posting_sizes = np.diff(inverted.indptr).astype(np.int64)
    work = np.empty(len(tail.indices) + 1, dtype=np.int64)
    work[0] = 0
    np.cumsum(posting_sizes[tail.indices], out=work[1:])
    row_work = work[tail.indptr]
    gram = torch.empty((n, n), dtype=torch.float16, device=device)
    begin = 0
    while begin < n:
        stop = int(np.searchsorted(
            row_work, row_work[begin] + 14000000, side="right"
        )) - 1
        stop = min(n, begin + 1536, max(begin + 1, stop))
        if len(common):
            block = torch.mm(dense[begin:stop], dense.t()).float()
        else:
            block = torch.zeros((stop - begin, n), device=device)
        left = int(tail.indptr[begin])
        right = int(tail.indptr[stop])
        count = int(work[right] - work[left])
        if count:
            features = tail_indices[left:right]
            starts = posting_offsets[features]
            sizes = posting_offsets[features + 1] - starts
            row_ids = torch.as_tensor(
                np.repeat(
                    np.arange(stop - begin, dtype=np.int64),
                    np.diff(tail.indptr[begin:stop + 1]),
                ),
                device=device,
            )
            repeat_ids = torch.repeat_interleave(
                sizes, output_size=count
            )
            cumulative = sizes.cumsum(0) - sizes
            locations = torch.arange(count, device=device)
            locations.add_((starts - cumulative)[repeat_ids])
            dest = row_ids[repeat_ids].mul_(n)
            dest.add_(posting_rows[locations])
            values = posting_values[locations]
            values.mul_(tail_values[left:right][repeat_ids])
            block.view(-1).scatter_add_(0, dest, values)
            del repeat_ids, locations, dest, values
            del cumulative, row_ids, features, starts, sizes
        block.clamp_(0, 1.0001)
        gram[begin:stop].copy_(_kernel_transform(block))
        del block
        begin = stop
        if time.monotonic() >= deadline:
            return None
    gram.diagonal().fill_(1.0)
    return gram


@torch.no_grad()
def _kernel_matmul(gram, v):
    result = torch.empty_like(v)
    for start in range(0, len(v), 3072):
        end = min(len(v), start + 3072)
        result[start:end] = gram[start:end].float() @ v
    return result


@torch.no_grad()
def _solve_kernel(gram, y, train_indices, deadline, ridge=0.32):
    n = len(y)
    target = F.one_hot(y, 4).float() - 0.25
    mask = torch.zeros((n, 1), device=y.device)
    mask[train_indices] = 1
    target.mul_(mask)
    solution = torch.zeros_like(target)
    residual = target.clone()
    direction = residual.clone()
    rr = residual.square().sum(0)
    initial = rr.clone()
    for i in range(85):
        product = _kernel_matmul(gram, direction)
        product.mul_(mask).add_(direction, alpha=ridge)
        denom = (direction * product).sum(0).clamp_min_(1e-20)
        alpha = rr / denom
        solution.add_(direction * alpha)
        residual.sub_(product * alpha)
        new_rr = residual.square().sum(0)
        direction.mul_(new_rr / rr.clamp_min(1e-20)).add_(residual)
        rr = new_rr
        if i % 5 == 4:
            if float((rr / initial.clamp_min(1)).max()) < 1e-8:
                break
            if time.monotonic() >= deadline:
                break
    return solution


class _KernelClassifier:
    def __init__(self):
        self.reference = None
        self.alpha = None
        self.targets = None

    def fit(self, x, y, train, val, device, deadline):
        if device.type != "cuda" or len(y) > 102000:
            return None
        gram = _build_gram(x, device, deadline)
        if gram is None or time.monotonic() >= deadline - 25:
            return None
        partial_deadline = time.monotonic() + (
            deadline - time.monotonic()
        ) * 0.45
        valid_alpha = _solve_kernel(gram, y, train, partial_deadline)
        valid_scores = []
        valid_neighbors = []
        targets = F.one_hot(y, 4).float()
        mask = torch.zeros(len(y), device=device)
        mask[train] = 1
        for ix in val.split(384):
            block = gram[ix].float()
            valid_scores.append(block @ valid_alpha)
            similarity = block
            for _ in range(4):
                similarity = block / (
                    0.50 + similarity * (0.38 + 0.12 * similarity)
                ).clamp_min(0.5)
            similarity = similarity.clamp_(0, 1)
            similarity.mul_(mask.unsqueeze(0))
            weights = similarity.pow(5)
            votes = weights @ targets
            valid_neighbors.append(
                ((votes + 0.0015) / (votes.sum(1, keepdim=True) + 0.006)).log()
            )
        scores = torch.cat(valid_scores).cpu().numpy()
        neighbors = torch.cat(valid_neighbors).cpu().numpy()
        del valid_alpha, valid_scores, valid_neighbors
        if time.monotonic() >= deadline - 12:
            return None
        alpha = _solve_kernel(
            gram, y, torch.arange(len(y), device=device), deadline
        )
        self.alpha = alpha.cpu().numpy().copy()
        self.targets = targets.cpu().numpy().copy()
        self.reference = x.transpose().tocsr()
        self.reference.sort_indices()
        del gram
        return scores, neighbors

    def predict(self, x):
        scores = []
        neighbors = []
        for start in range(0, x.shape[0], 128):
            block = (x[start:start + 128] @ self.reference).toarray()
            np.clip(block, 0, 1, out=block)
            kernel = _kernel_transform(block)
            scores.append(np.einsum(
                "ij,jk->ik", kernel, self.alpha, optimize=False
            ))
            np.power(block, 5, out=block)
            votes = np.einsum(
                "ij,jk->ik", block, self.targets, optimize=False
            )
            neighbors.append(np.log(
                (votes + 0.0015) / (votes.sum(1, keepdims=True) + 0.006)
            ))
        return np.concatenate(scores), np.concatenate(neighbors)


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
    keep = (0.00018 / probability.clamp_min(1e-12)).sqrt()
    keep = (keep + keep.square()).clamp_max_(1.0)
    keep[:2] = 0
    offsets = torch.tensor(
        [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5],
        device=device, dtype=torch.long
    )
    rows = torch.arange(len(ids), device=device).unsqueeze(1).expand_as(ids)
    batch = 4096 if device.type == "cuda" else 1024
    epochs = 15 if device.type == "cuda" else 2
    for epoch in range(epochs):
        select = torch.rand(ids.shape, device=device) < keep[ids]
        words = ids[select]
        doc = rows[select]
        count = len(words)
        if count < 2:
            break
        order = torch.randperm(count, device=device)
        optimizer.param_groups[0]["lr"] = 0.105 * (
            1.0 - 0.72 * epoch / epochs
        )
        for step, ix in enumerate(order.split(batch)):
            neighbors = ix[:, None] + offsets[None, :]
            in_bounds = (neighbors >= 0) & (neighbors < count)
            neighbors.clamp_(0, count - 1)
            same = doc[neighbors].eq(doc[ix, None]) & in_bounds
            positive = words[neighbors].masked_fill(~same, 0)
            negative = negative_pool[torch.randint(
                len(negative_pool), (len(ix), 14), device=device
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
        a = F.normalize(net.input.weight.detach(), dim=1)
        b = F.normalize(net.output.weight.detach(), dim=1)
        h = a + 0.65 * b
        if size > 2:
            h = h - h[2:].mean(0, keepdim=True)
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
        self.case = nn.Embedding(6, 8, padding_idx=0)
        self.position = nn.Embedding(_LENGTH, 8)
        self.register_buffer("positions", torch.arange(_LENGTH))
        self.word_drop = nn.Dropout(0.23)
        self.context_drop = nn.Dropout(0.18)
        self.piece_drop = nn.Dropout(0.20)
        width = 192
        self.project = nn.Sequential(
            nn.Linear(336, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(0.14),
        )
        if kind in (0, 3):
            self.blocks = nn.ModuleList([
                _ConvBlock(width, 3, 1),
                _ConvBlock(width, 3 if kind == 0 else 5, 1),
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
                    width, 4, 448, dropout=0.16,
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
            drop = torch.rand(ids.shape, device=ids.device) < 0.085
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
        if self.kind in (0, 3):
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
    raw = torch.full(
        (z.shape[1],), -0.6, dtype=torch.float64, requires_grad=True
    )
    bias = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    correction = torch.zeros(
        (4, 4), dtype=torch.float64, requires_grad=True
    )
    opt = torch.optim.LBFGS(
        [raw, bias, correction], lr=0.8, max_iter=110,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        weights = F.softplus(raw)
        base = (z * weights[None, :, None]).sum(1)
        pred = base + base @ correction + bias
        loss = F.cross_entropy(pred, labels)
        loss = loss + 0.00035 * weights.square().sum()
        loss = loss + 0.003 * bias.square().sum()
        loss = loss + 0.035 * correction.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        weights = (F.softplus(raw) / scales).numpy().copy()
        transform = np.eye(4, dtype=np.float64) + correction.numpy()
        return weights, bias.numpy().copy(), transform


class Classifier:
    def __init__(self):
        self.models = []

    def _make_dictionary(self, tokens):
        counts = Counter()
        for words in tokens:
            counts.update(w.lower() for w in words)
        for w in _PUNCT:
            counts[w] += 3
        self.vocab = {
            w: i + 2
            for i, (w, count) in enumerate(
                (item for item in counts.most_common(125000)
                 if item[1] >= 2)
            )
        }
        pc = Counter()
        for w in counts:
            pc.update(_pieces(w))
        self.piece_vocab = {
            p: i + 1
            for i, (p, count) in enumerate(
                (item for item in pc.most_common(90000)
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
        warm = max(1, int(0.5 * steps_per_epoch))
        snapshots = {}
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
                    factor = 0.08 + 0.92 * (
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
                        output.float(), y[idx], label_smoothing=0.02
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                if j % 64 == 0 and time.monotonic() >= deadline:
                    stopped = True
                    break
            if stopped:
                break
            if epoch + 1 in (3, epochs):
                stage = 0 if epoch + 1 == 3 else 1
                net.eval()
                if validation is not None:
                    result = self._network_logits(
                        net, x[validation], pieces
                    )
                elif epoch + 1 == epochs:
                    result = net
                else:
                    result = self._new_model(kind)
                    result.load_state_dict(net.state_dict())
                    result.eval()
                snapshots[stage] = result
            if time.monotonic() >= deadline:
                break
        return snapshots

    def _fit_sparse_pair(self, sx, y, train, train_np, val_np,
                         deadline, strength):
        now = time.monotonic()
        full_limit = now + 0.54 * max(0, deadline - now)
        full = _fit_linear(
            sx, y, self.device, full_limit, strength
        )
        valid = None
        if time.monotonic() < deadline - 3:
            partial = _fit_linear(
                sx[train_np], y[train], self.device, deadline, strength
            )
            valid = np.asarray(sx[val_np] @ partial) - 0.55
        return full, valid

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        deadline = start + 4060.0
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
            total_memory = torch.cuda.get_device_properties(
                self.device
            ).total_memory
            free_memory = torch.cuda.mem_get_info(self.device)[0]
            allowed = min(
                39 * 1024 ** 3,
                max(1, free_memory - 4 * 1024 ** 3),
            )
            torch.cuda.set_per_process_memory_fraction(
                min(0.95, allowed / total_memory)
            )
        self.models = []
        self.bias = np.zeros(4, dtype=np.float64)
        self.transform = np.eye(4, dtype=np.float64)
        self.weights = {"lexical": 1.0}
        self.char_linear = None
        self.kernel = None
        self.sparse = _SparseFeatures()
        y_np = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(y_np, dtype=torch.long, device=self.device)
        n = len(y)
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(n)
        nv = min(10000, max(1, n // 10))
        val_np = perm[:nv]
        train_np = perm[nv:]
        val = torch.as_tensor(val_np, device=self.device)
        train = torch.as_tensor(train_np, device=self.device)
        full = torch.arange(n, device=self.device)
        validation = {}

        tokens = [_tokenize(t) for t in X_train]
        texts = [" ".join(w.lower() for w in words) for words in tokens]
        self._make_dictionary(tokens)
        x, pieces = self._encode(tokens)
        del tokens

        words = self.sparse.words(texts, fit=True)
        sx = self.sparse.lexical(texts, words, fit=True)
        del texts
        self.linear, valid = self._fit_sparse_pair(
            sx, y, train, train_np, val_np,
            min(deadline - 200, time.monotonic() + 410), 2.0
        )
        if valid is not None:
            validation["lexical"] = valid
        del sx
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        styles = [_style_text(t) for t in X_train]
        style = self.sparse.styles(styles, fit=True)
        del styles
        if time.monotonic() < deadline - 750:
            raw = [_surface_text(t) for t in X_train]
            sx = self.sparse.character_view(raw, style, fit=True)
            del raw
            self.char_linear, valid = self._fit_sparse_pair(
                sx, y, train, train_np, val_np,
                min(deadline - 400, time.monotonic() + 420), 2.5
            )
            if valid is not None:
                validation["character"] = valid
            del sx
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if (
            self.device.type == "cuda"
            and allowed > 29 * 1024 ** 3
            and time.monotonic() < deadline - 1000
        ):
            kx = self.sparse.kernel_view(words, style)
            kernel = _KernelClassifier()
            result = kernel.fit(
                kx, y, train, val, self.device,
                min(deadline - 800, time.monotonic() + 490)
            )
            if result is not None:
                self.kernel = kernel
                validation["kernel"], validation["neighbors"] = result
            del kx, kernel
            torch.cuda.empty_cache()
        del words, style

        if time.monotonic() < deadline - 180:
            self.context = _learn_context(
                x[:, :, 0].contiguous(),
                len(self.vocab) + 2,
                self.device,
                min(deadline - 150, time.monotonic() + 570.0),
            )
        else:
            self.context = torch.zeros(
                (len(self.vocab) + 2, 128), device=self.device
            )

        views = {0: (x, pieces)}
        if time.monotonic() < deadline - 200:
            raw_tokens = [_raw_tokens(t) for t in X_train]
            views[1] = self._encode(raw_tokens)
            del raw_tokens
        kinds = (0, 1, 3, 2) if 1 in views else (0, 1, 2)
        measured = {}
        neural_valid = {}
        now = time.monotonic()
        calibration_deadline = min(
            deadline - 100,
            now + 0.32 * max(0, deadline - now),
        )
        if "lexical" in validation:
            for kind in kinds:
                if time.monotonic() >= calibration_deadline - 12:
                    break
                vx, vp = views[int(kind == 3)]
                before = time.monotonic()
                outputs = self._train_network(
                    kind, vx, vp, y, train, val,
                    calibration_deadline,
                )
                measured[kind] = time.monotonic() - before
                for stage, output in outputs.items():
                    neural_valid[(kind, stage)] = output
                if len(outputs) < 2:
                    break

        collected = {}
        rounds = 3 if self.device.type == "cuda" else 1
        for repeat in range(rounds):
            for kind in kinds:
                now = time.monotonic()
                estimate = measured.get(kind, 45.0)
                if now + max(15.0, estimate * 1.13) >= deadline:
                    continue
                if repeat and (kind, 0) not in neural_valid and neural_valid:
                    continue
                before = time.monotonic()
                vx, vp = views[int(kind == 3)]
                outputs = self._train_network(
                    kind, vx, vp, y, full, None, deadline
                )
                measured[kind] = time.monotonic() - before
                for stage, model in outputs.items():
                    model.eval()
                    model.requires_grad_(False)
                    collected.setdefault((kind, stage), []).append(model)
                if time.monotonic() >= deadline:
                    break
            if time.monotonic() >= deadline:
                break

        for key, output in neural_valid.items():
            if key in collected:
                validation[key] = output

        if "lexical" in validation and len(validation) > 1:
            keys = list(validation)
            coefs, self.bias, self.transform = _calibrate(
                [validation[key] for key in keys], y_np[val_np]
            )
            self.weights = dict(zip(keys, coefs.tolist()))
        else:
            self.weights = {"lexical": 2.0}
            if self.char_linear is not None:
                self.weights["character"] = 1.3
            if self.kernel is not None:
                self.weights["kernel"] = 1.7
                self.weights["neighbors"] = 0.045
            for key in collected:
                self.weights[key] = 0.18 if key[1] == 0 else 0.14

        for key, models in collected.items():
            if key in self.weights:
                weight = self.weights[key]
            else:
                learned = [
                    v for k, v in self.weights.items()
                    if isinstance(k, tuple) and k[1] == key[1]
                ]
                weight = 0.45 * float(np.mean(learned)) if learned else 0.06
            if weight > 0.0005:
                for model in models:
                    self.models.append(
                        (model, weight / len(models), int(key[0] == 3))
                    )
        del collected, validation, neural_valid, views
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        answers = []
        need_style = (
            self.weights.get("character", 0.0) > 0
            or self.weights.get("kernel", 0.0) > 0
            or self.weights.get("neighbors", 0.0) > 0
        )
        for start in range(0, len(X), 1024):
            batch = X[start:start + 1024]
            tokens = [_tokenize(t) for t in batch]
            texts = [" ".join(w.lower() for w in words) for words in tokens]
            words = self.sparse.words(texts)
            sx = self.sparse.lexical(texts, words)
            scores = np.asarray(sx @ self.linear, dtype=np.float64)
            scores -= 0.55
            scores *= self.weights.get("lexical", 1.0)
            del sx
            if need_style:
                style = self.sparse.styles([_style_text(t) for t in batch])
                if self.weights.get("character", 0.0) > 0:
                    raw = [_surface_text(t) for t in batch]
                    sx = self.sparse.character_view(raw, style)
                    logits = np.asarray(sx @ self.char_linear, dtype=np.float64)
                    scores += (logits - 0.55) * self.weights["character"]
                    del sx
                if self.kernel is not None and (
                    self.weights.get("kernel", 0.0) > 0
                    or self.weights.get("neighbors", 0.0) > 0
                ):
                    kx = self.sparse.kernel_view(words, style)
                    kernel, neighbors = self.kernel.predict(kx)
                    scores += kernel.astype(np.float64) * self.weights.get(
                        "kernel", 0.0
                    )
                    scores += neighbors.astype(np.float64) * self.weights.get(
                        "neighbors", 0.0
                    )
            if self.models:
                views = {0: self._encode(tokens)}
                if any(view == 1 for _, _, view in self.models):
                    views[1] = self._encode([_raw_tokens(t) for t in batch])
                for model, weight, view in self.models:
                    x, pieces = views[view]
                    logits = self._network_logits(model, x, pieces)
                    scores += logits.astype(np.float64) * weight
            scores -= scores.mean(axis=1, keepdims=True)
            scores = np.einsum(
                "ij,jk->ik", scores, self.transform, optimize=False
            )
            scores += self.bias
            answers.append(np.argmax(scores, axis=1).astype(np.int64))
        return np.concatenate(answers)
