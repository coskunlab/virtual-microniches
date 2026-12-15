"""Niche-structured encoder-decoder over the MSI image.

A small U-Net (two down-sampling levels) maps the input image (lipids, nuclear guide features, tissue indicator) to
a per-pixel feature vector h. A 1x1 head gives soft membership A over K niches; each niche has its own linear
readout (W_k, b_k). Prediction = sum_k A_k (h W_k + b_k). K = 1 is the ablation (one shared readout, no niches).
Training: random crops of the training samples, in-plane flips / transposes, squared error on standardised targets
over measured tissue pixels; early stopping on held-out pixel blocks of the training samples (never the test sample).
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class NicheUNet(nn.Module):
    def __init__(self, c_in, c_out, K=8, width=64, dropout=0.1, zero_init=False):
        super().__init__()
        w = width
        self.e1, self.e2, self.e3 = block(c_in, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.d2, self.d1 = block(4 * w + 2 * w, 2 * w), block(2 * w + w, w)
        self.drop = nn.Dropout2d(dropout)
        self.K, self.c_out = K, c_out
        self.niche = nn.Conv2d(w, K, 1)
        self.W = nn.Parameter(torch.randn(K, w, c_out) * (1.0 / np.sqrt(w)))
        self.b = nn.Parameter(torch.zeros(K, c_out))
        if zero_init:                        # residual mode: the network starts at a zero correction
            nn.init.zeros_(self.W)

    def forward(self, x):
        h1 = self.e1(x)
        h2 = self.e2(F.max_pool2d(h1, 2))
        h3 = self.e3(F.max_pool2d(h2, 2))
        u2 = self.d2(torch.cat([F.interpolate(h3, size=h2.shape[-2:]), h2], 1))
        h = self.drop(self.d1(torch.cat([F.interpolate(u2, size=h1.shape[-2:]), h1], 1)))
        A = torch.softmax(self.niche(h), 1)                                    # (B, K, H, W)
        out = torch.einsum("bfhw,kfc->bkchw", h, self.W) + self.b[None, :, :, None, None]
        return (A[:, :, None] * out).sum(1), A


def _crops(imgs, size, rng, min_tissue=0.3):
    """Random crop from a random training image: (x, y, loss mask)."""
    while True:
        X, Y, M = imgs[rng.integers(len(imgs))]
        H, W = M.shape
        r, c = rng.integers(0, max(H - size, 0) + 1), rng.integers(0, max(W - size, 0) + 1)
        m = M[r:r + size, c:c + size]
        if m.float().mean() >= min_tissue:
            return X[:, r:r + size, c:c + size], Y[:, r:r + size, c:c + size], m


def fit(train_imgs, val_imgs, c_in, c_out, *, K=8, width=64, dropout=0.1, crop=96, batch=16, steps=4000, lr=1e-3,
        weight_decay=1e-4, val_every=200, seed=0, device="cuda", zero_init=False, amp=False, **_):
    """train_imgs / val_imgs: lists of (X (c_in,H,W), Y (c_out,H,W), mask (H,W) bool) torch tensors on `device`;
    val masks select held-out pixel blocks of the same training samples. Returns the best model (eval mode).
    amp: bfloat16 autocast for the training forward pass (speed); loss, validation and prediction stay float32."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = NicheUNet(c_in, c_out, K, width, dropout, zero_init).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)

    def val_loss():
        net.eval()
        tot, n = 0.0, 0.0
        with torch.no_grad():
            for X, Y, M in val_imgs:
                P, _ = predict_image(net, X)
                tot += float((((P - Y) ** 2) * M[None]).sum())
                n += float(M.sum()) * Y.shape[0]
        net.train()
        return tot / max(n, 1.0)

    best, best_step = val_loss(), 0                       # step 0 counts (= zero correction in residual mode)
    best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
    for step in range(1, steps + 1):
        xs, ys, ms = [], [], []
        for _ in range(batch):
            x, y, m = _crops(train_imgs, crop, rng)
            f = rng.integers(8)
            if f & 1:
                x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
            if f & 2:
                x, y, m = x.flip(-2), y.flip(-2), m.flip(-2)
            if f & 4:
                x, y, m = x.transpose(-1, -2), y.transpose(-1, -2), m.transpose(-1, -2)
            xs.append(x), ys.append(y), ms.append(m)
        x, y, m = torch.stack(xs), torch.stack(ys), torch.stack(ms).float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            p, _ = net(x)
        p = p.float()
        loss = (((p - y) ** 2) * m[:, None]).sum() / (m.sum() * y.shape[1] + 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if step % val_every == 0 or step == steps:
            v = val_loss()
            if v < best:
                best, best_step = v, step
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.best_step = best_step
    return net.eval()


@torch.no_grad()
def predict_image(net, X):
    """Full-image prediction (c_out, H, W) and memberships (K, H, W); pads to a multiple of 4."""
    H, W = X.shape[-2:]
    ph, pw = (-H) % 4, (-W) % 4
    x = F.pad(X[None], (0, pw, 0, ph))
    P, A = net(x)
    return P[0, :, :H, :W], A[0, :, :H, :W]
