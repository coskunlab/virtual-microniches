"""Sub-pixel output for one MSI channel from a high-resolution guide (Supplementary Figs. 12, 13).

    o     = bicubic(y) + f(bicubic(y), g, d)          residual network, last layer starts at zero
    z_hat = o + cubic(y - area(o))                    consistency: area average of z_hat = measured pixels y

Training uses measured MSI only: y is area-averaged by `factor`, upsampled again, and the network learns the way back
to y on the native grid (guide and nuclear density averaged onto that grid). Applied once at the guide grid.

Validated scope: MBP and H2A.X of the Alzheimer's model protein series, swap guide (IF of the other protein + nuclear
density), against IF of the same protein. For display; no niche or statistic in the study uses these values.

    from vimet.subpixel import prepare_target, fit, apply, save_model, load_model
    d = prepare_target(sample, "MBP")           # dual-label protein (or any MSI channel with guide=...)
    net = fit([train_pair(d, mp["factor"])], mp)
    out, bic = apply(net, d)
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

FROZEN = dict(factor=8, width=64, depth=8, smooth=0.0, crop=64, batch=16, steps=2000, lr=1e-3, weight_decay=1e-4)
NUCLEAR_SIGMA_PX = None   # taken from config/experiments/subpixel_2d.yaml when prepare_target is called without one


def z(a, m):
    return (a - a[m].mean()) / (a[m].std() + 1e-6)


def area(a, shape):
    return cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def cubic(a, shape):
    return cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def prepare_target(sample, channel, guide=None, nuclear_sigma_px=None, dataset_cfg=None):
    """Inputs for one MSI channel of a loaded `vimet.data.Sample`.

    channel: MSI channel name, or the protein name of a dual-labelled pair (log1p, z-scored in tissue). guide: name of the guide IF channel to use; default =
    the swap guide, i.e. the guide channel other than the one dual-labelled with `channel`.
    Returns dict(native, ntis, other, dens, IF (guide of `channel` itself if dual-labelled, else None), tis).
    """
    from vimet.crossmodal.inputs import density_from_points
    from vimet.crossmodal.inputs import prepare
    from vimet.utils.config import dataset_config, load_yaml
    dc = dataset_cfg or dataset_config(sample.dataset)
    if nuclear_sigma_px is None:
        root = Path(__file__).resolve().parents[3]
        nuclear_sigma_px = load_yaml(root / "config/experiments/subpixel_2d.yaml")["nuclear_prior_sigma_px"]
    gch = list(dc["guide"]["channels"])
    dual = {m: g for g, m in dc["guide"].get("dual_label", {}).items()}
    channel = dc["guide"].get("dual_label", {}).get(channel, channel)   # protein name -> its MSI channel
    if guide is None:
        if channel in dual:
            guide = [g for g in gch if g != dual[channel]][0]
        elif len(gch) == 1:
            guide = gch[0]
        else:
            raise ValueError(f"{channel}: pass guide=, one of {gch}")
    if guide == dual.get(channel):
        raise ValueError("guide measures the same protein as the target (leakage)")
    G = np.asarray(sample.guide).astype(np.float32)
    tis = sample.tissue_mask()
    dens = density_from_points(prepare(sample).nuclei_rc, tis.shape, nuclear_sigma_px).astype(np.float32)
    names = sample.channels.name.tolist()
    native = np.log1p(np.asarray(sample.msi[names.index(channel)], np.float32))
    ntis = area(tis.astype(np.float32), native.shape) > 0.5
    IF = G[gch.index(dual[channel])] if channel in dual else None
    return dict(native=z(native, ntis), ntis=ntis, other=z(np.log1p(G[gch.index(guide)]), tis), dens=z(dens, tis),
                IF=IF, tis=tis, channel=channel, guide=guide)


class Net(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        L, c = [], 3
        for _ in range(depth - 1):
            L += [nn.Conv2d(c, width, 3, padding=1), nn.GELU()]
            c = width
        self.body = nn.Sequential(*L)
        self.head = nn.Conv2d(c, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):                                   # x: (B, 3, H, W) = bicubic, guide, nuclei
        return x[:, :1] + self.head(self.body(x))


def train_pair(d, factor):
    """Coarse -> native training pair at the native grid (only measured MSI is a target)."""
    n, h, w = d["native"], *d["native"].shape
    lo = area(n, (max(h // factor, 1), max(w // factor, 1)))
    x = np.stack([cubic(lo, (h, w)), area(d["other"], (h, w)), area(d["dens"], (h, w))])
    return torch.as_tensor(x), torch.as_tensor(n), torch.as_tensor(d["ntis"])


def fit(pairs, mp=FROZEN, seed=0, device="cuda"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(mp["width"], mp["depth"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=mp["lr"], weight_decay=mp["weight_decay"])
    cr = mp["crop"]
    for step in range(mp["steps"]):
        xb, yb, mb = [], [], []
        for _ in range(mp["batch"]):
            x, y, m = pairs[rng.integers(len(pairs))]
            for _ in range(20):
                r, c = rng.integers(0, y.shape[0] - cr), rng.integers(0, y.shape[1] - cr)
                if m[r:r + cr, c:c + cr].float().mean() > 0.5:
                    break
            xb.append(x[:, r:r + cr, c:c + cr]); yb.append(y[r:r + cr, c:c + cr]); mb.append(m[r:r + cr, c:c + cr])
        x, y, m = (torch.stack(a).to(device) for a in (xb, yb, mb))
        p = net(x)[:, 0]
        loss = ((p - y) ** 2)[m].mean()
        if mp["smooth"]:
            r = p - x[:, 0]
            loss = loss + mp["smooth"] * ((r[:, 1:] - r[:, :-1]) ** 2).mean() + mp["smooth"] * ((r[:, :, 1:] - r[:, :, :-1]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def apply(net, d, other=None):
    """Guide-grid output with the consistency step; returns (sub-pixel, bicubic), z-scored log intensity."""
    other = d["other"] if other is None else other
    H, W = d["tis"].shape
    bic = cubic(d["native"], (H, W))
    dev = next(net.parameters()).device
    x = torch.as_tensor(np.stack([bic, other, d["dens"]]))[None].to(dev)
    out = net(x)[0, 0].cpu().numpy()
    h, w = d["native"].shape
    return out + cubic(d["native"] - area(out, (h, w)), (H, W)), bic


def save_model(net, path, mp, **meta):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), model=dict(mp), meta=meta), path)


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = Net(ck["model"]["width"], ck["model"]["depth"]).to(device)
    net.load_state_dict(ck["state"])
    return net.eval(), ck["meta"]
