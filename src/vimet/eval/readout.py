"""Readouts from a per-pixel representation F to held-out targets Y. Every representation (raw inputs,
PCA, learned latents, ...) goes through the same readouts, so differences come from the representation.

- ridge: standardised features, RidgeCV (as in baselines).
- mlp:   2 hidden layers (128), standardised features and targets, Adam, early stopping on a
         validation subset of the training rows (never the test rows).
"""
import numpy as np
import torch
import torch.nn as nn

from vimet.eval.baselines import fit_predict as ridge_fit_predict


def mlp_fit_predict(F_tr, Y_tr, F_te, hidden=128, epochs=60, batch=4096, lr=1e-3, val_frac=0.1, patience=6,
                    seed=0, device="cuda"):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    fm, fs = F_tr.mean(0), F_tr.std(0) + 1e-6
    ym, ys = Y_tr.mean(0), Y_tr.std(0) + 1e-6
    X = torch.as_tensor((F_tr - fm) / fs, dtype=torch.float32, device=device)
    Y = torch.as_tensor((Y_tr - ym) / ys, dtype=torch.float32, device=device)
    n = len(X)
    perm = rng.permutation(n)
    nv = max(int(val_frac * n), 1)
    va, tr = torch.as_tensor(perm[:nv], device=device), torch.as_tensor(perm[nv:], device=device)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                        nn.Linear(hidden, Y.shape[1])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, bad = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for i in range(0, len(tr), batch):
            b = tr[torch.randperm(len(tr), device=device)[:batch]]
            loss = ((net(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(X[va]) - Y[va]) ** 2).mean())
        if v < best - 1e-4:
            best, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        Xt = torch.as_tensor((F_te - fm) / fs, dtype=torch.float32, device=device)
        out = torch.cat([net(Xt[i:i + 65536]) for i in range(0, len(Xt), 65536)]).cpu().numpy()
    return out * ys + ym


def readout(kind, F_tr, Y_tr, F_te, seed=0):
    if kind == "ridge":
        return ridge_fit_predict(F_tr, Y_tr, F_te)
    if kind == "mlp":
        return mlp_fit_predict(F_tr, Y_tr, F_te, seed=seed)
    raise ValueError(kind)
