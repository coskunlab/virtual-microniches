"""ViMET in 3D: development and withheld-section tests against the 3D Gaussian reconstruction.

    python scripts/50_he_fine_3d.py --mode dev  [--variants 0 1 ...] [--max_sections N] [--gap_factors ...] [--tag ...]
    python scripts/50_he_fine_3d.py --mode test [--gap_factors ...] [--tag ...]

Held-out-section protocol of scripts/11 (vimet.eval.heldout3d), unchanged: gauss3d comparator with its setting
chosen by inner held-out sections, linear_z reference for detail r, scored-pixel rule, niche ARI (G1).
Model (the 2D IF recipe carried to 3D): U-Net (vimet.crossmodal NicheUNet, K = 1) on the held-out section's MSI raster.
  inputs   gauss3d from the training sections (C); the nearest training section on each side (m = 1; values C,
           support, depth offset); the section's own H&E (haematoxylin, eosin, residual, grey; standardised within
           the section over tissue, a fixed transform) area-resampled to R x the MSI grid and rearranged so each MSI
           pixel carries its R x R H&E pixels (space-to-depth, 4 R^2 channels); tissue indicator
  output   gauss3d + correction (readout zero-initialised: training starts at gauss3d)
  training every training section j predicted from J minus j with its own H&E (Noise2Noise), whole rasters,
           flips / transposes; early stopping on n_val evenly spaced training sections (step 0 = gauss3d)
`use_he: false` removes the H&E channels (ablation); `m: 0` removes the neighbour channels.
Tables: sections.csv, summary.csv, tests.csv (test only).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon
from skimage.color import rgb2gray, rgb2hed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from vimet.crossmodal.model import NicheUNet
from vimet.eval.heldout3d import HeldOut3D, med_r
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/he_fine_3d.yaml")
ap.add_argument("--mode", choices=["dev", "test"], required=True)
ap.add_argument("--variants", type=int, nargs="*")
ap.add_argument("--max_sections", type=int, default=0, help="dev only: evenly spaced subset of held-out sections")
ap.add_argument("--gap_factors", type=int, nargs="*", help="dev: override; test: a subset of the pre-registered gaps")
ap.add_argument("--seeds", type=int, nargs="*", help="test: a subset of the pre-registered seeds (split across computers)")
ap.add_argument("--no_control", action="store_true", help="test: skip the no-H&E control (run it in one split only)")
ap.add_argument("--tag", default="")
ap.add_argument("--only_sections", nargs="*", help="figures: rerun only these held-out sections (sample ids)")
ap.add_argument("--save_maps", action="store_true", help="figures: save measured / Gaussian / model per section")
args = ap.parse_args()
cfg = load_yaml(args.config)
part = dict(cfg[args.mode])
if args.gap_factors:
    assert args.mode == "dev" or set(args.gap_factors) <= set(part["gap_factors"])
    part["gap_factors"] = args.gap_factors
run = start_run(cfg["experiment"], config=dict(cfg, cli=vars(args)), tag=args.tag or args.mode)
if args.mode == "dev":
    grid = [dict(cfg["model"], **g) for g in part["grid"]]
    jobs = [(v, grid[v], 0) for v in (args.variants or range(len(grid)))]
else:
    if args.seeds:
        assert set(args.seeds) <= set(part["seeds"])
        part["seeds"] = args.seeds
    jobs = [(-1, cfg["model"], s) for s in part["seeds"]] + ([] if args.no_control else
            [(-2, dict(cfg["model"], use_he=False, fusion=None, ensemble=1), 0)])   # no-H&E control (dev v1)
DEV = "cuda"

ds = part["dataset"]
H = HeldOut3D(ds, cfg["tic_floor"], cfg["min_weight"], cfg["gauss3d"], cfg["max_inner"])
print(f"{ds}: {H.n} sections, {H.C} channels, spacing {H.dz:.0f} µm", flush=True)

_he = {}


def he_sub(i, R):
    """(4 R^2, h, w) space-to-depth H&E of section i on its own MSI raster (fixed transform, cached)."""
    if (i, R) not in _he:
        m = H.data[i][1]
        h, w = m.shape
        rgb = np.moveaxis(np.asarray(H.vol.sections[i].guide), 0, -1)
        rgb = rgb.astype(np.float32) / (255.0 if rgb.dtype == np.uint8 else max(float(rgb.max()), 1.0))
        maps = np.stack(list(np.moveaxis(rgb2hed(rgb), -1, 0)) + [rgb2gray(rgb)]).astype(np.float32)
        tis = cv2.resize(m.astype(np.float32), maps.shape[:0:-1], interpolation=cv2.INTER_NEAREST) > 0
        maps = (maps - maps[:, tis].mean(1)[:, None, None]) / (maps[:, tis].std(1)[:, None, None] + 1e-6)
        hi = np.stack([cv2.resize(c, (w * R, h * R), interpolation=cv2.INTER_AREA) for c in maps])
        _he[i, R] = F.pixel_unshuffle(torch.as_tensor(hi)[None], R)[0].numpy() * m[None]
    return _he[i, R]


def kmeans(X, K):
    return KMeans(K, n_init=4, random_state=0).fit_predict(X)


def inputs(i, S, st, mp, k, mu, sd, cutoff=None):
    """Network input (d_in, h, w) for section i from sources S, and the standardised gauss3d (C, h, w)."""
    base = (H.gauss_grid(i, S, st, cutoff)[0] - mu[:, None, None]) / sd[:, None, None]
    h, w = base.shape[1:]
    parts = [base]
    m = mp.get("m", 1)
    if m:
        below, above = [j for j in S if j < i][-m:], [j for j in S if j > i][:m]
        for j in [None] * (m - len(below)) + below + above + [None] * (m - len(above)):
            if j is None:
                parts.append(np.zeros((H.C + 2, h, w), np.float32))
                continue
            v, sup = H.sample_grid(j, i, 0)
            parts += [((v - mu[:, None, None]) / sd[:, None, None]) * (sup > 0)[None], sup[None],
                      np.full((1, h, w), (H.z[j] - H.z[i]) / (k * H.dz), np.float32)]
    if mp.get("use_he", True):
        parts.append(he_sub(i, mp["R"]))
    parts.append(H.data[i][1][None].astype(np.float32))
    return np.concatenate(parts).astype(np.float32), base.astype(np.float32)


def train_and_predict(mp, seed, t, k, J, st):
    Ytr = np.concatenate([H.truth(j) for j in J])
    mu, sd = Ytr.mean(0).astype(np.float32), (Ytr.std(0) + 1e-6).astype(np.float32)
    X, B, T, M = [], [], [], []
    for j in J:
        x, b = inputs(j, [i for i in J if i != j], st, mp, k, mu, sd, cfg["base_cutoff_sigma"])
        N, msk = H.data[j]
        X.append(torch.as_tensor(x, device=DEV))
        B.append(torch.as_tensor(b, device=DEV))
        T.append(torch.as_tensor((N - mu[:, None, None]) / sd[:, None, None] * msk[None], device=DEV))
        M.append(torch.as_tensor(msk.astype(np.float32), device=DEV))
    nv = mp.get("n_val", 3)
    val = list(np.unique(np.linspace(1, len(J) - 2, nv).astype(int))) if nv else []
    trn = [q for q in range(len(J)) if q not in val]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = NicheUNet(X[0].shape[0], H.C, 1, mp["width"], mp.get("dropout", 0.1), zero_init=True).to(DEV)

    def fwd(x, b):
        return b + net(x)[0]

    def val_score():
        if not val:
            return 0.0
        net.eval()
        with torch.no_grad():
            v = [med_r(fwd(X[q][None], B[q][None])[0][:, M[q] > 0].T.cpu().numpy(),
                       T[q][:, M[q] > 0].T.cpu().numpy()) for q in val]
        net.train()
        return float(np.mean(v))

    opt = torch.optim.AdamW(net.parameters(), lr=mp["lr"], weight_decay=mp.get("weight_decay", 1e-4))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, mp["steps"])
    best_s, best_step, best_state = val_score(), 0, {k_: v_.clone() for k_, v_ in net.state_dict().items()}
    net.train()
    for step in range(1, mp["steps"] + 1):
        loss = 0.0
        for q in rng.choice(trn, mp["batch"]):
            x, b, y, msk = (a[q][None] for a in (X, B, T, M))
            f = rng.integers(8)
            if f & 1:
                x, b, y, msk = (a.flip(-1) for a in (x, b, y, msk))
            if f & 2:
                x, b, y, msk = (a.flip(-2) for a in (x, b, y, msk))
            if f & 4:
                x, b, y, msk = (a.transpose(-1, -2) for a in (x, b, y, msk))
            p = fwd(x, b)
            loss = loss + (((p - y) ** 2) * msk[:, None]).sum() / (msk.sum() * H.C + 1e-6)
        opt.zero_grad()
        (loss / mp["batch"]).backward()
        opt.step()
        sch.step()
        if val and step % mp.get("val_every", 50) == 0:
            sc = val_score()
            if sc > best_s:
                best_s, best_step, best_state = sc, step, {k_: v_.clone() for k_, v_ in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    train_and_predict.best_step = best_step
    x, b = inputs(t, J, st, mp, k, mu, sd)
    with torch.no_grad():
        p = fwd(torch.as_tensor(x, device=DEV)[None], torch.as_tensor(b, device=DEV)[None])[0].cpu().numpy()
    p = p * sd[:, None, None] + mu[:, None, None]
    return p[:, H.data[t][1]].T


def late_fusion(mp, seed, t, k, J, st):
    """Variant `fusion: late`: an H&E-only U-Net (2D recipe: crops, early stopping on pixel blocks)
    trained on J minus n_val evenly spaced sections; per-channel blend weight w in [0, 1] between its prediction and
    gauss3d fitted by least squares on those n_val sections (gauss3d from J minus each); prediction = w P_he + (1 - w) G.
    Targets z-scored per section over tissue (as the 2D recipe); P_he is rescaled to each section's gauss3d mean / SD."""
    from vimet.crossmodal import fit, predict_image
    from vimet.eval import pixel_holdout
    nv = mp.get("n_val", 3)
    val = [J[q] for q in np.unique(np.linspace(1, len(J) - 2, nv).astype(int))]
    trn = [j for j in J if j not in val]

    def zsec(j):
        Yj = H.truth(j)
        return (Yj - Yj.mean(0)) / (Yj.std(0) + 1e-6)

    def tens(j, pix=None):
        m = H.data[j][1]
        rc = np.argwhere(m)
        X = np.concatenate([he_sub(j, mp["R"]), m[None].astype(np.float32)])
        Yimg = np.zeros((H.C,) + m.shape, np.float32)
        Yimg[:, rc[:, 0], rc[:, 1]] = zsec(j).T
        msk = np.zeros(m.shape, bool)
        sel = np.ones(len(rc), bool) if pix is None else pix
        msk[rc[sel, 0], rc[sel, 1]] = True
        return tuple(torch.as_tensor(a, device=DEV) for a in (X, Yimg, msk))

    hold = {j: pixel_holdout(np.argwhere(H.data[j][1]), **cfg["val_holdout"]) for j in trn}
    net = fit([tens(j, ~hold[j]) for j in trn], [tens(j, hold[j]) for j in trn], 4 * mp["R"] ** 2 + 1, H.C,
              **dict(cfg["he_net"], seed=seed))

    def p_he(j):
        m = H.data[j][1]
        P, _ = predict_image(net, tens(j)[0])
        return P[:, m].T.cpu().numpy()

    def rescale(P, G):
        return (P - P.mean(0)) / (P.std(0) + 1e-6) * G.std(0) + G.mean(0)

    num, den = np.zeros(H.C), np.zeros(H.C)
    for j in val:
        G = H.gauss(j, [i for i in J if i != j], st)[0]
        D = rescale(p_he(j), G) - G
        E = H.truth(j) - G
        num += (D * E).sum(0)
        den += (D * D).sum(0)
    w = np.clip(num / np.maximum(den, 1e-9), 0, 1)
    late_fusion.weight = float(np.median(w))
    G = H.gauss(t, J, st)[0]
    out = G + w * (rescale(p_he(t), G) - G)
    del net
    torch.cuda.empty_cache()
    return out


rows = []
t0 = time.time()
K = cfg["K_niches"]
for k in part["gap_factors"]:
    outer = [t for t in range(H.n) if t - k >= 0 and t + k < H.n]
    if args.mode == "dev" and args.max_sections:
        outer = [outer[i] for i in np.unique(np.linspace(0, len(outer) - 1, args.max_sections).astype(int))]
    if args.only_sections:
        outer = [t for t in outer if H.vol.sections[t].sample_id in args.only_sections]
    for t in outer:
        J = [j for j in range(H.n) if j != t and (j - t) % k == 0]
        st = H.select(t, J, k)
        msk = H.score_mask(t, J)
        Y = H.truth(t)
        Pg = H.gauss(t, J, st)[0]
        lin = H.linear(t, J)
        mu, sd = Y[msk].mean(0), Y[msk].std(0) + 1e-6
        lab = kmeans((Y[msk] - mu) / sd, K)

        def score(P):
            return dict(r=med_r(P[msk], Y[msk]), detail_r=med_r(P[msk] - lin[msk], Y[msk] - lin[msk]),
                        ari=adjusted_rand_score(lab, kmeans((P[msk] - mu) / sd, K)))

        base = dict(dataset=ds, k=k, spacing_um=k * H.dz, held_out=H.vol.sections[t].sample_id, z_um=H.z[t],
                    n_px=int(msk.sum()), setting=str(tuple(float(x) for x in st)))
        rows.append(dict(base, variant=-1, seed=0, method="gauss3d", **score(Pg)))
        rows.append(dict(base, variant=-1, seed=0, method="linear_z", **score(lin)))
        for v, mp, seed in jobs:
            ens = mp.get("ensemble", 1)
            fn = late_fusion if mp.get("fusion") == "late" else train_and_predict
            P = np.mean([fn(mp, seed * 100 + e if ens > 1 else seed, t, k, J, st) for e in range(ens)], 0)
            extra = dict(he_weight=late_fusion.weight) if fn is late_fusion else dict(best_step=train_and_predict.best_step)
            rows.append(dict(base, variant=v, seed=seed, method="he_fine" if mp.get("use_he", True) else "no_he",
                             **extra, **score(P)))
            if args.save_maps and mp.get("use_he", True) and seed == 0:
                (run.root / "maps").mkdir(exist_ok=True)
                np.savez_compressed(run.root / "maps" / f"{ds}_k{k}_{base['held_out']}.npz", Y=Y.astype(np.float32),
                                    Pg=Pg.astype(np.float32), P=P.astype(np.float32), t=t, J=np.array(J))
        cur = [r for r in rows if r["held_out"] == base["held_out"] and r["k"] == k]
        print(f"k={k} {base['held_out']} ({time.time() - t0:.0f}s): " +
              " ".join(f"{r['method']}[{r['variant']},{r['seed']}]={r['r']:.3f}/{r['ari']:.2f}" +
                       (f" w={r['he_weight']:.2f}" if "he_weight" in r else f"@{r['best_step']}" if "best_step" in r else "") for r in cur), flush=True)
        run.save_csv(pd.DataFrame(rows), "sections")

sec = pd.DataFrame(rows)
summ = sec.groupby(["dataset", "k", "spacing_um", "variant", "seed", "method"])[["r", "detail_r", "ari"]].median().reset_index()
run.save_csv(summ, "summary")
print(summ.round(3).to_string())
for (kk, v), d in sec[sec.method != "linear_z"].groupby(["k", "variant"]):
    if v == -1:
        continue
    g = sec[(sec.k == kk) & (sec.method == "gauss3d")].set_index("held_out").r
    a = d[d.seed == d.seed.min()].set_index("held_out").r.loc[g.index]
    print(f"k={kk} variant {v}: {(a > g).sum()}/{len(g)} sections above gauss3d, median gain {(a - g).median():+.4f}, "
          f"p = {wilcoxon(a, g, alternative='greater').pvalue:.4g}")
if args.mode == "test":
    tests = []
    for kk, d in sec.groupby("k"):
        g = d[d.method == "gauss3d"].set_index("held_out")
        for seed, e in d[d.method == "he_fine"].groupby("seed"):
            e = e.set_index("held_out").loc[g.index]
            for metric in ["r", "ari", "detail_r"]:
                a, b = e[metric], g[metric]
                ok = a.notna() & b.notna()
                tests.append(dict(dataset=ds, k=kk, seed=seed, metric=metric, n=int(ok.sum()),
                                  median_model=a[ok].median(), median_gauss3d=b[ok].median(),
                                  p_greater=wilcoxon(a[ok], b[ok], alternative="greater").pvalue))
    tests = pd.DataFrame(tests)
    run.save_csv(tests, "tests")
    print(tests.round(4).to_string())
