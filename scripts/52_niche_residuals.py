"""The 2D model as an anatomy-expected lipid baseline (pre-registered).

    python scripts/52_niche_residuals.py [--config config/experiments/niche_residuals.yaml] [--tag ...]

Inputs: saved leave-one-brain-out lipid predictions (scripts/51 predict runs) and the reference measured-lipid
niches (scripts/17 run). Lipids measured and predicted in the model's target space (scripts/48: TIC over lipids,
floor 0.1 x median, log1p, z-scored within the brain).
W1 (descriptive): per niche and brain, median over lipids of Pearson r (predicted vs measured) within the niche.
W2 (test E): residual = measured - predicted. Per niche / lipid / brain: niche mean; contrasts vs the reference brain;
tissue-wide part removed (median over niches); consistency rho between the dataset's two contrasts (AD: ad1 vs ad2;
clozapine: low vs high) for residual and for measured lipids. Pass: rho(residual) > 0 (permutation p, lipid labels
permuted within niche) and rho(residual) > rho(measured) (paired bootstrap over lipids), both p < alpha.
Tables: niche_accuracy.csv, contrasts.csv, tests.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vimet.data import load_sample
from vimet.eval import msi_matrix
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/niche_residuals.yaml")
ap.add_argument("--tag", default="")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
ccfg = load_yaml(ROOT / cfg["condition_config"])
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "test")
refdir = ROOT / cfg["reference_condition_run"]
prof = pd.read_csv(refdir / "tables" / "niche_profile.csv")
spec = pd.read_csv(ROOT / cfg["reference_specific_run"] / "tables" / "niche_specific.csv")
rng = np.random.default_rng(0)


def zs(A):
    return (A - A.mean(0, keepdims=True)) / (A.std(0, keepdims=True) + 1e-6)


def measured_lipids(ds, sid):
    M = msi_matrix(load_sample(ds, sid))
    ch = M.channels
    lip = ch.index[ch.modality == "lipid"].to_numpy()
    X = M.X.astype(np.float32)[:, lip]
    tic = X.sum(1)
    med = np.median(tic[tic > 0])
    return M.rc, zs(np.log1p(X * (med / np.maximum(tic, 0.1 * med))[:, None]))


def contrasts(V, L, sids, dc, niches):
    """Niche-mean per brain, minus the reference brain, minus the median over niches -> {brain: (niche, lipid)}."""
    ref = [s for s in sids if dc["group"][s] == dc["reference"]][0]
    mean = {s: np.stack([V[s][L[s] == k].mean(0) for k in niches]) for s in sids}
    out = {}
    for s in [x for x in sids if x != ref]:
        d = mean[s] - mean[ref]
        out[s] = d - np.median(d, axis=0, keepdims=True)
    return out


def rho(a, b):
    return spearmanr(a.ravel(), b.ravel()).correlation


acc_rows, con_rows, test_rows = [], [], []
for ds, dc in ccfg["datasets"].items():
    sids = dc["samples"]
    lab = np.load(refdir / f"labels_{ds}.npz")
    p = prof[prof.dataset == ds]
    niches = sorted(p[p.comparable & ~p.no_readout].niche)
    heads = set(spec[(spec.dataset == ds) & spec.niche_specific].niche)
    L, Ymeas = {}, {}
    for s in sids:
        rc, Ymeas[s] = measured_lipids(ds, s)
        assert (lab[f"rc_{s}"] == rc).all()
        L[s] = lab[f"L_{s}"]
    for seed in cfg["seeds"]:
        Pred = {}
        for s in sids:
            z = np.load(ROOT / cfg["pred_runs"][ds] / "preds" / f"{ds}__{s}__s{seed}.npz")
            assert (z["rc"] == lab[f"rc_{s}"]).all() and z["lipid"].shape == Ymeas[s].shape
            Pred[s] = z["lipid"]
        for s in sids:                                                       # W1
            for k in niches:
                m = L[s] == k
                r = [np.corrcoef(Pred[s][m, j], Ymeas[s][m, j])[0, 1] for j in range(Ymeas[s].shape[1])]
                acc_rows.append(dict(dataset=ds, seed=seed, sample=s, niche=k, n_px=int(m.sum()),
                                     niche_specific_headline=k in heads, median_r=float(np.nanmedian(r))))
        Res = {s: Ymeas[s] - Pred[s] for s in sids}
        cr, cm = contrasts(Res, L, sids, dc, niches), contrasts(Ymeas, L, sids, dc, niches)
        a, b = [x for x in sids if dc["group"][x] != dc["reference"]]
        for kind, c in [("residual", cr), ("measured", cm)]:
            for s, A in c.items():
                con_rows += [dict(dataset=ds, seed=seed, kind=kind, sample=s, niche=k, lipid=j, value=float(A[i, j]))
                             for i, k in enumerate(niches) for j in range(A.shape[1])]
        r_res, r_meas = rho(cr[a], cr[b]), rho(cm[a], cm[b])
        perm = np.array([rho(cr[a], np.stack([row[rng.permutation(len(row))] for row in cr[b]]))
                         for _ in range(cfg["n_perm"])])
        p_pos = float((np.sum(perm >= r_res) + 1) / (len(perm) + 1))
        J = cr[a].shape[1]
        boot = []
        for _ in range(cfg["n_boot"]):
            j = rng.choice(J, J, replace=True)
            boot.append(rho(cr[a][:, j], cr[b][:, j]) - rho(cm[a][:, j], cm[b][:, j]))
        p_gt = float((np.sum(np.array(boot) <= 0) + 1) / (len(boot) + 1))
        test_rows.append(dict(dataset=ds, seed=seed, n_niches=len(niches), n_lipids=J, rho_residual=r_res,
                              rho_measured=r_meas, p_residual_positive=p_pos, p_residual_greater=p_gt,
                              passed=bool(r_res > 0 and p_pos < cfg["alpha"] and p_gt < cfg["alpha"])))
        print(f"{ds} seed {seed}: rho residual {r_res:.3f} (p {p_pos:.4f}), measured {r_meas:.3f}, "
              f"p greater {p_gt:.4f}", flush=True)
    run.save_csv(pd.DataFrame(acc_rows), "niche_accuracy")
    run.save_csv(pd.DataFrame(con_rows), "contrasts")
    run.save_csv(pd.DataFrame(test_rows), "tests")
acc = pd.DataFrame(acc_rows)
print(acc[acc.seed == 0].groupby(["dataset", "niche_specific_headline"]).median_r.describe().round(3).to_string())
print(pd.DataFrame(test_rows).round(4).to_string())
