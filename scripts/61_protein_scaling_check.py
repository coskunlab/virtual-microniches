"""Do the reported protein changes depend on how proteins are scaled? (descriptive check, niches not refitted)

    python scripts/61_protein_scaling_check.py

Niches, comparable niches and the reporting rule are those of the reference analysis (scripts/17 and 18). Only the
scaling of the readouts changes: lipid_total (as reported), none (log1p only), own_total (each modality by its own total).
Tables: changes.csv (niche x readout x scaling), tissue_wide.csv, summary.csv.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from vimet.data import load_sample
from vimet.eval import msi_matrix
from vimet.eval.baselines import normalize
from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

cfg = load_yaml(ROOT / "config/experiments/niche_specific.yaml")
src = ROOT / cfg["condition_run"]
ccfg, thr = load_yaml(src / "config.yaml"), cfg["headline_composition_sd"]
run = start_run("protein_scaling_check", config=cfg, tag="check")
ref_tab = pd.read_csv(src / "tables/composition.csv")
keep = ref_tab[~ref_tab.no_readout & ref_tab.comparable & ref_tab["diff"].notna()]


def reported(v, ds):
    a, b = v
    if "triomic" in ds:
        return bool(min(a, b) >= thr or max(a, b) <= -thr)
    return bool(np.sign(a) == np.sign(b - a) and abs(b) >= thr)


rows, wide = [], []
for ds, dc in ccfg["datasets"].items():
    L, Y = np.load(src / f"labels_{ds}.npz"), {}
    for sid in dc["samples"]:
        M = msi_matrix(load_sample(ds, sid))
        assert np.array_equal(M.rc, L[f"rc_{sid}"])
        ch = M.channels
        il = ch.index[ch.modality == "lipid"].to_numpy()
        io = ch.index[(ch.modality != "lipid") & ~ch.name.isin(ccfg["exclude_targets"])].to_numpy()
        own = np.zeros((len(M.X), len(io)), np.float32)
        for m in ch.modality[io].unique():
            full, sel = ch.index[ch.modality == m].to_numpy(), np.where(ch.modality[io] == m)[0]
            own[:, sel] = normalize(M.X[:, full], M.X[:, io[sel]])[1]
        Y[sid] = dict(lipid_total=normalize(M.X[:, il], M.X[:, io])[1], none=np.log1p(M.X[:, io]), own_total=own)
    names = [f"{n} ({m})" for n, m in zip(ch.name[io], ch.modality[io])]
    ref = [s for s in dc["samples"] if dc["group"][s] == dc["reference"]][0]
    others = [s for s in dc["samples"] if s != ref]
    niches = sorted(keep[keep.dataset == ds].niche.unique())
    for sc in ["lipid_total", "none", "own_total"]:
        A = np.concatenate([Y[s][sc] for s in dc["samples"]])
        mu, sd = A.mean(0), A.std(0) + 1e-9
        mean = {s: np.stack([((Y[s][sc][L[f"L_{s}"] == k] - mu) / sd).mean(0) for k in niches]) for s in dc["samples"]}
        D = np.stack([mean[s] - mean[ref] for s in others])                      # comparison x niche x readout
        if sc == "lipid_total":                                                  # must reproduce the reference table
            T = keep[(keep.dataset == ds)].set_index(["sample", "niche", "readout"])["diff"]
            err = max(abs(D[a, b, c] - T[s, k, n]) for a, s in enumerate(others) for b, k in enumerate(niches) for c, n in enumerate(names))
            print(ds, "largest difference from the reference table:", err)
            assert err < 1e-2
        W = np.median(D, 1)
        for c, n in enumerate(names):
            wide.append(dict(dataset=ds, scaling=sc, readout=n, first=W[0, c], second=W[1, c], reported=reported(W[:, c], ds)))
            for b, k in enumerate(niches):
                v = D[:, b, c] - W[:, c]
                rows.append(dict(dataset=ds, scaling=sc, niche=k, readout=n, first=v[0], second=v[1], reported=reported(v, ds)))
df, wd = pd.DataFrame(rows), pd.DataFrame(wide)
run.save_csv(df, "changes")
run.save_csv(wd, "tissue_wide")
out = []
for kind, d, key in [("niche-specific", df, ["niche", "readout"]), ("tissue-wide", wd, ["readout"])]:
    for ds, g in d.groupby("dataset"):
        R = g[g.scaling == "lipid_total"].set_index(key)
        for sc in ["none", "own_total"]:
            S = g[g.scaling == sc].set_index(key).loc[R.index]
            hit = R.reported
            out.append(dict(dataset=ds, kind=kind, scaling=sc, reported_ref=int(hit.sum()), reported_here=int(S.reported.sum()),
                            kept=int((hit & S.reported).sum()),
                            same_sign=int(((np.sign(S["first"]) == np.sign(R["first"])) & (np.sign(S["second"]) == np.sign(R["second"])))[hit].sum()),
                            spearman=pd.concat([R["first"], R["second"]]).reset_index(drop=True).corr(pd.concat([S["first"], S["second"]]).reset_index(drop=True), method="spearman")))
out = pd.DataFrame(out)
run.save_csv(out, "summary")
pd.set_option("display.width", 250)
print(out.round(3).to_string())
for d, key in [(df, ["dataset", "niche", "readout"]), (wd, ["dataset", "readout"])]:
    p = d.pivot(index=key, columns="scaling", values=["first", "second", "reported"])
    print(p[p["reported"].any(axis=1)].to_string(float_format=lambda x: f"{x:.2f}"))
print("run:", run.root)
