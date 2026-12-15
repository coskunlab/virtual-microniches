"""Noise ceiling of the 2D cross-modal score (descriptive; never a test). Measured data only. The 2D counterpart of
scripts/59: decides whether the 2D model, like the 3D model at 100 um, already sits close to what the data allow.

    python scripts/61_noise_ceiling_2d.py

Per held-out brain and channel: reliability rho = Pearson correlation between horizontally adjacent measured pixels of
the target as scored by the 2D tests (scripts/48: lipids TIC-normalised over lipids, floored, log1p; proteins and
transcripts log1p; pixels of vimet.eval.msi_matrix). Ceiling = sqrt(max(rho, 0)); conservative (true signal also changes
between neighbours). Compared per channel with the frozen test runs (seed 0): model and best baseline of tests.csv.
Run folder outputs/runs/noise_ceiling_2d/.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from vimet.data import load_sample
from vimet.eval.data import msi_matrix
from vimet.utils.run import start_run

RUNS = ROOT / "outputs/runs"
TESTS = {"mouse_brain_ad_triomic": RUNS / "if_replication/20261113_171256_ad_triomic",
         "mouse_brain_clozapine": RUNS / "if_replication/20261113_170322_clozapine",
         "mouse_brain_ad_he": RUNS / "if_protein_2d/20261113_162003_test_ad_he"}
run = start_run("noise_ceiling_2d", config={"tests": {k: str(v.relative_to(ROOT)) for k, v in TESTS.items()}},
                tag="all")
rows = []
for ds, trun in TESTS.items():
    ch = pd.read_csv(trun / "tables" / "channels.csv")
    if "modality" not in ch:
        ch["modality"] = "protein"
    for sid in sorted(ch.held_out.unique()):
        M = msi_matrix(load_sample(ds, sid))
        X, C = M.X.astype(np.float64), M.channels
        lip = C.index[C.modality == "lipid"].to_numpy()
        grid = -np.ones(M.shape, int); grid[M.rc[:, 0], M.rc[:, 1]] = np.arange(len(M.rc))
        a, b = grid[:, :-1].ravel(), grid[:, 1:].ravel()
        ok = (a >= 0) & (b >= 0); a, b = a[ok], b[ok]
        for mod in ch.modality.unique():
            idx = C.index[C.modality == mod].to_numpy()
            V = X[:, idx]
            if mod == "lipid":
                tic = X[:, lip].sum(1); med = np.median(tic[tic > 0])
                V = V * (med / np.maximum(tic, 0.1 * med))[:, None]
            V = np.log1p(V)
            A, B = V[a] - V[a].mean(0), V[b] - V[b].mean(0)
            rho = (A * B).sum(0) / np.sqrt((A * A).sum(0) * (B * B).sum(0) + 1e-12)
            for j, c in enumerate(idx):
                rows.append(dict(dataset=ds, held_out=sid, modality=mod, channel=C.name.iloc[c], reliability=rho[j],
                                 ceiling_r=float(np.sqrt(max(rho[j], 0)))))
        print(ds, sid, "done", flush=True)
R = pd.DataFrame(rows)
out = []
for ds, trun in TESTS.items():
    ch = pd.read_csv(trun / "tables" / "channels.csv"); te = pd.read_csv(trun / "tables" / "tests.csv")
    if "modality" not in ch:
        ch["modality"] = "protein"; te["modality"] = "protein"
    ch, te = ch[ch.seed == 0], te[te.seed == 0]
    for _, t in te.iterrows():
        c = ch[ch.modality == t.modality]
        w = c[c.method.isin(["model", t.best_baseline])].pivot_table(index=["held_out", "channel"], columns="method",
                                                                      values="pearson_r")
        w = w.rename(columns={"model": "model_r", t.best_baseline: "baseline_r"}).reset_index()
        w["dataset"], w["modality"], w["best_baseline"] = ds, t.modality, t.best_baseline
        out.append(w)
D = pd.concat(out).merge(R, on=["dataset", "held_out", "modality", "channel"], how="left")
D["model_share_of_ceiling"] = D.model_r / D.ceiling_r
D["baseline_share_of_ceiling"] = D.baseline_r / D.ceiling_r
D["room_above_model"] = D.ceiling_r - D.model_r
run.save_csv(D, "channels")
S = D.groupby(["dataset", "modality"])[["ceiling_r", "model_r", "baseline_r", "model_share_of_ceiling",
                                        "room_above_model"]].median()
S["n_channel_brain"] = D.groupby(["dataset", "modality"]).size()
S["unmatched"] = D.groupby(["dataset", "modality"]).ceiling_r.apply(lambda x: int(x.isna().sum()))
run.save_csv(S.reset_index(), "summary")
print(S.round(3).to_string())
