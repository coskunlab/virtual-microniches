"""Noise ceiling of the 3D withheld-section score (descriptive; decides whether a new 3D model round is worth it,
never a test). Measured data only.

    python scripts/59_noise_ceiling_3d.py [--dataset human_livermet_desi3d] [--test_run <he_fine_3d test run>]

For every section and ion: reliability rho = Pearson correlation between horizontally adjacent tissue pixels of the
measured image (signal shared by neighbours / total variance). A prediction of the expected image can correlate with
the measurement at most sqrt(rho) (attenuation by measurement noise); per section the ceiling is the median over ions
of sqrt(max(rho, 0)), matching the score (median over ions of r). Approximate and conservative: true signal also
changes between adjacent pixels, which lowers rho, so the real ceiling is at least this high.
Compared with the model and the Gaussian per section from the test run (seed 0). Run folder outputs/runs/noise_ceiling_3d/.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from vimet.eval.heldout3d import HeldOut3D
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="human_livermet_desi3d")
ap.add_argument("--test_run", default="outputs/runs/he_fine_3d/20261114_150531_test_livermet_k1_s0")
args = ap.parse_args()
run = start_run("noise_ceiling_3d", config=vars(args), tag=args.dataset.split("_")[1])
H = HeldOut3D(args.dataset)
rows = []
for i in range(H.n):
    N, m = H.data[i]                                   # (C, h, w), tissue mask
    pair = m[:, :-1] & m[:, 1:]
    a, b = N[:, :, :-1][:, pair], N[:, :, 1:][:, pair]   # (C, n_pairs)
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    rho = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    rows.append(dict(section=H.vol.sections[i].sample_id, n_pairs=int(pair.sum()),
                     reliability=float(np.median(rho)), ceiling_r=float(np.median(np.sqrt(np.clip(rho, 0, None))))))
C = pd.DataFrame(rows)
T = pd.read_csv(ROOT / args.test_run / "tables" / "sections.csv")
T = T[(T.seed == 0) & T.method.isin(["he_fine", "gauss3d"])].pivot_table(index="held_out", columns="method", values="r")
C = C.merge(T.rename(columns={"he_fine": "model_r", "gauss3d": "gauss_r"}), left_on="section", right_index=True)
C["model_share_of_ceiling"] = C.model_r / C.ceiling_r
C["gauss_share_of_ceiling"] = C.gauss_r / C.ceiling_r
C["room_above_model"] = C.ceiling_r - C.model_r
run.save_csv(C, "sections")
S = C[["ceiling_r", "model_r", "gauss_r", "model_share_of_ceiling", "gauss_share_of_ceiling", "room_above_model"]].median()
run.save_csv(S.rename("median").reset_index(), "summary")
print(C.round(3).to_string())
print(S.round(3).to_string())
