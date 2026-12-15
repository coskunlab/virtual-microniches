"""Pre-test check: how far the Gaussian baseline stays below the noise ceiling in the
liver volume at wider section spacing, to decide whether a pre-registered test of the frozen 3D model at 500 um is
worth running. The Gaussian only; the model is never run here. Descriptive, not a test.

    python scripts/60_gauss_room_3d.py [--gaps 1 2 5]

Gaussian = gauss3d of the withheld-section protocol (scripts/50: sources every k-th section, setting chosen on inner
training sections only, score mask, median r over ions). Gaps 1 and 2 reproduce the published test numbers (check).
Ceiling per section from the noise_ceiling_3d run (scripts/59). Run folder outputs/runs/gauss_room_3d/.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from vimet.eval.heldout3d import HeldOut3D, med_r
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="human_livermet_desi3d")
ap.add_argument("--gaps", type=int, nargs="*", default=[1, 2, 5])
ap.add_argument("--ceiling_run", default="outputs/runs/noise_ceiling_3d/20261116_235803_livermet")
args = ap.parse_args()
run = start_run("gauss_room_3d", config=vars(args), tag=args.dataset.split("_")[1])
H = HeldOut3D(args.dataset)
rows = []
for k in args.gaps:
    for t in [t for t in range(H.n) if t - k >= 0 and t + k < H.n]:
        J = [j for j in range(H.n) if j != t and (j - t) % k == 0]
        st = H.select(t, J, k)
        msk = H.score_mask(t, J)
        rows.append(dict(k=k, spacing_um=k * H.dz, section=H.vol.sections[t].sample_id,
                         gauss_r=med_r(H.gauss(t, J, st)[0][msk], H.truth(t)[msk])))
    print("gap", k, "done", flush=True)
G = pd.DataFrame(rows).merge(pd.read_csv(ROOT / args.ceiling_run / "tables" / "sections.csv")[["section", "ceiling_r"]],
                             on="section")
G["gauss_share_of_ceiling"] = G.gauss_r / G.ceiling_r
G["room_below_ceiling"] = G.ceiling_r - G.gauss_r
run.save_csv(G, "sections")
S = G.groupby("spacing_um")[["ceiling_r", "gauss_r", "gauss_share_of_ceiling", "room_below_ceiling"]].median()
run.save_csv(S.reset_index(), "summary")
print(S.round(3).to_string())
