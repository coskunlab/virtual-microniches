"""Putative m/z annotation (level 3: mass match only) of 3D DESI channels against LIPID MAPS.

    python scripts/19_annotate_mz.py [--config config/experiments/annotate_mz.yaml] [--tag ...]

Writes tables/candidates.csv (all matches) and tables/annotations.csv (one row per channel: all candidate names
joined; top = ranked by ion form, lipid class, unoxidised, even chain, |delta|;
13C isotope peaks flagged: a 13C channel is labelled as isotope unless its top candidate is plausible =
[M-H]-, core class, even chain, unoxidised). Labels are "putative"; no single identity is claimed.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import requests

from vimet.utils.config import load_yaml
from vimet.utils.run import start_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/experiments/annotate_mz.yaml")
ap.add_argument("--tag")
args = ap.parse_args()
cfg = load_yaml(ROOT / args.config)
run = start_run(cfg["experiment"], config=cfg, tag=args.tag or "full")
H, H2O = 1.007276, 18.010565
URL = "https://www.lipidmaps.org/rest/moverz/{db}/{mz:.4f}/{ion}/{tol:.4f}/txt"


def query(mz, ion, tol):
    q_mz, q_ion = (mz + H + H2O, "Neutral") if ion == "M-H-H2O" else (mz, ion)
    for attempt in range(4):
        try:
            r = requests.get(URL.format(db=cfg["database"], mz=q_mz, ion=q_ion, tol=tol), timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(2 ** attempt)
    else:
        return None
    out = []
    for line in r.text.replace("<pre>", "").replace("</pre>", "").splitlines()[1:]:
        f = [x.strip() for x in line.split("\t")]
        if len(f) >= 5 and f[3] and f[2] != "Delta":
            out.append(dict(name=f[3], formula=f[4], delta_da=abs(float(f[2] or 0))))
    return out


rows, fails = [], []
for ds, dc in cfg["datasets"].items():
    ch = pd.read_csv(ROOT / f"config/channels/{ds}.tsv", sep="\t")
    jobs = [(r["name"], float(r["mz"]), ion, dc.get("tol_da") or float(r["mz"]) * dc["tol_ppm"] * 1e-6)
            for _, r in ch.iterrows() for ion in cfg["ions"]]
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda j: query(j[1], j[2], j[3]), jobs))
    for (name, mz, ion, tol), hits in zip(jobs, res):
        if hits is None:
            fails.append(dict(dataset=ds, channel=name, ion=ion))
            continue
        rows += [dict(dataset=ds, channel=name, mz=mz, ion=ion, tol_da=tol, **h) for h in hits]
    print(f"{ds}: {len(jobs)} queries", flush=True)

cand = pd.DataFrame(rows)
run.save_csv(cand, "candidates")
if fails:
    run.save_csv(pd.DataFrame(fails), "failed_queries")
# ranking for the displayed top candidate (all candidates kept): [M-H]- first, common mammalian classes,
# unoxidised, even total chain length, then mass error
ION_RANK = {"M-H": 0, "M.Cl": 1, "M-H-H2O": 2}
CLASSES = ["FA", "PE", "PI", "PS", "PG", "PA", "SHexCer", "Cer", "HexCer", "SM", "PC", "LPE", "LPI", "LPS", "LPG",
           "LPA", "LPC", "CL", "DG", "TG", "CE", "MG", "ST", "CAR"]
CORE = 11                        # first 11 classes = core membrane lipids / FA
ann = []
for ds, dc in cfg["datasets"].items():
    ch = pd.read_csv(ROOT / f"config/channels/{ds}.tsv", sep="\t")
    for _, r in ch.iterrows():
        g = cand[(cand.dataset == ds) & (cand.channel == r["name"])] if len(cand) else cand
        if len(g):
            cls = g.name.str.extract(r"^([A-Za-z]+)")[0]
            chain = g.name.str.extract(r"(\d+):\d+")[0].astype(float)
            g = g.assign(ion_rank=g.ion.map(ION_RANK).fillna(9),
                         cls_rank=cls.map(lambda c: CLASSES.index(c) if c in CLASSES else len(CLASSES)),
                         odd=(chain % 2 == 1).astype(int), ox=g.name.str.contains(";O").astype(int))
            g = g.sort_values(["ion_rank", "cls_rank", "ox", "odd", "delta_da"])
            top = g.iloc[0]
            plaus = bool(top.ion_rank == 0 and top.cls_rank < CORE and not top.odd and not top.ox)
            ann.append(dict(dataset=ds, channel=r["name"], mz=r["mz"], n_candidates=g.name.nunique(), top_plausible=plaus,
                            top=f"{top['name']} [{top.ion}]", delta_da=top.delta_da,
                            label=f"{r['name']} ({top['name']}?)",
                            candidates="; ".join(dict.fromkeys(f"{n} [{i}]" for n, i in zip(g.name, g.ion)))))
        else:
            ann.append(dict(dataset=ds, channel=r["name"], mz=r["mz"], n_candidates=0, top="", delta_da=None,
                            label=r["name"], candidates="", top_plausible=False))
ann = pd.DataFrame(ann)
# 13C isotope peak: a channel at mz - 1.00336 exists (same dataset, within tolerance) -> label as isotope
ann["isotope_of"] = ""
for ds, dc in cfg["datasets"].items():
    m = ann.dataset == ds
    mzs = ann.loc[m, "mz"].to_numpy()
    for i in ann.index[m]:
        tol = dc.get("tol_da") or ann.at[i, "mz"] * dc["tol_ppm"] * 1e-6
        j = ann.index[m][abs(mzs - (ann.at[i, "mz"] - 1.003355)) <= max(tol, 0.003)]
        if len(j):
            ann.at[i, "isotope_of"] = ann.at[j[0], "channel"]
            if ann.at[i, "top_plausible"]:     # [M-H]- of a core class, even chain, unoxidised wins; isotope kept as a note
                continue
            ann.at[i, "label"] = f"{ann.at[i, 'channel']} (13C of {ann.at[j[0], 'mz']:.2f})"
run.save_csv(ann, "annotations")
print(f"failed queries: {len(fails)}")
print(ann.groupby("dataset").n_candidates.apply(lambda s: f"{(s > 0).mean():.0%} annotated, median {s.median():.0f}"))
print("run:", run.root)
