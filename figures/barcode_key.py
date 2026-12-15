"""Supplementary Data: barcode key. One sheet per dataset; one row per strip position, in the order the
barcode strips are drawn (lipids, proteins, transcripts / ions), with name (putative for lipids and ions), m/z,
modality, and per niche the value (mean in niche, SD from tissue mean, averaged over brains) and barcode membership.

    python figures/barcode_key.py

Reads the members tables written by the barcode figure scripts; writes outputs/Supplementary Data 1.xlsx.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from vimet.viz.style import molecule_label

F = ROOT / "outputs/figures"
SHEETS = {"Triomic series": ("mouse_brain_ad_triomic", F / "niche_signature/signature_members.csv"),
          "Clozapine series": ("mouse_brain_clozapine", F / "niche_signature_clozapine/signature_members.csv"),
          "Colorectal cancer": ("human_crc_imc", F / "niche_signature_crc/signature_members.csv")}
ORDER = {"lipid": 0, "protein": 1, "transcript": 2}
out = ROOT / "outputs/Supplementary Data 1.xlsx"
with pd.ExcelWriter(out) as xw:
    readme = pd.DataFrame({"Column": ["Position", "Molecule", "m/z", "Modality", "<niche>: value", "<niche>: member"],
                           "Meaning": ["Position of the bar in every barcode strip of this dataset (left to right)",
                                       "Name; lipid and ion names are putative assignments (blank: no assignment)",
                                       "m/z of the ion (lipids and ions)",
                                       "Lipid, protein, transcript or metabolite (all ions of the three-dimensional volumes)",
                                       "Mean in the niche, in standard deviations from the tissue mean, averaged over brains (colorectal cancer: tissues; volumes: all sections)",
                                       "Barcode member: q < 0.05 in every brain (colorectal cancer: tissues from at least two patients; volumes: whole stack, same sign in odd and even sections) with the same sign (circular-shift test, Methods)"]})
    readme.to_excel(xw, sheet_name="Read me", index=False)
    for sheet, (ds, f) in SHEETS.items():
        T = pd.read_csv(f)
        T["Modality"] = T.modality.str.capitalize()
        base = T.drop_duplicates(["channel", "modality"])[["channel", "modality", "Modality"]].copy()
        base["o"] = base.modality.map(ORDER)
        # strip order = channel-table order within each modality (as drawn)
        base["i"] = range(len(base)); base = base.sort_values(["o", "i"])
        base["Position"] = range(1, len(base) + 1)
        lab = base.channel.map(lambda c: molecule_label(c.split(" [")[0], ds))
        base["Molecule"] = lab.str.replace(r" \(m/z [0-9.]+\)$", "", regex=True)
        base["m/z"] = lab.str.extract(r"m/z ([0-9.]+)")[0]
        tab = base[["Position", "Molecule", "m/z", "Modality"]].reset_index(drop=True)
        for niche, g in T.groupby("niche", sort=False):
            g = g.set_index(["channel", "modality"]).loc[list(zip(base.channel, base.modality))]
            tab[f"{niche}: value"] = g.mean_z.round(3).to_numpy()
            tab[f"{niche}: member"] = g.member.map({True: "yes", False: ""}).to_numpy()
        tab.to_excel(xw, sheet_name=sheet, index=False)
        print(sheet, tab.shape, "members:", int((tab.filter(like="member") == "yes").sum().sum()))
    # 3D volumes (Fig. 6, Supplementary Fig. 26): ions in m/z order, as in the strips; putative names as in the figures
    A = pd.read_csv(ROOT / "outputs/runs/annotate_mz/20261111_194150_full/tables/annotations.csv")
    M3 = pd.read_csv(F / "niche_identity_3d/signature_members_3d.csv")
    for sheet in ("Liver metastasis", "Colorectal adenocarcinoma"):
        T = M3[M3.Dataset == sheet].copy()
        ds = T.dataset.iloc[0]
        a = A[A.dataset == ds]
        T["mzv"] = T.ion.str.extract(r"m/z ([0-9.]+)")[0].astype(float)
        ions = T.drop_duplicates("ion").sort_values("mzv")[["ion", "mzv"]].reset_index(drop=True)

        def name(mz):
            j = (a.mz - mz).abs().idxmin() if len(a) else None
            ok = j is not None and abs(a.mz[j] - mz) <= 0.015 and bool(a.top_plausible[j]) and isinstance(a.top[j], str)
            return a.top[j].split(" [")[0] if ok else ""
        tab = pd.DataFrame({"Position": range(1, len(ions) + 1), "Molecule": [i.split(" (m/z")[0] if "(m/z" in i else name(v) for i, v in zip(ions.ion, ions.mzv)],
                            "m/z": ions.mzv.map(lambda v: f"{v:.2f}"), "Modality": "Metabolite"})
        for niche, g in T.groupby("Niche", sort=False):
            g = g.set_index("ion").loc[ions.ion]
            tab[f"{niche}: value"] = g.mean_z.round(3).to_numpy()
            tab[f"{niche}: member"] = g.member.map({True: "yes", False: ""}).to_numpy()
        tab.to_excel(xw, sheet_name=sheet, index=False)
        print(sheet, tab.shape, "named:", int((tab.Molecule != "").sum()), "members:",
              int((tab.filter(like="member") == "yes").sum().sum()))
print(out)
