# Ion images of the three-dimensional DESI datasets

These scripts make the per-section inputs in `data/raw/human_crc_desi3d/` and
`data/raw/human_livermet_desi3d/` from the public data. They write to `data/processed/<dataset>/prep_3d/`
so that `data/raw/` is never overwritten; compare the output with `data/raw/` to check a rebuild.

| Step | Colorectal adenocarcinoma (GigaDB 100131) | Liver metastasis (MetaboLights MTBLS282) |
|---|---|---|
| 1. Download | `Colorectal_Adenocarcinoma.h5` from GigaDB 100131 (manual) | `python scripts/prep_3d/download_livermet.py --out <dir>` |
| 2. Select ions | `python scripts/prep_3d/select_ions_3d.py crc --src <h5>` | `python scripts/prep_3d/select_ions_3d.py livermet --src <dir>/raw --top 75` |
| 3. Section images | `python scripts/prep_3d/sections_crc.py --src <h5>` | `python scripts/prep_3d/sections_livermet.py --src <dir>` |

Ion selection: peaks are assigned to 0.01 Da bins (the colorectal file is already binned), bins are ranked by
total intensity over all sections, and the ranking is cut at its knee (`vimet.data.ions.knee_from_scores`):
148 of 8,073 bins in the colorectal adenocarcinoma, 418 of 135,011 in the liver metastasis, of which the 75 most
intense are kept. Tissue borders, H&E annotations and registration were added afterwards (see the dataset YAMLs).
