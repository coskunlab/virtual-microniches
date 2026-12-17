# ViMET

**Multimodal virtual microniche-based metabotyping**, in two and three dimensions.

Mass spectrometry imaging (MSI) shows the chemistry of tissue, but it is slow, and its pixels usually cover several
cells. Microscopy is finer, faster and widely available. ViMET predicts the MSI that was not measured from microscopy
of the same tissue. We call these predictions *virtual* images. ViMET then divides measured and virtual images into
niches, regions that share a molecular profile, and describes each niche by its molecular barcode.

This repository holds the code for the paper *Multimodal virtual microniches enable microenvironmental metabotyping in
2D and 3D spatial metabolomics*.

![ViMET workflow in two and three dimensions](docs/vimet_overview.png)

*Top: in 2D, a model trained on other brains predicts the MSI of a section from immunofluorescence (IF) and nuclei.
Bottom: in 3D, sections without MSI are filled by combining a prediction from their own H&E image with a Gaussian
reconstruction from the measured neighbouring sections. In both, niches and their barcodes are read from the result.
Drawn from a synthetic tissue.*

## How ViMET works

### 1. ViMET in 2D: from immunofluorescence to MSI

**Situation:** a brain section has IF but no MSI. The model learns from other brains that have both.

1. **Inputs.** Two IF channels and a nuclear density map. Each MSI pixel (20 µm) covers about 8 × 8 IF pixels (2.6 µm).
   These are stacked as 8 × 8 × 3 = 192 input channels of that MSI pixel, together with a tissue indicator. The detail
   inside each pixel is kept, and the MSI is never upsampled.
2. **Network.** A U-Net with three resolution levels predicts every lipid, protein and transcript channel.
3. **Training.** The squared error against measured MSI pixels. A prediction is the mean of three networks. Proteins
   that the IF already shows are never predicted or scored.
4. **Test.** One brain is held out at a time and compared with its measured MSI, against six baselines (three sets of
   IF features, each with ridge regression and a small neural network) trained on the same brains.

The output features $\mathbf{h}_i$ of the U-Net at pixel $i$ are read out by $K$ linear readouts, weighted by a soft
assignment of the pixel to $K$ learned groups:

```math
\hat{\mathbf{y}}_i = \sum_{k=1}^{K} a_{ik}\left(\mathbf{W}_k^{\top}\mathbf{h}_i + \mathbf{b}_k\right), \qquad \mathbf{a}_i = \mathrm{softmax}\left(\mathbf{U}^{\top}\mathbf{h}_i\right)
```

Code: `src/vimet/crossmodal/`, `scripts/46_if_protein_2d.py`, `scripts/48_if_replication.py`

### 2. ViMET in 3D: filling unmeasured sections

**Situation:** a tissue volume is cut into serial sections. Every section has an H&E image, but only some have MSI.

1. **Gaussian reconstruction.** $g_c$ is the value of ion $c$ expected from the measured neighbouring sections: an
   average weighted by distance in the plane and in depth. Its widths are chosen on the measured sections only.
2. **H&E network.** The U-Net of the 2D model predicts the same section, $f_c$, from its own H&E image, packed onto the
   MSI pixels in the same way.
3. **Blend.** The two are combined with one weight per ion, fitted on measured sections set aside for validation.
4. **Test.** The model was designed on one tumour volume (colorectal adenocarcinoma). With its settings fixed, it was
   trained and tested on another (liver metastasis), by withholding measured sections. In the sparse-acquisition
   analysis, only one section in two, three or four is kept and the rest are filled.

The virtual value of ion $c$ in pixel $i$ is

```math
\hat{x}_{ic} = \alpha_c\, f_c(\mathrm{H\&E})_i + (1 - \alpha_c)\, g_{ic}
```

where the weight $\alpha_c$ lies between 0 and 1. An ion that follows the histology relies on the H&E; an ion that does not
relies on the neighbours.

Code: `src/vimet/eval/heldout3d.py`, `scripts/50_he_fine_3d.py`, `scripts/53_half_acquisition_3d.py`

### 3. Virtual microniches

A niche is a group of MSI pixels with a similar molecular profile. In 2D, each pixel is described by its lipids and by
the same lipids smoothed over its surroundings, reduced by principal component analysis and grouped by k-means. All
brains of a series are clustered together, so they share the same niches. Proteins, transcripts, IF and nuclei are not
used for clustering, so they remain independent measurements of each niche. In 3D, the pixels of all sections of a
volume are clustered together on their ions.

Code: `scripts/17_niches_condition.py` (2D), `scripts/14_niches_3d.py` and `scripts/53_half_acquisition_3d.py` (3D)

### 4. Niche barcodes

The barcode of a niche is the set of molecules that are consistently higher or lower in it than in the rest of the
tissue. The value of channel $c$ in niche $k$ is its mean inside the niche, in standard deviations from the tissue mean:

```math
s_{kc} = \frac{1}{|N_k|}\sum_{i \in N_k}\frac{x_{ic} - \mu_c}{\sigma_c}
```

To belong to the barcode, a channel must pass two checks:

- its absolute value is larger than in circularly shifted copies of the niche map, which keep the shape of the niche but break its
  match with the tissue (false discovery rate below 0.05);
- it has the same sign in every brain of the series or, in 3D, in both halves of the stack.

Code: `src/vimet/eval/barcode.py`, `figures/niche_signature.py`, `figures/niche_signature_3d.py`

### 5. What the virtual images are used for

- **Region-specific changes.** A virtual image shows what tissue structure alone predicts. Subtracting it from the
  measured image leaves the part that structure does not explain (`scripts/52_niche_residuals.py`).
- **Sparse 3D acquisition.** Niches of a whole volume from a fraction of its sections
  (`scripts/53_half_acquisition_3d.py`).
- **Detail below the MSI pixel.** A second, smaller network refines a measured 20 µm image to the 2.6 µm IF grid, so
  that its average over each MSI pixel still equals the measurement. It was tested on MBP, whose own IF is the
  ground truth. Histone H2A.X is used only as an input, because the nuclei were segmented from its IF
  (`src/vimet/subpixel/`, `scripts/50_subpixel_2d.py`, `scripts/60_subpixel_apply.py`).

## Getting started

Python 3.12, with a CUDA GPU for training.

    git clone https://github.com/coskunlab/virtual-microniches.git
    cd virtual-microniches
    pip install -r requirements.txt

Scripts are run from the repository root and find the `vimet` package in `src/` by themselves. Put the data in
`data/raw/<dataset>/<sample>/`, with the file names given in `config/datasets/<dataset>.yaml`, then:

    python scripts/01_check_data.py                                          # check that every sample loads

    # ViMET in 2D: leave one brain out
    python scripts/48_if_replication.py --dataset mouse_brain_ad_triomic

    # ViMET in 3D: withheld sections, then a volume with one section in four measured
    python scripts/50_he_fine_3d.py --mode test
    python scripts/53_half_acquisition_3d.py --dataset human_livermet_desi3d --every 4

Every run writes its settings, a copy of the code and its result tables to `outputs/runs/<experiment>/<run>/`. The
figure scripts read these tables. Some configuration files and figure scripts name the runs used for the paper; replace
these with your own.

Nuclear segmentation (`scripts/02_segment_nuclei.py`) needs Mesmer (DeepCell) in a separate environment. Set
`MESMER_PYTHON` to the Python executable of that environment.

## Data

| Dataset in the paper | Name in the code | Content | Source |
|---|---|---|---|
| Triomic series | `mouse_brain_ad_triomic` | 3 mouse brains; lipids, proteins, transcripts, IF | See Data availability in the paper |
| Clozapine series | `mouse_brain_clozapine` | 3 mouse brains; lipids, proteins, IF | See Data availability in the paper |
| Protein series | `mouse_brain_ad_he` | 2 mouse brains; proteins, IF, H&E | See Data availability in the paper |
| Development series | `mouse_brain_ad_reps` | 3 mouse brain sections; proteins, IF | See Data availability in the paper |
| Colorectal cancer | `human_crc_imc` | 6 tissues; lipids, imaging mass cytometry | Nunes et al., *Nat. Methods* 2024, s41592-024-02392 |
| Colorectal adenocarcinoma, 3D | `human_crc_desi3d` | 26 sections; DESI-MSI, H&E | Oetjen et al. 2015; MetaboLights MTBLS176, GigaDB 100131 |
| Liver metastasis, 3D | `human_livermet_desi3d` | 51 sections; DESI-MSI, H&E | MetaboLights MTBLS282 |

The steps from the public 3D files to ion images are in [`scripts/prep_3d/README.md`](scripts/prep_3d/README.md).

## From figure to code

| Figure | Content | Analysis (`scripts/`) | Figure (`figures/`) |
|---|---|---|---|
| 1 | Overview of ViMET | `48`, `51`, `53_half_acquisition_3d` | `overview`, `schematics_models` |
| 2 | Lipid niches, barcodes, cells | `17`, `20`, `22`, `24` | `niches_condition`, `niche_signature`, `spatial_2d`, `niches_boundaries` |
| 3 | ViMET in 2D on held-out brains | `46`, `48`, `51`, `62` | `crossmodal_2d`, `spatial_2d`, `niche_signature`, `schematics_models` |
| 4 | Region-specific changes | `17`, `18`, `51`, `52_niche_residuals` | `niches_msi_maps`, `niches_condition`, `niche_residuals`, `spatial_2d`, `niche_signature_clozapine`, `schematics` |
| 5 | ViMET in 3D on withheld sections | `10`, `50_he_fine_3d`, `53_half_acquisition_3d` | `he_fine_3d`, `niche_signature_3d`, `schematics_models` |
| 6 | Sparse acquisition, 3D niches | `14`, `25`, `53_half_acquisition_3d` | `sparse_3d`, `niche_signature_3d`, `niche_identity_3d` |

<details>
<summary>Supplementary Figures</summary>

| Supplementary Figure | Analysis (`scripts/`) | Figure (`figures/`) |
|---|---|---|
| 1, 2: datasets | none | `datasets` |
| 3 to 5: niches and barcodes, triomic series | `17`, `51` | `niches_msi_maps`, `spatial_2d`, `signature_supp`, `niche_signature` |
| 6 to 8: niche borders and nuclei | `02`, `20`, `22`, `24` | `spatial_2d`, `niches_boundaries`, `niches_singlecell`, `nuclei_qc` |
| 9: lipid niches and cell types, colorectal cancer | `21` | `niches_celltypes`, `niche_signature_crc` |
| 10 to 12: 2D model, every brain and baseline | `46`, `48`, `51`, `54` | `crossmodal_2d`, `supplement_models`, `scale_maps_2d` |
| 13: noise ceiling and error maps | `59`, `61_noise_ceiling_2d`, `62` | `noise_ceiling`, `error_maps_2d`, `schematics_models` |
| 14: barcodes, clozapine series | `17`, `51` | `niche_signature_clozapine` |
| 15 to 17: sub-pixel output | `50_subpixel_2d`, `52_subpixel_borders`, `60_subpixel_apply` | `schematic_subpixel`, `subpixel_2d`, `subpixel_gallery` |
| 18 to 22: changes between conditions | `17`, `18`, `20`, `24`, `51`, `52_niche_residuals` | `niches_msi_maps`, `supplement_models`, `spatial_2d`, `niche_residuals`, `niches_condition`, `niche_signature_clozapine`, `niches_cells`, `niches_singlecell` |
| 23: 3D model, development and seeds | `50_he_fine_3d`, `53_half_acquisition_3d` | `supplement_models`, `he_fine_3d`, `sparse_3d` |
| 24: ions through depth | `15`, `19`, `53_half_acquisition_3d` | `tracked_ions_3d` |
| 25 to 28: sparse acquisition and 3D niches | `14`, `25`, `53_half_acquisition_3d` | `sparse_3d`, `signature_supp`, `niche_identity_3d`, `niche_signature_3d`, `niches_single_section`, `niches_he` |

Further values in the Methods come from `11` (Gaussian settings), `43` (the earlier model from which the network design
came), `49` (H&E alone), `60_gauss_room_3d`, `61_protein_scaling_check`, `63` and `64` (sensitivity checks).
Supplementary Data 1 is written by `figures/barcode_key.py`.

</details>

## Repository layout

| Folder | Content |
|---|---|
| `src/vimet/` | The `vimet` package: data loading, models, evaluation, plotting |
| `scripts/` | Analyses, one script each; every script starts with a description and its usage |
| `figures/` | One script per group of figure panels |
| `config/` | Datasets, channels and the settings of every analysis |

## Citation

If you use ViMET, please cite *Multimodal virtual microniches enable microenvironmental metabotyping in 2D and 3D
spatial metabolomics* (manuscript in preparation).

## Licence

MIT, see [`LICENSE`](LICENSE). It covers the code, not the datasets.
