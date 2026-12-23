# Conformal-TabDRP

**Parameter-Efficient Heteroscedastic Tabular Ensembles and Cluster-Aware Conformal Calibration for Cancer Drug Response Prediction**

This repository contains the complete, self-contained code to reproduce all 5-fold Cold-Cell GDSC, external CTRPv2 (zero hyperparameter retuning), 5-seed cross-laboratory BeatAML2 primary *ex vivo* patient transfer, ensemble-size ($K \in \{4, 8, 16, 32\}$) sensitivity, conformal calibration/selection, biological/attribution audits, and publication figures (Figures 1–6 and Supplementary Figure S1) reported in the manuscript.

---

## Repository Structure

```text
Conformal-TabDRP/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── metadata/
│   └── drug_mechanism_map.json            # Deterministic GDSC pharmacology map (23 cytotoxic vs. 341 targeted)
└── scripts/
    ├── _paths.py                          # Shared local/Colab path resolver (CLI > env var > default)
    ├── 01_gdsc_coldcell_benchmark.py      # 5-fold Cold-Cell GDSC FP128 (Tables 1A, 2, 3, 4A, 5)
    ├── 02_ctrpv2_coldcell_benchmark.py    # External 5-fold Cold-Cell CTRPv2, zero retuning (Tables 1B, 2, 3, 4A)
    ├── 03_conformal_granularity_and_ig.py # Mondrian-5/10 vs. Cell-Weighted CP + 5-fold IG & Enrichr (Tables 2, 5)
    ├── 04_lightgbm_coldcell_baseline.py   # Low-RAM 5-fold Cold-Cell GDSC LightGBM + CQR + paired t-tests (Tables 1A, 2, 3)
    ├── 05_beataml2_patient_transfer.py    # 5-seed CTRPv2 -> BeatAML2 483 AML patients + CurveCurator audit (Table 4B)
    ├── 06_coldcell_k_sensitivity.py       # 5-fold Cold-Cell GDSC ensemble-size K in {4,8,16,32} audit (Table S1, Fig. S1)
    └── 07_generate_figures.py             # Generates all 6 Main + 1 Supplementary figures at 300 DPI (PDF & PNG)
```

---

## Installation

Python 3.10+ with PyTorch (CUDA GPU recommended; all experiments were executed on a single NVIDIA Tesla T4 16 GB GPU, except LightGBM which runs on CPU):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Data Preparation

All datasets are publicly available on Zenodo and match the exact feature definitions, splits, and loaders of [Iversen et al. (2026)](https://github.com/PascalIversen/LUDRP) and [DrEvalPy](https://doi.org/10.5281/zenodo.12633909):

1. **GDSC 5-Fold Cold-Cell Data (LUDRP Zenodo Archive — DOI: `10.5281/zenodo.19219090`):**
   - Download `LUDRP_input_data.zip` and extract into `./data/ludrp_data/` (or let `01_gdsc_coldcell_benchmark.py` download it automatically).
   - For exact paired fold comparisons against the 7 published CTRPv2 baselines, optionally place the official LUDRP Zenodo CTRPv2 baseline CSVs (`cv_*_ctrpv2_z_norm/results_0..4.csv`) under `./data/ludrp_zenodo_data/ctrpv2_benchmark/results/`.
2. **CTRPv2 & BeatAML2 Screening Data (DrEvalPy Zenodo Archive — DOI: `10.5281/zenodo.12633909`, Record `24558031`):**
   - Place `CTRPv2.zip` and `BeatAML2.zip` inside `./data/drevalpy_data/`.

Default directories can be overridden for any script via `--data-dir` / `--out-dir` or environment variables `CONFORMAL_TABDRP_DATA` and `CONFORMAL_TABDRP_OUT`. On Google Colab, pass `--colab` to mount Google Drive automatically.

---

## Reproducing All Manuscript Tables and Figures

Run the numbered scripts in order (every fold/seed prediction cache is automatically saved to `./outputs/`, so interrupted runs resume seamlessly without retraining completed folds):

| Step | Command | Reproduces | Approx. Runtime (Tesla T4 / CPU) |
| :--- | :--- | :--- | :--- |
| **1** | `python scripts/01_gdsc_coldcell_benchmark.py` | **Tables 1A, 2, 3, 4A, 5** (4 TabM models $\times$ 5 folds, conformal intervals, three-zone selection, synthetic OOD, pharmacology OLS $M_3$, unseen tissue audit) | ~30 min (T4 GPU) |
| **2** | `python scripts/02_ctrpv2_coldcell_benchmark.py` | **Tables 1B, 2, 3, 4A** (external CTRPv2 zero retuning + paired $t$-tests vs. 7 official Zenodo baselines) | ~15 min (T4 GPU) |
| **3** | `python scripts/03_conformal_granularity_and_ig.py` | **Table 2** ($B \in \{1, 5, 10\}$ Mondrian granularity sweep) & **Table 5** (5-fold Cold-Cell IG stability + Enrichr KEGG/Reactome pathway separation) | ~1 min (T4 GPU) |
| **4** | `python scripts/04_lightgbm_coldcell_baseline.py` | **Tables 1A, 2, 3** (low-RAM 5-fold Cold-Cell GDSC LightGBM + LightGBM-CQR + paired $t$-tests vs. TabM) | ~75 min (CPU, <3 GB RAM) |
| **5** | `python scripts/05_beataml2_patient_transfer.py` | **Table 4B** (5-seed `CTRPv2 -> BeatAML2` transfer to 483 primary *ex vivo* AML patients, shifted conformal coverage, and `|y_z| <= 5.0` `CurveCurator` artifact audit) | ~12 min (T4 GPU) |
| **6** | `python scripts/06_coldcell_k_sensitivity.py` | **Supplementary Table S1 & Fig. S1** (5-fold Cold-Cell GDSC ensemble-size sweep $K \in \{4, 8, 16, 32\}$; reuses locked $K=8$ cache from Step 1) | ~90 min (T4 GPU) |
| **7** | `python scripts/07_generate_figures.py` | **Figures 1–6 & Supplementary Fig. S1** (300-DPI vector `.pdf` and raster `.png` saved to `./outputs/paper1_figures_300dpi/`) | ~20 s (CPU) |

### Example with Custom Paths

```bash
python scripts/01_gdsc_coldcell_benchmark.py --data-dir /path/to/data --out-dir /path/to/outputs
python scripts/07_generate_figures.py --data-dir /path/to/data --out-dir /path/to/outputs --fig-dir ./figures
```

---

## Locked Architecture & Calibration Summary

- **Backbone:** Single shared rank-1 TabM backbone (`n_blocks=3`, `d_block=192`, `k=8`, `dropout=0.15`, raw standardized inputs, no PLE).
- **Coupled `TabM-DRP` (`0.53M` params):** Per-member $(\hat{\mu}_k, \ell_k)$ trained with member-averaged Gaussian NLL (`lr=5e-4`, cosine decay to `1e-5`, `max_epochs=80`, `min_epochs=12`, `patience=15`).
- **Representation-Decoupled `Decoupled-TabM` (`0.68M` params):** Shared TabM mean backbone + separate raw-input variance MLP (`D_in -> 64 -> 64 -> 1`, SiLU, input dropout `0.20`, hidden dropout `0.30`, zero-initialized output layer).
- **Leakage-Free Calibration:** Each fold's validation cell lines (`74` GDSC / `82` CTRPv2) are partitioned 50/50 strictly by cell line into early stopping ($\mathcal{D}_{\text{es}}$: `37` / `41` cells) and conformal calibration ($\mathcal{D}_{\text{cal}}$: `37` / `41` cells). All interval scaling uses the parameter-free Law of Total Variance ($\hat{\sigma}_{\text{tot}} = \sqrt{\hat{\sigma}_{\text{alea}}^2 + \hat{\sigma}_{\text{epi}}^2}$).

---

## Citation

If you use this code or find our benchmarks helpful, please cite our manuscript (citation details to be updated upon publication) alongside the foundational benchmark and method references:

- Iversen, P., Renard, B. Y., & Baum, K. (2026). *Leveraging uncertainty estimates for drug response prediction in cancer cell lines.* Bioinformatics Advances, 6(1), vbag246.
- Gorishniy, Y., Kotelnikov, A., & Babenko, A. (2025). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling.* ICLR 2025.
- Dunn, R., Wasserman, L., & Ramdas, A. (2023). *Distribution-Free Prediction Sets for Two-Layer Hierarchical Models.* JASA, 118(544), 2491–2502.
- Jin, Y., & Candès, E. J. (2023). *Selection by Prediction with Conformal p-values.* JMLR, 24(244), 1–41.

## License

Released under the [MIT License](LICENSE).
