# Conformal-TabDRP

Code, verified audit summaries, and reproducible pipeline for **Conformal-TabDRP: Separating Drug Composition from Within-Drug Uncertainty in Cancer Drug Response Prediction**.

## Repository Structure

```text
Conformal-TabDRP/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── metadata/
│   └── drug_mechanism_map.json
├── results/
│   ├── v41_final_audit_summary.json  # Locked 5-fold / 5-seed audit JSON (source for Figs. 1, 4–6, S1 & Tables 1–5, S1–S3)
│   ├── gdsc_recheck_v41.json         # Independent post-resampling tie-aware GDSC bootstrap & strict RepSub check
│   └── ctrp_recheck_v41.json         # Independent post-resampling tie-aware CTRPv2 bootstrap & strict RepSub check
└── scripts/
    ├── _paths.py
    ├── 01_gdsc_coldcell_benchmark.py
    ├── 02_ctrpv2_coldcell_benchmark.py
    ├── 03_conformal_granularity_and_ig.py
    ├── 04_lightgbm_coldcell_baseline.py
    ├── 05_beataml2_patient_transfer.py
    ├── 06_coldcell_k_sensitivity.py
    ├── 07_generate_figures.py
    ├── 08_controlled_ablations_and_audits.py
    ├── 09_within_drug_uq_and_closure.py
    ├── 10_conformal_ols_and_lineage_audit.py
    └── 11_v4_unbiased_audit_and_figures.py
```

## Installation & Verified Environment

Experiments were executed on Python 3.10–3.13 with PyTorch + CUDA (single NVIDIA Tesla T4 GPU for neural training; LightGBM and zero-retraining audits run on CPU). Exact package floors are pinned in `requirements.txt`:

- Core scientific stack: `numpy>=1.24,<2.3`, `pandas>=2.0`, `scipy>=1.11`, `scikit-learn>=1.3`, `matplotlib>=3.8`
- Deep tabular ensemble backbone: `torch>=2.1`, `tabm>=0.0.2`, `rtdl-num-embeddings>=0.0.11`
- Baselines & diagnostics: `lightgbm>=4.1`, `rdkit>=2023.9.1`, `gseapy>=1.1.0`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify chance-corrected ranking skill, exact analytical tie-handling, Lee et al. (2026) HCP quantiles, Section 2.3.4 strict RepSub inversion (`m=37 -> rank 6840`, `m=41 -> rank 7560`), and post-resampling tie-aware cell-cluster bootstrap immediately without data downloads:

```bash
python scripts/11_v4_unbiased_audit_and_figures.py --self-test
python scripts/07_generate_figures.py --self-test
```

## Public Data Sources

All pharmacogenomic datasets are publicly archived on Zenodo:

- **GDSC (5-fold Cold-Cell splits, basal RMA expression, 128-bit Morgan fingerprints, drug annotations):** Zenodo DOI `10.5281/zenodo.19219090` (`LUDRP_input_data.zip`). Extract to `data/ludrp_data/` (or allow script `01` to fetch automatically). Public CTRPv2 baseline predictions for exact 176,961-row paired comparisons (`results_{0..4}.csv`) are hosted at `https://github.com/PascalIversen/LUDRP` and expected under `data/zenodo_baselines/ctrpv2_benchmark/results/`.
- **CTRPv2 and BeatAML2 (`LN_IC50_curvecurator`, RNA-seq, drug SMILES):** Zenodo DOI `10.5281/zenodo.12633909` (DrEvalPy record `24558031`). Place `CTRPv2.zip` and `BeatAML2.zip` in `data/drevalpy_data/` (or allow scripts `02`, `05`, and `11` to stream them automatically).

All scripts share `scripts/_paths.py` (`resolve_roots`, `resolve_stage_dir`, `resolve_lgbm_dir`). Default roots (`./data` and `./outputs`) can be overridden via `--data-dir`, `--out-dir`, `--lgbm-dir`, or environment variables `CONFORMAL_TABDRP_DATA` and `CONFORMAL_TABDRP_OUT`.

## Execution Order & Output-to-Manuscript Mapping

| Step | Command | Outputs (`outputs/...`) | Manuscript Targets |
| :--- | :--- | :--- | :--- |
| 1 | `python scripts/01_gdsc_coldcell_benchmark.py` | `gdsc/pred_cache/*.npz` | Tables 1A, 3, 4, 5A; Figs. 2a, 2c, 3, 4 |
| 2 | `python scripts/02_ctrpv2_coldcell_benchmark.py` | `ctrpv2/pred_cache/*.npz` | Tables 1B, 3, 4, 5A; Figs. 2b, 3, 4 |
| 3 | `python scripts/03_conformal_granularity_and_ig.py` | `gdsc/` & `ctrpv2/` Mondrian sweep | Table 3 (legacy IG superseded by Step 7) |
| 4 | `python scripts/04_lightgbm_coldcell_baseline.py` | `audits/lgbm_fp128_fold{0..4}_preds.npz` | Tables 1A, 2A, 2C, 3, 4; Figs. 2a, 3c |
| 5 | `python scripts/05_beataml2_patient_transfer.py` | `beataml2/pred_cache/*.npz` | Table 5B; Fig. 5b–c |
| 6 | `python scripts/06_coldcell_k_sensitivity.py` | `k_sensitivity/` | Table S1; Fig. S1 |
| 7 | `python scripts/08_controlled_ablations_and_audits.py` | `controlled_ablations/pred_cache/*.npz`, `controlled_ablations/step2_gpu_controls_summary.json` | Tables 1, 2, 5A, S2A–B, S3C; Figs. 2, 5a, 6c |
| 8 | `python scripts/09_within_drug_uq_and_closure.py` | `controlled_ablations/` (matched `d=0.10`) | Tables 1A, 2, S2A, S2C; Fig. 2a, 2c |
| 9 | `python scripts/10_conformal_ols_and_lineage_audit.py` | `step3_final_closure/step3_final_closure_summary.json` (expanded 364-drug OLS sensitivity & lineage parity) | Table S3A–B; Fig. 6b |
| 10 | `python scripts/11_v4_unbiased_audit_and_figures.py` | `v4_final_audit/v41_final_audit_summary.json` & 7 300-DPI figures | Tables 1–5, S2–S3; Figs. 1–6, S1 |
| 10 (alt) | `python scripts/07_generate_figures.py --data-dir ./data --out-dir ./outputs --fig-dir ./outputs/figures` | Same 7 300-DPI PDF + PNG figures | Figs. 1–6, S1 |

**Note on published source JSONs & legacy LightGBM cache:** `results/v41_final_audit_summary.json`, `results/gdsc_recheck_v41.json`, and `results/ctrp_recheck_v41.json` record all locked numerical summaries: all 35 CTRPv2 Zenodo baseline fold alignments (`7 models × 5 folds`, `176,961` matched rows each, `min r > 0.999999`, `max |y_ours - y_Zen| ≈ 0.00984`), per-model and paired cell-cluster bootstrap 95% percentile intervals (`B = 500`, post-resampling tie handling), strict Lee et al. (2026) Section 2.3.4 RepSub (`B = 200`) diagnostics, BeatAML2 row-level and pair-averaged within-drug correlations, exact `scipy.stats.t.sf` 6-variable OLS (`n = 365`, `df = 358`), and verified custom-2,089 ORA source counts. Legacy cached GDSC LightGBM `.npz` files omitted `te_ci`, `te_di`, `y_te`, and `qlo_e`/`qhi_e`; test-row pairing relied on deterministic split extraction order and the three conditional decile cells (`MACCD`, `WDec`, `D10`) used calibration-set decile edges (fresh runs of `scripts/04_lightgbm_coldcell_baseline.py` now save all five fields).

## Citation

If you use this code, please cite our manuscript (reference to be updated upon publication):

```bibtex
@article{heidari2026conformal_tabdrp,
  title   = {Conformal-TabDRP: Separating Drug Composition from Within-Drug Uncertainty in Cancer Drug Response Prediction},
  author  = {Heidari, Amirhossein and Mirrashid, Mohammadmehdi and Kavousi, Kaveh},
  journal = {Manuscript in submission},
  year    = {2026}
}
```

## License

MIT License (see [LICENSE](LICENSE)).
