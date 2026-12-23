# Conformal-TabDRP

Code and scripts for **Parameter-Efficient Heteroscedastic Tabular Ensembles and Cluster-Aware Conformal Calibration for Cancer Drug Response Prediction**.

## Structure

```text
Conformal-TabDRP/
├── README.md
├── LICENSE
├── requirements.txt
├── metadata/
│   └── drug_mechanism_map.json
└── scripts/
    ├── _paths.py
    ├── 01_gdsc_coldcell_benchmark.py
    ├── 02_ctrpv2_coldcell_benchmark.py
    ├── 03_conformal_granularity_and_ig.py
    ├── 04_lightgbm_coldcell_baseline.py
    ├── 05_beataml2_patient_transfer.py
    ├── 06_coldcell_k_sensitivity.py
    └── 07_generate_figures.py
```

## Installation

Tested with Python 3.10+ and PyTorch with CUDA (single NVIDIA T4 GPU; LightGBM runs on CPU).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

All pharmacogenomic datasets are publicly available on Zenodo:

- **GDSC (5-fold Cold-Cell splits, basal expression, 128-bit Morgan fingerprints, annotations):** Zenodo DOI `10.5281/zenodo.19219090` (`LUDRP_input_data.zip`). Extract to `data/ludrp_data/` (or allow script `01` to fetch it automatically). Optional CTRPv2 baseline CSVs for paired fold tests can be placed under `data/zenodo_baselines/ctrpv2_benchmark/results/`.
- **CTRPv2 and BeatAML2 (`LN_IC50_curvecurator`, RNA-seq, drug SMILES):** Zenodo DOI `10.5281/zenodo.12633909` (archive record `24558031`). Place `CTRPv2.zip` and `BeatAML2.zip` in `data/drevalpy_data/`.

Default paths (`./data` and `./outputs`) can be overridden via `--data-dir` / `--out-dir` or environment variables `CONFORMAL_TABDRP_DATA` and `CONFORMAL_TABDRP_OUT`.

## Usage

Run the scripts sequentially. Per-fold and per-seed prediction caches are written under `outputs/` (`gdsc/`, `ctrpv2/`, `audits/`, `beataml2/`, `k_sensitivity/`, `figures/`) so interrupted runs resume automatically.

```bash
# 1. 5-fold Cold-Cell GDSC benchmark (Tables 1A, 2, 3, 4A, 5)
python scripts/01_gdsc_coldcell_benchmark.py

# 2. External 5-fold Cold-Cell CTRPv2 benchmark without retuning (Tables 1B, 2, 3, 4A)
python scripts/02_ctrpv2_coldcell_benchmark.py

# 3. Mondrian granularity sweep (B in {1, 5, 10}) and 5-fold IG/Enrichr audit (Tables 2, 5)
python scripts/03_conformal_granularity_and_ig.py

# 4. 5-fold Cold-Cell GDSC LightGBM and LightGBM-CQR baseline (Tables 1A, 2, 3)
python scripts/04_lightgbm_coldcell_baseline.py

# 5. 5-seed CTRPv2 -> BeatAML2 primary ex vivo patient transfer (Table 4B)
python scripts/05_beataml2_patient_transfer.py

# 6. 5-fold Cold-Cell GDSC ensemble-size sweep K in {4, 8, 16, 32} (Supplementary Table S1, Fig. S1)
python scripts/06_coldcell_k_sensitivity.py

# 7. Generate all main and supplementary figures (300-DPI PDF and PNG)
python scripts/07_generate_figures.py
```

Example with explicit directories:

```bash
python scripts/01_gdsc_coldcell_benchmark.py --data-dir /path/to/data --out-dir /path/to/outputs
python scripts/07_generate_figures.py --data-dir /path/to/data --out-dir /path/to/outputs --fig-dir ./figures
```

## Citation

If you use this code, please cite our manuscript (reference to be updated upon publication):

```bibtex
@article{conformal_tabdrp_2026,
  title   = {Parameter-Efficient Heteroscedastic Tabular Ensembles and Cluster-Aware Conformal Calibration for Cancer Drug Response Prediction},
  author  = {Authors},
  journal = {Manuscript in submission},
  year    = {2026}
}
```

## License

MIT License (see [LICENSE](LICENSE)).
