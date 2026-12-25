"""Generate all 7 publication figures (300-DPI PDF + PNG) directly from verified audit caches.

Replaces the legacy hardcoded plotting script with a single-source-of-truth,
zero-fallback figure generator backed directly by `11_v4_unbiased_audit_and_figures.py`.
Every figure fails loudly on missing prediction caches (zero synthetic data, zero
silent fallback to unmatched dropout=0.15 checkpoints, exact 176,961-row CTRPv2
Zenodo alignment, and unified training-fitted y_tr selection cutoffs).

Usage:
    python scripts/07_generate_figures.py --self-test
    python scripts/07_generate_figures.py --data-dir ./data --out-dir ./outputs --fig-dir ./outputs/figures
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import resolve_roots  # noqa: E402


def _load_v4_module():
    mod_path = Path(__file__).resolve().parent / "11_v4_unbiased_audit_and_figures.py"
    spec = importlib.util.spec_from_file_location("v4_audit_engine", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_all_figures(
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    fig_dir: str | Path | None = None,
    lgbm_dir: str | Path | None = None,
) -> Path:
    """Run the canonical v4 audit and generate all 7 300-DPI PDF+PNG figures."""
    v4 = _load_v4_module()
    v4.run_self_test()
    _, resolved_out = resolve_roots(data_dir=data_dir, out_dir=out_dir)
    paths = v4.resolve_workspace(resolved_out, lgbm_override=Path(lgbm_dir) if lgbm_dir else None)
    if fig_dir is not None:
        paths["fig_out"] = Path(fig_dir).expanduser().resolve()
        paths["fig_out"].mkdir(parents=True, exist_ok=True)
    if data_dir is not None:
        paths["local_dd"] = Path(data_dir).expanduser().resolve() / "drevalpy_data"
        paths["local_dd"].mkdir(parents=True, exist_ok=True)

    splits_dir, ex_data, gdsc_tr, ref_cells, ref_drugs = v4.load_gdsc_split_tables(paths)
    _, ctrp_tr, ctrp_cells, ctrp_drugs = v4.load_ctrpv2_split_tables(paths)

    audit = {}
    audit["block1"], aligned_cache = v4.run_block1_unbiased_uq(paths, gdsc_tr, ctrp_tr, ctrp_cells, ctrp_drugs)
    audit["block2"] = v4.run_block2_conformal_audit(paths)
    audit["block3"] = v4.run_block3_selection_audit(paths, gdsc_tr, ctrp_tr)
    audit["block4"] = v4.run_block4_beataml2_audit(paths)
    audit["block5"] = v4.run_block5_table5_audit(paths, splits_dir, ex_data, ref_cells, ref_drugs)

    out_json = paths["v4_out"] / "v41_final_audit_summary.json"
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    v4.generate_all_v4_figures(paths, audit, aligned_cache)
    return paths["fig_out"]


def main():
    ap = argparse.ArgumentParser(description="Conformal-TabDRP data-driven 300-DPI publication figure generator")
    ap.add_argument("--self-test", action="store_true", help="Run mathematical & tie-handling self-test and exit")
    ap.add_argument("--data-dir", type=str, default=None, help="Input data directory (overrides CONFORMAL_TABDRP_DATA)")
    ap.add_argument("--out-dir", type=str, default=None, help="Outputs/checkpoint root (overrides CONFORMAL_TABDRP_OUT)")
    ap.add_argument("--lgbm-dir", type=str, default=None, help="Explicit LightGBM prediction cache directory")
    ap.add_argument("--fig-dir", type=str, default=None, help="Destination directory for 300-DPI PDF & PNG figures")
    args = ap.parse_args()

    if args.self_test:
        v4 = _load_v4_module()
        v4.run_self_test()
        print("\n[ok] 07_generate_figures.py self-test passed.")
        return

    dest = run_all_figures(data_dir=args.data_dir, out_dir=args.out_dir, fig_dir=args.fig_dir, lgbm_dir=args.lgbm_dir)
    print(f"\n[DONE] All 7 300-DPI figures written to {dest}")


if __name__ == "__main__":
    main()
