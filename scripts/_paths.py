"""Shared path utilities for all Conformal-TabDRP scripts."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def detect_colab(mount_drive: bool = False) -> bool:
    """Return True when running in Google Colab; optionally mount Drive."""
    try:
        from google.colab import drive as _colab_drive  # type: ignore
    except ImportError:
        return False
    if mount_drive and not Path("/content/drive/MyDrive").exists():
        _colab_drive.mount("/content/drive", force_remount=False)
    return True


def resolve_roots(
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    mount_colab: bool = False,
) -> tuple[Path, Path]:
    """Resolve (data_root, out_root) with priority: CLI arg > env var > default."""
    detect_colab(mount_drive=mount_colab)

    if data_dir is not None:
        d_root = Path(data_dir).expanduser().resolve()
    elif os.environ.get("CONFORMAL_TABDRP_DATA"):
        d_root = Path(os.environ["CONFORMAL_TABDRP_DATA"]).expanduser().resolve()
    else:
        d_root = REPO_ROOT / "data"

    if out_dir is not None:
        o_root = Path(out_dir).expanduser().resolve()
    elif os.environ.get("CONFORMAL_TABDRP_OUT"):
        o_root = Path(os.environ["CONFORMAL_TABDRP_OUT"]).expanduser().resolve()
    else:
        o_root = REPO_ROOT / "outputs"

    o_root.mkdir(parents=True, exist_ok=True)
    return d_root, o_root


def resolve_stage_dir(out_root: Path, repo_name: str, legacy_name: str | None = None) -> Path:
    """Return stage output directory under out_root, supporting clean repo or legacy Colab layouts.

    Fails loudly if both repo_name and legacy_name exist simultaneously under out_root to prevent
    silent cross-version mixing.
    """
    p_repo = out_root / repo_name
    if legacy_name is None or legacy_name == repo_name:
        return p_repo
    p_leg = out_root / legacy_name
    if p_repo.exists() and p_leg.exists():
        raise RuntimeError(
            f"Ambiguous dual stage directories under {out_root}: both '{repo_name}' and '{legacy_name}' exist. "
            "Remove or consolidate one directory before running."
        )
    return p_leg if p_leg.exists() else p_repo


def resolve_lgbm_dir(
    out_root: Path,
    gdsc_dir: Path,
    override: str | Path | None = None,
) -> Path:
    """Resolve the LightGBM 5-fold prediction cache directory unambiguously.

    Checks `--lgbm-dir` override first, then searches standard script 04 (`audits/`),
    `lightgbm/`, and legacy Colab (`gdsc/final_polish_audit/`) directories. Fails
    loudly when multiple directories contain `lgbm_fp128_fold*_preds.npz` files.
    """
    if override is not None:
        p = Path(override).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Specified --lgbm-dir does not exist: {p}")
        return p

    candidates = [
        out_root / "audits",
        out_root / "lightgbm",
        gdsc_dir / "final_polish_audit",
    ]
    hits = [c for c in candidates if c.is_dir() and any(c.glob("lgbm_fp128_fold*_preds.npz"))]
    if len(hits) > 1:
        raise RuntimeError(
            f"Ambiguous LightGBM prediction caches found in multiple directories: {hits}. "
            "Pass --lgbm-dir explicitly or consolidate into one directory."
        )
    if len(hits) == 1:
        return hits[0]
    return out_root / "audits"


def search_roots(data_root: Path) -> list[Path]:
    """Return candidate directories searched for downloaded datasets."""
    roots = [data_root, REPO_ROOT / "data"]
    for extra in (Path("/content/data"), Path("/content/drevalpy_data"), Path("/content/drive/MyDrive")):
        if extra.exists() and extra not in roots:
            roots.append(extra)
    return roots
