"""Shared path utilities for Conformal-TabDRP scripts."""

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


def search_roots(data_root: Path) -> list[Path]:
    """Return candidate directories searched for downloaded datasets."""
    roots = [data_root, REPO_ROOT / "data"]
    for extra in (Path("/content/data"), Path("/content/drive/MyDrive")):
        if extra.exists() and extra not in roots:
            roots.append(extra)
    return roots
