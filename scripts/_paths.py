"""Shared path resolution for Conformal-TabDRP reproducibility scripts.

Supports local Linux/macOS/Windows execution out of the box via CLI arguments or
environment variables (`CONFORMAL_TABDRP_DATA`, `CONFORMAL_TABDRP_OUT`), while
preserving optional Google Colab Drive auto-detection when running in Colab.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def detect_colab(mount_drive: bool = False) -> bool:
    """Return True if running inside Google Colab; optionally mount Drive."""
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
    """Resolve `(data_root, out_root)` with priority: CLI arg > env var > default.

    Default local layout:
      - `<repo>/data`    (holds LUDRP GDSC & DrEvalPy CTRPv2/BeatAML2 files)
      - `<repo>/outputs` (holds fold caches, checkpoints, summaries, figures)
    """
    in_colab = detect_colab(mount_drive=mount_colab)
    colab_drive = Path("/content/drive/MyDrive")

    if data_dir is not None:
        d_root = Path(data_dir).expanduser().resolve()
    elif os.environ.get("CONFORMAL_TABDRP_DATA"):
        d_root = Path(os.environ["CONFORMAL_TABDRP_DATA"]).expanduser().resolve()
    elif in_colab and colab_drive.exists():
        d_root = colab_drive
    else:
        d_root = REPO_ROOT / "data"

    if out_dir is not None:
        o_root = Path(out_dir).expanduser().resolve()
    elif os.environ.get("CONFORMAL_TABDRP_OUT"):
        o_root = Path(os.environ["CONFORMAL_TABDRP_OUT"]).expanduser().resolve()
    elif in_colab and (colab_drive / "confLUDRP_checkpoints").exists():
        o_root = colab_drive / "confLUDRP_checkpoints"
    else:
        o_root = REPO_ROOT / "outputs"

    o_root.mkdir(parents=True, exist_ok=True)
    return d_root, o_root


def search_roots(data_root: Path) -> list[Path]:
    """Candidate roots searched for downloaded Zenodo datasets."""
    roots = [data_root, REPO_ROOT / "data"]
    for extra in (Path("/content/ludrp_data"), Path("/content/drevalpy_data"), Path("/content/drive/MyDrive")):
        if extra.exists() and extra not in roots:
            roots.append(extra)
    return roots
