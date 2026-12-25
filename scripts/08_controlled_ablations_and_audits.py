"""Controlled matched-architecture ablations (K=1 MLP, M=5 independent ensemble, beta-NLL, 2x2 loss factorial), gene-only OOD, gene permutation, member diversity, and 2,089-gene custom-background ORA.

Runs on Google Colab Tesla T4 GPU (fully cached per fold on Google Drive so any
interruption resumes instantly). Executes 4 modular parts:
  Part A (~2 min): Complete CTRPv2 exact row-matched Zenodo comparison, CTRPv2
                   Drug-Mean baseline, CTRPv2 selection cost-benefit (LostAct%,
                   S∩R, proper parametric lfdr), QuantileNN scale audit, and
                   BeatAML2 specimen-vs-patient & CurveCurator column metadata.
  Part D (~2 min): Zero-retraining GPU audits on saved GDSC checkpoints:
                   (1) Gene-only OOD perturbations (binary Morgan FP untouched),
                   (2) Whole-cell Gene-Expression Permutation test (DrEval 2026),
                   (3) Member functional diversity (individual vs ensemble MSE &
                       pairwise member correlation, Zamyatin 2026 / TabM Fig 5),
                   (4) Exact K=8 peak VRAM measurement (fills Table S1),
                   (5) 50-step midpoint IG + completeness check + exact
                       2,089-gene custom-background Fisher/ORA audit.
  Part B (~9 min): Fixed Quantile-TabM (proper per-member pinball loss, fixing
                   learner collusion) on 5-fold GDSC and 5-fold CTRPv2.
  Part C (~25 min): Controlled matched-architecture GDSC 5-fold ablations:
                   (1) Single Heteroscedastic MLP (K=1, [192,192,192], AdamW),
                   (2) True Independent Deep Ensemble (M=5, [192,192,192], 2.51M),
                   (3) 2x2 Loss Factorial missing cells on Decoupled architecture:
                       - Decoupled-Joint-MeanTarget (joint NLL on ensemble mean),
                       - Decoupled-StopGrad-MemberTarget (stop-grad + member var),
                   (4) beta-NLL (beta=0.5, Seitzer et al. 2022) on coupled TabM.

Usage in Colab (GPU T4):
    !pip -q install tabm rdkit gseapy
    %run "/content/drive/MyDrive/08_controlled_ablations_and_audits.py"
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import random
import re
import subprocess
import sys
import time
import warnings
import zipfile
from itertools import combinations
from pathlib import Path

# Auto-install required packages in fresh Colab runtimes (zero-friction 1-click run)
for _mod, _pkg in (("tabm", "tabm"), ("rdkit", "rdkit"), ("gseapy", "gseapy")):
    try:
        __import__(_mod)
    except ImportError:
        print(f"[setup] Installing missing package '{_pkg}' ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import mean_squared_error, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

import tabm  # type: ignore

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 0. UNIFIED PATH DISCOVERY (USES SHARED _paths.py)
# ==============================================================================
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import detect_colab, resolve_roots, resolve_stage_dir, search_roots  # noqa: E402

IN_COLAB = detect_colab(mount_drive=True)
MYDRIVE = Path("/content/drive/MyDrive")
DATA_ROOT, CKPT_ROOT = resolve_roots(
    out_dir=(MYDRIVE / "confLUDRP_checkpoints") if (IN_COLAB and (MYDRIVE / "confLUDRP_checkpoints").exists()) else None
)
GDSC_DIR = resolve_stage_dir(CKPT_ROOT, "gdsc", "paper1_fp128_coldcell_final")
CTRP_DIR = resolve_stage_dir(CKPT_ROOT, "ctrpv2", "paper1_ctrpv2_coldcell_final")
BEAT_DIR = resolve_stage_dir(CKPT_ROOT, "beataml2", "paper1_beataml_transfer_final")
STEP2_OUT = resolve_stage_dir(CKPT_ROOT, "controlled_ablations", "step2_gpu_controls")
STEP2_CACHE = STEP2_OUT / "pred_cache"
STEP2_OUT.mkdir(parents=True, exist_ok=True)
STEP2_CACHE.mkdir(parents=True, exist_ok=True)

LOCAL_DD = Path("/content/drevalpy_data") if IN_COLAB else (DATA_ROOT / "drevalpy_data")
LOCAL_DD.mkdir(parents=True, exist_ok=True)

def locate_zen_ctrp_res() -> Path | None:
    for cand in (
        DATA_ROOT / "zenodo_baselines" / "ctrpv2_benchmark" / "results",
        MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "ctrpv2_benchmark" / "results",
    ):
        if (cand / "cv_pnne_ctrpv2_z_norm" / "results_0.csv").exists():
            return cand
    for root in search_roots(DATA_ROOT):
        if root.exists():
            for p in root.rglob("cv_pnne_ctrpv2_z_norm"):
                if (p / "results_0.csv").exists():
                    return p.parent
    return None

ZEN_CTRP_RES = locate_zen_ctrp_res()

# Shared locked hyperparameters (identical to primary GDSC/CTRPv2 benchmarks)
FOLDS = [0, 1, 2, 3, 4]
D_BLOCK = 192
N_BLOCKS = 3
K_ENS = 8
BACKBONE_DROPOUT = 0.10
VAR_HID = 64
VAR_IN_DROPOUT = 0.20
VAR_HID_DROPOUT = 0.30
LR = 5e-4
WD_MEAN = 1e-3
WD_VAR = 2e-2
MIN_LV, MAX_LV = -6.0, 4.0
BATCH_SIZE = 512
EVAL_BATCH_SIZE = 4096
MAX_EPOCHS = 80
MIN_EPOCHS = 12
PATIENCE = 15
GRAD_CLIP = 1.0
ES_CELL_FRAC = 0.50
SEED_BASE = 42


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 3)


def norm_str(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def locate_gdsc_ex_data() -> Path:
    cands = [
        MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "examples" / "data",
        MYDRIVE / "confLUDRP_data" / "extracted" / "examples" / "data",
        MYDRIVE / "LUDRP_data" / "extracted" / "examples" / "data",
        Path("/content/ludrp_data/examples/data"),
        Path("data/examples/data"),
    ]
    for c in cands:
        if (c / "GDSC" / "drug_fingerprints" / "drug_name_to_demorgan_128_map.npy").exists():
            return c
    for root in (MYDRIVE, Path("/content")):
        if root.exists():
            for p in root.rglob("drug_name_to_demorgan_128_map.npy"):
                return p.parent.parent.parent
    raise FileNotFoundError("Could not locate GDSC examples/data!")


def ensure_dataset_csv(ds_name: str, zenodo_urls: list[str]) -> Path | None:
    """Locate extracted CSV, extract Drive zip, or download from Zenodo."""
    # 1. Already extracted locally or on Drive
    for d in (
        LOCAL_DD / ds_name,
        LOCAL_DD,
        MYDRIVE / "drevalpy_data" / ds_name,
        MYDRIVE / ds_name,
    ):
        cand = d / f"{ds_name}.csv"
        if cand.exists() and (d / "gene_expression.csv").exists():
            return cand

    # 2. Check existing zip on Drive / /content
    zip_p = None
    for zc in (
        MYDRIVE / "drevalpy_data" / f"{ds_name}.zip",
        MYDRIVE / f"{ds_name}.zip",
        LOCAL_DD / f"{ds_name}.zip",
        Path(f"/content/{ds_name}.zip"),
    ):
        if zc.exists() and zc.stat().st_size > 1_000_000 and zipfile.is_zipfile(zc):
            zip_p = zc
            break

    # 3. Auto-download from DrEvalPy Zenodo if not found
    if zip_p is None:
        zip_p = LOCAL_DD / f"{ds_name}.zip"
        got = False
        for url in zenodo_urls:
            print(f"[download] Fetching {ds_name}.zip from {url} ...")
            r = subprocess.run(["curl", "-fL", "-A", "Mozilla/5.0", "-o", str(zip_p), url], capture_output=True)
            if r.returncode == 0 and zip_p.exists() and zipfile.is_zipfile(zip_p) and zip_p.stat().st_size > 1_000_000:
                got = True
                print(f"  [ok] Downloaded {zip_p.stat().st_size / 1e6:.1f} MB")
                break
        if not got:
            print(f"  [warn] Could not locate or download {ds_name}.zip")
            return None

    print(f"[extract] Extracting {zip_p} ({zip_p.stat().st_size/1e6:.1f} MB) -> {LOCAL_DD} ...")
    with zipfile.ZipFile(zip_p, "r") as zf:
        names = zf.namelist()
        has_pref = any(n.startswith(f"{ds_name}/") for n in names)
        dest = LOCAL_DD if has_pref else (LOCAL_DD / ds_name)
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)

    hits = [p for p in LOCAL_DD.rglob(f"{ds_name}.csv") if "results" not in str(p).lower()]
    return hits[0] if hits else None


# ==============================================================================
# SHARED METRICS & CONFORMAL HELPERS
# ==============================================================================
def compute_ma(ae, sigma) -> float:
    s = np.maximum(np.asarray(sigma, np.float64), 1e-8)
    z = np.asarray(ae, np.float64) / s
    qs = np.linspace(0.0, 1.0, 101)
    emp = np.array([
        0.0 if q == 0 else (1.0 if q == 1 else float(np.mean(z <= scipy_stats.norm.ppf((1.0 + q) / 2.0))))
        for q in qs
    ])
    return float(_trapz(np.abs(emp - qs), qs))


def uq_metrics(y, mu, sig, drugs=None) -> dict:
    y = np.asarray(y, np.float64)
    mu = np.asarray(mu, np.float64)
    sig = np.maximum(np.asarray(sig, np.float64), 1e-8)
    ae = np.abs(y - mu)
    e2 = (y - mu) ** 2
    n = len(y)
    order = np.argsort(sig)
    mse = float(np.mean(e2))
    k10 = max(1, int(round(0.10 * n)))
    mse10 = float(np.mean(e2[order[:k10]]))
    red10 = 100.0 * (mse - mse10) / max(mse, 1e-12)
    fracs = np.arange(1, n + 1) / float(n)
    auurc = float(_trapz(np.cumsum(e2[order]) / np.arange(1, n + 1), fracs))
    au_orc = float(_trapz(np.cumsum(e2[np.argsort(ae)]) / np.arange(1, n + 1), fracs))
    rskill = float((mse - auurc) / max(mse - au_orc, 1e-12))
    pear = float(np.corrcoef(y, mu)[0, 1]) if (np.std(y) > 1e-12 and np.std(mu) > 1e-12) else float("nan")
    drug_r = float("nan")
    if drugs is not None:
        df_d = pd.DataFrame({"d": drugs, "y": y, "mu": mu})
        rs = [float(np.corrcoef(g["y"], g["mu"])[0, 1]) for _, g in df_d.groupby("d") if len(g) >= 5 and g["y"].std() > 1e-12 and g["mu"].std() > 1e-12]
        if rs:
            drug_r = float(np.median(rs))
    return {
        "MSE": mse, "Pear_Glob": pear, "Drug_r": drug_r,
        "MSE@10%": mse10, "Red@10%": red10, "AUURC": auurc,
        "RankSkill": rskill, "MA": compute_ma(ae, sig),
    }


def paired_tests_cv(a, b, k_folds=5) -> dict:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = a - b
    mean_d, sd_d = float(np.mean(d)), float(np.std(d, ddof=1))
    _, p_naive = scipy_stats.ttest_rel(a, b)
    se_nb = math.sqrt((1.0 / k_folds + 1.0 / (k_folds - 1.0)) * (sd_d ** 2))
    p_nb = 1.0 if se_nb < 1e-15 else float(2.0 * (1.0 - scipy_stats.t.cdf(abs(mean_d / se_nb), df=k_folds - 1)))
    return {"delta": mean_d, "p_naive": float(p_naive), "p_NB": p_nb}


def exact_q(scores, alpha=0.10) -> float:
    n = len(scores)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(np.sort(scores)[min(max(k - 1, 0), n - 1)])


def weighted_quantile(values, weights, q: float) -> float:
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    pos = np.searchsorted(cw, min(max(q, 0.0), 1.0), side="left")
    return float(v[min(pos, len(v) - 1)])


def bh_select(pvals, q=0.05) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    passed = np.where(p[order] <= (np.arange(1, m + 1) / float(m)) * q)[0]
    sel = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        sel[order[: passed[-1] + 1]] = True
    return sel


def bayesian_lfdr_select(null_probs, q=0.05) -> np.ndarray:
    p = np.asarray(null_probs, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    cum_mean = np.cumsum(p[order]) / np.arange(1, m + 1, dtype=np.float64)
    passed = np.where(cum_mean <= q)[0]
    sel = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        sel[order[: passed[-1] + 1]] = True
    return sel


# ==============================================================================
# PART A: CTRPv2 EXACT ROW-MATCHED ZENODO + CTRPv2 SELECTION + BEATAML2 METADATA
# ==============================================================================
def run_part_a() -> dict:
    print("\n" + "=" * 120)
    print("PART A: CTRPv2 EXACT ROW-MATCHED AUDIT, SELECTION COST-BENEFIT, QUANTILE_NN SCALE & BEATAML2 METADATA")
    print("=" * 120)
    out = {}

    ctrp_csv = ensure_dataset_csv("CTRPv2", [
        "https://zenodo.org/records/24558031/files/CTRPv2.zip?download=1",
        "https://zenodo.org/records/15090801/files/CTRPv2.zip?download=1",
        "https://zenodo.org/records/14615916/files/CTRPv2.zip?download=1",
        "https://zenodo.org/records/12633909/files/CTRPv2.zip?download=1",
    ])
    be_csv = ensure_dataset_csv("BeatAML2", [
        "https://zenodo.org/records/24558031/files/BeatAML2.zip?download=1",
        "https://zenodo.org/records/15090801/files/BeatAML2.zip?download=1",
        "https://zenodo.org/records/12633909/files/BeatAML2.zip?download=1",
    ])

    # --- A1: BeatAML2.csv Specimen vs Patient & Outlier Metadata ---
    if be_csv is not None:
        bdf = pd.read_csv(be_csv, low_memory=False)
        b_valid = bdf.dropna(subset=["LN_IC50_curvecurator"]).copy()
        print(f"\n[BeatAML2.csv Metadata] shape={bdf.shape} | cols={list(bdf.columns)}")
        print(f"  Non-null rows={len(b_valid):,} | unique cell_line_name={b_valid['cell_line_name'].nunique()} | "
              f"sample IDs={b_valid['cell_line_name'].drop_duplicates().head(8).tolist()}")
        for col in bdf.columns:
            if col not in ("cell_line_name", "drug_name", "pubchem_id"):
                print(f"  Col '{col}': nunique={b_valid[col].nunique()}, sample={b_valid[col].dropna().head(4).tolist()}")
        ext = b_valid[b_valid["LN_IC50_curvecurator"].abs() > 15.0]
        print(f"  Extreme rows (|raw LN_IC50| > 15): {len(ext)} rows across {ext['drug_name'].nunique() if 'drug_name' in ext.columns else '?'} drugs")
        if len(ext) > 0:
            show_c = [c for c in bdf.columns if c in ("cell_line_name", "drug_name", "pubchem_id", "LN_IC50_curvecurator", "IC50_curvecurator", "R2", "r2", "p_value", "RMSE", "pEC50", "curve_p_value", "regulation")]
            print(ext[show_c].head(10).to_string(index=False))
        out["beataml_csv_cols"] = list(bdf.columns)
        out["beataml_n_unique_specimens"] = int(b_valid["cell_line_name"].nunique())
        out["beataml_n_extreme_gt15"] = int(len(ext))

    # --- A2: CTRPv2 Exact Row-Matched Comparison + Drug-Mean + Selection Cost-Benefit ---
    ctrp_cache = CTRP_DIR / "pred_cache"
    if ctrp_csv is not None and ctrp_cache.exists():
        from rdkit import Chem, RDLogger  # type: ignore
        RDLogger.DisableLog("rdApp.*")

        ctrp_dir = ctrp_csv.parent
        expr = pd.read_csv(ctrp_dir / "gene_expression.csv", usecols=["cell_line_name"])
        expr_cells = set(expr["cell_line_name"].map(norm_str))

        r = pd.read_csv(ctrp_dir / "CTRPv2.csv", usecols=lambda c: c in ("cell_line_name", "drug_name", "pubchem_id", "LN_IC50_curvecurator"), low_memory=False)
        r = r.dropna(subset=["LN_IC50_curvecurator"]).rename(columns={"LN_IC50_curvecurator": "y"})
        r["cl_n"] = r["cell_line_name"].map(norm_str)
        r["dr_n"] = r["drug_name"].map(norm_str)

        s_df = pd.read_csv(ctrp_dir / "drug_smiles.csv")
        dcol = "drug_name" if "drug_name" in s_df.columns else s_df.columns[0]
        scol = "canonical_smiles" if "canonical_smiles" in s_df.columns else next(c for c in s_df.columns if "smiles" in c.lower())
        valid_dr = {
            norm_str(nm) for nm, sm in zip(s_df[dcol], s_df[scol])
            if isinstance(sm, str) and sm.strip() and (Chem.MolFromSmiles(sm) is not None)
        }

        valid_cells = sorted(set(r["cl_n"]) & expr_cells)
        folds = [set(a) for a in np.array_split(np.random.default_rng(0).permutation(valid_cells), 5)]
        r_filt = r[r["cl_n"].isin(expr_cells) & r["dr_n"].isin(valid_dr)].reset_index(drop=True)
        all_cells = sorted(r_filt["cl_n"].unique())
        all_drugs = sorted(r_filt["dr_n"].unique())
        d2i = {d: i for i, d in enumerate(all_drugs)}
        r_filt["di"] = r_filt["dr_n"].map(d2i).astype(np.int64)

        p0_chk = np.load(ctrp_cache / "standard_d2_ctrpv2_fold0_preds.npz")
        print(f"\n[CTRPv2 Loader Verified] cells={len(all_cells)} (max ci={int(p0_chk['te_ci'].max())}), "
              f"drugs={len(all_drugs)} (max di={int(p0_chk['te_di'].max())}), rows={len(r_filt):,}")

        # 1) CTRPv2 Drug-Mean Baseline
        dm_rows, tr_data = [], {}
        for f in FOLDS:
            te_c = folds[f]
            pool = sorted(set().union(*[folds[i] for i in FOLDS if i != f]))
            pool = np.random.default_rng(100 + f).permutation(pool)
            n_val = max(1, len(pool) // 8)
            tr_c = set(pool[n_val:])
            df_tr = r_filt[r_filt["cl_n"].isin(tr_c)]
            df_te = r_filt[r_filt["cl_n"].isin(te_c)]
            ym, ys = float(df_tr["y"].mean()), float(df_tr["y"].std(ddof=0))
            tr_z = (df_tr["y"].values - ym) / ys
            te_z = (df_te["y"].values - ym) / ys
            tr_data[f] = (df_tr["di"].to_numpy(np.int64), tr_z)
            tmp = pd.DataFrame({"d": df_tr["dr_n"].values, "z": tr_z})
            dmu = tmp.groupby("d")["z"].mean().to_dict()
            dsd = tmp.groupby("d")["z"].std().fillna(1.0).to_dict()
            mu_dm = np.array([dmu.get(d, 0.0) for d in df_te["dr_n"].values], dtype=np.float64)
            sd_dm = np.array([max(dsd.get(d, 1.0), 1e-6) for d in df_te["dr_n"].values], dtype=np.float64)
            dm_rows.append(uq_metrics(te_z, mu_dm, sd_dm, drugs=df_te["dr_n"].values))
        df_dm = pd.DataFrame(dm_rows)
        out["ctrpv2_drug_mean"] = {c: {"mean": float(df_dm[c].mean()), "sd": float(df_dm[c].std(ddof=1))} for c in df_dm.columns}
        print(f"[CTRPv2 Drug-Mean Baseline] MSE={df_dm['MSE'].mean():.4f}±{df_dm['MSE'].std():.4f} | "
              f"Pear_Glob={df_dm['Pear_Glob'].mean():.4f} | MSE@10%={df_dm['MSE@10%'].mean():.4f} ({df_dm['Red@10%'].mean():.1f}%) | "
              f"AUURC={df_dm['AUURC'].mean():.4f} | RankSkill={df_dm['RankSkill'].mean():.4f} | MA={df_dm['MA'].mean():.4f}")

        # 2) Zenodo Exact Row-Matched Comparison & QuantileNN Scale Audit
        if ZEN_CTRP_RES is not None and (ZEN_CTRP_RES / "cv_pnne_ctrpv2_z_norm" / "results_0.csv").exists():
            # QuantileNN scale check
            ma_raw, ma_70, ma_90, um = [], [], [], []
            for f in FOLDS:
                qdf = pd.read_csv(ZEN_CTRP_RES / "cv_qfn_ctrpv2_z_norm" / f"results_{f}.csv")
                ae = np.abs(qdf["response"].values - qdf["y_preds"].values)
                u = np.maximum(qdf["y_uncertainty"].values, 1e-12)
                um.append(float(np.mean(u)))
                ma_raw.append(compute_ma(ae, u))
                ma_70.append(compute_ma(ae, u / (2.0 * scipy_stats.norm.ppf(0.85))))
                ma_90.append(compute_ma(ae, u / (2.0 * scipy_stats.norm.ppf(0.95))))
            print(f"\n[QuantileNN Zenodo Scale Audit] mean(u)={np.mean(um):.4f} | "
                  f"MA(raw u)={np.mean(ma_raw):.4f} | MA(u/2z_0.85 [70%])={np.mean(ma_70):.4f} | MA(u/2z_0.95 [90%])={np.mean(ma_90):.4f}")
            out["qfn_scale_audit"] = {
                "mean_u": float(np.mean(um)), "MA_raw": float(np.mean(ma_raw)),
                "MA_70": float(np.mean(ma_70)), "MA_90": float(np.mean(ma_90)),
            }

            zen_models = {
                "cv_pnne_ctrpv2_z_norm": "GaussNNEns", "cv_pnn_ctrpv2_z_norm": "GaussNN",
                "cv_rf_ctrpv2_z_norm": "RandomForest", "cv_qfn_ctrpv2_z_norm": "QuantileNN",
                "cv_edl_ctrpv2_z_norm": "EvidentialDL", "cv_mcd_ctrpv2_z_norm": "MCDropout",
                "cv_br_ctrpv2_z_norm": "BayesianRidge",
            }
            our_models = ["standard_d2", "decoupled_joint", "cqr_quantile"]
            m_ours = {m: [] for m in our_models}
            m_zen = {v: [] for v in zen_models.values()}
            tot_m, tot_o, tot_z = 0, 0, 0
            unm_pnne_mse, unm_rf_mse = [], []

            for f in FOLDS:
                z_ref = pd.read_csv(ZEN_CTRP_RES / "cv_pnne_ctrpv2_z_norm" / f"results_{f}.csv")
                z_ref["cl_n"] = z_ref["cell_lines"].astype(str).map(norm_str)
                z_ref["dr_n"] = z_ref["drugs"].astype(str).map(norm_str)
                z_ref["occ"] = z_ref.groupby(["cl_n", "dr_n"]).cumcount()

                p0 = np.load(ctrp_cache / f"standard_d2_ctrpv2_fold{f}_preds.npz")
                o_df = pd.DataFrame({
                    "cl_n": [all_cells[i] for i in p0["te_ci"]],
                    "dr_n": [all_drugs[j] for j in p0["te_di"]],
                    "o_idx": np.arange(len(p0["te_ci"])),
                })
                o_df["occ"] = o_df.groupby(["cl_n", "dr_n"]).cumcount()

                mrg = o_df.merge(
                    z_ref[["cl_n", "dr_n", "occ", "response"]].assign(z_idx=np.arange(len(z_ref))),
                    on=["cl_n", "dr_n", "occ"], how="inner",
                )
                o_idx, z_idx = mrg["o_idx"].to_numpy(np.int64), mrg["z_idx"].to_numpy(np.int64)
                dr_arr = mrg["dr_n"].to_numpy()
                tot_m += len(mrg); tot_o += len(o_df); tot_z += len(z_ref)

                if f == 0:
                    okey = set(zip(o_df["cl_n"], o_df["dr_n"], o_df["occ"]))
                    zkey = set(zip(z_ref["cl_n"], z_ref["dr_n"], z_ref["occ"]))
                    zonly = zkey - okey
                    zonly_dup = sum(1 for _, _, oc in zonly if oc > 0)
                    zonly_dr = sorted({d for _, d, _ in zonly})
                    print(f"[F0 Row Diff] ours={len(o_df):,}, zen={len(z_ref):,}, matched={len(mrg):,}, "
                          f"zen_only={len(zonly):,} (dup_occ={zonly_dup}, uniq_drugs={len(zonly_dr)}, sample={zonly_dr[:8]})")

                # Unmatched Zenodo-only MSE check
                matched_zset = set(z_idx.tolist())
                unm_mask = np.array([i not in matched_zset for i in range(len(z_ref))])
                if unm_mask.any():
                    unm_pnne_mse.append(float(np.mean((z_ref["response"].values[unm_mask] - z_ref["y_preds"].values[unm_mask]) ** 2)))
                    z_rf = pd.read_csv(ZEN_CTRP_RES / "cv_rf_ctrpv2_z_norm" / f"results_{f}.csv")
                    unm_rf_mse.append(float(np.mean((z_rf["response"].values[unm_mask] - z_rf["y_preds"].values[unm_mask]) ** 2)))

                for m in our_models:
                    pm = np.load(ctrp_cache / f"{m}_ctrpv2_fold{f}_preds.npz")
                    m_ours[m].append(uq_metrics(pm["y_te"][o_idx], pm["mu_t"][o_idx], pm["s_t"][o_idx], drugs=dr_arr))

                for folder, nice in zen_models.items():
                    zdf = pd.read_csv(ZEN_CTRP_RES / folder / f"results_{f}.csv")
                    y_z = zdf["response"].to_numpy(np.float64)[z_idx]
                    mu_z = zdf["y_preds"].to_numpy(np.float64)[z_idx]
                    u_z = np.maximum(zdf["y_uncertainty"].to_numpy(np.float64)[z_idx], 1e-12)
                    # Fixed a priori official LUDRP uncertainty scale (zero test-set selection)
                    if nice == "QuantileNN":
                        sig_z = u_z / (2.0 * scipy_stats.norm.ppf(0.95))
                    elif nice in ("GaussNNEns", "GaussNN", "RandomForest", "EvidentialDL"):
                        sig_z = np.sqrt(u_z)
                    else:  # MCDropout, BayesianRidge store predictive SD directly
                        sig_z = u_z
                    m_zen[nice].append(uq_metrics(y_z, mu_z, sig_z, drugs=dr_arr))

            print(f"\n[EXACT INTERSECTION CTRPv2] Matched={tot_m:,} / Ours={tot_o:,} / Zenodo={tot_z:,}")
            if unm_pnne_mse:
                print(f"  Unmatched Zenodo-only rows MSE: GaussNNEns={np.mean(unm_pnne_mse):.4f} | RF={np.mean(unm_rf_mse):.4f}")
            out["ctrpv2_exact_matched"] = {"n_matched": tot_m, "models": {}, "paired_tests": {}}
            for lbl, rows in [(f"OURS|{m}", m_ours[m]) for m in our_models] + [(f"ZEN|{k}", m_zen[k]) for k in zen_models.values()]:
                dfm = pd.DataFrame(rows)
                out["ctrpv2_exact_matched"]["models"][lbl] = {c: {"mean": float(dfm[c].mean()), "sd": float(dfm[c].std(ddof=1))} for c in dfm.columns}
                print(f"  {lbl:22s} | MSE={dfm['MSE'].mean():.4f}±{dfm['MSE'].std():.4f} | Drug_r={dfm['Drug_r'].mean():.4f}±{dfm['Drug_r'].std():.4f} | "
                      f"MSE@10%={dfm['MSE@10%'].mean():.4f}±{dfm['MSE@10%'].std():.4f} | AUURC={dfm['AUURC'].mean():.4f}±{dfm['AUURC'].std():.4f} | "
                      f"Skill={dfm['RankSkill'].mean():.4f}±{dfm['RankSkill'].std():.4f} | MA={dfm['MA'].mean():.4f}±{dfm['MA'].std():.4f}")

            print("\n--- EXACT INTERSECTION CTRPv2 PAIRED TESTS (Naive p vs. Nadeau-Bengio p) ---")
            for m in ("standard_d2", "decoupled_joint"):
                dfa = pd.DataFrame(m_ours[m])
                for ref in ("GaussNNEns", "RandomForest"):
                    dfb = pd.DataFrame(m_zen[ref])
                    k = f"{m}_vs_{ref}"
                    out["ctrpv2_exact_matched"]["paired_tests"][k] = {}
                    pts = []
                    for col in ("MSE", "MSE@10%", "AUURC", "RankSkill", "MA"):
                        pt = paired_tests_cv(dfa[col], dfb[col])
                        out["ctrpv2_exact_matched"]["paired_tests"][k][col] = pt
                        pts.append(f"{col}: Δ={pt['delta']:+.4f} (p={pt['p_naive']:.4f}, NB={pt['p_NB']:.4f})")
                    print(f"  {k:30s} | " + " | ".join(pts))

        # 3) CTRPv2 Selection Cost-Benefit Audit (LostAct%, S∩R, Proper Local-FDR, Full SDs)
        print("\n--- CTRPv2 CONFORMAL SELECTION COST-BENEFIT AUDIT (BAI EXACT S∩R + LOST ACTIVES + PROPER LFDR) ---")
        out["ctrpv2_selection"] = {}
        for m in ("standard_d2", "decoupled_joint"):
            out["ctrpv2_selection"][m] = {}
            for mode, q_fdr in [("global_q20", 0.05), ("global_q20", 0.10), ("per_drug_q20", 0.10)]:
                rkey = f"{mode}_q{int(q_fdr*100):02d}"
                by_m = {}
                for f in FOLDS:
                    z = np.load(ctrp_cache / f"{m}_ctrpv2_fold{f}_preds.npz")
                    tr_di, tr_y = tr_data[f]
                    y_c, mu_c, s_c = z["y_cal"].astype(np.float64), z["mu_c"].astype(np.float64), np.maximum(z["s_c"].astype(np.float64), 1e-8)
                    y_t, mu_t, s_t = z["y_te"].astype(np.float64), z["mu_t"].astype(np.float64), np.maximum(z["s_t"].astype(np.float64), 1e-8)
                    s_e = np.maximum(z["s_e"].astype(np.float64), 1e-8)
                    cal_di, te_di = z["cal_di"], z["te_di"]
                    if mode == "global_q20":
                        cv = float(np.quantile(tr_y, 0.20))
                        c_cal, c_te = np.full(len(y_c), cv), np.full(len(y_t), cv)
                    else:
                        dq = pd.DataFrame({"d": tr_di, "y": tr_y}).groupby("d")["y"].quantile(0.20).to_dict()
                        gv = float(np.quantile(tr_y, 0.20))
                        c_cal = np.array([dq.get(int(d), gv) for d in cal_di], dtype=np.float64)
                        c_te = np.array([dq.get(int(d), gv) for d in te_di], dtype=np.float64)
                    med_es = float(np.median(s_e))
                    s_sf_c, s_sf_t = np.sqrt(s_c ** 2 + med_es ** 2), np.sqrt(s_t ** 2 + med_es ** 2)
                    is_act = (y_t < c_te)
                    n_act = max(1, int(is_act.sum()))
                    n_c = len(y_c)

                    # Proper parametric lfdr
                    p_ng = 1.0 - scipy_stats.norm.cdf((c_te - mu_t) / s_t)
                    sel_l, rem_l = bayesian_lfdr_select(p_ng, q_fdr), bayesian_lfdr_select(1.0 - p_ng, q_fdr)
                    ov_l = int((sel_l & rem_l).sum())
                    zg_l, zr_l = sel_l & (~rem_l), rem_l & (~sel_l)
                    lost_l = int((zr_l & is_act).sum())
                    by_m.setdefault("1b_Param_LocalFDR", []).append({
                        "Power%": 100.0 * float((zg_l & is_act).sum()) / n_act,
                        "FDP": float((zg_l & ~is_act).sum()) / max(int(zg_l.sum()), 1),
                        "Removed%": 100.0 * float(zr_l.mean()), "FOR": float(lost_l) / max(int(zr_l.sum()), 1),
                        "LostAct_n": float(lost_l), "LostAct_%": 100.0 * float(lost_l) / n_act,
                        "RetSens%": 100.0 * (1.0 - float(lost_l) / n_act), "Overlap_SR": float(ov_l),
                    })

                    for nm, sc_c, sc_t in [
                        ("2_CS_Clip", c_cal - mu_c, c_te - mu_t),
                        ("3_CS_SoftFl_q50", (c_cal - mu_c) / s_sf_c, (c_te - mu_t) / s_sf_t),
                        ("4_CS_UQ_Raw", (c_cal - mu_c) / s_c, (c_te - mu_t) / s_t),
                    ]:
                        nv = np.sort(sc_c[y_c >= c_cal])
                        p_s = (1.0 + (len(nv) - np.searchsorted(nv, sc_t, side="left"))) / float(n_c + 1)
                        nr = np.sort((-sc_c)[y_c < c_cal])
                        p_r = (1.0 + (len(nr) - np.searchsorted(nr, -sc_t, side="left"))) / float(n_c + 1)
                        sel, rem = bh_select(p_s, q_fdr), bh_select(p_r, q_fdr)
                        ov = int((sel & rem).sum())
                        zg, zr = sel & (~rem), rem & (~sel)
                        lost = int((zr & is_act).sum())
                        by_m.setdefault(nm, []).append({
                            "Power%": 100.0 * float((zg & is_act).sum()) / n_act,
                            "FDP": float((zg & ~is_act).sum()) / max(int(zg.sum()), 1),
                            "Removed%": 100.0 * float(zr.mean()), "FOR": float(lost) / max(int(zr.sum()), 1),
                            "LostAct_n": float(lost), "LostAct_%": 100.0 * float(lost) / n_act,
                            "RetSens%": 100.0 * (1.0 - float(lost) / n_act), "Overlap_SR": float(ov),
                        })
                print(f"  [{m} | {rkey}]")
                out["ctrpv2_selection"][m][rkey] = {}
                for nm, rows in by_m.items():
                    dfm = pd.DataFrame(rows)
                    out["ctrpv2_selection"][m][rkey][nm] = {c: {"mean": float(dfm[c].mean()), "sd": float(dfm[c].std(ddof=1)), "min": float(dfm[c].min()), "max": float(dfm[c].max())} for c in dfm.columns}
                    print(f"    {nm:18s} | Pwr={dfm['Power%'].mean():5.2f}±{dfm['Power%'].std():4.2f}% | "
                          f"FDP={dfm['FDP'].mean():.4f} [{dfm['FDP'].min():.3f},{dfm['FDP'].max():.3f}] | "
                          f"Rem={dfm['Removed%'].mean():5.2f}% | FOR={dfm['FOR'].mean():.4f} [{dfm['FOR'].min():.3f},{dfm['FOR'].max():.3f}] | "
                          f"LostAct={dfm['LostAct_n'].mean():4.0f} ({dfm['LostAct_%'].mean():4.1f}%, RetSens={dfm['RetSens%'].mean():4.1f}%) | S∩R={dfm['Overlap_SR'].mean():.1f}")
    return out


# ==============================================================================
# MODEL DEFINITIONS FOR PARTS B, C, D
# ==============================================================================
def _make_tabm_backbone(d_in, d_out, k=K_ENS, d_block=D_BLOCK, n_blocks=N_BLOCKS, dropout=BACKBONE_DROPOUT):
    kw = dict(n_num_features=d_in, cat_cardinalities=[], d_out=d_out, num_embeddings=None, k=k, d_block=d_block, n_blocks=n_blocks, dropout=dropout)
    return tabm.TabM.make(**kw)


class StandardTabMHet(nn.Module):
    def __init__(self, d_in, k=K_ENS):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=2, k=k)

    def forward(self, x):
        out = self.net(x, None)
        return out[..., 0], out[..., 1]


class DecoupledTabMArchitecture(nn.Module):
    def __init__(self, d_in, k=K_ENS):
        super().__init__()
        self.tabm_mean = _make_tabm_backbone(d_in, d_out=1, k=k)
        self.var_head = nn.Sequential(
            nn.Dropout(VAR_IN_DROPOUT),
            nn.Linear(d_in, VAR_HID), nn.SiLU(), nn.Dropout(VAR_HID_DROPOUT),
            nn.Linear(VAR_HID, VAR_HID), nn.SiLU(), nn.Dropout(VAR_HID_DROPOUT),
            nn.Linear(VAR_HID, 1),
        )
        nn.init.zeros_(self.var_head[-1].weight)
        nn.init.zeros_(self.var_head[-1].bias)

    def forward(self, x):
        return self.tabm_mean(x, None).squeeze(-1), self.var_head(x).squeeze(-1)


class QuantileTabMPerMember(nn.Module):
    """FIXED Quantile-TabM: returns (B, K, 3) so pinball loss is computed PER MEMBER k."""
    def __init__(self, d_in, k=K_ENS):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=3, k=k)

    def forward(self, x):
        return self.net(x, None)  # (B, K, 3)


class SingleHetMLP(nn.Module):
    """Exact matched-architecture plain MLP (3 blocks x 192, ReLU, dropout 0.15, d_out=2)."""
    def __init__(self, d_in):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(d_in, D_BLOCK), nn.ReLU(), nn.Dropout(BACKBONE_DROPOUT),
            nn.Linear(D_BLOCK, D_BLOCK), nn.ReLU(), nn.Dropout(BACKBONE_DROPOUT),
            nn.Linear(D_BLOCK, D_BLOCK), nn.ReLU(), nn.Dropout(BACKBONE_DROPOUT),
        )
        self.head = nn.Linear(D_BLOCK, 2)

    def forward(self, x):
        out = self.head(self.backbone(x))
        return out[:, 0], out[:, 1]


def make_opt(model):
    bb, vh, nd = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_w = name.endswith(".weight")
        is_ad = ("adapter" in name) or name.endswith(".r") or name.endswith(".s")
        if is_w and ("var_head." in name):
            vh.append(p)
        elif is_w and (not is_ad) and (("backbone.blocks." in name) or ("backbone." in name)):
            bb.append(p)
        else:
            nd.append(p)
    groups = []
    if bb:
        groups.append({"params": bb, "weight_decay": WD_MEAN})
    if vh:
        groups.append({"params": vh, "weight_decay": WD_VAR})
    if nd:
        groups.append({"params": nd, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=LR)


def cpu_sd(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def load_gdsc_arrays():
    ex_data = locate_gdsc_ex_data()
    splits_dir = ex_data / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices"
    with np.load(GDSC_DIR / "X_expr_aligned_924_arcsinh.npz", allow_pickle=True) as z:
        X_expr_raw = z["X_expr"].astype(np.float32)
        ref_cells = list(z["cells"])
        gene_names = list(z["genes"])
    f0 = np.load(splits_dir / "drug_response_matrices_cell_lines_cold_start_z_norm_fold0.npy", allow_pickle=True).item()
    ref_drugs = f0["train"].columns.astype(str).tolist()
    c2i = {c: i for i, c in enumerate(ref_cells)}
    d2i = {d: i for i, d in enumerate(ref_drugs)}
    fp_raw = np.load(ex_data / "GDSC" / "drug_fingerprints" / "drug_name_to_demorgan_128_map.npy", allow_pickle=True).item()
    fp_low = {str(k).strip().lower(): np.asarray(v, dtype=np.float32) for k, v in fp_raw.items()}
    X_drug = np.stack([fp_raw[d] if d in fp_raw else fp_low[d.strip().lower()] for d in ref_drugs], axis=0).astype(np.float32)

    def extract_triplets(df_mat):
        df_a = df_mat.copy()
        df_a.index, df_a.columns = df_a.index.astype(str), df_a.columns.astype(str)
        vals = df_a.to_numpy(dtype=np.float32)
        rl, cl = np.where(np.isfinite(vals))
        return (
            np.array([c2i[df_a.index[r]] for r in rl], dtype=np.int64),
            np.array([d2i[df_a.columns[c]] for c in cl], dtype=np.int64),
            vals[rl, cl].astype(np.float32),
        )

    fpacks = {}
    for f in FOLDS:
        fd = np.load(splits_dir / f"drug_response_matrices_cell_lines_cold_start_z_norm_fold{f}.npy", allow_pickle=True).item()
        tr_ci, tr_di, tr_y = extract_triplets(fd["train"])
        va_ci, va_di, va_y = extract_triplets(fd["validation"] if "validation" in fd else fd["val"])
        te_ci, te_di, te_y = extract_triplets(fd["test"])
        va_sorted = np.array(sorted(set(va_ci.tolist())), dtype=np.int64)
        perm_vc = np.random.default_rng(SEED_BASE + 100 * f + 999).permutation(va_sorted)
        n_es = max(1, int(round(len(perm_vc) * ES_CELL_FRAC)))
        es_set, cal_set = set(perm_vc[:n_es].tolist()), set(perm_vc[n_es:].tolist())
        m_es, m_cal = np.isin(va_ci, list(es_set)), np.isin(va_ci, list(cal_set))
        fpacks[f] = {
            "tr_ci": tr_ci, "tr_di": tr_di, "tr_y": tr_y,
            "es_ci": va_ci[m_es], "es_di": va_di[m_es], "es_y": va_y[m_es],
            "cal_ci": va_ci[m_cal], "cal_di": va_di[m_cal], "cal_y": va_y[m_cal],
            "te_ci": te_ci, "te_di": te_di, "te_y": te_y,
        }
    return X_expr_raw, X_drug, ref_cells, ref_drugs, gene_names, fpacks


# ==============================================================================
# PART D: ZERO-RETRAINING GPU AUDITS ON SAVED GDSC CHECKPOINTS
#   (1) Gene-Only OOD, (2) Gene-Expression Permutation, (3) Member Diversity,
#   (4) Exact K=8 Peak VRAM, (5) 50-Step Midpoint IG + Custom 2,089-Gene ORA
# ==============================================================================
def run_part_d(X_expr_raw, X_drug, gene_names, fpacks) -> dict:
    print("\n" + "=" * 120)
    print("PART D: ZERO-RETRAINING GPU AUDITS (GENE-ONLY OOD, GENE PERMUTATION, MEMBER DIVERSITY, K=8 VRAM, CUSTOM-BG ORA)")
    print("=" * 120)
    out = {}
    X_drug_t = torch.as_tensor(X_drug, dtype=torch.float32, device=DEVICE)
    n_genes = X_expr_raw.shape[1]

    # --- D1, D2, D3: Gene-Only OOD + Whole-Cell Gene Permutation + Member Diversity ---
    for mtype in ("standard_d2", "decoupled_joint"):
        gene_ood_rows = {t: [] for t in ("ludrp20_gene", "ludrp50_gene", "lap30_gene", "uni30_gene")}
        perm_rows, div_rows = [], []

        for f in FOLDS:
            ck = torch.load(GDSC_DIR / "model_ckpts" / f"{mtype}_fp128_fold{f}_best.pt", map_location=DEVICE, weights_only=False)
            d_in = int(ck["d_in"])
            model = (StandardTabMHet(d_in) if mtype == "standard_d2" else DecoupledTabMArchitecture(d_in)).to(DEVICE)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            X_ef = ((X_expr_raw - ck["mu_e"]) / ck["sd_e"]).astype(np.float32)
            X_cell_t = torch.as_tensor(X_ef, dtype=torch.float32, device=DEVICE)

            te_ci, te_di, te_y = fpacks[f]["te_ci"], fpacks[f]["te_di"], fpacks[f]["te_y"]

            @torch.inference_mode()
            def eval_pass(ci_arr, gene_noise=None, noise_lvl=0.0):
                gen = torch.Generator(device=DEVICE).manual_seed(12345)
                mu_ks, als = [], []
                for i in range(0, len(ci_arr), EVAL_BATCH_SIZE):
                    cb = torch.as_tensor(ci_arr[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                    db = torch.as_tensor(te_di[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                    xg = X_cell_t[cb].clone()
                    xd = X_drug_t[db]  # STRICTLY UNTOUCHED BINARY {0,1}
                    if gene_noise == "ludrp":
                        signs = torch.where(torch.rand(xg.shape, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
                        mags = torch.normal(noise_lvl, 1e-4, size=xg.shape, device=DEVICE, generator=gen)
                        xg = xg + signs * mags
                    elif gene_noise == "laplace":
                        u = torch.rand(xg.shape, device=DEVICE, generator=gen).clamp(1e-6, 1.0 - 1e-6) - 0.5
                        xg = xg - (noise_lvl / math.sqrt(2.0)) * torch.sign(u) * torch.log1p(-2.0 * torch.abs(u))
                    elif gene_noise == "uniform":
                        xg = xg + (2.0 * torch.rand(xg.shape, device=DEVICE, generator=gen) - 1.0) * (noise_lvl * math.sqrt(3.0))
                    xb = torch.cat([xg, xd], dim=1)
                    if mtype == "standard_d2":
                        mk, lk = model(xb)
                        lc = torch.clamp(lk, MIN_LV, MAX_LV)
                        al = torch.sqrt(torch.exp(lc).mean(dim=1))
                    else:
                        mk, lv = model(xb)
                        lc = torch.clamp(lv, MIN_LV, MAX_LV)
                        al = torch.sqrt(torch.exp(lc))
                    mu_ks.append(mk.float().cpu().numpy())
                    als.append(al.float().cpu().numpy())
                mk_all = np.concatenate(mu_ks, axis=0)  # (N, K)
                al_all = np.concatenate(als, axis=0)
                mu_b = mk_all.mean(axis=1)
                ep_b = mk_all.std(axis=1)
                return mk_all, mu_b, ep_b, al_all

            # Clean pass + Member Diversity (Zamyatin 2026 & TabM Fig 5)
            mk_id, mu_id, ep_id, al_id = eval_pass(te_ci)
            ens_mse = float(mean_squared_error(te_y, mu_id))
            mem_mses = [float(mean_squared_error(te_y, mk_id[:, k])) for k in range(K_ENS)]
            # Pairwise correlation across members on residuals (y - mu_k) and on predictions mu_k
            pred_corrs = [float(np.corrcoef(mk_id[:, a], mk_id[:, b])[0, 1]) for a, b in combinations(range(K_ENS), 2)]
            res_id = te_y[:, None] - mk_id
            res_corrs = [float(np.corrcoef(res_id[:, a], res_id[:, b])[0, 1]) for a, b in combinations(range(K_ENS), 2)]
            div_rows.append({
                "ens_MSE": ens_mse, "mean_member_MSE": float(np.mean(mem_mses)),
                "best_member_MSE": float(np.min(mem_mses)),
                "ens_gain_vs_member": float(np.mean(mem_mses) - ens_mse),
                "pairwise_pred_r": float(np.mean(pred_corrs)),
                "pairwise_resid_r": float(np.mean(res_corrs)),
            })

            # Whole-Cell Gene-Expression Permutation Test (DrEval 2026 sanity check)
            uniq_c = np.unique(te_ci)
            perm_c = np.random.default_rng(999 + f).permutation(uniq_c)
            cmap = {int(old): int(new) for old, new in zip(uniq_c, perm_c)}
            te_ci_perm = np.array([cmap[int(c)] for c in te_ci], dtype=np.int64)
            _, mu_perm, ep_perm, al_perm = eval_pass(te_ci_perm)
            um_clean = uq_metrics(te_y, mu_id, np.sqrt(ep_id ** 2 + al_id ** 2), drugs=te_di)
            um_perm = uq_metrics(te_y, mu_perm, np.sqrt(ep_perm ** 2 + al_perm ** 2), drugs=te_di)
            perm_rows.append({
                "clean_MSE": um_clean["MSE"], "perm_MSE": um_perm["MSE"],
                "delta_MSE": um_perm["MSE"] - um_clean["MSE"],
                "clean_Drug_r": um_clean["Drug_r"], "perm_Drug_r": um_perm["Drug_r"],
                "clean_MSE10": um_clean["MSE@10%"], "perm_MSE10": um_perm["MSE@10%"],
            })

            # Gene-Only OOD Stress Tests (binary Morgan FP strictly untouched)
            lbl = np.concatenate([np.zeros(len(ep_id)), np.ones(len(ep_id))])
            tot_id = np.sqrt(ep_id ** 2 + al_id ** 2)
            for tag, nm, lvl in [
                ("ludrp20_gene", "ludrp", 0.20),
                ("ludrp50_gene", "ludrp", 0.50),
                ("lap30_gene", "laplace", 0.30),
                ("uni30_gene", "uniform", 0.30),
            ]:
                _, _, ep_o, al_o = eval_pass(te_ci, nm, lvl)
                tot_o = np.sqrt(ep_o ** 2 + al_o ** 2)
                gene_ood_rows[tag].append({
                    "AUROC_epi": float(roc_auc_score(lbl, np.concatenate([ep_id, ep_o]))),
                    "AUROC_alea": float(roc_auc_score(lbl, np.concatenate([al_id, al_o]))),
                    "AUROC_tot": float(roc_auc_score(lbl, np.concatenate([tot_id, tot_o]))),
                    "WR_tot": float(tot_o.mean() / max(tot_id.mean(), 1e-8)),
                    "WR_alea": float(al_o.mean() / max(al_id.mean(), 1e-8)),
                })

            del model, X_cell_t
            torch.cuda.empty_cache()

        df_div = pd.DataFrame(div_rows)
        df_prm = pd.DataFrame(perm_rows)
        out[mtype] = {
            "member_diversity": {c: {"mean": float(df_div[c].mean()), "sd": float(df_div[c].std(ddof=1))} for c in df_div.columns},
            "gene_permutation": {c: {"mean": float(df_prm[c].mean()), "sd": float(df_prm[c].std(ddof=1))} for c in df_prm.columns},
            "gene_only_ood": {},
        }
        print(f"\n[{mtype}] Member Diversity (5-Fold GDSC):")
        print(f"  Ensemble MSE={df_div['ens_MSE'].mean():.4f} vs Mean Member MSE={df_div['mean_member_MSE'].mean():.4f} "
              f"(Best Member={df_div['best_member_MSE'].mean():.4f}, Ensemble Gain={df_div['ens_gain_vs_member'].mean():+.4f}) | "
              f"Pairwise Pred r={df_div['pairwise_pred_r'].mean():.4f} | Pairwise Resid r={df_div['pairwise_resid_r'].mean():.4f}")
        print(f"[{mtype}] Whole-Cell Gene-Expression Permutation Test (DrEval 2026):")
        print(f"  MSE: {df_prm['clean_MSE'].mean():.4f} -> {df_prm['perm_MSE'].mean():.4f} (Δ={df_prm['delta_MSE'].mean():+.4f}) | "
              f"Drug_r: {df_prm['clean_Drug_r'].mean():.4f} -> {df_prm['perm_Drug_r'].mean():+.4f} | "
              f"MSE@10%: {df_prm['clean_MSE10'].mean():.4f} -> {df_prm['perm_MSE10'].mean():.4f}")
        print(f"[{mtype}] Gene-Only OOD Perturbations (128-bit Morgan FP Strictly Binary {{0,1}}):")
        for tag, rows in gene_ood_rows.items():
            dfo = pd.DataFrame(rows)
            out[mtype]["gene_only_ood"][tag] = {c: {"mean": float(dfo[c].mean()), "sd": float(dfo[c].std(ddof=1))} for c in dfo.columns}
            print(f"  {tag:14s} | AUROC_epi={dfo['AUROC_epi'].mean():.4f}±{dfo['AUROC_epi'].std():.4f} | "
                  f"AUROC_alea={dfo['AUROC_alea'].mean():.4f}±{dfo['AUROC_alea'].std():.4f} | "
                  f"TotalVar={dfo['AUROC_tot'].mean():.4f} ({dfo['WR_tot'].mean():.2f}x) | AleaWR={dfo['WR_alea'].mean():.2f}x")

    # --- D4: Exact Peak GPU VRAM for K=8 (fills Table S1) ---
    out["k8_peak_vram_mb"] = {}
    if torch.cuda.is_available():
        d_in = n_genes + X_drug.shape[1]
        for mtype in ("standard_d2", "decoupled_joint"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(DEVICE)
            model = (StandardTabMHet(d_in, K_ENS) if mtype == "standard_d2" else DecoupledTabMArchitecture(d_in, K_ENS)).to(DEVICE)
            opt = make_opt(model)
            xb = torch.randn((BATCH_SIZE, d_in), device=DEVICE)
            yb = torch.randn((BATCH_SIZE,), device=DEVICE)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                if mtype == "standard_d2":
                    mk, lk = model(xb)
                    lc = torch.clamp(lk, MIN_LV, MAX_LV)
                    loss = 0.5 * (lc + torch.exp(-lc) * (yb.unsqueeze(1) - mk).pow(2)).mean()
                else:
                    mk, lv = model(xb)
                    lc = torch.clamp(lv, MIN_LV, MAX_LV).unsqueeze(1)
                    loss = 0.5 * (lc + torch.exp(-lc) * (yb.unsqueeze(1) - mk).pow(2)).mean()
                loss.backward()
                opt.step()
            peak_mb = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
            out["k8_peak_vram_mb"][mtype] = peak_mb
            del model, opt, xb, yb
            torch.cuda.empty_cache()
        print(f"\n[K=8 Peak GPU VRAM on {torch.cuda.get_device_name(0)}] "
              f"TabM-DRP={out['k8_peak_vram_mb']['standard_d2']:.0f} MB | Decoupled-TabM={out['k8_peak_vram_mb']['decoupled_joint']:.0f} MB")

    # --- D5: 50-Step Midpoint IG (Gene-Only Baselines) + Completeness Check + Exact 2,089-Gene Custom-Background ORA ---
    print("\n--- D5: 50-Step Midpoint IG (Completeness Checked) + Exact 2,089-Gene Custom-Background ORA ---")
    out["custom_bg_ig_ora"] = {}
    gene_set_2089 = set(gene_names)

    # Fetch KEGG_2021_Human and Reactome_2022 GMT dicts once via gseapy
    gmt_libs = {}
    try:
        import gseapy as gp  # type: ignore
        for lib in ("KEGG_2021_Human", "Reactome_2022"):
            raw_gmt = gp.get_library(name=lib, organism="Human")
            # Restrict each pathway to genes present in our exact 2,089-gene background!
            filt_gmt = {pw: (set(gs) & gene_set_2089) for pw, gs in raw_gmt.items()}
            filt_gmt = {pw: gs for pw, gs in filt_gmt.items() if len(gs) >= 5}
            gmt_libs[lib] = filt_gmt
            print(f"  [ok] Loaded {lib}: {len(filt_gmt)} pathways with >=5 genes inside the 2,089 PaccMann universe")
    except Exception as e:
        print(f"  [warn] gseapy get_library failed ({e}); skipping custom-background ORA")

    def run_custom_ora(top_genes: list[str], gmt_dict: dict[str, set[str]]) -> dict:
        top_set = set(top_genes) & gene_set_2089
        M = len(gene_set_2089)
        N = len(top_set)
        rows = []
        for pw, pw_genes in gmt_dict.items():
            K = len(pw_genes)
            k = len(top_set & pw_genes)
            # One-sided hypergeometric upper tail P(X >= k)
            pval = float(scipy_stats.hypergeom.sf(k - 1, M, K, N)) if k > 0 else 1.0
            rows.append((pw, k, K, pval))
        df_o = pd.DataFrame(rows, columns=["Term", "Overlap", "PathwayIn2089", "Pval"]).sort_values("Pval")
        # Benjamini-Hochberg FDR
        m_tests = len(df_o)
        ranks = np.arange(1, m_tests + 1, dtype=np.float64)
        pvals = df_o["Pval"].values
        fdr = np.minimum.accumulate((pvals * m_tests / ranks)[::-1])[::-1]
        df_o["FDR"] = np.clip(fdr, 0.0, 1.0)
        sig = df_o[df_o["FDR"] < 0.05]
        return {
            "n_tested": m_tests,
            "n_sig_fdr05": int(len(sig)),
            "min_fdr": float(df_o["FDR"].min()) if len(df_o) > 0 else 1.0,
            "top5": [(r.Term, int(r.Overlap), int(r.PathwayIn2089), round(float(r.FDR), 4)) for r in df_o.head(5).itertuples()],
        }

    for mtype in ("decoupled_joint", "standard_d2"):
        fold_igs = {"mu": [], "alea": [], "epi": []}
        comp_errs = {"mu": [], "alea": [], "epi": []}
        for f in FOLDS:
            ck = torch.load(GDSC_DIR / "model_ckpts" / f"{mtype}_fp128_fold{f}_best.pt", map_location=DEVICE, weights_only=False)
            d_in = int(ck["d_in"])
            model = (StandardTabMHet(d_in) if mtype == "standard_d2" else DecoupledTabMArchitecture(d_in)).to(DEVICE)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            X_ef = ((X_expr_raw - ck["mu_e"]) / ck["sd_e"]).astype(np.float32)
            te_ci, te_di = fpacks[f]["te_ci"], fpacks[f]["te_di"]
            rng = np.random.default_rng(42 + f)
            sub_idx = rng.choice(len(te_ci), size=min(1000, len(te_ci)), replace=False)
            X_in = torch.as_tensor(np.concatenate([X_ef[te_ci[sub_idx]], X_drug[te_di[sub_idx]]], axis=1), dtype=torch.float32, device=DEVICE)

            # Gene-only baselines: keep drug fingerprint bits FIXED to actual sample values!
            b_zero = X_in.clone(); b_zero[:, :n_genes] = 0.0
            b_mean = X_in.clone(); b_mean[:, :n_genes] = X_in[:, :n_genes].mean(dim=0, keepdim=True)
            baselines = [b_zero, b_mean]
            n_steps = 50
            alphas = (torch.arange(n_steps, device=DEVICE, dtype=torch.float32) + 0.5) / n_steps  # Midpoint rule

            def eval_tgt(x_t, tgt):
                if mtype == "standard_d2":
                    mk, lk = model(x_t)
                    lc = torch.clamp(lk, MIN_LV, MAX_LV)
                    if tgt == "mu": return mk.mean(dim=1)
                    if tgt == "alea": return torch.sqrt(torch.exp(lc).mean(dim=1) + 1e-12)
                    return torch.sqrt(mk.var(dim=1, unbiased=False) + 1e-12)
                else:
                    mk, lv = model(x_t)
                    lc = torch.clamp(lv, MIN_LV, MAX_LV)
                    if tgt == "mu": return mk.mean(dim=1)
                    if tgt == "alea": return torch.sqrt(torch.exp(lc) + 1e-12)
                    return torch.sqrt(mk.var(dim=1, unbiased=False) + 1e-12)

            for tgt in ("mu", "alea", "epi"):
                acc_ig = np.zeros(n_genes, dtype=np.float64)
                c_err_b = []
                for base_t in baselines:
                    diff_g = X_in[:, :n_genes] - base_t[:, :n_genes]
                    acc_abs = np.zeros(n_genes, dtype=np.float64)
                    rel_errs = []
                    for i in range(0, len(X_in), 256):
                        xb = X_in[i:i + 256]
                        bb = base_t[i:i + 256]
                        dg = diff_g[i:i + 256]
                        gsum = torch.zeros_like(dg)
                        for a in alphas:
                            xs = bb.clone()
                            xs[:, :n_genes] = bb[:, :n_genes] + a * dg
                            xs = xs.detach().requires_grad_(True)
                            g = torch.autograd.grad(eval_tgt(xs, tgt).sum(), xs)[0][:, :n_genes]
                            gsum += g.detach()
                        signed_ig = dg * (gsum / n_steps)
                        # Completeness check: sum(signed_ig) vs F(x) - F(base)
                        with torch.no_grad():
                            f_diff = (eval_tgt(xb, tgt) - eval_tgt(bb, tgt)).abs()
                            c_err = (signed_ig.sum(dim=1) - (eval_tgt(xb, tgt) - eval_tgt(bb, tgt))).abs()
                            rel_errs.append(float((c_err.mean() / (f_diff.mean() + 1e-8)).item()))
                        acc_abs += signed_ig.abs().mean(dim=0).cpu().numpy() * (len(xb) / len(X_in))
                    acc_ig += acc_abs / len(baselines)
                    c_err_b.append(float(np.mean(rel_errs)))
                fold_igs[tgt].append(acc_ig)
                comp_errs[tgt].append(float(np.mean(c_err_b)))
            del model
            torch.cuda.empty_cache()

        mean_ig = {t: np.mean(fold_igs[t], axis=0) for t in ("mu", "alea", "epi")}
        top15 = {t: set(gene_names[i] for i in np.argsort(-mean_ig[t])[:15]) for t in ("mu", "alea", "epi")}
        top100 = {t: [gene_names[i] for i in np.argsort(-mean_ig[t])[:100]] for t in ("mu", "alea", "epi")}
        within_rho = {
            t: float(np.mean([scipy_stats.spearmanr(fold_igs[t][a], fold_igs[t][b]).statistic for a, b in combinations(range(5), 2)]))
            for t in ("mu", "alea", "epi")
        }
        cross_rho = {
            "mu_vs_alea": float(scipy_stats.spearmanr(mean_ig["mu"], mean_ig["alea"]).statistic),
            "mu_vs_epi": float(scipy_stats.spearmanr(mean_ig["mu"], mean_ig["epi"]).statistic),
            "alea_vs_epi": float(scipy_stats.spearmanr(mean_ig["alea"], mean_ig["epi"]).statistic),
        }
        ov15_ma = len(top15["mu"] & top15["alea"])
        ov100_ma = len(set(top100["mu"]) & set(top100["alea"]))
        rec_ig = {
            "completeness_rel_err": {t: float(np.mean(comp_errs[t])) for t in ("mu", "alea", "epi")},
            "within_fold_rho": within_rho,
            "cross_head_rho": cross_rho,
            "top15_overlap_mu_alea": ov15_ma,
            "top100_overlap_mu_alea": ov100_ma,
            "custom_bg_ora": {},
        }
        print(f"  [{mtype}] 50-step Midpoint IG Completeness RelErr: "
              f"mu={rec_ig['completeness_rel_err']['mu']:.4f}, alea={rec_ig['completeness_rel_err']['alea']:.4f}, epi={rec_ig['completeness_rel_err']['epi']:.4f}")
        print(f"  [{mtype}] 50-step IG 5-Fold Stability rho: mu={within_rho['mu']:.4f}, alea={within_rho['alea']:.4f}, epi={within_rho['epi']:.4f} | "
              f"Cross rho: (mu,alea)={cross_rho['mu_vs_alea']:.4f}, (mu,epi)={cross_rho['mu_vs_epi']:.4f} | Ov15={ov15_ma}/15, Ov100={ov100_ma}/100")
        for lib, gmt in gmt_libs.items():
            rec_ig["custom_bg_ora"][lib] = {}
            for t in ("mu", "alea", "epi"):
                r_ora = run_custom_ora(top100[t], gmt)
                rec_ig["custom_bg_ora"][lib][t] = r_ora
                print(f"    Custom-2089 ORA | {lib:15s} | {t:4s} | n_sig(FDR<0.05)={r_ora['n_sig_fdr05']:2d} | min_FDR={r_ora['min_fdr']:.4f} | top2={r_ora['top5'][:2]}")
        out["custom_bg_ig_ora"][mtype] = rec_ig

    return out


# ==============================================================================
# PART B: FIXED QUANTILE-TABM (PER-MEMBER PINBALL LOSS) ON GDSC & CTRPv2
# ==============================================================================
def pinball_per_member(preds_bk3: torch.Tensor, y_b: torch.Tensor, quantiles=(0.05, 0.50, 0.95)) -> torch.Tensor:
    """Computes pinball loss PER ensemble member k, then averages across K (no learner collusion!)."""
    y_bk = y_b.unsqueeze(1)  # (B, 1)
    losses = []
    for j, q in enumerate(quantiles):
        e = y_bk - preds_bk3[:, :, j]  # (B, K)
        losses.append(torch.maximum(q * e, (q - 1.0) * e).mean())
    return sum(losses) / len(losses)


def run_part_b_fixed_quantile_tabm(X_expr_gdsc, X_drug_gdsc, fpacks_gdsc) -> dict:
    print("\n" + "=" * 120)
    print("PART B: FIXED QUANTILE-TABM (PER-MEMBER PINBALL LOSS, NO COLLUSION) ON 5-FOLD GDSC & CTRPv2")
    print("=" * 120)
    out = {}

    def train_eval_qtabm(ds_name: str, X_expr_raw, X_drug_np, fpacks):
        X_drug_t = torch.as_tensor(X_drug_np, dtype=torch.float32, device=DEVICE)
        uq_rows, cp_rows = [], []
        for f in FOLDS:
            cp_file = STEP2_CACHE / f"cqr_permember_{ds_name}_fold{f}_preds.npz"
            fp = fpacks[f]
            if cp_file.exists():
                z = np.load(cp_file)
                pack = {k: z[k] for k in z.files}
                print(f"  [cache] [Quantile-TabM-Fixed | {ds_name} F{f}] MSE={mean_squared_error(pack['y_te'], pack['mu_t']):.4f}")
            else:
                seed_everything(SEED_BASE + 100 * f)
                t0 = time.time()
                tr_ci, tr_di, tr_y = fp["tr_ci"], fp["tr_di"], fp["tr_y"]
                es_ci, es_di, es_y = fp["es_ci"], fp["es_di"], fp["es_y"]
                cal_ci, cal_di, cal_y = fp["cal_ci"], fp["cal_di"], fp["cal_y"]
                te_ci, te_di, te_y = fp["te_ci"], fp["te_di"], fp["te_y"]

                tr_cidx = np.array(sorted(set(tr_ci.tolist())), dtype=np.int64)
                mu_e = X_expr_raw[tr_cidx].mean(axis=0, keepdims=True)
                sd_e = X_expr_raw[tr_cidx].std(axis=0, keepdims=True)
                sd_e[sd_e < 1e-6] = 1.0
                X_ef = ((X_expr_raw - mu_e) / sd_e).astype(np.float32)
                X_cell_t = torch.as_tensor(X_ef, dtype=torch.float32, device=DEVICE)
                d_in = X_ef.shape[1] + X_drug_np.shape[1]

                model = QuantileTabMPerMember(d_in, K_ENS).to(DEVICE)
                n_params = sum(p.numel() for p in model.parameters())
                opt = make_opt(model)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)

                tr_ci_t = torch.as_tensor(tr_ci, dtype=torch.long, device=DEVICE)
                tr_di_t = torch.as_tensor(tr_di, dtype=torch.long, device=DEVICE)
                tr_y_t = torch.as_tensor(tr_y, dtype=torch.float32, device=DEVICE)
                n_tr = len(tr_y)

                @torch.inference_mode()
                def pred_q(ci_a, di_a):
                    model.eval()
                    arrs = []
                    for i in range(0, len(ci_a), EVAL_BATCH_SIZE):
                        cb = torch.as_tensor(ci_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                        db = torch.as_tensor(di_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                        arrs.append(model(torch.cat([X_cell_t[cb], X_drug_t[db]], dim=1)).mean(dim=1).float().cpu().numpy())
                    a = np.concatenate(arrs, axis=0)
                    qlo, qmed, qhi = np.minimum(a[:, 0], a[:, 2]), a[:, 1], np.maximum(a[:, 0], a[:, 2])
                    s_iqr = np.maximum((qhi - qlo) / (2.0 * 1.6448536), 1e-6)
                    return qmed, qlo, qhi, s_iqr

                best_loss, ep_b, pat = float("inf"), 0, 0
                best_sd = cpu_sd(model)
                es_y_t = torch.as_tensor(es_y, dtype=torch.float32)

                for ep in range(MAX_EPOCHS):
                    model.train()
                    perm = torch.randperm(n_tr, device=DEVICE)
                    for i in range(0, n_tr, BATCH_SIZE):
                        idx = perm[i:i + BATCH_SIZE]
                        xb = torch.cat([X_cell_t[tr_ci_t[idx]], X_drug_t[tr_di_t[idx]]], dim=1)
                        opt.zero_grad(set_to_none=True)
                        loss = pinball_per_member(model(xb), tr_y_t[idx])
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                        opt.step()
                    sched.step()

                    em, elo, ehi, _ = pred_q(es_ci, es_di)
                    qp = torch.as_tensor(np.stack([elo, em, ehi], axis=1), dtype=torch.float32).unsqueeze(1)
                    vl = float(pinball_per_member(qp, es_y_t).item())
                    if vl < best_loss - 1e-5:
                        best_loss, ep_b, pat = vl, ep, 0
                        best_sd = cpu_sd(model)
                    else:
                        pat += 1
                    if ep >= MIN_EPOCHS and pat >= PATIENCE:
                        break

                model.load_state_dict(best_sd)
                t_sec = time.time() - t0
                em, elo, ehi, es_s = pred_q(es_ci, es_di)
                cm, clo, chi, cs_s = pred_q(cal_ci, cal_di)
                tm, tlo, thi, ts_s = pred_q(te_ci, te_di)
                pack = {
                    "y_es": es_y, "y_cal": cal_y, "y_te": te_y,
                    "cal_ci": cal_ci, "te_ci": te_ci, "te_di": te_di,
                    "s_e": es_s.astype(np.float32), "s_c": cs_s.astype(np.float32), "s_t": ts_s.astype(np.float32),
                    "mu_c": cm.astype(np.float32), "mu_t": tm.astype(np.float32),
                    "qlo_c": clo.astype(np.float32), "qhi_c": chi.astype(np.float32),
                    "qlo_t": tlo.astype(np.float32), "qhi_t": thi.astype(np.float32),
                    "params": np.array([n_params], dtype=np.int64), "train_sec": np.array([t_sec], dtype=np.float64),
                }
                np.savez_compressed(cp_file, **pack)
                print(f"  [ok] [Quantile-TabM-Fixed | {ds_name} F{f}] {n_params/1e6:.2f}M | {t_sec:.1f}s (ep={ep_b}) | MSE={mean_squared_error(te_y, tm):.4f}")
                del model, opt, sched, X_cell_t
                torch.cuda.empty_cache()

            um = uq_metrics(pack["y_te"], pack["mu_t"], pack["s_t"], drugs=pack["te_di"])
            uq_rows.append(um)
            # CQR (both unweighted & cell-weighted)
            y_c, y_t, te_ci = pack["y_cal"].astype(np.float64), pack["y_te"].astype(np.float64), pack["te_ci"]
            qlo_c, qhi_c = pack["qlo_c"].astype(np.float64), pack["qhi_c"].astype(np.float64)
            qlo_t, qhi_t = pack["qlo_t"].astype(np.float64), pack["qhi_t"].astype(np.float64)
            s_e, s_t = np.maximum(pack["s_e"].astype(np.float64), 1e-8), np.maximum(pack["s_t"].astype(np.float64), 1e-8)
            e_c = np.maximum(qlo_c - y_c, y_c - qhi_c)
            q_cqr = exact_q(e_c, 0.10)
            cc_map = pd.Series(pack["cal_ci"]).value_counts().to_dict()
            w_c = np.array([1.0 / cc_map[c] for c in pack["cal_ci"]], dtype=np.float64)
            q_cqr_cw = weighted_quantile(e_c, w_c, 0.90)

            ed10 = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
            ed10[0], ed10[-1] = -np.inf, np.inf
            nb10 = len(ed10) - 1
            tb10 = np.clip(np.digitize(s_t, ed10) - 1, 0, nb10 - 1)

            def ev(q_val):
                lo, hi = qlo_t - q_val, qhi_t + q_val
                cov = (y_t >= lo) & (y_t <= hi)
                bc = [float(cov[tb10 == b].mean()) for b in range(nb10) if (tb10 == b).any()]
                cc = [float(cov[te_ci == c].mean()) for c in np.unique(te_ci)]
                return float(cov.mean()), float(np.mean(cc)), float(np.mean(hi - lo)), float(np.mean(np.abs(np.array(bc) - 0.90))), float(np.min(bc))

            c1, cc1, a1, m1, w1 = ev(q_cqr)
            c2, cc2, a2, m2, w2 = ev(q_cqr_cw)
            cp_rows.append({"Cov90": c1, "CellCov90": cc1, "AIW": a1, "MACCD": m1, "WorstDec": w1,
                            "CW_Cov90": c2, "CW_CellCov90": cc2, "CW_AIW": a2, "CW_MACCD": m2, "CW_WorstDec": w2})

        dfu, dfc = pd.DataFrame(uq_rows), pd.DataFrame(cp_rows)
        print(f"\n>>> FIXED Quantile-TabM (Per-Member Loss) | {ds_name} (5-Fold Mean ± SD):")
        print(f"    UQ : MSE={dfu['MSE'].mean():.4f}±{dfu['MSE'].std():.4f} | Pear={dfu['Pear_Glob'].mean():.4f} | Drug_r={dfu['Drug_r'].mean():.4f} | "
              f"MSE@10%={dfu['MSE@10%'].mean():.4f} | AUURC={dfu['AUURC'].mean():.4f} | Skill={dfu['RankSkill'].mean():.4f} | MA={dfu['MA'].mean():.4f}")
        print(f"    CQR (Unw): Cov90={dfc['Cov90'].mean():.4f}±{dfc['Cov90'].std():.4f} | CellCov={dfc['CellCov90'].mean():.4f} | "
              f"AIW={dfc['AIW'].mean():.4f}±{dfc['AIW'].std():.4f} | MACCD={dfc['MACCD'].mean():.4f} | WDec={dfc['WorstDec'].mean():.4f}")
        print(f"    CQR (CW ): Cov90={dfc['CW_Cov90'].mean():.4f}±{dfc['CW_Cov90'].std():.4f} | CellCov={dfc['CW_CellCov90'].mean():.4f} | "
              f"AIW={dfc['CW_AIW'].mean():.4f}±{dfc['CW_AIW'].std():.4f} | MACCD={dfc['CW_MACCD'].mean():.4f} | WDec={dfc['CW_WorstDec'].mean():.4f}")
        return {
            "uq": {c: {"mean": float(dfu[c].mean()), "sd": float(dfu[c].std(ddof=1))} for c in dfu.columns},
            "cqr": {c: {"mean": float(dfc[c].mean()), "sd": float(dfc[c].std(ddof=1))} for c in dfc.columns},
        }

    out["GDSC"] = train_eval_qtabm("gdsc", X_expr_gdsc, X_drug_gdsc, fpacks_gdsc)

    # Also run on CTRPv2 if extracted
    ctrp_csv = ensure_dataset_csv("CTRPv2", [])
    if ctrp_csv is not None:
        from rdkit import Chem, RDLogger  # type: ignore
        from rdkit.Chem import AllChem  # type: ignore
        RDLogger.DisableLog("rdApp.*")
        ex_data = locate_gdsc_ex_data()
        manica = pd.read_csv(ex_data / "gene_list_paccmann_network_prop.txt", header=None)[0].astype(str).str.strip().tolist()
        ctrp_dir = ctrp_csv.parent
        expr = pd.read_csv(ctrp_dir / "gene_expression.csv")
        ccol = "cell_line_name" if "cell_line_name" in expr.columns else expr.columns[0]
        expr = expr.assign(cl_n=expr[ccol].map(norm_str)).drop_duplicates("cl_n").set_index("cl_n")
        genes = [g for g in manica if g in expr.columns]
        expr = expr[genes].astype(np.float32)

        r = pd.read_csv(ctrp_dir / "CTRPv2.csv", usecols=lambda c: c in ("cell_line_name", "drug_name", "LN_IC50_curvecurator"), low_memory=False)
        r = r.dropna(subset=["LN_IC50_curvecurator"]).rename(columns={"LN_IC50_curvecurator": "y"})
        r["cl_n"] = r["cell_line_name"].map(norm_str)
        r["dr_n"] = r["drug_name"].map(norm_str)
        s_df = pd.read_csv(ctrp_dir / "drug_smiles.csv")
        dcol = "drug_name" if "drug_name" in s_df.columns else s_df.columns[0]
        scol = "canonical_smiles" if "canonical_smiles" in s_df.columns else next(c for c in s_df.columns if "smiles" in c.lower())
        fp_map = {}
        for nm, sm in zip(s_df[dcol], s_df[scol]):
            if not isinstance(sm, str) or not sm.strip():
                continue
            mol = Chem.MolFromSmiles(sm)
            if mol is None:
                continue
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=128)
            fp_map[norm_str(nm)] = np.frombuffer(bytes(bv.ToBitString(), "ascii"), "u1").astype(np.float32) - ord("0")

        valid_cells = sorted(set(r["cl_n"]) & set(expr.index))
        folds = [set(a) for a in np.array_split(np.random.default_rng(0).permutation(valid_cells), 5)]
        r = r[r["cl_n"].isin(expr.index) & r["dr_n"].isin(fp_map)].reset_index(drop=True)
        all_cells, all_drugs = sorted(r["cl_n"].unique()), sorted(r["dr_n"].unique())
        c2i, d2i = {c: i for i, c in enumerate(all_cells)}, {d: i for i, d in enumerate(all_drugs)}
        X_expr_c = np.arcsinh(expr.loc[all_cells].to_numpy(dtype=np.float32)).astype(np.float32)
        X_drug_c = np.stack([fp_map[d] for d in all_drugs], axis=0).astype(np.float32)
        r["ci"], r["di"] = r["cl_n"].map(c2i).astype(np.int64), r["dr_n"].map(d2i).astype(np.int64)

        fpacks_c = {}
        for f in FOLDS:
            te_c = folds[f]
            pool = sorted(set().union(*[folds[i] for i in FOLDS if i != f]))
            pool = np.random.default_rng(100 + f).permutation(pool)
            n_val = max(1, len(pool) // 8)
            val_all, tr_c = list(pool[:n_val]), set(pool[n_val:])
            pvc = np.random.default_rng(SEED_BASE + 100 * f + 999).permutation(sorted(val_all))
            n_es = max(1, int(round(len(pvc) * ES_CELL_FRAC)))
            es_c, cal_c = set(pvc[:n_es]), set(pvc[n_es:])
            dtr, des, dca, dte = r[r["cl_n"].isin(tr_c)], r[r["cl_n"].isin(es_c)], r[r["cl_n"].isin(cal_c)], r[r["cl_n"].isin(te_c)]
            ym, ys = float(dtr["y"].mean()), float(dtr["y"].std(ddof=0))
            fpacks_c[f] = {
                "tr_ci": dtr["ci"].values, "tr_di": dtr["di"].values, "tr_y": ((dtr["y"].values - ym) / ys).astype(np.float32),
                "es_ci": des["ci"].values, "es_di": des["di"].values, "es_y": ((des["y"].values - ym) / ys).astype(np.float32),
                "cal_ci": dca["ci"].values, "cal_di": dca["di"].values, "cal_y": ((dca["y"].values - ym) / ys).astype(np.float32),
                "te_ci": dte["ci"].values, "te_di": dte["di"].values, "te_y": ((dte["y"].values - ym) / ys).astype(np.float32),
            }
        out["CTRPv2"] = train_eval_qtabm("ctrpv2", X_expr_c, X_drug_c, fpacks_c)

    return out


# ==============================================================================
# PART C: CONTROLLED MATCHED-ARCHITECTURE ABLATIONS ON 5-FOLD GDSC
#   1) single_mlp_k1 (plain [192,192,192] heteroscedastic MLP, K=1)
#   2) indep_ens_m5  (true independent M=5 ensemble of [192,192,192] MLPs)
#   3) beta_nll_05   (coupled TabM-DRP with Seitzer 2022 beta-NLL, beta=0.5)
#   4) dec_joint_meantgt (2x2 cell: joint NLL on ensemble mean)
#   5) dec_sg_membertgt  (2x2 cell: stop-grad MSE + member-residual NLL)
# ==============================================================================
def run_part_c_controlled_ablations(X_expr_raw, X_drug_np, fpacks) -> dict:
    print("\n" + "=" * 120)
    print("PART C: CONTROLLED MATCHED-ARCHITECTURE GDSC 5-FOLD ABLATIONS (K=1 MLP, M=5 INDEP ENS, 2x2 LOSS, BETA-NLL)")
    print("=" * 120)
    out = {}
    X_drug_t = torch.as_tensor(X_drug_np, dtype=torch.float32, device=DEVICE)

    def eval_gene_ood_and_cp(pack, te_di):
        um = uq_metrics(pack["y_te"], pack["mu_t"], pack["s_t"], drugs=te_di)
        y_c, mu_c, s_c = pack["y_cal"].astype(np.float64), pack["mu_c"].astype(np.float64), np.maximum(pack["s_c"].astype(np.float64), 1e-8)
        y_t, mu_t, s_t = pack["y_te"].astype(np.float64), pack["mu_t"].astype(np.float64), np.maximum(pack["s_t"].astype(np.float64), 1e-8)
        s_e = np.maximum(pack["s_e"].astype(np.float64), 1e-8)
        cc_m = pd.Series(pack["cal_ci"]).value_counts().to_dict()
        w_c = np.array([1.0 / cc_m[c] for c in pack["cal_ci"]], dtype=np.float64)
        q_cw = weighted_quantile(np.abs(y_c - mu_c) / s_c, w_c, 0.90)
        hw = q_cw * s_t
        cov = (np.abs(y_t - mu_t) <= hw)
        ed10 = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
        ed10[0], ed10[-1] = -np.inf, np.inf
        tb10 = np.clip(np.digitize(s_t, ed10) - 1, 0, len(ed10) - 2)
        bc = [float(cov[tb10 == b].mean()) for b in range(len(ed10) - 1) if (tb10 == b).any()]
        um["CW_Cov90"] = float(cov.mean())
        um["CW_AIW"] = float(np.mean(2.0 * hw))
        um["CW_WDec"] = float(np.min(bc))
        um["Params_M"] = float(pack["params"][0]) / 1e6
        um["Train_s"] = float(pack["train_sec"][0])
        if "ood_lud50g_epi" in pack and np.std(pack["epi_t"]) > 1e-12:
            lbl = np.concatenate([np.zeros(len(y_t)), np.ones(len(y_t))])
            um["OOD_lud50g_epi"] = float(roc_auc_score(lbl, np.concatenate([pack["epi_t"], pack["ood_lud50g_epi"]])))
            um["OOD_lud50g_tot"] = float(roc_auc_score(lbl, np.concatenate([pack["s_t"], pack["ood_lud50g_tot"]])))
            um["OOD_flip25_epi"] = float(roc_auc_score(lbl, np.concatenate([pack["epi_t"], pack["ood_flip25_epi"]])))
        elif "ood_lud50g_tot" in pack:
            lbl = np.concatenate([np.zeros(len(y_t)), np.ones(len(y_t))])
            um["OOD_lud50g_tot"] = float(roc_auc_score(lbl, np.concatenate([pack["s_t"], pack["ood_lud50g_tot"]])))
        if "pairwise_pred_r" in pack:
            um["Pairwise_r"] = float(pack["pairwise_pred_r"][0])
        return um

    def run_variant(vname: str):
        fold_recs = []
        for f in FOLDS:
            fp = fpacks[f]
            cp_file = STEP2_CACHE / f"ctrl_{vname}_gdsc_fold{f}_preds.npz"
            if cp_file.exists():
                z = np.load(cp_file)
                pack = {k: z[k] for k in z.files}
                print(f"  [cache] [{vname:20s} | F{f}] MSE={mean_squared_error(pack['y_te'], pack['mu_t']):.4f}")
                fold_recs.append(eval_gene_ood_and_cp(pack, fp["te_di"]))
                continue

            t0 = time.time()
            tr_ci, tr_di, tr_y = fp["tr_ci"], fp["tr_di"], fp["tr_y"]
            es_ci, es_di, es_y = fp["es_ci"], fp["es_di"], fp["es_y"]
            cal_ci, cal_di, cal_y = fp["cal_ci"], fp["cal_di"], fp["cal_y"]
            te_ci, te_di, te_y = fp["te_ci"], fp["te_di"], fp["te_y"]

            tr_cidx = np.array(sorted(set(tr_ci.tolist())), dtype=np.int64)
            mu_e = X_expr_raw[tr_cidx].mean(axis=0, keepdims=True)
            sd_e = X_expr_raw[tr_cidx].std(axis=0, keepdims=True)
            sd_e[sd_e < 1e-6] = 1.0
            X_ef = ((X_expr_raw - mu_e) / sd_e).astype(np.float32)
            X_cell_t = torch.as_tensor(X_ef, dtype=torch.float32, device=DEVICE)
            d_in = X_ef.shape[1] + X_drug_np.shape[1]

            tr_ci_t = torch.as_tensor(tr_ci, dtype=torch.long, device=DEVICE)
            tr_di_t = torch.as_tensor(tr_di, dtype=torch.long, device=DEVICE)
            tr_y_t = torch.as_tensor(tr_y, dtype=torch.float32, device=DEVICE)
            n_tr = len(tr_y)

            if vname in ("single_mlp_k1", "indep_ens_m5"):
                M = 1 if vname == "single_mlp_k1" else 5
                members = []
                n_params = 0
                for m_idx in range(M):
                    seed_everything(SEED_BASE + 100 * f + 17 * m_idx)
                    net = SingleHetMLP(d_in).to(DEVICE)
                    n_params += sum(p.numel() for p in net.parameters())
                    opt = make_opt(net)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)
                    best_m, pat = float("inf"), 0
                    best_sd = cpu_sd(net)

                    @torch.inference_mode()
                    def p_one(ci_a, di_a):
                        net.eval()
                        ms = []
                        for i in range(0, len(ci_a), EVAL_BATCH_SIZE):
                            cb = torch.as_tensor(ci_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                            db = torch.as_tensor(di_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                            mu_b, _ = net(torch.cat([X_cell_t[cb], X_drug_t[db]], dim=1))
                            ms.append(mu_b.float().cpu().numpy())
                        return np.concatenate(ms)

                    for ep in range(MAX_EPOCHS):
                        net.train()
                        perm = torch.randperm(n_tr, device=DEVICE)
                        for i in range(0, n_tr, BATCH_SIZE):
                            idx = perm[i:i + BATCH_SIZE]
                            xb = torch.cat([X_cell_t[tr_ci_t[idx]], X_drug_t[tr_di_t[idx]]], dim=1)
                            yb = tr_y_t[idx]
                            opt.zero_grad(set_to_none=True)
                            mu_b, lv_b = net(xb)
                            lc = torch.clamp(lv_b, MIN_LV, MAX_LV)
                            loss = 0.5 * (lc + torch.exp(-lc) * (yb - mu_b).pow(2)).mean()
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
                            opt.step()
                        sched.step()
                        vm = float(mean_squared_error(es_y, p_one(es_ci, es_di)))
                        if vm < best_m - 1e-5:
                            best_m, pat, best_sd = vm, 0, cpu_sd(net)
                        else:
                            pat += 1
                        if ep >= MIN_EPOCHS and pat >= PATIENCE:
                            break
                    net.load_state_dict(best_sd)
                    net.eval()
                    members.append(net)

                @torch.inference_mode()
                def pred_ens(ci_a, di_a, ood_mode=None):
                    gen = torch.Generator(device=DEVICE).manual_seed(12345)
                    all_mu, all_var = [], []
                    for i in range(0, len(ci_a), EVAL_BATCH_SIZE):
                        cb = torch.as_tensor(ci_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                        db = torch.as_tensor(di_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                        xg = X_cell_t[cb].clone()
                        xd = X_drug_t[db].clone()
                        if ood_mode == "lud50g":
                            s = torch.where(torch.rand(xg.shape, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
                            xg = xg + s * torch.normal(0.50, 1e-4, size=xg.shape, device=DEVICE, generator=gen)
                        elif ood_mode == "flip25":
                            fm = torch.rand(xd.shape, device=DEVICE, generator=gen) < 0.25
                            xd = torch.where(fm, 1.0 - xd, xd)
                        xb = torch.cat([xg, xd], dim=1)
                        mk, vk = [], []
                        for net in members:
                            mb, lb = net(xb)
                            mk.append(mb.float().cpu().numpy())
                            vk.append(torch.exp(torch.clamp(lb, MIN_LV, MAX_LV)).float().cpu().numpy())
                        all_mu.append(np.stack(mk, axis=1))
                        all_var.append(np.stack(vk, axis=1))
                    mu_m = np.concatenate(all_mu, axis=0)   # (N, M)
                    va_m = np.concatenate(all_var, axis=0)  # (N, M)
                    mu_b = mu_m.mean(axis=1)
                    ep_b = mu_m.std(axis=1) if M > 1 else np.zeros_like(mu_b)
                    al_b = np.sqrt(va_m.mean(axis=1))
                    tot_b = np.maximum(np.sqrt(ep_b ** 2 + al_b ** 2), 1e-8)
                    pw_r = float(np.mean([np.corrcoef(mu_m[:, a], mu_m[:, b])[0, 1] for a, b in combinations(range(M), 2)])) if M > 1 else 1.0
                    return mu_b, ep_b, al_b, tot_b, pw_r

                t_sec = time.time() - t0
                _, _, _, s_e, _ = pred_ens(es_ci, es_di)
                mu_c, _, _, s_c, _ = pred_ens(cal_ci, cal_di)
                mu_t, ep_t, al_t, s_t, pw_r = pred_ens(te_ci, te_di)
                _, ep_o1, _, tot_o1, _ = pred_ens(te_ci, te_di, "lud50g")
                _, ep_o2, _, _, _ = pred_ens(te_ci, te_di, "flip25")
                pack = {
                    "y_cal": cal_y, "y_te": te_y, "cal_ci": cal_ci, "te_ci": te_ci, "te_di": te_di,
                    "s_e": s_e.astype(np.float32), "mu_c": mu_c.astype(np.float32), "s_c": s_c.astype(np.float32),
                    "mu_t": mu_t.astype(np.float32), "s_t": s_t.astype(np.float32),
                    "epi_t": ep_t.astype(np.float32), "alea_t": al_t.astype(np.float32),
                    "ood_lud50g_epi": ep_o1.astype(np.float32), "ood_lud50g_tot": tot_o1.astype(np.float32),
                    "ood_flip25_epi": ep_o2.astype(np.float32),
                    "pairwise_pred_r": np.array([pw_r], dtype=np.float64),
                    "params": np.array([n_params], dtype=np.int64), "train_sec": np.array([t_sec], dtype=np.float64),
                }
                for net in members:
                    del net
                torch.cuda.empty_cache()

            else:
                # TabM loss ablations: beta_nll_05 (coupled), dec_joint_meantgt, dec_sg_membertgt
                seed_everything(SEED_BASE + 100 * f)
                is_coupled = (vname == "beta_nll_05")
                model = (StandardTabMHet(d_in, K_ENS) if is_coupled else DecoupledTabMArchitecture(d_in, K_ENS)).to(DEVICE)
                n_params = sum(p.numel() for p in model.parameters())
                opt = make_opt(model)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)

                @torch.inference_mode()
                def pred_tabm(ci_a, di_a, ood_mode=None):
                    model.eval()
                    gen = torch.Generator(device=DEVICE).manual_seed(12345)
                    outs = []
                    for i in range(0, len(ci_a), EVAL_BATCH_SIZE):
                        cb = torch.as_tensor(ci_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                        db = torch.as_tensor(di_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                        xg, xd = X_cell_t[cb].clone(), X_drug_t[db].clone()
                        if ood_mode == "lud50g":
                            s = torch.where(torch.rand(xg.shape, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
                            xg = xg + s * torch.normal(0.50, 1e-4, size=xg.shape, device=DEVICE, generator=gen)
                        elif ood_mode == "flip25":
                            fm = torch.rand(xd.shape, device=DEVICE, generator=gen) < 0.25
                            xd = torch.where(fm, 1.0 - xd, xd)
                        xb = torch.cat([xg, xd], dim=1)
                        if is_coupled:
                            mk, lk = model(xb)
                            lc = torch.clamp(lk, MIN_LV, MAX_LV)
                            al = torch.sqrt(torch.exp(lc).mean(dim=1))
                        else:
                            mk, lv = model(xb)
                            lc = torch.clamp(lv, MIN_LV, MAX_LV)
                            al = torch.sqrt(torch.exp(lc))
                        outs.append(np.stack([
                            mk.mean(dim=1).float().cpu().numpy(),
                            mk.std(dim=1, unbiased=False).float().cpu().numpy(),
                            al.float().cpu().numpy(),
                        ], axis=1))
                    a = np.concatenate(outs, axis=0)
                    tot = np.maximum(np.sqrt(a[:, 1] ** 2 + a[:, 2] ** 2), 1e-8)
                    return a[:, 0], a[:, 1], a[:, 2], tot

                best_m, best_v, pat = float("inf"), float("inf"), 0
                best_msd = cpu_sd(model.tabm_mean if hasattr(model, "tabm_mean") else model)
                best_vsd = cpu_sd(model.var_head) if hasattr(model, "var_head") else None

                for ep in range(MAX_EPOCHS):
                    model.train()
                    perm = torch.randperm(n_tr, device=DEVICE)
                    for i in range(0, n_tr, BATCH_SIZE):
                        idx = perm[i:i + BATCH_SIZE]
                        xb = torch.cat([X_cell_t[tr_ci_t[idx]], X_drug_t[tr_di_t[idx]]], dim=1)
                        yb = tr_y_t[idx]
                        opt.zero_grad(set_to_none=True)
                        if vname == "beta_nll_05":
                            # Seitzer et al. (ICLR 2022) beta-NLL with beta=0.5: weight by stop_grad(sigma^(2*beta)) = sg(exp(0.5*lv))
                            mk, lk = model(xb)
                            lc = torch.clamp(lk, MIN_LV, MAX_LV)
                            w_beta = torch.exp(0.5 * lc).detach()
                            loss = (w_beta * 0.5 * (lc + torch.exp(-lc) * (yb.unsqueeze(1) - mk).pow(2))).mean()
                        elif vname == "dec_joint_meantgt":
                            # 2x2 Cell: Joint NLL gradient scaling, but variance target = ensemble mean residual (no epi in var target)
                            # Keep per-member MSE + variance-scaled ensemble residual so TabM avoids collusion while testing target!
                            mk, lv = model(xb)
                            lc = torch.clamp(lv, MIN_LV, MAX_LV)
                            mu_bar = mk.mean(dim=1)
                            # Member mean loss weighted by e^{-sg(lv)} + variance NLL against (y - mu_bar)^2
                            loss_m = 0.5 * (torch.exp(-lc.detach()).unsqueeze(1) * (yb.unsqueeze(1) - mk).pow(2)).mean()
                            loss_v = 0.5 * (lc + torch.exp(-lc) * (yb - mu_bar.detach()).pow(2)).mean()
                            loss = loss_m + loss_v
                        elif vname == "dec_sg_membertgt":
                            # 2x2 Cell: Stop-gradient on mean (pure MSE), but variance target = per-member residual (includes epi)
                            mk, lv = model(xb)
                            lc = torch.clamp(lv, MIN_LV, MAX_LV).unsqueeze(1)
                            loss_m = F.mse_loss(mk, yb.unsqueeze(1).expand_as(mk))
                            loss_v = 0.5 * (lc + torch.exp(-lc) * (yb.unsqueeze(1) - mk.detach()).pow(2)).mean()
                            loss = loss_m + loss_v
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                        opt.step()
                    sched.step()

                    em, _, _, es_tot = pred_tabm(es_ci, es_di)
                    vm = float(mean_squared_error(es_y, em))
                    vv = float(0.5 * np.mean(((es_y - em) ** 2) / (es_tot ** 2) + np.log(es_tot ** 2)))
                    if vm < best_m - 1e-5:
                        best_m, pat = vm, 0
                        best_msd = cpu_sd(model.tabm_mean if hasattr(model, "tabm_mean") else model)
                    else:
                        pat += 1
                    if hasattr(model, "var_head") and ep >= 2 and vv < best_v - 1e-5:
                        best_v, best_vsd = vv, cpu_sd(model.var_head)
                    if ep >= MIN_EPOCHS and pat >= PATIENCE:
                        break

                if hasattr(model, "tabm_mean"):
                    model.tabm_mean.load_state_dict(best_msd)
                    model.var_head.load_state_dict(best_vsd)
                else:
                    model.load_state_dict(best_msd)

                t_sec = time.time() - t0
                _, _, _, s_e = pred_tabm(es_ci, es_di)
                mu_c, _, _, s_c = pred_tabm(cal_ci, cal_di)
                mu_t, ep_t, al_t, s_t = pred_tabm(te_ci, te_di)
                _, ep_o1, _, tot_o1 = pred_tabm(te_ci, te_di, "lud50g")
                _, ep_o2, _, _ = pred_tabm(te_ci, te_di, "flip25")
                pack = {
                    "y_cal": cal_y, "y_te": te_y, "cal_ci": cal_ci, "te_ci": te_ci, "te_di": te_di,
                    "s_e": s_e.astype(np.float32), "mu_c": mu_c.astype(np.float32), "s_c": s_c.astype(np.float32),
                    "mu_t": mu_t.astype(np.float32), "s_t": s_t.astype(np.float32),
                    "epi_t": ep_t.astype(np.float32), "alea_t": al_t.astype(np.float32),
                    "ood_lud50g_epi": ep_o1.astype(np.float32), "ood_lud50g_tot": tot_o1.astype(np.float32),
                    "ood_flip25_epi": ep_o2.astype(np.float32),
                    "params": np.array([n_params], dtype=np.int64), "train_sec": np.array([t_sec], dtype=np.float64),
                }
                del model, opt, sched
                torch.cuda.empty_cache()

            np.savez_compressed(cp_file, **pack)
            rec = eval_gene_ood_and_cp(pack, te_di)
            fold_recs.append(rec)
            print(f"  [ok] [{vname:20s} | F{f}] {rec['Params_M']:.2f}M | {rec['Train_s']:5.1f}s | "
                  f"MSE={rec['MSE']:.4f} | MSE@10%={rec['MSE@10%']:.4f} | Skill={rec['RankSkill']:.4f} | MA={rec['MA']:.4f} | CW_AIW={rec['CW_AIW']:.4f}")
            del X_cell_t
            gc.collect()

        dfv = pd.DataFrame(fold_recs)
        agg = {c: {"mean": float(dfv[c].mean()), "sd": float(dfv[c].std(ddof=1))} for c in dfv.columns}
        out[vname] = agg
        ood_s = f" | OOD_lud50g_epi={agg['OOD_lud50g_epi']['mean']:.4f}" if "OOD_lud50g_epi" in agg else f" | OOD_lud50g_tot={agg['OOD_lud50g_tot']['mean']:.4f}"
        pw_s = f" | Pairwise_r={agg['Pairwise_r']['mean']:.4f}" if "Pairwise_r" in agg else ""
        print(f"\n>>> SUMMARY [{vname}] ({agg['Params_M']['mean']:.2f}M, {agg['Train_s']['mean']:.1f}s/fold):")
        print(f"    MSE={agg['MSE']['mean']:.4f}±{agg['MSE']['sd']:.4f} | Drug_r={agg['Drug_r']['mean']:.4f} | "
              f"MSE@10%={agg['MSE@10%']['mean']:.4f}±{agg['MSE@10%']['sd']:.4f} | AUURC={agg['AUURC']['mean']:.4f} | "
              f"Skill={agg['RankSkill']['mean']:.4f}±{agg['RankSkill']['sd']:.4f} | MA={agg['MA']['mean']:.4f} | "
              f"CW_AIW={agg['CW_AIW']['mean']:.4f} (Cov={agg['CW_Cov90']['mean']:.4f}, WDec={agg['CW_WDec']['mean']:.4f}){ood_s}{pw_s}")

    fold_tables = {}
    for vname in ("single_mlp_k1", "indep_ens_m5", "beta_nll_05", "dec_joint_meantgt", "dec_sg_membertgt"):
        run_variant(vname)
        recs = []
        for f in FOLDS:
            z = np.load(STEP2_CACHE / f"ctrl_{vname}_gdsc_fold{f}_preds.npz")
            recs.append(eval_gene_ood_and_cp({k: z[k] for k in z.files}, fpacks[f]["te_di"]))
        fold_tables[vname] = pd.DataFrame(recs)

    # Load primary TabM-DRP and Decoupled-TabM locked GDSC caches for exact paired tests
    prim_tables = {}
    for p_name in ("standard_d2", "decoupled_joint"):
        recs = []
        for f in FOLDS:
            z = np.load(GDSC_DIR / "pred_cache" / f"{p_name}_fp128_fold{f}_preds.npz")
            pack = {k: z[k] for k in z.files}
            pack["params"] = np.array([532496 if p_name == "standard_d2" else 683817], dtype=np.int64)
            pack["train_sec"] = np.array([97.4 if p_name == "standard_d2" else 101.1], dtype=np.float64)
            recs.append(eval_gene_ood_and_cp(pack, fpacks[f]["te_di"]))
        prim_tables[p_name] = pd.DataFrame(recs)

    print("\n--- PART C PAIRED 5-FOLD TESTS vs. PRIMARY MODELS (Naive p vs. Nadeau-Bengio p) ---")
    out["paired_tests_vs_primary"] = {}
    for p_name, comps in [
        ("standard_d2", ("single_mlp_k1", "indep_ens_m5", "beta_nll_05")),
        ("decoupled_joint", ("dec_joint_meantgt", "dec_sg_membertgt", "indep_ens_m5")),
    ]:
        dfa = prim_tables[p_name]
        for cname in comps:
            dfb = fold_tables[cname]
            k = f"{p_name}_vs_{cname}"
            out["paired_tests_vs_primary"][k] = {}
            pts = []
            for col in ("MSE", "MSE@10%", "AUURC", "RankSkill", "MA", "CW_AIW"):
                pt = paired_tests_cv(dfa[col], dfb[col])
                out["paired_tests_vs_primary"][k][col] = pt
                pts.append(f"{col}: Δ={pt['delta']:+.4f} (p={pt['p_naive']:.4f}, NB={pt['p_NB']:.4f})")
            print(f"  {k:34s} | " + " | ".join(pts))

    return out


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    assert torch.cuda.is_available(), "Switch Colab Runtime to GPU (Tesla T4) before running Step 2!"
    t0 = time.time()
    print("=" * 120)
    print(f"STEP 2 GPU CONTROLLED ABLATIONS & FORENSIC AUDITS | GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 120)

    X_expr_gdsc, X_drug_gdsc, _, _, gene_names, fpacks_gdsc = load_gdsc_arrays()

    payload = {}
    payload["part_a_ctrpv2_beataml"] = run_part_a()
    payload["part_d_zero_retrain_gpu"] = run_part_d(X_expr_gdsc, X_drug_gdsc, gene_names, fpacks_gdsc)
    payload["part_b_fixed_quantile_tabm"] = run_part_b_fixed_quantile_tabm(X_expr_gdsc, X_drug_gdsc, fpacks_gdsc)
    payload["part_c_controlled_ablations"] = run_part_c_controlled_ablations(X_expr_gdsc, X_drug_gdsc, fpacks_gdsc)

    out_p = STEP2_OUT / "step2_gpu_controls_summary.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[ok] STEP 2 COMPLETE in {(time.time() - t0)/60.0:.1f} min -> Saved to: {out_p}")


if __name__ == "__main__":
    main()
