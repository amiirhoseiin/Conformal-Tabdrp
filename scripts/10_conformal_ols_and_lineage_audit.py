"""Step 1 Forensic CPU Re-Analysis for Conformal-TabDRP (Zero Retraining).

Runs on existing Google Drive / local prediction caches (.npz) in ~2-4 minutes
on CPU (no GPU needed) and resolves all data-alignment, conformal, selection,
double-counting, BeatAML2, and pharmacology confounder questions raised in
peer review.

Usage (Colab):
    %run "/content/drive/MyDrive/Paper1_Step1_CPU_Reanalysis.py"
or paste into a single Colab cell and run.
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import mean_squared_error, roc_auc_score

warnings.filterwarnings("ignore")

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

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
SEARCH_ROOTS = [p for p in [CKPT_ROOT, DATA_ROOT, *search_roots(DATA_ROOT), Path(".").resolve()] if p.exists()]


def find_dir_with(filename: str) -> Path | None:
    gdsc_dir = resolve_stage_dir(CKPT_ROOT, "gdsc", "paper1_fp128_coldcell_final")
    ctrp_dir = resolve_stage_dir(CKPT_ROOT, "ctrpv2", "paper1_ctrpv2_coldcell_final")
    beat_dir = resolve_stage_dir(CKPT_ROOT, "beataml2", "paper1_beataml_transfer_final")
    fast_dirs = [
        gdsc_dir / "pred_cache",
        gdsc_dir,
        ctrp_dir / "pred_cache",
        ctrp_dir,
        beat_dir / "pred_cache",
        beat_dir,
        CKPT_ROOT / "audits",
        CKPT_ROOT / "paper1_polish_audits",
        DATA_ROOT / "ludrp_data" / "examples" / "data" / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices",
        DATA_ROOT / "ludrp_data" / "examples" / "data" / "GDSC" / "drug_fingerprints",
        DATA_ROOT / "ludrp_data" / "examples" / "data" / "GDSC",
        DATA_ROOT / "zenodo_baselines" / "ctrpv2_benchmark" / "results",
        DATA_ROOT / "drevalpy_data" / "CTRPv2",
        DATA_ROOT / "drevalpy_data" / "BeatAML2",
        MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "examples" / "data" / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices",
        MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "examples" / "data" / "GDSC" / "drug_fingerprints",
        MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "examples" / "data" / "GDSC",
        MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "ctrpv2_benchmark" / "results",
        MYDRIVE / "drevalpy_data" / "CTRPv2",
        MYDRIVE / "drevalpy_data" / "BeatAML2",
        MYDRIVE,
        Path("/content/drevalpy_data/CTRPv2"),
        Path("/content/drevalpy_data/BeatAML2"),
        Path(".").resolve(),
    ]
    for d in fast_dirs:
        if (d / filename).exists():
            return d
    for root in SEARCH_ROOTS:
        try:
            for p in root.rglob(filename):
                return p.parent
        except Exception:
            continue
    return None


def find_file(filename: str) -> Path | None:
    d = find_dir_with(filename)
    return (d / filename) if d is not None else None


def norm_str(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def norm_pubchem(x) -> str:
    s = str(x).strip()
    if s.lower() in ("", "nan", "none"):
        return ""
    return s[:-2] if s.endswith(".0") else s


# ==============================================================================
# SHARED STATISTICAL HELPERS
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
    err_r = float(np.corrcoef(ae, sig)[0, 1]) if (np.std(ae) > 1e-12 and np.std(sig) > 1e-12) else float("nan")

    drug_r = float("nan")
    if drugs is not None:
        df_d = pd.DataFrame({"d": drugs, "y": y, "mu": mu})
        rs = [
            float(np.corrcoef(g["y"], g["mu"])[0, 1])
            for _, g in df_d.groupby("d")
            if len(g) >= 5 and g["y"].std() > 1e-12 and g["mu"].std() > 1e-12
        ]
        if rs:
            drug_r = float(np.median(rs))

    return {
        "MSE": mse,
        "Pear_Glob": pear,
        "Drug_r": drug_r,
        "MSE@10%": mse10,
        "Red@10%": red10,
        "AUURC": auurc,
        "RankSkill": rskill,
        "ErrUQ_r": err_r,
        "MA": compute_ma(ae, sig),
    }


def paired_tests_cv(a, b, k_folds=5) -> dict:
    """Naive paired t-test AND Nadeau-Bengio (2003) corrected CV t-test."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    d = a - b
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    # Naive SE = sd / sqrt(k)
    t_naive, p_naive = scipy_stats.ttest_rel(a, b)
    # Nadeau-Bengio (2003) for k-fold CV: var_corr = (1/k + n_te/n_tr) * s^2
    # In 5-fold CV, n_te/n_tr = 1/4 = 0.25 -> factor = 1/5 + 1/4 = 0.45 (vs 0.20 naive)
    se_nb = math.sqrt((1.0 / k_folds + 1.0 / (k_folds - 1.0)) * (sd_d ** 2))
    if se_nb < 1e-15:
        t_nb, p_nb = 0.0, 1.0
    else:
        t_nb = mean_d / se_nb
        p_nb = float(2.0 * (1.0 - scipy_stats.t.cdf(abs(t_nb), df=k_folds - 1)))
    return {
        "delta": mean_d,
        "sd": sd_d,
        "p_naive": float(p_naive),
        "p_nadeau_bengio": float(p_nb),
    }


def exact_q(scores, alpha=0.10) -> float:
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(np.sort(scores)[min(max(k - 1, 0), n - 1)])


def weighted_quantile(values, weights, q: float) -> float:
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    pos = np.searchsorted(cw, min(max(q, 0.0), 1.0), side="left")
    return float(v[min(pos, len(v) - 1)])


def dunn_exact_repeated_subsampling_q(scores, cell_ids, alpha=0.10, B=200, seed=42) -> float:
    """Exact Dunn et al. (2023, Theorem 6) repeated subsampling p-value averaging.

    For one-sided residual score r >= 0, each subsample b produces a valid p-value
    pi_b(r) = (1 + #{c : r_{c,b} >= r}) / (m + 1). Because the average p-value
    bar_pi(r) = (1/B) sum_b pi_b(r) is monotonically non-increasing in r, the
    acceptance region {r : bar_pi(r) >= alpha} equals [0, q_rep] where q_rep is
    the largest r whose averaged p-value is >= alpha.
    """
    rng = np.random.default_rng(seed)
    by_cell = {}
    for idx, c in enumerate(cell_ids):
        by_cell.setdefault(int(c), []).append(idx)
    cell_lists = [np.array(v, dtype=np.int64) for v in by_cell.values()]
    m = len(cell_lists)
    draws = np.empty((B, m), dtype=np.float64)
    for b in range(B):
        idx_b = [arr[rng.integers(0, len(arr))] for arr in cell_lists]
        draws[b] = scores[idx_b]
    # Flatten all B*m drawn scores: for any threshold r,
    # bar_pi(r) = (1 + (1/B) * #{(b,c) : draws[b,c] >= r}) / (m + 1)
    # bar_pi(r) >= alpha  <=>  #{(b,c) : draws[b,c] >= r} >= B * (alpha*(m+1) - 1)
    flat = np.sort(draws.ravel())  # length B*m
    req_ge = math.ceil(B * (alpha * (m + 1) - 1.0))
    if req_ge <= 0:
        return float("inf")
    # Largest r such that at least req_ge entries in flat are >= r is flat[len(flat) - req_ge]
    pos = max(0, len(flat) - req_ge)
    return float(flat[pos])


def dunn_median_quantile_q(scores, cell_ids, alpha=0.10, B=100, seed=42) -> float:
    rng = np.random.default_rng(seed)
    by_cell = {}
    for idx, c in enumerate(cell_ids):
        by_cell.setdefault(int(c), []).append(idx)
    cell_lists = [np.array(v, dtype=np.int64) for v in by_cell.values()]
    qs = [exact_q(scores[[arr[rng.integers(0, len(arr))] for arr in cell_lists]], alpha=alpha) for _ in range(B)]
    return float(np.median(qs))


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
    """Proper parametric local-FDR control (Newton et al. 2004 / Sheridan-style):
    sort posterior null probabilities P(H0 | X) ascending and select the largest
    prefix k whose cumulative mean (expected FDP) is <= q.
    """
    p = np.asarray(null_probs, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    cum_mean = np.cumsum(p[order]) / np.arange(1, m + 1, dtype=np.float64)
    passed = np.where(cum_mean <= q)[0]
    sel = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        sel[order[: passed[-1] + 1]] = True
    return sel


def cliffs_delta(a, b) -> float:
    u = scipy_stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2.0 * u / (len(a) * len(b)) - 1.0)


# ==============================================================================
# BLOCK 1: EXACT ROW-MATCHED CTRPv2 AUDIT + QUANTILE_NN SCALE + DRUG-MEAN BASELINE
# ==============================================================================
def run_block1_ctrpv2_and_drugmean(gdsc_cache: Path | None, ctrp_cache: Path | None) -> dict:
    print("\n" + "=" * 120)
    print("BLOCK 1: EXACT ROW-MATCHED CTRPv2 AUDIT, QUANTILE_NN SCALE CHECK, & DRUG-MEAN BASELINES")
    print("=" * 120)
    out = {}

    # --- 1A. Drug-Mean Baseline on GDSC ---
    if gdsc_cache is not None:
        splits_p = find_file("drug_response_matrices_cell_lines_cold_start_z_norm_fold0.npy")
        if splits_p is not None:
            splits_dir = splits_p.parent
            f0 = np.load(splits_p, allow_pickle=True).item()
            ref_cells = f0["train"].index.astype(str).tolist()
            ref_drugs = f0["train"].columns.astype(str).tolist()
            c2i = {c: i for i, c in enumerate(ref_cells)}
            d2i = {d: i for i, d in enumerate(ref_drugs)}

            dm_rows = []
            for f in range(5):
                fd = np.load(splits_dir / f"drug_response_matrices_cell_lines_cold_start_z_norm_fold{f}.npy", allow_pickle=True).item()
                tr_vals = fd["train"].to_numpy(np.float64)
                te_vals = fd["test"].to_numpy(np.float64)
                glob_mu = float(np.nanmean(tr_vals))
                glob_sd = float(np.nanstd(tr_vals))
                drug_mu = np.nanmean(tr_vals, axis=0)
                drug_sd = np.nanstd(tr_vals, axis=0)
                drug_mu = np.where(np.isfinite(drug_mu), drug_mu, glob_mu)
                drug_sd = np.where(np.isfinite(drug_sd) & (drug_sd > 1e-6), drug_sd, glob_sd)

                rl, cl = np.where(np.isfinite(te_vals))
                y_te = te_vals[rl, cl]
                mu_dm = drug_mu[cl]
                sd_dm = drug_sd[cl]
                dm_rows.append(uq_metrics(y_te, mu_dm, sd_dm, drugs=cl))

            df_dm = pd.DataFrame(dm_rows)
            out["gdsc_drug_mean"] = {c: {"mean": float(df_dm[c].mean()), "sd": float(df_dm[c].std(ddof=1))} for c in df_dm.columns}
            print("[GDSC 5-Fold Drug-Mean Baseline (train per-drug mean & SD)]:")
            print(f"  MSE={df_dm['MSE'].mean():.4f}±{df_dm['MSE'].std():.4f} | "
                  f"Pear_Glob={df_dm['Pear_Glob'].mean():.4f}±{df_dm['Pear_Glob'].std():.4f} | "
                  f"Drug_r={df_dm['Drug_r'].mean():.4f} (constant per drug!) | "
                  f"MSE@10%={df_dm['MSE@10%'].mean():.4f} ({df_dm['Red@10%'].mean():.1f}%) | "
                  f"AUURC={df_dm['AUURC'].mean():.4f} | RankSkill={df_dm['RankSkill'].mean():.4f} | "
                  f"MA={df_dm['MA'].mean():.4f}")

    # --- 1B. CTRPv2 Exact Row Matching + Zenodo Breakdown + Drug-Mean ---
    ctrp_csv = find_file("CTRPv2.csv")
    if ctrp_csv is None:
        ctrp_zip = find_file("CTRPv2.zip")
        if ctrp_zip is not None:
            dest = Path("/content/drevalpy_data")
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(ctrp_zip, "r") as zf:
                zf.extractall(dest)
            hits = [p for p in dest.rglob("CTRPv2.csv") if "results" not in str(p).lower()]
            ctrp_csv = hits[0] if hits else None

    zen_res_root = None
    fast_zen = Path("/content/drive/MyDrive/TabM_DRP_Official/ludrp_zenodo_data/ctrpv2_benchmark/results")
    if (fast_zen / "cv_pnne_ctrpv2_z_norm" / "results_0.csv").exists():
        zen_res_root = fast_zen
    else:
        for root in SEARCH_ROOTS:
            for p in root.rglob("cv_pnne_ctrpv2_z_norm"):
                if (p / "results_0.csv").exists():
                    zen_res_root = p.parent
                    break
            if zen_res_root is not None:
                break

    if ctrp_csv is not None and ctrp_cache is not None:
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
        try:
            from rdkit import Chem, RDLogger  # type: ignore
            RDLogger.DisableLog("rdApp.*")
            valid_dr_names = {
                norm_str(nm) for nm, sm in zip(s_df[dcol], s_df[scol])
                if isinstance(sm, str) and sm.strip() and (Chem.MolFromSmiles(sm) is not None)
            }
        except Exception:
            valid_dr_names = {
                norm_str(nm) for nm, sm in zip(s_df[dcol], s_df[scol])
                if isinstance(sm, str) and sm.strip()
            }

        # Reconstruct exact 5 folds + all_cells + all_drugs matching 02_ctrpv2_coldcell_benchmark.py
        valid_cells = sorted(set(r["cl_n"]) & expr_cells)
        folds = [set(a) for a in np.array_split(np.random.default_rng(0).permutation(valid_cells), 5)]

        r_filt = r[r["cl_n"].isin(expr_cells) & r["dr_n"].isin(valid_dr_names)].reset_index(drop=True)
        all_cells = sorted(r_filt["cl_n"].unique())
        all_drugs = sorted(r_filt["dr_n"].unique())
        p0_chk = np.load(ctrp_cache / "standard_d2_ctrpv2_fold0_preds.npz")
        print(f"[CTRPv2 Loader Alignment Check] cells={len(all_cells)} (max te_ci={int(p0_chk['te_ci'].max())}), "
              f"drugs={len(all_drugs)} (max te_di={int(p0_chk['te_di'].max())}), total_rows={len(r_filt):,}")

        # Check Drug-Mean Baseline on CTRPv2 (our exact 176,961 pairs)
        dm_ctrp = []
        for f in range(5):
            te_c = folds[f]
            pool = sorted(set().union(*[folds[i] for i in range(5) if i != f]))
            pool = np.random.default_rng(100 + f).permutation(pool)
            n_val = max(1, len(pool) // 8)
            tr_c = set(pool[n_val:])
            df_tr = r_filt[r_filt["cl_n"].isin(tr_c)]
            df_te = r_filt[r_filt["cl_n"].isin(te_c)]
            ym, ys = float(df_tr["y"].mean()), float(df_tr["y"].std(ddof=0))
            tr_z = (df_tr["y"].values - ym) / ys
            te_z = (df_te["y"].values - ym) / ys
            tmp = pd.DataFrame({"d": df_tr["dr_n"].values, "z": tr_z})
            dmu = tmp.groupby("d")["z"].mean().to_dict()
            dsd = tmp.groupby("d")["z"].std().fillna(1.0).to_dict()
            mu_dm = np.array([dmu.get(d, 0.0) for d in df_te["dr_n"].values], dtype=np.float64)
            sd_dm = np.array([max(dsd.get(d, 1.0), 1e-6) for d in df_te["dr_n"].values], dtype=np.float64)
            dm_ctrp.append(uq_metrics(te_z, mu_dm, sd_dm, drugs=df_te["dr_n"].values))

        df_dmc = pd.DataFrame(dm_ctrp)
        out["ctrpv2_drug_mean"] = {c: {"mean": float(df_dmc[c].mean()), "sd": float(df_dmc[c].std(ddof=1))} for c in df_dmc.columns}
        print("\n[CTRPv2 5-Fold Drug-Mean Baseline (train per-drug mean & SD)]:")
        print(f"  MSE={df_dmc['MSE'].mean():.4f}±{df_dmc['MSE'].std():.4f} | "
              f"Pear_Glob={df_dmc['Pear_Glob'].mean():.4f}±{df_dmc['Pear_Glob'].std():.4f} | "
              f"MSE@10%={df_dmc['MSE@10%'].mean():.4f} ({df_dmc['Red@10%'].mean():.1f}%) | "
              f"AUURC={df_dmc['AUURC'].mean():.4f} | RankSkill={df_dmc['RankSkill'].mean():.4f} | "
              f"MA={df_dmc['MA'].mean():.4f}")

        if zen_res_root is not None:
            print(f"\n[ok] Found Zenodo CTRPv2 baseline directory: {zen_res_root}")
            # 1) Audit QuantileNN scale factor explicitly!
            qfn_dir = zen_res_root / "cv_qfn_ctrpv2_z_norm"
            if qfn_dir.exists():
                ma_raw, ma_70, ma_90, u_means = [], [], [], []
                for f in range(5):
                    qdf = pd.read_csv(qfn_dir / f"results_{f}.csv")
                    ae = np.abs(qdf["response"].values - qdf["y_preds"].values)
                    u = np.maximum(qdf["y_uncertainty"].values, 1e-12)
                    u_means.append(float(np.mean(u)))
                    ma_raw.append(compute_ma(ae, u))
                    ma_70.append(compute_ma(ae, u / (2.0 * scipy_stats.norm.ppf(0.85))))
                    ma_90.append(compute_ma(ae, u / (2.0 * scipy_stats.norm.ppf(0.95))))
                out["qfn_scale_audit"] = {
                    "mean_u": float(np.mean(u_means)),
                    "MA_as_raw_sd": float(np.mean(ma_raw)),
                    "MA_div_2z85_70pct": float(np.mean(ma_70)),
                    "MA_div_2z95_90pct": float(np.mean(ma_90)),
                }
                print(f"[QuantileNN Zenodo Scale Audit] mean(u)={np.mean(u_means):.4f} | "
                      f"MA(raw u)={np.mean(ma_raw):.4f} | MA(u/2z_0.85 [70%])={np.mean(ma_70):.4f} | "
                      f"MA(u/2z_0.95 [90%])={np.mean(ma_90):.4f}")

            # 2) Diagnose exact 176,961 vs 180,490 row difference & run EXACT INTERSECTION benchmark!
            zen_models = {
                "cv_pnne_ctrpv2_z_norm": "GaussNNEns",
                "cv_pnn_ctrpv2_z_norm": "GaussNN",
                "cv_rf_ctrpv2_z_norm": "RandomForest",
                "cv_qfn_ctrpv2_z_norm": "QuantileNN",
                "cv_edl_ctrpv2_z_norm": "EvidentialDL",
                "cv_mcd_ctrpv2_z_norm": "MCDropout",
                "cv_br_ctrpv2_z_norm": "BayesianRidge",
            }
            our_models = ["standard_d2", "decoupled_joint", "cqr_quantile"]
            diff_diag = []
            matched_ours = {m: [] for m in our_models}
            matched_zen = {v: [] for v in zen_models.values()}
            n_matched_total = 0
            n_ours_total = 0
            n_zen_total = 0

            for f in range(5):
                z_ref = pd.read_csv(zen_res_root / "cv_pnne_ctrpv2_z_norm" / f"results_{f}.csv")
                z_ref["cl_n"] = z_ref["cell_lines"].astype(str).map(norm_str)
                z_ref["dr_n"] = z_ref["drugs"].astype(str).map(norm_str)
                z_ref["occ"] = z_ref.groupby(["cl_n", "dr_n"]).cumcount()

                p0 = np.load(ctrp_cache / f"standard_d2_ctrpv2_fold{f}_preds.npz")
                o_df = pd.DataFrame({
                    "cl_n": [all_cells[i] for i in p0["te_ci"]],
                    "dr_n": [all_drugs[j] for j in p0["te_di"]],
                    "o_idx": np.arange(len(p0["te_ci"])),
                    "y_o": p0["y_te"].astype(np.float64),
                })
                o_df["occ"] = o_df.groupby(["cl_n", "dr_n"]).cumcount()

                # Breakdown of unmatched rows
                z_keys = set(zip(z_ref["cl_n"], z_ref["dr_n"], z_ref["occ"]))
                o_keys = set(zip(o_df["cl_n"], o_df["dr_n"], o_df["occ"]))
                z_only = z_keys - o_keys
                o_only = o_keys - z_keys
                z_only_drugs = sorted({d for _, d, _ in z_only})
                z_dup_only = sum(1 for _, _, occ in z_only if occ > 0)
                diff_diag.append({
                    "fold": f,
                    "n_ours": len(o_df),
                    "n_zen": len(z_ref),
                    "n_matched": len(z_keys & o_keys),
                    "n_zen_only": len(z_only),
                    "n_zen_only_dup_occ": z_dup_only,
                    "n_zen_only_unique_drugs": len(z_only_drugs),
                    "sample_zen_only_drugs": z_only_drugs[:8],
                    "n_ours_only": len(o_only),
                })

                # Exact 1-to-1 matched index table on (cl_n, dr_n, occ)
                mrg = o_df.merge(
                    z_ref[["cl_n", "dr_n", "occ", "response"]].assign(z_idx=np.arange(len(z_ref))),
                    on=["cl_n", "dr_n", "occ"],
                    how="inner",
                )
                o_idx = mrg["o_idx"].to_numpy(np.int64)
                z_idx = mrg["z_idx"].to_numpy(np.int64)
                dr_arr = mrg["dr_n"].to_numpy()
                n_matched_total += len(mrg)
                n_ours_total += len(o_df)
                n_zen_total += len(z_ref)

                # Evaluate OUR models on exact matched indices using identical z_ref response (or o_df y_o)
                for m in our_models:
                    pm = np.load(ctrp_cache / f"{m}_ctrpv2_fold{f}_preds.npz")
                    matched_ours[m].append(uq_metrics(pm["y_te"][o_idx], pm["mu_t"][o_idx], pm["s_t"][o_idx], drugs=dr_arr))

                # Evaluate ALL 7 ZENODO baselines on exact matched indices
                for folder, nice in zen_models.items():
                    zdf = pd.read_csv(zen_res_root / folder / f"results_{f}.csv")
                    y_z = zdf["response"].to_numpy(np.float64)[z_idx]
                    mu_z = zdf["y_preds"].to_numpy(np.float64)[z_idx]
                    u_z = np.maximum(zdf["y_uncertainty"].to_numpy(np.float64)[z_idx], 1e-12)
                    if nice == "QuantileNN":
                        # Pick whichever standard normal conversion matches Zenodo's exported unit (report best MA scale)
                        cands = [u_z, u_z / (2.0 * scipy_stats.norm.ppf(0.85)), u_z / (2.0 * scipy_stats.norm.ppf(0.95))]
                        sig_z = min(cands, key=lambda s: compute_ma(np.abs(y_z - mu_z), s))
                    else:
                        sig_z = np.sqrt(u_z) if compute_ma(np.abs(y_z - mu_z), np.sqrt(u_z)) < compute_ma(np.abs(y_z - mu_z), u_z) else u_z
                    matched_zen[nice].append(uq_metrics(y_z, mu_z, sig_z, drugs=dr_arr))

            print(f"\n[CTRPv2 Row-Difference Forensics] Total Ours={n_ours_total:,} | Zenodo={n_zen_total:,} | Exact 1-to-1 Matched={n_matched_total:,}")
            for dd in diff_diag:
                print(f"  Fold {dd['fold']}: ours={dd['n_ours']:,}, zen={dd['n_zen']:,}, matched={dd['n_matched']:,}, "
                      f"zen_only={dd['n_zen_only']:,} (dup_occ={dd['n_zen_only_dup_occ']}, uniq_drugs={dd['n_zen_only_unique_drugs']}), "
                      f"ours_only={dd['n_ours_only']:,}")
            print(f"  Sample Zenodo-only drugs (F0): {diff_diag[0]['sample_zen_only_drugs']}")

            print("\n--- EXACT ROW-MATCHED CTRPv2 TABLE (IDENTICAL PAIRS ACROSS ALL 10 MODELS) ---")
            out["ctrpv2_exact_matched"] = {"n_matched_total": n_matched_total, "diff_diag": diff_diag, "models": {}, "paired_tests": {}}
            for label, rows in [(f"OURS|{m}", matched_ours[m]) for m in our_models] + [(f"ZEN|{k}", matched_zen[k]) for k in zen_models.values()]:
                dfm = pd.DataFrame(rows)
                out["ctrpv2_exact_matched"]["models"][label] = {
                    c: {"mean": float(dfm[c].mean()), "sd": float(dfm[c].std(ddof=1))} for c in dfm.columns
                }
                print(f"  {label:22s} | MSE={dfm['MSE'].mean():.4f}±{dfm['MSE'].std():.4f} | "
                      f"Drug_r={dfm['Drug_r'].mean():.4f}±{dfm['Drug_r'].std():.4f} | "
                      f"MSE@10%={dfm['MSE@10%'].mean():.4f}±{dfm['MSE@10%'].std():.4f} | "
                      f"AUURC={dfm['AUURC'].mean():.4f}±{dfm['AUURC'].std():.4f} | "
                      f"Skill={dfm['RankSkill'].mean():.4f}±{dfm['RankSkill'].std():.4f} | "
                      f"MA={dfm['MA'].mean():.4f}±{dfm['MA'].std():.4f}")

            print("\n--- EXACT ROW-MATCHED PAIRED TESTS (Naive p vs. Nadeau-Bengio Corrected p) ---")
            for m in ("standard_d2", "decoupled_joint"):
                df_a = pd.DataFrame(matched_ours[m])
                for ref in ("GaussNNEns", "RandomForest"):
                    df_b = pd.DataFrame(matched_zen[ref])
                    key = f"{m}_vs_{ref}"
                    out["ctrpv2_exact_matched"]["paired_tests"][key] = {}
                    parts = []
                    for col in ("MSE", "MSE@10%", "AUURC", "RankSkill", "MA"):
                        pt = paired_tests_cv(df_a[col], df_b[col])
                        out["ctrpv2_exact_matched"]["paired_tests"][key][col] = pt
                        parts.append(f"{col}: Δ={pt['delta']:+.4f} (p={pt['p_naive']:.4f}, NB={pt['p_nadeau_bengio']:.4f})")
                    print(f"  {key:32s} | " + " | ".join(parts))

            # Check MSE on the 3,529 Zenodo-only rows to see if they were harder/easier!
            z_only_mses_pnne, z_only_mses_rf = [], []
            for f in range(5):
                z_p = pd.read_csv(zen_res_root / "cv_pnne_ctrpv2_z_norm" / f"results_{f}.csv")
                z_r = pd.read_csv(zen_res_root / "cv_rf_ctrpv2_z_norm" / f"results_{f}.csv")
                z_p["cl_n"] = z_p["cell_lines"].astype(str).map(norm_str)
                z_p["dr_n"] = z_p["drugs"].astype(str).map(norm_str)
                z_p["occ"] = z_p.groupby(["cl_n", "dr_n"]).cumcount()
                p0 = np.load(ctrp_cache / f"standard_d2_ctrpv2_fold{f}_preds.npz")
                o_df = pd.DataFrame({"cl_n": [all_cells[i] for i in p0["te_ci"]], "dr_n": [all_drugs[j] for j in p0["te_di"]]})
                o_df["occ"] = o_df.groupby(["cl_n", "dr_n"]).cumcount()
                okey = set(zip(o_df["cl_n"], o_df["dr_n"], o_df["occ"]))
                mask_unm = np.array([(c, d, o) not in okey for c, d, o in zip(z_p["cl_n"], z_p["dr_n"], z_p["occ"])])
                if mask_unm.any():
                    z_only_mses_pnne.append(float(np.mean((z_p["response"].values[mask_unm] - z_p["y_preds"].values[mask_unm]) ** 2)))
                    z_only_mses_rf.append(float(np.mean((z_r["response"].values[mask_unm] - z_r["y_preds"].values[mask_unm]) ** 2)))
            if z_only_mses_pnne:
                print(f"  [Unmatched Zenodo-only rows MSE] GaussNNEns={np.mean(z_only_mses_pnne):.4f} | RF={np.mean(z_only_mses_rf):.4f}")
                out["ctrpv2_exact_matched"]["unmatched_zen_mse"] = {
                    "GaussNNEns": float(np.mean(z_only_mses_pnne)),
                    "RandomForest": float(np.mean(z_only_mses_rf)),
                }

    return out


# ==============================================================================
# BLOCK 2: CONFORMAL 2x2 FACTORIAL + LEE-BARBER-WILLETT HCP + DUNN EXACT THM 6 + FULL SDs + P05 CELL + LGBM DECILES
# ==============================================================================
def run_block2_conformal_audit(gdsc_cache: Path | None, ctrp_cache: Path | None, lgbm_dir: Path | None) -> dict:
    print("\n" + "=" * 120)
    print("BLOCK 2: CONFORMAL 2x2 DECOMPOSITION, LEE-BARBER-WILLETT HCP, DUNN THM 6 EXACT, FULL SDs & WORST-5% CELLS")
    print("=" * 120)
    out = {}

    for ds_name, cdir, tag, models in [
        ("GDSC", gdsc_cache, "fp128", ["standard_d2", "decoupled_joint", "faithful_tabm", "cqr_quantile"]),
        ("CTRPv2", ctrp_cache, "ctrpv2", ["standard_d2", "decoupled_joint", "cqr_quantile"]),
    ]:
        if cdir is None:
            continue
        out[ds_name] = {}
        for m in models:
            per_meth = {}
            all_cell_covs = {}
            for f in range(5):
                p = cdir / f"{m}_{tag}_fold{f}_preds.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                y_c, mu_c, s_c = z["y_cal"].astype(np.float64), z["mu_c"].astype(np.float64), np.maximum(z["s_c"].astype(np.float64), 1e-8)
                y_t, mu_t, s_t = z["y_te"].astype(np.float64), z["mu_t"].astype(np.float64), np.maximum(z["s_t"].astype(np.float64), 1e-8)
                s_e = np.maximum(z["s_e"].astype(np.float64), 1e-8)
                cal_ci, te_ci = z["cal_ci"], z["te_ci"]

                ed10 = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
                ed10[0], ed10[-1] = -np.inf, np.inf
                nb10 = len(ed10) - 1
                tb10 = np.clip(np.digitize(s_t, ed10) - 1, 0, nb10 - 1)

                def eval_iv(lo, hi, mname):
                    cov = (y_t >= lo) & (y_t <= hi)
                    bc = [float(cov[tb10 == b].mean()) for b in range(nb10) if (tb10 == b).any()]
                    cc = [float(cov[te_ci == c].mean()) for c in np.unique(te_ci)]
                    all_cell_covs.setdefault(mname, []).extend(cc)
                    return {
                        "Cov90": float(cov.mean()),
                        "CellCov90": float(np.mean(cc)),
                        "CellCov_SD": float(np.std(cc)),
                        "AIW": float(np.mean(hi - lo)),
                        "MACCD": float(np.mean(np.abs(np.array(bc) - 0.90))),
                        "WorstDec": float(np.min(bc)),
                    }

                if m == "cqr_quantile":
                    e_c = np.maximum(z["qlo_c"].astype(np.float64) - y_c, y_c - z["qhi_c"].astype(np.float64))
                    q_cqr = exact_q(e_c, 0.10)
                    rec_m = {"CQR_Romano2019": eval_iv(z["qlo_t"].astype(np.float64) - q_cqr, z["qhi_t"].astype(np.float64) + q_cqr, "CQR_Romano2019")}
                else:
                    ae_c = np.abs(y_c - mu_c)
                    r_c = ae_c / s_c
                    cc_map = pd.Series(cal_ci).value_counts().to_dict()
                    m_cal = len(cc_map)
                    w_cal = np.array([1.0 / cc_map[c] for c in cal_ci], dtype=np.float64)

                    q_abs_unw = exact_q(ae_c, 0.10)
                    q_abs_cw = weighted_quantile(ae_c, w_cal, 0.90)
                    q_stu_unw = exact_q(r_c, 0.10)
                    q_stu_cw = weighted_quantile(r_c, w_cal, 0.90)
                    # Lee, Barber & Willett (2023) Prop 1 finite-sample HCP quantile
                    q_hcp_lbw = weighted_quantile(r_c, w_cal, min(1.0, 0.90 * (m_cal + 1.0) / m_cal))
                    # Dunn (2023) Theorem 6 exact repeated subsampling p-value averaging
                    q_dunn_thm6 = dunn_exact_repeated_subsampling_q(r_c, cal_ci, alpha=0.10, B=200, seed=42 + f)
                    # Old median-of-quantiles heuristic
                    q_sub_med = dunn_median_quantile_q(r_c, cal_ci, alpha=0.10, B=100, seed=42)

                    # Cell-Weighted Mondrian-5
                    ed5 = np.unique(np.percentile(s_e, np.linspace(0, 100, 6)))
                    ed5[0], ed5[-1] = -np.inf, np.inf
                    nb5 = len(ed5) - 1
                    cb5 = np.clip(np.digitize(s_c, ed5) - 1, 0, nb5 - 1)
                    tb5 = np.clip(np.digitize(s_t, ed5) - 1, 0, nb5 - 1)
                    qwm5 = np.array([weighted_quantile(r_c[cb5 == b], w_cal[cb5 == b], 0.90) if (cb5 == b).any() else q_stu_cw for b in range(nb5)])

                    rec_m = {
                        "1_Abs_Unweighted_SplitCP": eval_iv(mu_t - q_abs_unw, mu_t + q_abs_unw, "1_Abs_Unweighted_SplitCP"),
                        "2_Abs_CellWeighted_CP": eval_iv(mu_t - q_abs_cw, mu_t + q_abs_cw, "2_Abs_CellWeighted_CP"),
                        "3_Stud_Unweighted_Lei2018": eval_iv(mu_t - q_stu_unw * s_t, mu_t + q_stu_unw * s_t, "3_Stud_Unweighted_Lei2018"),
                        "4_Stud_CellWeighted_Dunn": eval_iv(mu_t - q_stu_cw * s_t, mu_t + q_stu_cw * s_t, "4_Stud_CellWeighted_Dunn"),
                        "5_Stud_HCP_LeeBarberWillett": eval_iv(mu_t - q_hcp_lbw * s_t, mu_t + q_hcp_lbw * s_t, "5_Stud_HCP_LeeBarberWillett"),
                        "6_Stud_DunnThm6_ExactRepSub": eval_iv(mu_t - q_dunn_thm6 * s_t, mu_t + q_dunn_thm6 * s_t, "6_Stud_DunnThm6_ExactRepSub"),
                        "7_Stud_SubsampleMedian_Old": eval_iv(mu_t - q_sub_med * s_t, mu_t + q_sub_med * s_t, "7_Stud_SubsampleMedian_Old"),
                        "8_Stud_CellWeighted_Mond5": eval_iv(mu_t - qwm5[tb5] * s_t, mu_t + qwm5[tb5] * s_t, "8_Stud_CellWeighted_Mond5"),
                    }

                for k, v in rec_m.items():
                    per_meth.setdefault(k, []).append(v)

            if not per_meth:
                continue
            out[ds_name][m] = {}
            print(f"\n--- {ds_name} | {m} (5-Fold Mean ± SD + Unseen Cell-Line P05/Min) ---")
            for meth, rows in per_meth.items():
                dfm = pd.DataFrame(rows)
                cc_all = np.array(all_cell_covs[meth], dtype=np.float64)
                p05, p10, cmin = float(np.percentile(cc_all, 5)), float(np.percentile(cc_all, 10)), float(np.min(cc_all))
                agg = {c: {"mean": float(dfm[c].mean()), "sd": float(dfm[c].std(ddof=1))} for c in dfm.columns}
                agg["CellCov_P05"] = p05
                agg["CellCov_P10"] = p10
                agg["CellCov_Min"] = cmin
                out[ds_name][m][meth] = agg
                print(f"  {meth:28s} | Cov90={agg['Cov90']['mean']:.4f}±{agg['Cov90']['sd']:.4f} | "
                      f"CellCov={agg['CellCov90']['mean']:.4f}±{agg['CellCov90']['sd']:.4f} (P05={p05:.3f}, min={cmin:.3f}) | "
                      f"AIW={agg['AIW']['mean']:.4f}±{agg['AIW']['sd']:.4f} | "
                      f"MACCD={agg['MACCD']['mean']:.4f}±{agg['MACCD']['sd']:.4f} | "
                      f"WDec={agg['WorstDec']['mean']:.4f}±{agg['WorstDec']['sd']:.4f}")

    # --- LightGBM-CQR 10-Decile MACCD & WorstDec on GDSC ---
    if lgbm_dir is not None and gdsc_cache is not None:
        lgb_rows = []
        lgb_cc = []
        for f in range(5):
            lp = lgbm_dir / f"lgbm_fp128_fold{f}_preds.npz"
            gp = gdsc_cache / f"standard_d2_fp128_fold{f}_preds.npz"
            if not (lp.exists() and gp.exists()):
                continue
            lz, gz = np.load(lp), np.load(gp)
            y_c, y_t, te_ci = gz["y_cal"].astype(np.float64), gz["y_te"].astype(np.float64), gz["te_ci"]
            qlo_c, qhi_c = lz["qlo_c"].astype(np.float64), lz["qhi_c"].astype(np.float64)
            qlo_t, qhi_t = lz["qlo_t"].astype(np.float64), lz["qhi_t"].astype(np.float64)
            # LightGBM's own predicted uncertainty width on cal & test (cal deciles for 10-bin audit)
            s_lgb_c = np.maximum((qhi_c - qlo_c) / (2.0 * 1.6448536), 1e-6)
            s_lgb_t = np.maximum((qhi_t - qlo_t) / (2.0 * 1.6448536), 1e-6)
            ed10 = np.unique(np.percentile(s_lgb_c, np.linspace(0, 100, 11)))
            ed10[0], ed10[-1] = -np.inf, np.inf
            nb10 = len(ed10) - 1
            tb10 = np.clip(np.digitize(s_lgb_t, ed10) - 1, 0, nb10 - 1)
            e_cqr = np.maximum(qlo_c - y_c, y_c - qhi_c)
            q_cqr = exact_q(e_cqr, 0.10)
            lo, hi = qlo_t - q_cqr, qhi_t + q_cqr
            cov = (y_t >= lo) & (y_t <= hi)
            bc = [float(cov[tb10 == b].mean()) for b in range(nb10) if (tb10 == b).any()]
            cc = [float(cov[te_ci == c].mean()) for c in np.unique(te_ci)]
            lgb_cc.extend(cc)
            lgb_rows.append({
                "Cov90": float(cov.mean()), "CellCov90": float(np.mean(cc)),
                "AIW": float(np.mean(hi - lo)),
                "MACCD": float(np.mean(np.abs(np.array(bc) - 0.90))),
                "WorstDec": float(np.min(bc)),
            })
        if lgb_rows:
            dfl = pd.DataFrame(lgb_rows)
            out["GDSC_LightGBM_CQR"] = {c: {"mean": float(dfl[c].mean()), "sd": float(dfl[c].std(ddof=1))} for c in dfl.columns}
            out["GDSC_LightGBM_CQR"]["CellCov_P05"] = float(np.percentile(lgb_cc, 5))
            print(f"\n--- GDSC | LightGBM-CQR (10-Decile Complete Audit) ---")
            print(f"  LightGBM-CQR | Cov90={dfl['Cov90'].mean():.4f}±{dfl['Cov90'].std():.4f} | "
                  f"CellCov={dfl['CellCov90'].mean():.4f}±{dfl['CellCov90'].std():.4f} (P05={np.percentile(lgb_cc,5):.3f}) | "
                  f"AIW={dfl['AIW'].mean():.4f}±{dfl['AIW'].std():.4f} | "
                  f"MACCD={dfl['MACCD'].mean():.4f}±{dfl['MACCD'].std():.4f} | "
                  f"WDec={dfl['WorstDec'].mean():.4f}±{dfl['WorstDec'].std():.4f}")

            # Nadeau-Bengio paired t-tests for AIW vs LightGBM-CQR
            for m in ("standard_d2", "decoupled_joint"):
                aiws = []
                for f in range(5):
                    z = np.load(gdsc_cache / f"{m}_fp128_fold{f}_preds.npz")
                    y_c, mu_c, s_c = z["y_cal"].astype(np.float64), z["mu_c"].astype(np.float64), np.maximum(z["s_c"].astype(np.float64), 1e-8)
                    s_t = np.maximum(z["s_t"].astype(np.float64), 1e-8)
                    cc_m = pd.Series(z["cal_ci"]).value_counts().to_dict()
                    w_c = np.array([1.0 / cc_m[c] for c in z["cal_ci"]], dtype=np.float64)
                    q_cw = weighted_quantile(np.abs(y_c - mu_c) / s_c, w_c, 0.90)
                    aiws.append(float(np.mean(2.0 * q_cw * s_t)))
                pt = paired_tests_cv(aiws, dfl["AIW"].values)
                print(f"  [AIW Paired Test] {m} vs LightGBM-CQR: Δ={pt['delta']:+.4f} (p_naive={pt['p_naive']:.4f}, p_NB={pt['p_nadeau_bengio']:.4f})")

    return out


# ==============================================================================
# BLOCK 3: CONFORMAL SELECTION COMPLETE COST-BENEFIT AUDIT + LFDR + HIERARCHICAL CHECK
# ==============================================================================
def run_block3_selection_audit(gdsc_cache: Path | None, ctrp_cache: Path | None, lgbm_dir: Path | None) -> dict:
    print("\n" + "=" * 120)
    print("BLOCK 3: CONFORMAL SELECTION COST-BENEFIT (LOST ACTIVES, S∩R CONFLICT, PROPER LFDR, HIER-WEIGHTED p, FULL SDs)")
    print("=" * 120)
    out = {}

    # Load training thresholds per fold cleanly
    gdsc_tr_data = {}
    splits_p = find_file("drug_response_matrices_cell_lines_cold_start_z_norm_fold0.npy")
    if splits_p is not None:
        splits_dir = splits_p.parent
        for f in range(5):
            fd = np.load(splits_dir / f"drug_response_matrices_cell_lines_cold_start_z_norm_fold{f}.npy", allow_pickle=True).item()
            vals = fd["train"].to_numpy(np.float64)
            rl, cl = np.where(np.isfinite(vals))
            gdsc_tr_data[f] = (cl.astype(np.int64), vals[rl, cl].astype(np.float64))

    ctrp_tr_data = {}
    ctrp_csv = find_file("CTRPv2.csv")
    if ctrp_csv is not None:
        ctrp_dir = ctrp_csv.parent
        expr = pd.read_csv(ctrp_dir / "gene_expression.csv", usecols=["cell_line_name"])
        expr_cells = set(expr["cell_line_name"].map(norm_str))
        r = pd.read_csv(ctrp_dir / "CTRPv2.csv", usecols=lambda c: c in ("cell_line_name", "drug_name", "LN_IC50_curvecurator"), low_memory=False)
        r = r.dropna(subset=["LN_IC50_curvecurator"]).rename(columns={"LN_IC50_curvecurator": "y"})
        r["cl_n"] = r["cell_line_name"].map(norm_str)
        r["dr_n"] = r["drug_name"].map(norm_str)
        s_df = pd.read_csv(ctrp_dir / "drug_smiles.csv")
        dcol = "drug_name" if "drug_name" in s_df.columns else s_df.columns[0]
        scol = "canonical_smiles" if "canonical_smiles" in s_df.columns else next(c for c in s_df.columns if "smiles" in c.lower())
        vdr = {norm_str(nm) for nm, sm in zip(s_df[dcol], s_df[scol]) if isinstance(sm, str) and sm.strip()}
        valid_cells = sorted(set(r["cl_n"]) & expr_cells)
        folds = [set(a) for a in np.array_split(np.random.default_rng(0).permutation(valid_cells), 5)]
        r = r[r["cl_n"].isin(expr_cells) & r["dr_n"].isin(vdr)].reset_index(drop=True)
        all_drugs = sorted(r["dr_n"].unique())
        d2i = {d: i for i, d in enumerate(all_drugs)}
        r["di"] = r["dr_n"].map(d2i).astype(np.int64)
        for f in range(5):
            pool = sorted(set().union(*[folds[i] for i in range(5) if i != f]))
            pool = np.random.default_rng(100 + f).permutation(pool)
            n_val = max(1, len(pool) // 8)
            tr_c = set(pool[n_val:])
            df_tr = r[r["cl_n"].isin(tr_c)]
            ym, ys = float(df_tr["y"].mean()), float(df_tr["y"].std(ddof=0))
            ctrp_tr_data[f] = (df_tr["di"].to_numpy(np.int64), ((df_tr["y"].to_numpy(np.float64) - ym) / ys))

    def eval_sel_fold(tr_di, tr_y, y_c, mu_c, s_c, s_e, cal_ci, cal_di, y_t, mu_t, s_t, te_di, q_fdr, mode):
        if mode == "global_q20":
            c_val = float(np.quantile(tr_y, 0.20))
            c_cal, c_te = np.full(len(y_c), c_val), np.full(len(y_t), c_val)
        else:
            d_q20 = pd.DataFrame({"d": tr_di, "y": tr_y}).groupby("d")["y"].quantile(0.20).to_dict()
            g_q20 = float(np.quantile(tr_y, 0.20))
            c_cal = np.array([d_q20.get(int(d), g_q20) for d in cal_di], dtype=np.float64)
            c_te = np.array([d_q20.get(int(d), g_q20) for d in te_di], dtype=np.float64)

        med_es = float(np.median(s_e))
        s_soft_c = np.sqrt(s_c ** 2 + med_es ** 2)
        s_soft_t = np.sqrt(s_t ** 2 + med_es ** 2)
        is_act = (y_t < c_te)
        n_act = max(1, int(is_act.sum()))
        n_c = len(y_c)

        # Cell weights for hierarchical-weighted conformal p-value check
        cc_map = pd.Series(cal_ci).value_counts().to_dict()
        m_cal = float(len(cc_map))
        w_c = np.array([1.0 / cc_map[c] for c in cal_ci], dtype=np.float64)

        res = {}
        # 1) Naive Gaussian tail -> BH (diagnostic)
        p_null_g = 1.0 - scipy_stats.norm.cdf((c_te - mu_t) / s_t)
        sel_nbh = bh_select(p_null_g, q=q_fdr)
        res["1a_GaussianTail_NaiveBH"] = {
            "Power%": 100.0 * float((sel_nbh & is_act).sum()) / n_act,
            "FDP": float((sel_nbh & ~is_act).sum()) / max(int(sel_nbh.sum()), 1),
            "Removed%": 0.0, "FOR": 0.0, "LostAct_n": 0.0, "LostAct_%": 0.0, "RetSens%": 100.0,
            "Overlap_SR": 0.0, "Indet%": 100.0 * float((~sel_nbh).mean()),
            "UniqDrugs": float(len(set(te_di[sel_nbh]))) if sel_nbh.any() else 0.0,
        }

        # 2) PROPER Parametric Local-FDR (Newton 2004 / Sheridan-style cumulative mean <= q)
        sel_lf = bayesian_lfdr_select(p_null_g, q=q_fdr)
        rem_lf_raw = bayesian_lfdr_select(1.0 - p_null_g, q=q_fdr)
        ov_lf = int((sel_lf & rem_lf_raw).sum())
        # Bai exact rule: conflicts go to grey zone
        z_green_lf = sel_lf & (~rem_lf_raw)
        z_red_lf = rem_lf_raw & (~sel_lf)
        lost_lf = int((z_red_lf & is_act).sum())
        res["1b_Parametric_LocalFDR_Proper"] = {
            "Power%": 100.0 * float((z_green_lf & is_act).sum()) / n_act,
            "FDP": float((z_green_lf & ~is_act).sum()) / max(int(z_green_lf.sum()), 1),
            "Removed%": 100.0 * float(z_red_lf.mean()),
            "FOR": float(lost_lf) / max(int(z_red_lf.sum()), 1),
            "LostAct_n": float(lost_lf),
            "LostAct_%": 100.0 * float(lost_lf) / n_act,
            "RetSens%": 100.0 * (1.0 - float(lost_lf) / n_act),
            "Overlap_SR": float(ov_lf),
            "Indet%": 100.0 * float((~z_green_lf & ~z_red_lf).mean()),
            "UniqDrugs": float(len(set(te_di[z_green_lf]))) if z_green_lf.any() else 0.0,
        }

        # 3) Conformal Selection variants (pair-level + cell-weighted cluster-level check)
        for name, sc_c, sc_t in [
            ("2_CS_Clip", c_cal - mu_c, c_te - mu_t),
            ("3_CS_SoftFl_q50", (c_cal - mu_c) / s_soft_c, (c_te - mu_t) / s_soft_t),
            ("4_CS_UQ_Raw", (c_cal - mu_c) / s_c, (c_te - mu_t) / s_t),
        ]:
            null_v = np.sort(sc_c[y_c >= c_cal])
            p_sel = (1.0 + (len(null_v) - np.searchsorted(null_v, sc_t, side="left"))) / float(n_c + 1)
            sel = bh_select(p_sel, q=q_fdr)

            null_r = np.sort((-sc_c)[y_c < c_cal])
            p_rem = (1.0 + (len(null_r) - np.searchsorted(null_r, -sc_t, side="left"))) / float(n_c + 1)
            rem_raw = bh_select(p_rem, q=q_fdr)

            ov_sr = int((sel & rem_raw).sum())
            # Bai (2025, p.14) exact three-zone: conflicts -> grey
            z_green = sel & (~rem_raw)
            z_red = rem_raw & (~sel)
            lost_n = int((z_red & is_act).sum())
            n_sel = int(z_green.sum())
            if n_sel > 0:
                vc = pd.Series(te_di[z_green]).value_counts()
                ud, t10 = float(len(vc)), float(100.0 * vc.iloc[:10].sum() / n_sel)
            else:
                ud, t10 = 0.0, float("nan")

            res[name] = {
                "Power%": 100.0 * float((z_green & is_act).sum()) / n_act,
                "FDP": float((z_green & ~is_act).sum()) / max(n_sel, 1),
                "Removed%": 100.0 * float(z_red.mean()),
                "FOR": float(lost_n) / max(int(z_red.sum()), 1),
                "LostAct_n": float(lost_n),
                "LostAct_%": 100.0 * float(lost_n) / n_act,
                "RetSens%": 100.0 * (1.0 - float(lost_n) / n_act),
                "Overlap_SR": float(ov_sr),
                "Indet%": 100.0 * float((~z_green & ~z_red).mean()),
                "UniqDrugs": ud,
                "Top10%": t10,
            }

            # Cell-weighted cluster-level conformal p-value check (denominator m_cal + 1)
            if name in ("2_CS_Clip", "4_CS_UQ_Raw"):
                null_mask = (y_c >= c_cal)
                nv_s = sc_c[null_mask]
                nw_s = w_c[null_mask]
                ord_n = np.argsort(nv_s)
                nv_s, nw_s = nv_s[ord_n], nw_s[ord_n]
                suffix_w = np.concatenate([np.cumsum(nw_s[::-1])[::-1], [0.0]])
                pos_s = np.searchsorted(nv_s, sc_t, side="left")
                p_sel_cw = (1.0 + suffix_w[pos_s]) / (m_cal + 1.0)
                sel_cw = bh_select(p_sel_cw, q=q_fdr)
                res[f"{name}_CellWt_mCal"] = {
                    "Power%": 100.0 * float((sel_cw & is_act).sum()) / n_act,
                    "FDP": float((sel_cw & ~is_act).sum()) / max(int(sel_cw.sum()), 1),
                    "Removed%": 0.0, "FOR": 0.0, "LostAct_n": 0.0, "LostAct_%": 0.0, "RetSens%": 100.0,
                    "Overlap_SR": 0.0, "Indet%": 100.0 * float((~sel_cw).mean()),
                    "UniqDrugs": float(len(set(te_di[sel_cw]))) if sel_cw.any() else 0.0,
                }
        return res

    for ds_name, cdir, tag, tr_data in [
        ("GDSC", gdsc_cache, "fp128", gdsc_tr_data),
        ("CTRPv2", ctrp_cache, "ctrpv2", ctrp_tr_data),
    ]:
        if cdir is None or not tr_data:
            continue
        out[ds_name] = {}
        for m in ("standard_d2", "decoupled_joint"):
            out[ds_name][m] = {}
            for mode, q_fdr in [("global_q20", 0.05), ("global_q20", 0.10), ("per_drug_q20", 0.10)]:
                rkey = f"{mode}_q{int(q_fdr*100):02d}"
                by_meth = {}
                for f in range(5):
                    z = np.load(cdir / f"{m}_{tag}_fold{f}_preds.npz")
                    res_f = eval_sel_fold(
                        tr_data[f][0], tr_data[f][1],
                        z["y_cal"].astype(np.float64), z["mu_c"].astype(np.float64), np.maximum(z["s_c"].astype(np.float64), 1e-8),
                        np.maximum(z["s_e"].astype(np.float64), 1e-8), z["cal_ci"], z["cal_di"],
                        z["y_te"].astype(np.float64), z["mu_t"].astype(np.float64), np.maximum(z["s_t"].astype(np.float64), 1e-8),
                        z["te_di"], q_fdr, mode,
                    )
                    for k, v in res_f.items():
                        by_meth.setdefault(k, []).append(v)

                print(f"\n--- {ds_name} | {m} | {rkey} (5-Fold Mean ± SD; FDP/FOR [min, max]) ---")
                out[ds_name][m][rkey] = {}
                for meth, rows in by_meth.items():
                    dfm = pd.DataFrame(rows)
                    out[ds_name][m][rkey][meth] = {
                        c: {"mean": float(dfm[c].mean()), "sd": float(dfm[c].std(ddof=1)),
                            "min": float(dfm[c].min()), "max": float(dfm[c].max())}
                        for c in dfm.columns
                    }
                    print(f"  {meth:28s} | Pwr={dfm['Power%'].mean():5.2f}±{dfm['Power%'].std():4.2f}% | "
                          f"FDP={dfm['FDP'].mean():.4f}±{dfm['FDP'].std():.4f} [{dfm['FDP'].min():.3f},{dfm['FDP'].max():.3f}] | "
                          f"Rem={dfm['Removed%'].mean():5.2f}% | FOR={dfm['FOR'].mean():.4f} [{dfm['FOR'].min():.3f},{dfm['FOR'].max():.3f}] | "
                          f"LostAct={dfm['LostAct_n'].mean():5.0f} ({dfm['LostAct_%'].mean():4.1f}% of actives, RetSens={dfm['RetSens%'].mean():4.1f}%) | "
                          f"S∩R={dfm['Overlap_SR'].mean():.1f}")

    # LightGBM missing Table 3 columns (FOR, LostAct%, UniqDrugs, Top10%)
    if lgbm_dir is not None and gdsc_cache is not None and gdsc_tr_data:
        rows_l = []
        for f in range(5):
            lp = lgbm_dir / f"lgbm_fp128_fold{f}_preds.npz"
            gp = gdsc_cache / f"standard_d2_fp128_fold{f}_preds.npz"
            if not (lp.exists() and gp.exists()):
                continue
            lz, gz = np.load(lp), np.load(gp)
            tr_di, tr_y = gdsc_tr_data[f]
            c_val = float(np.quantile(tr_y, 0.20))
            y_c, y_t, te_di = gz["y_cal"].astype(np.float64), gz["y_te"].astype(np.float64), gz["te_di"]
            mu_c, mu_t = lz["mu_c"].astype(np.float64), lz["mu_t"].astype(np.float64)
            sc_c, sc_t = c_val - mu_c, c_val - mu_t
            is_act = (y_t < c_val)
            n_act = max(1, int(is_act.sum()))
            nv = np.sort(sc_c[y_c >= c_val])
            p_sel = (1.0 + (len(nv) - np.searchsorted(nv, sc_t, side="left"))) / float(len(y_c) + 1)
            nr = np.sort((-sc_c)[y_c < c_val])
            p_rem = (1.0 + (len(nr) - np.searchsorted(nr, -sc_t, side="left"))) / float(len(y_c) + 1)
            sel = bh_select(p_sel, 0.05)
            rem = bh_select(p_rem, 0.05) & (~sel)
            vc = pd.Series(te_di[sel]).value_counts()
            lost_n = int((rem & is_act).sum())
            rows_l.append({
                "Power%": 100.0 * float((sel & is_act).sum()) / n_act,
                "FDP": float((sel & ~is_act).sum()) / max(int(sel.sum()), 1),
                "Removed%": 100.0 * float(rem.mean()),
                "FOR": float(lost_n) / max(int(rem.sum()), 1),
                "LostAct_%": 100.0 * float(lost_n) / n_act,
                "UniqDrugs": float(len(vc)),
                "Top10%": float(100.0 * vc.iloc[:10].sum() / max(int(sel.sum()), 1)),
            })
        if rows_l:
            dfl = pd.DataFrame(rows_l)
            out["GDSC_LightGBM_CSClip_q05"] = {c: {"mean": float(dfl[c].mean()), "sd": float(dfl[c].std(ddof=1))} for c in dfl.columns}
            print(f"\n--- GDSC | LightGBM CS-Clip (q=5%) Complete Missing Columns ---")
            print(f"  Power={dfl['Power%'].mean():.2f}±{dfl['Power%'].std():.2f}% | FDP={dfl['FDP'].mean():.4f} | "
                  f"Rem={dfl['Removed%'].mean():.2f}% | FOR={dfl['FOR'].mean():.4f} | LostAct={dfl['LostAct_%'].mean():.1f}% | "
                  f"UniqDrugs={dfl['UniqDrugs'].mean():.1f} | Top10%={dfl['Top10%'].mean():.1f}%")

    return out


# ==============================================================================
# BLOCK 4: DOUBLE-COUNTING (R+2D) & DISENTANGLEMENT AUDIT (MUCSANYI 2024)
# ==============================================================================
def run_block4_disentanglement_and_r2d(gdsc_cache: Path | None, ctrp_cache: Path | None, be_cache: Path | None) -> dict:
    print("\n" + "=" * 120)
    print("BLOCK 4: DOUBLE-COUNTING (R+2D) & MUCSANYI (2024) EPISTEMIC-ALEATORIC CORRELATION AUDIT")
    print("=" * 120)
    out = {}

    for ds_name, cdir, tag, models in [
        ("GDSC", gdsc_cache, "fp128", ["standard_d2", "decoupled_joint", "faithful_tabm"]),
        ("CTRPv2", ctrp_cache, "ctrpv2", ["standard_d2", "decoupled_joint"]),
    ]:
        if cdir is None:
            continue
        out[ds_name] = {}
        for m in models:
            recs = []
            for f in range(5):
                p = cdir / f"{m}_{tag}_fold{f}_preds.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                y_c = z["y_cal"].astype(np.float64)
                mu_c = (z["mu_cal"] if "mu_cal" in z.files else z["mu_c"]).astype(np.float64)
                cal_ci = z["cal_ci"]
                y_t, mu_t = z["y_te"].astype(np.float64), z["mu_t"].astype(np.float64)
                ep_c, al_c, tot_c = z["epi_c"].astype(np.float64), z["alea_c"].astype(np.float64), z["s_c"].astype(np.float64)
                ep_t, al_t, tot_t = z["epi_t"].astype(np.float64), z["alea_t"].astype(np.float64), z["s_t"].astype(np.float64)
                s_e = np.maximum(z["s_e"].astype(np.float64), 1e-8)

                rho_ea = float(scipy_stats.spearmanr(ep_t, al_t).statistic)
                r_ea = float(np.corrcoef(ep_t, al_t)[0, 1])
                epi_var_frac = float(np.mean((ep_t ** 2) / np.maximum(tot_t ** 2, 1e-12)))

                # Compare exact same mean under 3 scales: s_alea (= sqrt(R+D) in Decoupled), s_tot (= sqrt(R+2D)), s_epi (= sqrt(D))
                cc_map = pd.Series(cal_ci).value_counts().to_dict()
                w_cal = np.array([1.0 / cc_map[c] for c in cal_ci], dtype=np.float64)
                ed10 = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
                ed10[0], ed10[-1] = -np.inf, np.inf
                nb10 = len(ed10) - 1
                tb10 = np.clip(np.digitize(tot_t, ed10) - 1, 0, nb10 - 1)

                row = {"rho_epi_alea": rho_ea, "r_epi_alea": r_ea, "epi_var_share": epi_var_frac}
                for stag, sc, st in [("alea_only", al_c, al_t), ("tot_var", tot_c, tot_t), ("epi_only", ep_c, ep_t)]:
                    um = uq_metrics(y_t, mu_t, st)
                    q_cw = weighted_quantile(np.abs(y_c - mu_c) / np.maximum(sc, 1e-8), w_cal, 0.90)
                    hw = q_cw * np.maximum(st, 1e-8)
                    cov = (np.abs(y_t - mu_t) <= hw)
                    bc = [float(cov[tb10 == b].mean()) for b in range(nb10) if (tb10 == b).any()]
                    row[f"{stag}_MSE10"] = um["MSE@10%"]
                    row[f"{stag}_Skill"] = um["RankSkill"]
                    row[f"{stag}_MA"] = um["MA"]
                    row[f"{stag}_AIW"] = float(np.mean(2.0 * hw))
                    row[f"{stag}_WDec"] = float(np.min(bc))
                recs.append(row)

            if not recs:
                continue
            dfm = pd.DataFrame(recs)
            out[ds_name][m] = {c: {"mean": float(dfm[c].mean()), "sd": float(dfm[c].std(ddof=1))} for c in dfm.columns}
            print(f"\n[{ds_name} | {m}] In-Dist Spearman ρ(σ_epi, σ_alea) = {dfm['rho_epi_alea'].mean():.4f}±{dfm['rho_epi_alea'].std():.4f} | "
                  f"Pearson r = {dfm['r_epi_alea'].mean():.4f} | Mean σ²_epi/σ²_tot = {100*dfm['epi_var_share'].mean():.1f}%")
            for stag in ("alea_only", "tot_var", "epi_only"):
                print(f"    Scale={stag:10s} | MSE@10%={dfm[f'{stag}_MSE10'].mean():.4f} | Skill={dfm[f'{stag}_Skill'].mean():.4f} | "
                      f"MA={dfm[f'{stag}_MA'].mean():.4f} | CW_AIW={dfm[f'{stag}_AIW'].mean():.4f} | WDec={dfm[f'{stag}_WDec'].mean():.4f}")

    # Also check BeatAML2 correlation & variance share
    if be_cache is not None:
        out["BeatAML2"] = {}
        for m in ("standard_d2", "decoupled_joint"):
            id_rhos, be_rhos, id_frac, be_frac = [], [], [], []
            for s in range(5):
                p = be_cache / f"{m}_beataml_s{s}_preds.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                id_rhos.append(float(scipy_stats.spearmanr(z["epi_id"], z["alea_id"]).statistic))
                be_rhos.append(float(scipy_stats.spearmanr(z["epi_be"], z["alea_be"]).statistic))
                id_frac.append(float(np.mean((z["epi_id"] ** 2) / np.maximum(z["tot_id"] ** 2, 1e-12))))
                be_frac.append(float(np.mean((z["epi_be"] ** 2) / np.maximum(z["tot_be"] ** 2, 1e-12))))
            if id_rhos:
                out["BeatAML2"][m] = {
                    "ID_rho_epi_alea": float(np.mean(id_rhos)),
                    "BE_rho_epi_alea": float(np.mean(be_rhos)),
                    "ID_epi_var_share": float(np.mean(id_frac)),
                    "BE_epi_var_share": float(np.mean(be_frac)),
                }
                print(f"\n[BeatAML2 | {m}] ρ(epi,alea): ID={np.mean(id_rhos):.4f} -> BeatAML={np.mean(be_rhos):.4f} | "
                      f"σ²_epi/σ²_tot: ID={100*np.mean(id_frac):.1f}% -> BeatAML={100*np.mean(be_frac):.1f}%")
    return out


# ==============================================================================
# BLOCK 5: BEATAML2 DEEP AUDIT (UNIQUE PATIENTS, PER-DRUG r, CURVECURATOR QC, DRUG-MEAN)
# ==============================================================================
def run_block5_beataml2_audit(be_cache: Path | None) -> dict:
    print("\n" + "=" * 120)
    print("BLOCK 5: BEATAML2 DEEP AUDIT (SPECIMENS vs PATIENTS, OUTLIER METADATA, PER-DRUG r, CLEAN CONFORMAL, DRUG-MEAN)")
    print("=" * 120)
    out = {}

    be_csv = find_file("BeatAML2.csv")
    if be_csv is None:
        be_zip = find_file("BeatAML2.zip")
        if be_zip is not None:
            dest = Path("/content/drevalpy_data")
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(be_zip, "r") as zf:
                names = zf.namelist()
                has_pref = any(n.startswith("BeatAML2/") for n in names)
                (dest if has_pref else dest / "BeatAML2").mkdir(parents=True, exist_ok=True)
                zf.extractall(dest if has_pref else dest / "BeatAML2")
            hits = list(dest.rglob("BeatAML2.csv"))
            be_csv = hits[0] if hits else None

    if be_csv is not None:
        bdf = pd.read_csv(be_csv, low_memory=False)
        print(f"[BeatAML2.csv] shape={bdf.shape} | columns={list(bdf.columns)}")
        out["beataml_columns"] = list(bdf.columns)
        # Inspect unique specimens and any patient ID column
        b_valid = bdf.dropna(subset=["LN_IC50_curvecurator"]).copy()
        n_spec = b_valid["cell_line_name"].nunique()
        print(f"  Non-null LN_IC50_curvecurator rows={len(b_valid):,} | unique cell_line_name (specimens)={n_spec}")
        print(f"  Sample cell_line_name values: {b_valid['cell_line_name'].drop_duplicates().head(10).tolist()}")
        for col in bdf.columns:
            if any(k in col.lower() for k in ("patient", "subject", "donor", "indiv", "case", "p_value", "fdr", "r2", "rmse", "class", "reg", "fold", "ec50", "ic50")):
                print(f"  Col '{col}': nunique={b_valid[col].nunique()}, sample={b_valid[col].dropna().head(4).tolist()}")

        # Inspect extreme LN_IC50_curvecurator rows (> 15 or < -15)
        ext = b_valid[b_valid["LN_IC50_curvecurator"].abs() > 15.0]
        print(f"  Extreme rows (|raw LN_IC50_curvecurator| > 15): {len(ext)} rows across {ext['drug_name'].nunique() if 'drug_name' in ext.columns else '?'} drugs")
        if len(ext) > 0:
            show_cols = [c for c in ["cell_line_name", "drug_name", "pubchem_id", "LN_IC50_curvecurator", "IC50_curvecurator", "R2", "r2", "p_value", "curve_p_value", "RMSE"] if c in ext.columns]
            print(ext[show_cols].head(8).to_string(index=False))

    if be_cache is not None:
        out["models"] = {}
        for m in ("standard_d2", "decoupled_joint"):
            rows_raw, rows_clean = [], []
            for s in range(5):
                p = be_cache / f"{m}_beataml_s{s}_preds.npz"
                if not p.exists():
                    continue
                z = np.load(p)
                y_c = z["y_cal"].astype(np.float64)
                mu_c = (z["mu_cal"] if "mu_cal" in z.files else z["mu_c"]).astype(np.float64)
                cal_ci = z["cal_ci"]
                al_c, tot_c = np.maximum(z["alea_cal"].astype(np.float64), 1e-8), np.maximum(z["tot_cal"].astype(np.float64), 1e-8)
                y_be, mu_be, be_ci, be_di = z["y_be"].astype(np.float64), z["mu_be"].astype(np.float64), z["be_ci"], z["be_di"]
                ep_be, al_be, tot_be = z["epi_be"].astype(np.float64), np.maximum(z["alea_be"].astype(np.float64), 1e-8), np.maximum(z["tot_be"].astype(np.float64), 1e-8)

                cc_map = pd.Series(cal_ci).value_counts().to_dict()
                w_cal = np.array([1.0 / cc_map[c] for c in cal_ci], dtype=np.float64)
                q_glob = exact_q(np.abs(y_c - mu_c), 0.10)
                q_tot = weighted_quantile(np.abs(y_c - mu_c) / tot_c, w_cal, 0.90)

                for tag_rc, mask, dest_list in [("raw", np.ones(len(y_be), dtype=bool), rows_raw), ("clean", np.abs(y_be) <= 5.0, rows_clean)]:
                    ym, mm, sm, dm, cm = y_be[mask], mu_be[mask], tot_be[mask], be_di[mask], be_ci[mask]
                    um = uq_metrics(ym, mm, sm, drugs=dm)
                    # Pooled row-level error-uncertainty Spearman
                    ae = np.abs(ym - mm)
                    sp_err = float(scipy_stats.spearmanr(ae, sm).statistic)
                    sp_epi = float(scipy_stats.spearmanr(ae, ep_be[mask]).statistic)
                    # Within-drug selective ranking: median per-drug error-uncertainty Spearman
                    df_tmp = pd.DataFrame({"d": dm, "ae": ae, "s": sm})
                    dw_sp = [float(scipy_stats.spearmanr(g["ae"], g["s"]).statistic) for _, g in df_tmp.groupby("d") if len(g) >= 10]
                    cov_g = float((ae <= q_glob).mean())
                    cov_t = float((ae <= q_tot * sm).mean())
                    dest_list.append({
                        "MSE": um["MSE"], "Pear_Glob": um["Pear_Glob"], "Drug_r": um["Drug_r"],
                        "MSE@10%": um["MSE@10%"], "Red@10%": um["Red@10%"], "RankSkill": um["RankSkill"],
                        "ErrUQ_Spearman_tot": sp_err, "ErrUQ_Spearman_epi": sp_epi,
                        "PerDrug_ErrUQ_Spearman": float(np.nanmedian(dw_sp)) if dw_sp else float("nan"),
                        "Cov90_Glob": cov_g, "Cov90_Tot": cov_t,
                    })

            if rows_clean:
                dfr, dfc = pd.DataFrame(rows_raw), pd.DataFrame(rows_clean)
                out["models"][m] = {
                    "raw": {c: {"mean": float(dfr[c].mean()), "sd": float(dfr[c].std(ddof=1))} for c in dfr.columns},
                    "clean": {c: {"mean": float(dfc[c].mean()), "sd": float(dfc[c].std(ddof=1))} for c in dfc.columns},
                }
                print(f"\n[BeatAML2 Within-Cohort Trust Audit | {m} (5-Seed Mean ± SD)]:")
                print(f"  RAW   (11,901): MSE={dfr['MSE'].mean():.4f} | Drug_r={dfr['Drug_r'].mean():.4f}±{dfr['Drug_r'].std():.4f} | "
                      f"ErrUQ_ρ(tot)={dfr['ErrUQ_Spearman_tot'].mean():.4f} | PerDrug_ErrUQ_ρ={dfr['PerDrug_ErrUQ_Spearman'].mean():.4f} | "
                      f"Cov90(glob={dfr['Cov90_Glob'].mean():.4f}, tot={dfr['Cov90_Tot'].mean():.4f})")
                print(f"  CLEAN (11,869): MSE={dfc['MSE'].mean():.4f} | Drug_r={dfc['Drug_r'].mean():.4f}±{dfc['Drug_r'].std():.4f} | "
                      f"Red@10%={dfc['Red@10%'].mean():.1f}% | RankSkill={dfc['RankSkill'].mean():.4f} | "
                      f"ErrUQ_ρ(tot)={dfc['ErrUQ_Spearman_tot'].mean():.4f} | ErrUQ_ρ(epi)={dfc['ErrUQ_Spearman_epi'].mean():.4f} | "
                      f"PerDrug_ErrUQ_ρ={dfc['PerDrug_ErrUQ_Spearman'].mean():.4f} | "
                      f"Cov90(glob={dfc['Cov90_Glob'].mean():.4f}, tot={dfc['Cov90_Tot'].mean():.4f})")

    return out


# ==============================================================================
# BLOCK 6: BIOLOGICAL AUDIT — CELL-WEIGHTED LINEAGE PARITY + EXPANDED STANDARDIZED OLS M3 + RAW GDSC SENSITIVITY
# ==============================================================================
CHEMO_WHITELIST = {
    "Cisplatin", "Carboplatin", "Oxaliplatin", "Cyclophosphamide", "Ifosfamide",
    "Melphalan", "Chlorambucil", "Busulfan", "Dacarbazine", "Temozolomide", "Thiotepa",
    "Treosulfan", "Bendamustine", "Mitomycin C", "Mitoguazone",
    "Methotrexate", "Pemetrexed", "5-Fluorouracil", "Fluorouracil", "Capecitabine",
    "Gemcitabine", "Cytarabine", "Fludarabine", "Cladribine", "Clofarabine", "Nelarabine",
    "6-Mercaptopurine", "6-Thioguanine", "Thioguanine", "Hydroxyurea", "Decitabine",
    "Azacitidine", "Ara-G",
    "Doxorubicin", "Epirubicin", "Daunorubicin", "Etoposide", "Teniposide", "Irinotecan",
    "Topotecan", "Camptothecin", "Mitoxantrone", "Actinomycin D", "Dactinomycin",
    "Paclitaxel", "Docetaxel", "Vincristine", "Vinblastine", "Vinorelbine", "Vindesine",
    "Bleomycin",
}
TARGETED_OVERRIDES = {
    "A-83-01", "AGI-5198", "AGI-6780", "AICA Ribonucleotide", "Avagacestat",
    "BAM7", "BPTES", "BX-912", "Bexarotene", "Bryostatin 1", "CAY10566", "CPI-613",
    "Nutlin-3a (-)", "Nutlin-3a", "Nutlin-3", "RITA", "Tenovin-1", "Tenovin-6",
    "Obatoclax", "ABT737", "ABT-737", "ABT-199", "Venetoclax", "Navitoclax",
    "DAPT", "RO4929097", "MK-0752", "Semagacestat",
    "Dacinostat", "Panobinostat", "Vorinostat", "Entinostat",
    "VX-680", "MK-0457", "AZD1152", "Barasertib", "Reversine",
    "Nutlin", "Roscovitine", "Flavopiridol", "Alvocidib", "Dinaciclib",
    "AZD7762", "CHIR-99021", "Tanespimycin", "17-AAG", "Geldanamycin",
    "EHT-1864", "GSK269962A", "GSK429286A", "IPA-3", "KIN001-260", "KIN001-266",
    "Leflunomide", "PF-562271", "QL-XI-92", "XMD13-2", "Y-39983",
}


def fit_ols_full(y: np.ndarray, X_dict: dict[str, np.ndarray]) -> dict:
    """OLS with unstandardized beta, standardized beta*, t, p, partial R^2, and model R^2."""
    names = list(X_dict.keys())
    X_raw = np.column_stack([np.asarray(X_dict[k], np.float64) for k in names])
    n, p = X_raw.shape
    X = np.column_stack([np.ones(n), X_raw])
    y = np.asarray(y, np.float64)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, n - (p + 1))
    s2 = float(np.sum(resid ** 2) / dof)
    cov_b = s2 * np.linalg.inv(X.T @ X)
    se_b = np.sqrt(np.diag(cov_b))
    t_b = beta / np.maximum(se_b, 1e-12)
    p_b = 2.0 * scipy_stats.t.sf(np.abs(t_b), df=dof)
    r2 = float(1.0 - np.sum(resid ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))

    # Standardized beta* = beta_j * (sd(X_j) / sd(y)); partial R^2 = t^2 / (t^2 + dof)
    sd_y = float(np.std(y, ddof=1))
    coefs = {}
    for j, nm in enumerate(names):
        sd_x = float(np.std(X_raw[:, j], ddof=1))
        b_std = float(beta[j + 1] * sd_x / max(sd_y, 1e-12))
        pr2 = float((t_b[j + 1] ** 2) / (t_b[j + 1] ** 2 + dof))
        coefs[nm] = {
            "beta_raw": float(beta[j + 1]),
            "beta_std": b_std,
            "t": float(t_b[j + 1]),
            "p": float(p_b[j + 1]),
            "partial_R2": pr2,
        }
    return {"n": n, "R2": r2, "coefs": coefs}


def run_block6_bio_audit(gdsc_cache: Path | None) -> dict:
    print("\n" + "=" * 120)
    print("BLOCK 6: LINEAGE PARITY (CELL-WEIGHTED B=1 & B=5) + EXPANDED STANDARDIZED OLS M3 + RAW-LABEL SENSITIVITY")
    print("=" * 120)
    out = {}
    if gdsc_cache is None:
        return out

    splits_p = find_file("drug_response_matrices_cell_lines_cold_start_z_norm_fold0.npy")
    fp_p = find_file("drug_name_to_demorgan_128_map.npy")
    if splits_p is None or fp_p is None:
        print("  [warn] Missing GDSC split or fingerprint files.")
        return out

    splits_dir = splits_p.parent
    gdsc_dir = fp_p.parent.parent
    f0 = np.load(splits_p, allow_pickle=True).item()
    ref_cells = f0["train"].index.astype(str).tolist()
    ref_drugs = f0["train"].columns.astype(str).tolist()

    # Load fingerprints and compute nearest-neighbor Tanimoto similarity & bit density per drug
    fp_raw = np.load(fp_p, allow_pickle=True).item()
    fp_low = {str(k).strip().lower(): np.asarray(v, dtype=np.float32) for k, v in fp_raw.items()}
    X_fp = np.stack([fp_raw[d] if d in fp_raw else fp_low[d.strip().lower()] for d in ref_drugs], axis=0)
    bits = (X_fp > 0.5).astype(np.float64)
    inter = bits @ bits.T
    sums = bits.sum(axis=1)
    union = sums[:, None] + sums[None, :] - inter
    tani = np.divide(inter, np.maximum(union, 1.0))
    np.fill_diagonal(tani, -1.0)
    nn1_tani = {ref_drugs[j]: float(np.max(tani[j])) for j in range(len(ref_drugs))}
    fp_dens = {ref_drugs[j]: float(sums[j] / bits.shape[1]) for j in range(len(ref_drugs))}

    # Load raw GDSC Drug_list pathway annotations
    drug_hits = sorted(gdsc_dir.glob("Drug_list*.csv"))
    pw_lookup = {}
    if drug_hits:
        df_d = pd.read_csv(drug_hits[0])
        df_d.columns = df_d.columns.str.strip()
        df_d["Name"] = df_d["Name"].astype(str).str.strip()
        pw_col = next((c for c in df_d.columns if "pathway" in c.lower()), None)
        if pw_col:
            df_d[pw_col] = df_d[pw_col].astype(str).str.strip()
            pw_lookup = df_d.drop_duplicates(subset="Name").set_index("Name")[pw_col].to_dict()

    mech_curated, mech_raw_gdsc = {}, {}
    for d in ref_drugs:
        ds = str(d).strip()
        pw = pw_lookup.get(ds, "").lower()
        # Curated map (paper version)
        if ds in CHEMO_WHITELIST:
            mech_curated[d] = "chemo"
        elif ds in TARGETED_OVERRIDES:
            mech_curated[d] = "targeted"
        elif pw in ("", "nan", "unclassified"):
            mech_curated[d] = "unknown"
        elif any(t in pw for t in ("dna replication", "cytoskeleton")):
            mech_curated[d] = "chemo"
        else:
            mech_curated[d] = "targeted"
        # Raw unmodified GDSC Drug_list map (zero manual overrides)
        if pw in ("", "nan", "unclassified"):
            mech_raw_gdsc[d] = "unknown"
        elif any(t in pw for t in ("dna replication", "cytoskeleton")):
            mech_raw_gdsc[d] = "chemo"
        else:
            mech_raw_gdsc[d] = "targeted"

    # Load tissue map
    det_p = gdsc_dir / "Cell_Lines_Details_with_origin_information.csv"
    if not det_p.exists():
        det_p = gdsc_dir / "Cell_Lines_Details.csv"
    det = pd.read_csv(det_p)
    valid_cols = [c for c in det.columns if not str(c).lower().startswith("unnamed")]
    ref_norm = {norm_str(c) for c in ref_cells}
    name_col = max(valid_cols, key=lambda c: len({norm_str(v) for v in det[c].dropna().astype(str)} & ref_norm))
    tissue_col = next((c for c in valid_cols if any(k in c.lower() for k in ("tissue", "descriptor", "origin", "site"))), None)
    t_lookup = {norm_str(r[name_col]): str(r[tissue_col]).strip() for _, r in det[[name_col, tissue_col]].dropna().iterrows()}
    tissue_map = {}
    for c in ref_cells:
        t = t_lookup.get(norm_str(c), "Unknown")
        is_h = any(k in t.lower() for k in ("blood", "leukemia", "leukaemia", "lymphoma", "myeloma", "hematopoietic", "haematopoietic", "lymphoid", "myeloid"))
        tissue_map[c] = "Hematopoietic/Lymphoid" if is_h else ("Unknown" if t == "Unknown" else "Solid")

    # Compute train drug counts, drug y_mean, drug y_std across 5 folds
    tr_counts = {d: 0.0 for d in ref_drugs}
    for f in range(5):
        fd = np.load(splits_dir / f"drug_response_matrices_cell_lines_cold_start_z_norm_fold{f}.npy", allow_pickle=True).item()
        cnts = np.isfinite(fd["train"].to_numpy(np.float32)).sum(axis=0)
        for j, d in enumerate(ref_drugs):
            tr_counts[d] += float(cnts[j]) / 5.0

    for m in ("decoupled_joint", "standard_d2", "faithful_tabm"):
        dfs = []
        for f in range(5):
            p = gdsc_cache / f"{m}_fp128_fold{f}_preds.npz"
            if not p.exists():
                continue
            z = np.load(p)
            y_c, mu_c, s_c = z["y_cal"].astype(np.float64), z["mu_c"].astype(np.float64), np.maximum(z["s_c"].astype(np.float64), 1e-8)
            y_t, mu_t, s_t = z["y_te"].astype(np.float64), z["mu_t"].astype(np.float64), np.maximum(z["s_t"].astype(np.float64), 1e-8)
            s_e = np.maximum(z["s_e"].astype(np.float64), 1e-8)
            cal_ci = z["cal_ci"]
            cc_map = pd.Series(cal_ci).value_counts().to_dict()
            w_cal = np.array([1.0 / cc_map[c] for c in cal_ci], dtype=np.float64)
            r_c = np.abs(y_c - mu_c) / s_c

            q_cw1 = weighted_quantile(r_c, w_cal, 0.90)
            cov_cw1 = (np.abs(y_t - mu_t) <= q_cw1 * s_t).astype(np.float32)

            ed5 = np.unique(np.percentile(s_e, np.linspace(0, 100, 6)))
            ed5[0], ed5[-1] = -np.inf, np.inf
            nb5 = len(ed5) - 1
            cb5 = np.clip(np.digitize(s_c, ed5) - 1, 0, nb5 - 1)
            tb5 = np.clip(np.digitize(s_t, ed5) - 1, 0, nb5 - 1)
            qwm5 = np.array([weighted_quantile(r_c[cb5 == b], w_cal[cb5 == b], 0.90) if (cb5 == b).any() else q_cw1 for b in range(nb5)])
            cov_cw5 = (np.abs(y_t - mu_t) <= qwm5[tb5] * s_t).astype(np.float32)

            dfs.append(pd.DataFrame({
                "cell": [ref_cells[i] for i in z["te_ci"]],
                "drug": [ref_drugs[j] for j in z["te_di"]],
                "y": y_t, "mu": mu_t, "s_epi": z["epi_t"], "s_alea": z["alea_t"],
                "cov_cw1": cov_cw1, "cov_cw5": cov_cw5,
            }))

        if not dfs:
            continue
        df_m = pd.concat(dfs, ignore_index=True)
        df_m["tissue"] = df_m["cell"].map(tissue_map)

        # 1) Lineage parity under RECOMMENDED Cell-Weighted B=1 and B=5
        lin = {}
        print(f"\n--- {m} | Lineage Parity under RECOMMENDED Cell-Weighted CP (B=1) & Mondrian-5 (B=5) ---")
        for grp, g in df_m[df_m["tissue"].isin(["Hematopoietic/Lymphoid", "Solid"])].groupby("tissue"):
            cell_cov1 = g.groupby("cell")["cov_cw1"].mean()
            cell_cov5 = g.groupby("cell")["cov_cw5"].mean()
            lin[grp] = {
                "n_cells": int(g["cell"].nunique()),
                "MSE": float(np.mean((g["y"] - g["mu"]) ** 2)),
                "med_epi": float(np.median(g["s_epi"])),
                "Cov90_CW1": float(g["cov_cw1"].mean()),
                "CellCov90_CW1": float(cell_cov1.mean()),
                "Cov90_CW5": float(g["cov_cw5"].mean()),
                "CellCov90_CW5": float(cell_cov5.mean()),
            }
            print(f"  {grp:22s} ({lin[grp]['n_cells']:3d} cells) | MSE={lin[grp]['MSE']:.4f} | med_epi={lin[grp]['med_epi']:.4f} | "
                  f"CW1={lin[grp]['Cov90_CW1']:.4f} (cell={lin[grp]['CellCov90_CW1']:.4f}) | "
                  f"CW5={lin[grp]['Cov90_CW5']:.4f} (cell={lin[grp]['CellCov90_CW5']:.4f})")

        # 2) Expanded Standardized OLS M3 (Curated vs Raw Unmodified GDSC labels)
        ols_res = {}
        for label_mode, mmap in [("curated_map", mech_curated), ("raw_gdsc_no_overrides", mech_raw_gdsc)]:
            sub = df_m.assign(mech=df_m["drug"].map(mmap))
            sub = sub[sub["mech"].isin(["targeted", "chemo"])]
            dg = sub.groupby(["drug", "mech"], as_index=False).agg(
                med_epi=("s_epi", "median"),
                y_mean=("y", "mean"),
                y_std=("y", "std"),
            )
            dg["is_targeted"] = (dg["mech"] == "targeted").astype(np.float64)
            dg["log_n_train"] = dg["drug"].map(lambda d: math.log1p(tr_counts[d]))
            dg["tanimoto_nn1"] = dg["drug"].map(nn1_tani)
            dg["fp_density"] = dg["drug"].map(fp_dens)
            dg["y_std"] = dg["y_std"].fillna(dg["y_std"].median())

            a_d = dg.loc[dg["mech"] == "targeted", "med_epi"].values
            b_d = dg.loc[dg["mech"] == "chemo", "med_epi"].values
            mwu = scipy_stats.mannwhitneyu(a_d, b_d, alternative="two-sided")
            cd = cliffs_delta(a_d, b_d)

            m3_base = fit_ols_full(dg["med_epi"].values, {
                "is_targeted": dg["is_targeted"].values,
                "log_n_train": dg["log_n_train"].values,
            })
            m3_full = fit_ols_full(dg["med_epi"].values, {
                "is_targeted": dg["is_targeted"].values,
                "log_n_train": dg["log_n_train"].values,
                "drug_y_std": dg["y_std"].values,
                "drug_y_mean": dg["y_mean"].values,
                "tanimoto_nn1": dg["tanimoto_nn1"].values,
                "fp_density": dg["fp_density"].values,
            })
            ols_res[label_mode] = {
                "n_chemo": int(len(b_d)), "n_targeted": int(len(a_d)),
                "med_chemo": float(np.median(b_d)), "med_targeted": float(np.median(a_d)),
                "cliffs_delta": cd, "mwu_p": float(mwu.pvalue),
                "M3_base": m3_base, "M3_full": m3_full,
            }
            print(f"  [OLS {label_mode:21s}] Chemo({len(b_d)})={np.median(b_d):.4f} vs Targ({len(a_d)})={np.median(a_d):.4f} | "
                  f"δ={cd:+.3f} (p={mwu.pvalue:.2e})")
            cb = m3_base["coefs"]
            print(f"    M3_base (R²={m3_base['R2']:.4f}): is_targ β*={cb['is_targeted']['beta_std']:+.3f} (p={cb['is_targeted']['p']:.2e}, pR²={cb['is_targeted']['partial_R2']:.3f}) | "
                  f"logN β*={cb['log_n_train']['beta_std']:+.3f} (p={cb['log_n_train']['p']:.3f}, pR²={cb['log_n_train']['partial_R2']:.3f})")
            cf = m3_full["coefs"]
            print(f"    M3_full (R²={m3_full['R2']:.4f}): is_targ β*={cf['is_targeted']['beta_std']:+.3f} (p={cf['is_targeted']['p']:.2e}) | "
                  f"logN β*={cf['log_n_train']['beta_std']:+.3f} (p={cf['log_n_train']['p']:.3f}) | "
                  f"y_std β*={cf['drug_y_std']['beta_std']:+.3f} (p={cf['drug_y_std']['p']:.2e}) | "
                  f"y_mean β*={cf['drug_y_mean']['beta_std']:+.3f} (p={cf['drug_y_mean']['p']:.2e}) | "
                  f"tani β*={cf['tanimoto_nn1']['beta_std']:+.3f} (p={cf['tanimoto_nn1']['p']:.3f})")

        out[m] = {"lineage": lin, "pharmacology": ols_res}

    # Check saved IG summary JSON for alea_vs_epi cross-head correlation!
    pol_json = find_file("paper1_final_polish_summary.json") or find_file("conformal_granularity_and_ig_summary.json")
    if pol_json is not None:
        pj = json.loads(pol_json.read_text(encoding="utf-8"))
        ig_sec = pj.get("part2_coldcell_ig", {})
        if ig_sec:
            print("\n--- Saved 5-Fold IG Cross-Head Audit (Including Previously Unreported alea vs epi!) ---")
            for m, d in ig_sec.items():
                ch = d.get("cross_head", {})
                print(f"  [{m}] alea_vs_epi: {ch.get('alea_vs_epi')}")
                print(f"  [{m}] top3 KEGG/Reactome: {d.get('pathway_overlap_mu_vs_alea')}")
            out["saved_ig_summary"] = ig_sec

    return out


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    t0 = time.time()
    gdsc_cache = find_dir_with("standard_d2_fp128_fold0_preds.npz")
    ctrp_cache = find_dir_with("standard_d2_ctrpv2_fold0_preds.npz")
    be_cache = find_dir_with("standard_d2_beataml_s0_preds.npz")
    lgbm_dir = find_dir_with("lgbm_fp128_fold0_preds.npz")

    print("=" * 120)
    print("STEP 1 FORENSIC CPU RE-ANALYSIS (ZERO RETRAINING)")
    print("=" * 120)
    print(f"  GDSC cache   : {gdsc_cache}")
    print(f"  CTRPv2 cache : {ctrp_cache}")
    print(f"  BeatAML cache: {be_cache}")
    print(f"  LightGBM dir : {lgbm_dir}")

    payload = {
        "block1_ctrpv2_drugmean": run_block1_ctrpv2_and_drugmean(gdsc_cache, ctrp_cache),
        "block2_conformal": run_block2_conformal_audit(gdsc_cache, ctrp_cache, lgbm_dir),
        "block3_selection": run_block3_selection_audit(gdsc_cache, ctrp_cache, lgbm_dir),
        "block4_disentanglement_r2d": run_block4_disentanglement_and_r2d(gdsc_cache, ctrp_cache, be_cache),
        "block5_beataml2": run_block5_beataml2_audit(be_cache),
        "block6_bio": run_block6_bio_audit(gdsc_cache),
    }

    out_dir = Path("/content/drive/MyDrive/confLUDRP_checkpoints/step1_reanalysis") if IN_COLAB else Path("step1_reanalysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "step1_cpu_reanalysis_summary.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[ok] STEP 1 COMPLETE in {time.time()-t0:.1f}s -> Saved to: {out_p}")


if __name__ == "__main__":
    main()
