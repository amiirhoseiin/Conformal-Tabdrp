"""Step 3 Final Closure Audit & Matched Dropout=0.10 Controls for Conformal-TabDRP.

Closes every remaining scientific, statistical, and implementation question in one run:
  PART 1 (~1-2 min, zero retraining):
    1A) Live verification of actual tabm.TabM.make() dropout (=0.10) vs. SingleHetMLP
        and exact provenance of train_sec read directly from locked GDSC .npz caches.
    1B) Within-Drug Uncertainty Ranking & Between-Drug vs. Within-Drug Decomposition
        on BOTH 5-Fold GDSC and 5-Fold CTRPv2 (TabM-DRP, Decoupled-TabM, Quantile-TabM,
        LightGBM, Zenodo GaussNNEns, Zenodo RandomForest, and Drug-Mean):
          - Drug-composition-matched within-drug cell randomization test (analytical
            exact expectation + 200-replicate Monte Carlo p-value & SD)
          - Macro-averaged within-drug UQ metrics (Red@10%(d), RankSkill(d),
            Spearman(|err|, sigma)(d) across all drugs with >=10 test cell lines)
    1C) Independent per-model Zenodo CTRPv2 alignment across ALL 5 folds, all-fold
        duplicate audit, strict no-duplicate sensitivity analysis, AND strictly
        a priori fixed official LUDRP std_from_unc (ZERO test-set peeking for MA!),
        with Naive p, Nadeau-Bengio p_NB, and Holm-Bonferroni p_Holm.
    1D) Exact BeatAML2 post-filter 1-to-1 verification of all 483 unique
        dbgap_subject_id patients and full breakdown of the 32 |y_z|>5 outliers.
  PART 2 (~20-22 min on Tesla T4 GPU, cached per fold on Drive):
    2A) Exact dropout=0.10 matched SingleHetMLP (K=1, 0.50M) and Independent Deep
        Ensemble (M=5, 2.50M) on 5-fold Cold-Cell GDSC, plus Naive p, p_NB, and
        Holm-Bonferroni p_Holm comparisons against locked TabM-DRP and Decoupled-TabM.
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

for _mod, _pkg in (("tabm", "tabm"), ("rdkit", "rdkit"), ("requests", "requests")):
    try:
        __import__(_mod)
    except ImportError:
        print(f"[setup] Installing '{_pkg}' ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import numpy as np
import pandas as pd
import requests
from scipy import stats as scipy_stats
from sklearn.metrics import mean_squared_error, roc_auc_score

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

import tabm  # type: ignore
from rdkit import Chem, RDLogger  # type: ignore

RDLogger.DisableLog("rdApp.*")
_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import detect_colab, resolve_roots, resolve_stage_dir  # noqa: E402

IN_COLAB = detect_colab(mount_drive=True)
MYDRIVE = Path("/content/drive/MyDrive")
DATA_ROOT, CKPT_ROOT = resolve_roots(
    out_dir=(MYDRIVE / "confLUDRP_checkpoints") if (IN_COLAB and (MYDRIVE / "confLUDRP_checkpoints").exists()) else None
)
GDSC_DIR = resolve_stage_dir(CKPT_ROOT, "gdsc", "paper1_fp128_coldcell_final")
CTRP_DIR = resolve_stage_dir(CKPT_ROOT, "ctrpv2", "paper1_ctrpv2_coldcell_final")
BEAT_DIR = resolve_stage_dir(CKPT_ROOT, "beataml2", "paper1_beataml_transfer_final")
STEP2_DIR = resolve_stage_dir(CKPT_ROOT, "controlled_ablations", "step2_gpu_controls")
STEP2_CACHE = STEP2_DIR / "pred_cache"
STEP3_OUT = resolve_stage_dir(CKPT_ROOT, "within_drug_closure", "step3_final_closure")
STEP3_OUT.mkdir(parents=True, exist_ok=True)
STEP2_CACHE.mkdir(parents=True, exist_ok=True)
LOCAL_DD = Path("/content/drevalpy_data") if IN_COLAB else (DATA_ROOT / "drevalpy_data")
LOCAL_DD.mkdir(parents=True, exist_ok=True)

FOLDS = [0, 1, 2, 3, 4]
D_BLOCK, N_BLOCKS, K_ENS = 192, 3, 8
MATCHED_DROPOUT = 0.10  # Exact runtime dropout of tabm==0.0.3 TabM.make()
LR, WD_MEAN = 5e-4, 1e-3
MIN_LV, MAX_LV = -6.0, 4.0
BATCH_SIZE, EVAL_BATCH_SIZE = 512, 4096
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 80, 12, 15
GRAD_CLIP, ES_CELL_FRAC, SEED_BASE = 1.0, 0.50, 42


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 3)


def norm_str(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def norm_pubchem(x) -> str:
    s = str(x).strip()
    if s.lower() in ("", "nan", "none"):
        return ""
    return s[:-2] if s.endswith(".0") else s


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
    return {"MSE": mse, "Pear_Glob": pear, "Drug_r": drug_r, "MSE@10%": mse10, "Red@10%": red10, "AUURC": auurc, "RankSkill": rskill, "MA": compute_ma(ae, sig)}


def paired_tests_cv(a, b, k_folds=5) -> dict:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = a - b
    mean_d, sd_d = float(np.mean(d)), float(np.std(d, ddof=1))
    _, p_naive = scipy_stats.ttest_rel(a, b)
    se_nb = math.sqrt((1.0 / k_folds + 1.0 / (k_folds - 1.0)) * (sd_d ** 2))
    p_nb = 1.0 if se_nb < 1e-15 else float(2.0 * (1.0 - scipy_stats.t.cdf(abs(mean_d / se_nb), df=k_folds - 1)))
    return {"delta": mean_d, "p_naive": float(p_naive), "p_NB": p_nb}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * float(pvals[idx])))
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def weighted_quantile(values, weights, q: float) -> float:
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    pos = np.searchsorted(cw, min(max(q, 0.0), 1.0), side="left")
    return float(v[min(pos, len(v) - 1)])


def std_from_unc_official_ludrp(model_token: str, unc: np.ndarray) -> np.ndarray:
    """Strictly a priori official LUDRP unit conversion (figure_code/ctrpv2_benchmark_tables.py L74-80).

    ZERO test-set peeking:
      - pnn, pnne, edl, rf -> variance -> sqrt(unc)
      - qfn (Quantile NN)  -> 90% PI width -> unc / (2 * z_0.95) = unc / 3.2897
      - mcd, br            -> already std-like -> unc
    """
    u = np.maximum(np.asarray(unc, np.float64), 1e-12)
    if model_token in ("pnn", "pnne", "edl", "rf"):
        return np.sqrt(u)
    if model_token == "qfn":
        return u / (2.0 * scipy_stats.norm.ppf(0.95))
    return u


def within_drug_uq_decomposition(y, mu, sig, drugs, n_mc=200, seed=42) -> dict:
    """Decomposes global selective MSE@10% into Between-Drug Composition vs. Within-Drug Cell UQ,
    and computes macro-averaged per-drug UQ metrics (drugs with >=10 test cells).
    """
    y = np.asarray(y, np.float64)
    mu = np.asarray(mu, np.float64)
    sig = np.maximum(np.asarray(sig, np.float64), 1e-8)
    drugs = np.asarray(drugs)
    e2 = (y - mu) ** 2
    ae = np.abs(y - mu)
    n = len(y)
    k10 = max(1, int(round(0.10 * n)))
    order = np.argsort(sig)
    top10_idx = order[:k10]

    global_mse = float(np.mean(e2))
    actual_mse10 = float(np.mean(e2[top10_idx]))
    total_red = global_mse - actual_mse10

    # Group indices and e2 by drug
    df = pd.DataFrame({"d": drugs, "e2": e2, "ae": ae, "sig": sig})
    drug_groups = {d: g for d, g in df.groupby("d")}
    top10_counts = pd.Series(drugs[top10_idx]).value_counts().to_dict()

    # Exact analytical expectation under drug-composition-matched within-drug random cell selection:
    # E[MSE@10%_rand_within_drug] = (1 / k10) * sum_d k_d * mean(e2_d)
    exp_rand_mse10 = sum(cnt * float(drug_groups[d]["e2"].mean()) for d, cnt in top10_counts.items()) / float(k10)

    # Monte Carlo draws preserving exact k_d per drug to get null SD & empirical one-sided p-value
    rng = np.random.default_rng(seed)
    mc_mses = np.empty(n_mc, dtype=np.float64)
    drug_e2_arrays = {d: drug_groups[d]["e2"].to_numpy(np.float64) for d in top10_counts}
    for r in range(n_mc):
        s_err = 0.0
        for d, cnt in top10_counts.items():
            arr = drug_e2_arrays[d]
            if cnt >= len(arr):
                s_err += float(arr.sum())
            else:
                s_err += float(rng.choice(arr, size=cnt, replace=False).sum())
        mc_mses[r] = s_err / float(k10)

    within_gain = exp_rand_mse10 - actual_mse10
    between_gain = global_mse - exp_rand_mse10
    pct_between = 100.0 * between_gain / max(total_red, 1e-12)
    pct_within = 100.0 * within_gain / max(total_red, 1e-12)
    mc_p = float((1 + np.sum(mc_mses <= actual_mse10)) / (n_mc + 1))

    # Macro-averaged within-drug UQ metrics (drugs with >= 10 test cell lines)
    wd_mse, wd_mse10, wd_red10, wd_skill, wd_rho = [], [], [], [], []
    for d, g in drug_groups.items():
        if len(g) < 10:
            continue
        ge2 = g["e2"].to_numpy(np.float64)
        gae = g["ae"].to_numpy(np.float64)
        gsig = g["sig"].to_numpy(np.float64)
        gmse = float(np.mean(ge2))
        if gmse < 1e-12:
            continue
        m_d = len(ge2)
        kd = max(1, int(round(0.10 * m_d)))
        # If constant sigma (e.g. Drug-Mean), expected value over all permutations is gmse and skill=0
        if np.std(gsig) < 1e-12:
            wd_mse.append(gmse)
            wd_mse10.append(gmse)
            wd_red10.append(0.0)
            wd_skill.append(0.0)
            wd_rho.append(0.0)
            continue
        ord_d = np.argsort(gsig)
        m10_d = float(np.mean(ge2[ord_d[:kd]]))
        fracs_d = np.arange(1, m_d + 1) / float(m_d)
        au_d = float(_trapz(np.cumsum(ge2[ord_d]) / np.arange(1, m_d + 1), fracs_d))
        au_orc_d = float(_trapz(np.cumsum(ge2[np.argsort(gae)]) / np.arange(1, m_d + 1), fracs_d))
        sk_d = float((gmse - au_d) / max(gmse - au_orc_d, 1e-12))
        rho_d = float(scipy_stats.spearmanr(gae, gsig).statistic)
        wd_mse.append(gmse)
        wd_mse10.append(m10_d)
        wd_red10.append(100.0 * (gmse - m10_d) / gmse)
        wd_skill.append(sk_d)
        if np.isfinite(rho_d):
            wd_rho.append(rho_d)

    return {
        "Global_MSE": global_mse,
        "Actual_MSE10": actual_mse10,
        "RandWithinDrug_MSE10": exp_rand_mse10,
        "WithinDrug_DeltaMSE10": within_gain,
        "BetweenDrug_Pct": pct_between,
        "WithinDrug_Pct": pct_within,
        "MC_Null_SD": float(np.std(mc_mses, ddof=1)),
        "MC_p": mc_p,
        "Top10_UniqDrugs": int(len(top10_counts)),
        "Macro_WD_MSE": float(np.mean(wd_mse)),
        "Macro_WD_MSE10": float(np.mean(wd_mse10)),
        "Macro_WD_Red10%": float(np.mean(wd_red10)),
        "Macro_WD_RankSkill": float(np.mean(wd_skill)),
        "Macro_WD_Spearman_rho": float(np.mean(wd_rho)),
        "N_Drugs_ge10": int(len(wd_mse)),
    }


def locate_zen_ctrp_res() -> Path | None:
    fast = MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "ctrpv2_benchmark" / "results"
    if (fast / "cv_pnne_ctrpv2_z_norm" / "results_0.csv").exists():
        return fast
    for root in (MYDRIVE, Path("/content")):
        if root.exists():
            for p in root.rglob("cv_pnne_ctrpv2_z_norm"):
                if (p / "results_0.csv").exists():
                    return p.parent
    return None


def locate_gdsc_ex_data() -> Path:
    for c in (
        MYDRIVE / "TabM_DRP_Official" / "ludrp_zenodo_data" / "examples" / "data",
        MYDRIVE / "confLUDRP_data" / "extracted" / "examples" / "data",
        MYDRIVE / "LUDRP_data" / "extracted" / "examples" / "data",
    ):
        if (c / "GDSC" / "drug_fingerprints" / "drug_name_to_demorgan_128_map.npy").exists():
            return c
    for p in MYDRIVE.rglob("drug_name_to_demorgan_128_map.npy"):
        return p.parent.parent.parent
    raise FileNotFoundError("Could not locate GDSC examples/data!")


_ZEN_MAP = None


def ensure_dataset_csv(ds_name: str) -> Path | None:
    global _ZEN_MAP
    for d in (LOCAL_DD / ds_name, LOCAL_DD, MYDRIVE / "drevalpy_data" / ds_name, MYDRIVE / ds_name):
        cand = d / f"{ds_name}.csv"
        if cand.exists() and (d / "gene_expression.csv").exists():
            return cand
    zip_p = None
    for cand in (LOCAL_DD / f"{ds_name}.zip", MYDRIVE / "drevalpy_data" / f"{ds_name}.zip", MYDRIVE / f"{ds_name}.zip"):
        if cand.exists() and cand.stat().st_size > 1_000_000 and zipfile.is_zipfile(cand):
            zip_p = cand
            break
    if zip_p is None:
        if _ZEN_MAP is None:
            r = requests.get("https://zenodo.org/doi/10.5281/zenodo.12633909", timeout=60)
            r.raise_for_status()
            api_url = r.links["linkset"]["url"] if "linkset" in r.links else f"https://zenodo.org/api/records/{re.search(r'/records/(\d+)', r.url).group(1)}"
            data = requests.get(api_url, timeout=60).json()
            _ZEN_MAP = {(f.get("key") or f.get("filename")): ((f.get("links") or {}).get("self") or (f.get("links") or {}).get("content")) for f in data.get("files", [])}
        fname = f"{ds_name}.zip"
        if fname in _ZEN_MAP:
            zip_p = LOCAL_DD / fname
            print(f"[download] Streaming {fname} to temporary {zip_p} ...")
            with requests.get(_ZEN_MAP[fname], stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with open(zip_p, "wb") as fout:
                    for ch in resp.iter_content(chunk_size=1024 * 1024):
                        if ch:
                            fout.write(ch)
    if zip_p is None:
        return None
    with zipfile.ZipFile(zip_p, "r") as zf:
        has_pref = any(n.startswith(f"{ds_name}/") for n in zf.namelist())
        dest = LOCAL_DD if has_pref else (LOCAL_DD / ds_name)
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)
    hits = [p for p in LOCAL_DD.rglob(f"{ds_name}.csv") if "results" not in str(p).lower()]
    return hits[0] if hits else None


class SingleHetMLP(nn.Module):
    def __init__(self, d_in, dropout=MATCHED_DROPOUT):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(d_in, D_BLOCK), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(D_BLOCK, D_BLOCK), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(D_BLOCK, D_BLOCK), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(D_BLOCK, 2)

    def forward(self, x):
        out = self.head(self.backbone(x))
        return out[:, 0], out[:, 1]


def main():
    t0 = time.time()
    print("=" * 120)
    print(f"STEP 3 FINAL CLOSURE AUDIT & MATCHED DROPOUT=0.10 CONTROLS | Device: {DEVICE}")
    print("=" * 120)
    out = {}

    # --------------------------------------------------------------------------
    # 1A. LIVE VERIFICATION OF TABM ACTUAL DROPOUT & LOCKED CACHE RUNTIME PROVENANCE
    # --------------------------------------------------------------------------
    print("\n--- 1A. LIVE TABM DROPOUT & LOCKED CACHE RUNTIME PROVENANCE ---")
    sig_params = list(inspect.signature(tabm.TabM.make).parameters.keys())
    m_test = tabm.TabM.make(n_num_features=16, cat_cardinalities=[], d_out=2, num_embeddings=None, k=8, d_block=192, n_blocks=3)
    drop_ps = sorted({round(mod.p, 4) for mod in m_test.modules() if isinstance(mod, nn.Dropout)})
    m_test15 = tabm.TabM.make(n_num_features=16, cat_cardinalities=[], d_out=2, num_embeddings=None, k=8, d_block=192, n_blocks=3, dropout=0.15)
    drop_ps15 = sorted({round(mod.p, 4) for mod in m_test15.modules() if isinstance(mod, nn.Dropout)})
    print(f"  tabm version={getattr(tabm, '__version__', '?')} | TabM.make signature={sig_params}")
    print(f"  Actual Dropout p when omitted (old inspect guard): {drop_ps} | when passed directly dropout=0.15: {drop_ps15}")
    out["tabm_dropout_audit"] = {"signature": sig_params, "actual_trained_p": drop_ps, "explicit_015_p": drop_ps15}

    # Exact train_sec read directly from locked GDSC caches
    rt_prov = {}
    for m in ("standard_d2", "decoupled_joint", "faithful_tabm"):
        secs = []
        for f in FOLDS:
            z = np.load(GDSC_DIR / "pred_cache" / f"{m}_fp128_fold{f}_preds.npz")
            if "train_sec" in z.files:
                secs.append(float(z["train_sec"][0]))
        rt_prov[m] = {"per_fold_sec": [round(s, 1) for s in secs], "mean": round(float(np.mean(secs)), 1) if secs else None}
        print(f"  Locked GDSC {m:16s} train_sec from .npz: {rt_prov[m]}")
    out["runtime_provenance_gdsc"] = rt_prov

    # --------------------------------------------------------------------------
    # 1B. WITHIN-DRUG UNCERTAINTY RANKING & DECOMPOSITION ON 5-FOLD GDSC
    # --------------------------------------------------------------------------
    print("\n--- 1B. WITHIN-DRUG UNCERTAINTY RANKING & BETWEEN- vs. WITHIN-DRUG DECOMPOSITION (GDSC 5-FOLD) ---")
    ex_data = locate_gdsc_ex_data()
    splits_dir = ex_data / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices"
    with np.load(GDSC_DIR / "X_expr_aligned_924_arcsinh.npz", allow_pickle=True) as z:
        X_expr_raw = z["X_expr"].astype(np.float32)
        ref_cells = list(z["cells"])
    f0 = np.load(splits_dir / "drug_response_matrices_cell_lines_cold_start_z_norm_fold0.npy", allow_pickle=True).item()
    ref_drugs = f0["train"].columns.astype(str).tolist()
    c2i, d2i = {c: i for i, c in enumerate(ref_cells)}, {d: i for i, d in enumerate(ref_drugs)}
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

    fpacks_g = {}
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
        fpacks_g[f] = {
            "tr_ci": tr_ci, "tr_di": tr_di, "tr_y": tr_y,
            "es_ci": va_ci[m_es], "es_di": va_di[m_es], "es_y": va_y[m_es],
            "cal_ci": va_ci[m_cal], "cal_di": va_di[m_cal], "cal_y": va_y[m_cal],
            "te_ci": te_ci, "te_di": te_di, "te_y": te_y,
        }

    out["within_drug_gdsc"] = {}
    gdsc_sources = [
        ("TabM-DRP", GDSC_DIR / "pred_cache", "standard_d2_fp128_fold{f}_preds.npz"),
        ("Decoupled-TabM", GDSC_DIR / "pred_cache", "decoupled_joint_fp128_fold{f}_preds.npz"),
        ("Quantile-TabM-Fixed", STEP2_CACHE, "cqr_permember_gdsc_fold{f}_preds.npz"),
        ("LightGBM-CQR", GDSC_DIR / "final_polish_audit", "lgbm_fp128_fold{f}_preds.npz"),
        ("Drug-Mean", None, None),
    ]
    for mname, mdir, pat in gdsc_sources:
        rows = []
        for f in FOLDS:
            fp = fpacks_g[f]
            te_di, y_te = fp["te_di"], fp["te_y"]
            if mname == "Drug-Mean":
                tmp = pd.DataFrame({"d": fp["tr_di"], "y": fp["tr_y"]})
                dmu, dsd = tmp.groupby("d")["y"].mean().to_dict(), tmp.groupby("d")["y"].std().fillna(1.0).to_dict()
                mu = np.array([dmu.get(int(d), 0.0) for d in te_di])
                sig = np.array([max(dsd.get(int(d), 1.0), 1e-6) for d in te_di])
            else:
                p = mdir / pat.format(f=f)
                if not p.exists():
                    continue
                z = np.load(p)
                mu = z["mu_t"]
                if mname == "LightGBM-CQR":
                    sig = np.maximum((z["qhi_t"] - z["qlo_t"]) / (2.0 * 1.6448536), 1e-6)
                else:
                    sig = z["s_t"]
            rows.append(within_drug_uq_decomposition(y_te, mu, sig, te_di, n_mc=200, seed=100 + f))
        if rows:
            dfw = pd.DataFrame(rows)
            out["within_drug_gdsc"][mname] = {c: {"mean": float(dfw[c].mean()), "sd": float(dfw[c].std(ddof=1))} for c in dfw.columns}
            print(f"  GDSC | {mname:20s} | Act_MSE10={dfw['Actual_MSE10'].mean():.4f} vs RandWD_MSE10={dfw['RandWithinDrug_MSE10'].mean():.4f} "
                  f"(Δ_WD={dfw['WithinDrug_DeltaMSE10'].mean():+.4f}, Between={dfw['BetweenDrug_Pct'].mean():5.1f}%, Within={dfw['WithinDrug_Pct'].mean():5.1f}%, "
                  f"max_MCp={dfw['MC_p'].max():.4f}) | MacroWD: Red10={dfw['Macro_WD_Red10%'].mean():+5.1f}%, Skill={dfw['Macro_WD_RankSkill'].mean():+.4f}, ρ={dfw['Macro_WD_Spearman_rho'].mean():+.4f}")

    # --------------------------------------------------------------------------
    # 1C. INDEPENDENT PER-MODEL ZENODO CTRPv2 ALIGNMENT + FIXED LUDRP SCALE +
    #     NO-DUPLICATE SENSITIVITY + WITHIN-DRUG UQ DECOMPOSITION (CTRPv2)
    # --------------------------------------------------------------------------
    print("\n--- 1C. INDEPENDENT PER-MODEL ZENODO CTRPv2 ALIGNMENT, FIXED OFFICIAL LUDRP MA SCALE & WITHIN-DRUG UQ ---")
    ctrp_csv = ensure_dataset_csv("CTRPv2")
    be_csv = ensure_dataset_csv("BeatAML2")
    zen_res = locate_zen_ctrp_res()
    if ctrp_csv is not None and zen_res is not None:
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
        valid_dr = {norm_str(nm) for nm, sm in zip(s_df[dcol], s_df[scol]) if isinstance(sm, str) and sm.strip() and (Chem.MolFromSmiles(sm) is not None)}
        valid_cells = sorted(set(r["cl_n"]) & expr_cells)
        folds_c = [set(a) for a in np.array_split(np.random.default_rng(0).permutation(valid_cells), 5)]
        r_filt = r[r["cl_n"].isin(expr_cells) & r["dr_n"].isin(valid_dr)].reset_index(drop=True)
        all_cells_c, all_drugs_c = sorted(r_filt["cl_n"].unique()), sorted(r_filt["dr_n"].unique())

        zen_models = [
            ("cv_pnne_ctrpv2_z_norm", "pnne", "GaussNNEns"),
            ("cv_pnn_ctrpv2_z_norm", "pnn", "GaussNN"),
            ("cv_rf_ctrpv2_z_norm", "rf", "RandomForest"),
            ("cv_qfn_ctrpv2_z_norm", "qfn", "QuantileNN"),
            ("cv_edl_ctrpv2_z_norm", "edl", "EvidentialDL"),
            ("cv_mcd_ctrpv2_z_norm", "mcd", "MCDropout"),
            ("cv_br_ctrpv2_z_norm", "br", "BayesianRidge"),
        ]
        ctrp_cache = CTRP_DIR / "pred_cache"

        # Verify ALL 5 folds duplicate structure & independent per-model alignment
        all_fold_dup_stats = []
        indep_matched = {nice: [] for _, _, nice in zen_models}
        indep_nodup = {nice: [] for _, _, nice in zen_models}
        ours_matched = {m: [] for m in ("standard_d2", "decoupled_joint", "cqr_permember")}
        ours_nodup = {m: [] for m in ("standard_d2", "decoupled_joint", "cqr_permember")}
        wd_ctrp = {k: [] for k in ("TabM-DRP", "Decoupled-TabM", "Quantile-TabM-Fixed", "ZEN_GaussNNEns", "ZEN_RandomForest", "Drug-Mean")}

        row_order_diffs = {nice: 0 for _, _, nice in zen_models}
        max_y_diff = {nice: 0.0 for _, _, nice in zen_models}
        tot_nodup = 0

        for f in FOLDS:
            p0 = np.load(ctrp_cache / f"standard_d2_ctrpv2_fold{f}_preds.npz")
            o_df = pd.DataFrame({
                "cl_n": [all_cells_c[i] for i in p0["te_ci"]],
                "dr_n": [all_drugs_c[j] for j in p0["te_di"]],
                "o_idx": np.arange(len(p0["te_ci"])),
                "y_ours": p0["y_te"].astype(np.float64),
            })
            o_df["occ"] = o_df.groupby(["cl_n", "dr_n"]).cumcount()
            o_pair_cnt = o_df.groupby(["cl_n", "dr_n"]).size()
            o_dup_pairs = set(o_pair_cnt[o_pair_cnt > 1].index)

            # Check row alignment independently for EVERY Zenodo model + find union of duplicate pairs
            z_dfs, z_merges, all_dup_pairs = {}, {}, set(o_dup_pairs)
            ref_keys = None
            for folder, tok, nice in zen_models:
                zdf = pd.read_csv(zen_res / folder / f"results_{f}.csv")
                zdf["cl_n"] = zdf["cell_lines"].astype(str).map(norm_str)
                zdf["dr_n"] = zdf["drugs"].astype(str).map(norm_str)
                zdf["occ"] = zdf.groupby(["cl_n", "dr_n"]).cumcount()
                z_pair_cnt = zdf.groupby(["cl_n", "dr_n"]).size()
                all_dup_pairs |= set(z_pair_cnt[z_pair_cnt > 1].index)

                keys = list(zip(zdf["cl_n"], zdf["dr_n"], zdf["occ"]))
                if ref_keys is None:
                    ref_keys = keys
                    # All-fold Zenodo-only diagnostic
                    okey = set(zip(o_df["cl_n"], o_df["dr_n"], o_df["occ"]))
                    zonly = set(keys) - okey
                    zonly_dup = sum(1 for _, _, oc in zonly if oc > 0)
                    all_fold_dup_stats.append((f, len(o_df), len(zdf), len(zonly), zonly_dup, len(o_dup_pairs), len(all_dup_pairs)))
                else:
                    if keys != ref_keys:
                        row_order_diffs[nice] += 1

                mrg = o_df.merge(
                    zdf[["cl_n", "dr_n", "occ", "response", "y_preds", "y_uncertainty"]].assign(z_idx=np.arange(len(zdf))),
                    on=["cl_n", "dr_n", "occ"], how="inner",
                )
                max_y_diff[nice] = max(max_y_diff[nice], float(np.max(np.abs(mrg["y_ours"].values - mrg["response"].values))))
                z_dfs[nice] = zdf
                z_merges[nice] = mrg

            # Strict no-duplicate mask on o_df
            nodup_o_mask = np.array([(c, d) not in all_dup_pairs for c, d in zip(o_df["cl_n"], o_df["dr_n"])])
            tot_nodup += int(nodup_o_mask.sum())

            # Evaluate OUR models on full matched & strict no-duplicate
            for m, cdir, pat in [
                ("standard_d2", ctrp_cache, f"standard_d2_ctrpv2_fold{f}_preds.npz"),
                ("decoupled_joint", ctrp_cache, f"decoupled_joint_ctrpv2_fold{f}_preds.npz"),
                ("cqr_permember", STEP2_CACHE, f"cqr_permember_ctrpv2_fold{f}_preds.npz"),
            ]:
                pm = np.load(cdir / pat)
                dr_all = o_df["dr_n"].to_numpy()
                ours_matched[m].append(uq_metrics(pm["y_te"], pm["mu_t"], pm["s_t"], drugs=dr_all))
                ours_nodup[m].append(uq_metrics(pm["y_te"][nodup_o_mask], pm["mu_t"][nodup_o_mask], pm["s_t"][nodup_o_mask], drugs=dr_all[nodup_o_mask]))
                nice_k = {"standard_d2": "TabM-DRP", "decoupled_joint": "Decoupled-TabM", "cqr_permember": "Quantile-TabM-Fixed"}[m]
                wd_ctrp[nice_k].append(within_drug_uq_decomposition(pm["y_te"], pm["mu_t"], pm["s_t"], dr_all, n_mc=200, seed=200 + f))

            # CTRPv2 Drug-Mean Within-Drug check
            te_c = folds_c[f]
            pool = np.random.default_rng(100 + f).permutation(sorted(set().union(*[folds_c[i] for i in FOLDS if i != f])))
            tr_c = set(pool[max(1, len(pool) // 8):])
            dtr = r_filt[r_filt["cl_n"].isin(tr_c)]
            ym, ys = float(dtr["y"].mean()), float(dtr["y"].std(ddof=0))
            tmp = pd.DataFrame({"d": dtr["dr_n"].values, "z": (dtr["y"].values - ym) / ys})
            dmu, dsd = tmp.groupby("d")["z"].mean().to_dict(), tmp.groupby("d")["z"].std().fillna(1.0).to_dict()
            mu_dm = np.array([dmu.get(d, 0.0) for d in o_df["dr_n"].values])
            sd_dm = np.array([max(dsd.get(d, 1.0), 1e-6) for d in o_df["dr_n"].values])
            wd_ctrp["Drug-Mean"].append(within_drug_uq_decomposition(o_df["y_ours"].values, mu_dm, sd_dm, o_df["dr_n"].values, n_mc=200, seed=200 + f))

            # Evaluate EACH Zenodo model independently with strictly A PRIORI fixed std_from_unc
            for folder, tok, nice in zen_models:
                mrg = z_merges[nice]
                y_z = mrg["response"].to_numpy(np.float64)
                mu_z = mrg["y_preds"].to_numpy(np.float64)
                sig_z = std_from_unc_official_ludrp(tok, mrg["y_uncertainty"].to_numpy(np.float64))
                dr_z = mrg["dr_n"].to_numpy()
                indep_matched[nice].append(uq_metrics(y_z, mu_z, sig_z, drugs=dr_z))
                nd_m = np.array([(c, d) not in all_dup_pairs for c, d in zip(mrg["cl_n"], mrg["dr_n"])])
                indep_nodup[nice].append(uq_metrics(y_z[nd_m], mu_z[nd_m], sig_z[nd_m], drugs=dr_z[nd_m]))
                if nice in ("GaussNNEns", "RandomForest"):
                    wd_ctrp[f"ZEN_{nice}"].append(within_drug_uq_decomposition(y_z, mu_z, sig_z, dr_z, n_mc=200, seed=200 + f))

        print("  All-5-Fold Duplicate Audit (fold, n_ours, n_zen, n_zen_only, n_zen_only_dup_occ, n_ours_dup_pairs, n_union_dup_pairs):")
        for row in all_fold_dup_stats:
            print(f"    F{row[0]}: ours={row[1]:,}, zen={row[2]:,}, zen_only={row[3]:,} (all_dup_occ={row[4]==row[3]}), ours_dup_pairs={row[5]}, union_dup_pairs={row[6]}")
        print(f"  Zenodo Row-Order Mismatch Count Across 7 Models: {row_order_diffs}")
        print(f"  Max |y_ours - y_zenodo| Across All 5 Folds & 7 Models: { {k: round(v, 6) for k, v in max_y_diff.items()} }")

        print("\n  [INDEPENDENTLY ALIGNED CTRPv2 — FIXED A PRIORI OFFICIAL LUDRP std_from_unc (ZERO LEAKAGE)]:")
        out["ctrpv2_indep_fixed_scale"] = {}
        for lbl, rows in [(f"OURS|{k}", ours_matched[k]) for k in ours_matched] + [(f"ZEN|{k}", indep_matched[k]) for _, _, k in zen_models]:
            dfm = pd.DataFrame(rows)
            out["ctrpv2_indep_fixed_scale"][lbl] = {c: {"mean": float(dfm[c].mean()), "sd": float(dfm[c].std(ddof=1))} for c in dfm.columns}
            print(f"    {lbl:22s} | MSE={dfm['MSE'].mean():.4f}±{dfm['MSE'].std():.4f} | Drug_r={dfm['Drug_r'].mean():.4f} | "
                  f"MSE@10%={dfm['MSE@10%'].mean():.4f} | AUURC={dfm['AUURC'].mean():.4f} | Skill={dfm['RankSkill'].mean():.4f} | MA={dfm['MA'].mean():.4f}±{dfm['MA'].std():.4f}")

        print(f"\n  [STRICT NO-DUPLICATE CTRPv2 SENSITIVITY (Total Clean Unique Pairs = {tot_nodup:,} / 176,961)]:")
        out["ctrpv2_strict_nodup"] = {"n_pairs": tot_nodup, "models": {}}
        for lbl, rows in [(f"OURS|{k}", ours_nodup[k]) for k in ("standard_d2", "decoupled_joint")] + [(f"ZEN|{k}", indep_nodup[k]) for k in ("GaussNNEns", "RandomForest")]:
            dfm = pd.DataFrame(rows)
            out["ctrpv2_strict_nodup"]["models"][lbl] = {c: float(dfm[c].mean()) for c in ("MSE", "Drug_r", "MSE@10%", "AUURC", "RankSkill", "MA")}
            print(f"    {lbl:22s} | MSE={dfm['MSE'].mean():.4f} | Drug_r={dfm['Drug_r'].mean():.4f} | MSE@10%={dfm['MSE@10%'].mean():.4f} | AUURC={dfm['AUURC'].mean():.4f} | Skill={dfm['RankSkill'].mean():.4f} | MA={dfm['MA'].mean():.4f}")

        print("\n  [WITHIN-DRUG UNCERTAINTY RANKING & DECOMPOSITION — CTRPv2 5-FOLD]:")
        out["within_drug_ctrpv2"] = {}
        for mname, rows in wd_ctrp.items():
            dfw = pd.DataFrame(rows)
            out["within_drug_ctrpv2"][mname] = {c: {"mean": float(dfw[c].mean()), "sd": float(dfw[c].std(ddof=1))} for c in dfw.columns}
            print(f"    CTRP | {mname:20s} | Act_MSE10={dfw['Actual_MSE10'].mean():.4f} vs RandWD_MSE10={dfw['RandWithinDrug_MSE10'].mean():.4f} "
                  f"(Δ_WD={dfw['WithinDrug_DeltaMSE10'].mean():+.4f}, Between={dfw['BetweenDrug_Pct'].mean():5.1f}%, Within={dfw['WithinDrug_Pct'].mean():5.1f}%, "
                  f"max_MCp={dfw['MC_p'].max():.4f}) | MacroWD: Red10={dfw['Macro_WD_Red10%'].mean():+5.1f}%, Skill={dfw['Macro_WD_RankSkill'].mean():+.4f}, ρ={dfw['Macro_WD_Spearman_rho'].mean():+.4f}")

        # CTRPv2 Paired Tests with Naive, Nadeau-Bengio & Holm-Bonferroni (exact 5-metric family)
        print("\n  [CTRPv2 EXACT PAIRED TESTS: Naive p | Nadeau-Bengio p_NB | Holm-Adjusted p_Holm]:")
        out["ctrpv2_holm_tests"] = {}
        cols_t = ["MSE", "MSE@10%", "AUURC", "RankSkill", "MA"]
        for m in ("standard_d2", "decoupled_joint"):
            dfa = pd.DataFrame(ours_matched[m])
            for ref in ("GaussNNEns", "RandomForest"):
                dfb = pd.DataFrame(indep_matched[ref])
                pts = [paired_tests_cv(dfa[c], dfb[c]) for c in cols_t]
                ph = holm_adjust([pt["p_NB"] for pt in pts])
                k = f"{m}_vs_{ref}"
                out["ctrpv2_holm_tests"][k] = {c: {**pt, "p_Holm_NB": h} for c, pt, h in zip(cols_t, pts, ph)}
                s = " | ".join(f"{c}: Δ={pt['delta']:+.4f} (p={pt['p_naive']:.4f}, NB={pt['p_NB']:.4f}, Holm={h:.4f})" for c, pt, h in zip(cols_t, pts, ph))
                print(f"    {k:30s} | {s}")

    # --------------------------------------------------------------------------
    # 1D. EXACT BEATAML2 POST-FILTER 483-SUBJECT 1-TO-1 MAPPING & 32-OUTLIER AUDIT
    # --------------------------------------------------------------------------
    if be_csv is not None and ctrp_csv is not None:
        print("\n--- 1D. EXACT BEATAML2 POST-FILTER 483-PATIENT 1-TO-1 SUBJECT AUDIT ---")
        be_dir, ct_dir = be_csv.parent, ctrp_csv.parent
        bdf = pd.read_csv(be_csv, low_memory=False).dropna(subset=["LN_IC50_curvecurator"]).copy()
        bdf["cl_n"] = bdf["cell_line_name"].map(norm_str)
        bdf["pubchem"] = bdf["pubchem_id"].map(norm_pubchem)
        bexp = pd.read_csv(be_dir / "gene_expression.csv", usecols=["cell_line_name"])
        bexp_cells = set(bexp["cell_line_name"].map(norm_str))
        cdf = pd.read_csv(ct_dir / "CTRPv2.csv", usecols=["pubchem_id", "LN_IC50_curvecurator"], low_memory=False).dropna()
        ct_pubs = set(cdf["pubchem_id"].map(norm_pubchem))
        # Apply exact BeatAML2 transfer filter (matched RNA-seq + shared CTRPv2 PubChem + valid SMILES)
        smiles_ok = set()
        for ds_d in (ct_dir, be_dir):
            sf = ds_d / "drug_smiles.csv"
            if sf.exists():
                sdf = pd.read_csv(sf)
                pcol = "pubchem_id" if "pubchem_id" in sdf.columns else sdf.columns[0]
                scol = "canonical_smiles" if "canonical_smiles" in sdf.columns else next(c for c in sdf.columns if "smiles" in c.lower())
                for pid, sm in zip(sdf[pcol].map(norm_pubchem), sdf[scol]):
                    if isinstance(sm, str) and sm.strip() and Chem.MolFromSmiles(sm) is not None:
                        smiles_ok.add(pid)
        sub = bdf[bdf["cl_n"].isin(bexp_cells) & bdf["pubchem"].isin(ct_pubs & smiles_ok)].copy()
        n_cl = sub["cell_line_name"].nunique()
        n_subj = sub["dbgap_subject_id"].nunique()
        n_rna = sub["dbgap_rnaseq_sample"].nunique()
        subj_per_cl = int(sub.groupby("cell_line_name")["dbgap_subject_id"].nunique().max())
        cl_per_subj = int(sub.groupby("dbgap_subject_id")["cell_line_name"].nunique().max())
        # Check exact 32 outliers matching BeatAML seed0 z-score
        be_z = np.load(BEAT_DIR / "pred_cache" / "decoupled_joint_beataml_s0_preds.npz")
        n_out32 = int(np.sum(np.abs(be_z["y_be"]) > 5.0))
        ext_sub = sub[sub["LN_IC50_curvecurator"].abs() > 15.0]
        print(f"  Post-filter BeatAML2 rows={len(sub):,} (cache={len(be_z['y_be']):,}) | unique cell_line_name={n_cl} | "
              f"unique dbgap_subject_id={n_subj} | unique dbgap_rnaseq_sample={n_rna}")
        print(f"  1-to-1 check: max dbgap_subject_id per cell_line={subj_per_cl}, max cell_line per dbgap_subject_id={cl_per_subj} -> EXACT 1-to-1={n_cl==n_subj and subj_per_cl==1 and cl_per_subj==1}")
        print(f"  Post-filter |y_z|>5 outliers={n_out32} | |raw LN_IC50|>15 rows={len(ext_sub)} | "
              f"R2 range=[{ext_sub['R2'].min():.3f}, {ext_sub['R2'].max():.3f}] | IC50_curvecurator NaN count={int(ext_sub['IC50_curvecurator'].isna().sum())}/{len(ext_sub)}")
        out["beataml_postfilter_audit"] = {
            "n_rows": int(len(sub)), "n_unique_cell_line": int(n_cl), "n_unique_dbgap_subject_id": int(n_subj),
            "exact_1to1": bool(n_cl == n_subj and subj_per_cl == 1 and cl_per_subj == 1),
            "n_outliers_yz_gt5": n_out32, "n_raw_gt15": int(len(ext_sub)),
            "ext_r2_min": float(ext_sub["R2"].min()) if len(ext_sub) else None,
            "ext_r2_max": float(ext_sub["R2"].max()) if len(ext_sub) else None,
            "ext_ic50_nan": int(ext_sub["IC50_curvecurator"].isna().sum()) if len(ext_sub) else 0,
        }

    # --------------------------------------------------------------------------
    # PART 2: MATCHED DROPOUT=0.10 GPU CONTROLS (SingleHetMLP K=1 & IndepEns M=5)
    # --------------------------------------------------------------------------
    assert torch.cuda.is_available(), "Switch Colab Runtime to GPU (Tesla T4) for Part 2!"
    print("\n" + "=" * 120)
    print("PART 2: EXACT DROPOUT=0.10 MATCHED CONTROLS ON 5-FOLD GDSC (SingleHetMLP K=1 & IndepDeepEnsemble M=5)")
    print("=" * 120)
    X_drug_t = torch.as_tensor(X_drug, dtype=torch.float32, device=DEVICE)

    def make_mlp_opt(net):
        bb, nd = [], []
        for nm, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if nm.endswith(".weight") and ("backbone." in nm):
                bb.append(p)
            else:
                nd.append(p)
        return torch.optim.AdamW([{"params": bb, "weight_decay": WD_MEAN}, {"params": nd, "weight_decay": 0.0}], lr=LR)

    def eval_pack_full(pack, te_di):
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
        um["Train_s"] = float(pack["train_sec"][0]) if "train_sec" in pack else float("nan")
        if "pairwise_pred_r" in pack:
            um["Pairwise_r"] = float(pack["pairwise_pred_r"][0])
        if "ood_lud50g_epi" in pack and np.std(pack["epi_t"]) > 1e-12:
            lbl = np.concatenate([np.zeros(len(y_t)), np.ones(len(y_t))])
            um["OOD_lud50g_epi"] = float(roc_auc_score(lbl, np.concatenate([pack["epi_t"], pack["ood_lud50g_epi"]])))
        return um

    ctrl_dfs = {}
    out["dropout010_controls"] = {}
    for vname, M in [("single_mlp_k1_d010", 1), ("indep_ens_m5_d010", 5)]:
        recs, wd_rows = [], []
        for f in FOLDS:
            fp = fpacks_g[f]
            cp_file = STEP2_CACHE / f"ctrl_{vname}_gdsc_fold{f}_preds.npz"
            if cp_file.exists():
                z = np.load(cp_file)
                pack = {k: z[k] for k in z.files}
                print(f"  [cache] [{vname:20s} | F{f}] MSE={mean_squared_error(pack['y_te'], pack['mu_t']):.4f}")
            else:
                tf0 = time.time()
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
                d_in = X_ef.shape[1] + X_drug.shape[1]
                tr_ci_t = torch.as_tensor(tr_ci, dtype=torch.long, device=DEVICE)
                tr_di_t = torch.as_tensor(tr_di, dtype=torch.long, device=DEVICE)
                tr_y_t = torch.as_tensor(tr_y, dtype=torch.float32, device=DEVICE)
                n_tr = len(tr_y)

                members = []
                n_params = 0
                for m_idx in range(M):
                    seed_everything(SEED_BASE + 100 * f + 17 * m_idx)
                    net = SingleHetMLP(d_in, dropout=MATCHED_DROPOUT).to(DEVICE)
                    n_params += sum(p.numel() for p in net.parameters())
                    opt = make_mlp_opt(net)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)
                    best_m, pat = float("inf"), 0
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

                    @torch.inference_mode()
                    def p_one(ci_a, di_a):
                        net.eval()
                        ms = []
                        for i in range(0, len(ci_a), EVAL_BATCH_SIZE):
                            cb = torch.as_tensor(ci_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                            db = torch.as_tensor(di_a[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
                            mb, _ = net(torch.cat([X_cell_t[cb], X_drug_t[db]], dim=1))
                            ms.append(mb.float().cpu().numpy())
                        return np.concatenate(ms)

                    for ep in range(MAX_EPOCHS):
                        net.train()
                        perm = torch.randperm(n_tr, device=DEVICE)
                        for i in range(0, n_tr, BATCH_SIZE):
                            idx = perm[i:i + BATCH_SIZE]
                            xb = torch.cat([X_cell_t[tr_ci_t[idx]], X_drug_t[tr_di_t[idx]]], dim=1)
                            yb = tr_y_t[idx]
                            opt.zero_grad(set_to_none=True)
                            mb, lb = net(xb)
                            lc = torch.clamp(lb, MIN_LV, MAX_LV)
                            loss = 0.5 * (lc + torch.exp(-lc) * (yb - mb).pow(2)).mean()
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
                            opt.step()
                        sched.step()
                        vm = float(mean_squared_error(es_y, p_one(es_ci, es_di)))
                        if vm < best_m - 1e-5:
                            best_m, pat = vm, 0
                            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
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
                        xg, xd = X_cell_t[cb].clone(), X_drug_t[db].clone()
                        if ood_mode == "lud50g":
                            s = torch.where(torch.rand(xg.shape, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
                            xg = xg + s * torch.normal(0.50, 1e-4, size=xg.shape, device=DEVICE, generator=gen)
                        xb = torch.cat([xg, xd], dim=1)
                        mk, vk = [], []
                        for net in members:
                            mb, lb = net(xb)
                            mk.append(mb.float().cpu().numpy())
                            vk.append(torch.exp(torch.clamp(lb, MIN_LV, MAX_LV)).float().cpu().numpy())
                        all_mu.append(np.stack(mk, axis=1))
                        all_var.append(np.stack(vk, axis=1))
                    mu_m, va_m = np.concatenate(all_mu, axis=0), np.concatenate(all_var, axis=0)
                    mu_b = mu_m.mean(axis=1)
                    ep_b = mu_m.std(axis=1) if M > 1 else np.zeros_like(mu_b)
                    al_b = np.sqrt(va_m.mean(axis=1))
                    tot_b = np.maximum(np.sqrt(ep_b ** 2 + al_b ** 2), 1e-8)
                    pw_r = float(np.mean([np.corrcoef(mu_m[:, a], mu_m[:, b])[0, 1] for a, b in combinations(range(M), 2)])) if M > 1 else 1.0
                    return mu_b, ep_b, al_b, tot_b, pw_r

                t_sec = time.time() - tf0
                _, _, _, s_e, _ = pred_ens(es_ci, es_di)
                mu_c, _, _, s_c, _ = pred_ens(cal_ci, cal_di)
                mu_t, ep_t, al_t, s_t, pw_r = pred_ens(te_ci, te_di)
                _, ep_o, _, _, _ = pred_ens(te_ci, te_di, "lud50g")
                pack = {
                    "y_cal": cal_y, "y_te": te_y, "cal_ci": cal_ci, "te_ci": te_ci, "te_di": te_di,
                    "s_e": s_e.astype(np.float32), "mu_c": mu_c.astype(np.float32), "s_c": s_c.astype(np.float32),
                    "mu_t": mu_t.astype(np.float32), "s_t": s_t.astype(np.float32),
                    "epi_t": ep_t.astype(np.float32), "alea_t": al_t.astype(np.float32),
                    "ood_lud50g_epi": ep_o.astype(np.float32),
                    "pairwise_pred_r": np.array([pw_r], dtype=np.float64),
                    "params": np.array([n_params], dtype=np.int64), "train_sec": np.array([t_sec], dtype=np.float64),
                }
                np.savez_compressed(cp_file, **pack)
                for net in members:
                    del net
                del X_cell_t
                torch.cuda.empty_cache()

            rec = eval_pack_full(pack, fp["te_di"])
            recs.append(rec)
            wd_rows.append(within_drug_uq_decomposition(pack["y_te"], pack["mu_t"], pack["s_t"], fp["te_di"], n_mc=200, seed=300 + f))
            print(f"  [ok] [{vname:20s} | F{f}] {rec['Train_s']:5.1f}s | MSE={rec['MSE']:.4f} | MSE@10%={rec['MSE@10%']:.4f} | Skill={rec['RankSkill']:.4f} | MA={rec['MA']:.4f} | CW_AIW={rec['CW_AIW']:.4f}")

        dfv = pd.DataFrame(recs)
        dfw = pd.DataFrame(wd_rows)
        ctrl_dfs[vname] = dfv
        out["dropout010_controls"][vname] = {
            "metrics": {c: {"mean": float(dfv[c].mean()), "sd": float(dfv[c].std(ddof=1))} for c in dfv.columns},
            "within_drug": {c: {"mean": float(dfw[c].mean()), "sd": float(dfw[c].std(ddof=1))} for c in dfw.columns},
        }
        print(f"\n>>> SUMMARY [{vname}] (dropout=0.10, {dfv['Train_s'].mean():.1f}s/fold):")
        print(f"    MSE={dfv['MSE'].mean():.4f}±{dfv['MSE'].std():.4f} | Drug_r={dfv['Drug_r'].mean():.4f} | "
              f"MSE@10%={dfv['MSE@10%'].mean():.4f}±{dfv['MSE@10%'].std():.4f} | AUURC={dfv['AUURC'].mean():.4f} | "
              f"Skill={dfv['RankSkill'].mean():.4f}±{dfv['RankSkill'].std():.4f} | MA={dfv['MA'].mean():.4f} | "
              f"CW_AIW={dfv['CW_AIW'].mean():.4f} (Cov={dfv['CW_Cov90'].mean():.4f}, WDec={dfv['CW_WDec'].mean():.4f})"
              + (f" | Pairwise_r={dfv['Pairwise_r'].mean():.4f} | OOD_lud50g_epi={dfv['OOD_lud50g_epi'].mean():.4f}" if M > 1 else ""))
        print(f"    Within-Drug: Act={dfw['Actual_MSE10'].mean():.4f} vs RandWD={dfw['RandWithinDrug_MSE10'].mean():.4f} "
              f"(Between={dfw['BetweenDrug_Pct'].mean():.1f}%, Within={dfw['WithinDrug_Pct'].mean():.1f}%) | MacroWD Skill={dfw['Macro_WD_RankSkill'].mean():+.4f}")

    # Paired tests (Naive, Nadeau-Bengio & Holm-Bonferroni) vs locked primary TabM models (both at exact dropout=0.10!)
    prim_dfs = {}
    for pname in ("standard_d2", "decoupled_joint"):
        recs = []
        for f in FOLDS:
            z = np.load(GDSC_DIR / "pred_cache" / f"{pname}_fp128_fold{f}_preds.npz")
            recs.append(eval_pack_full({k: z[k] for k in z.files}, fpacks_g[f]["te_di"]))
        prim_dfs[pname] = pd.DataFrame(recs)

    print("\n--- EXACT DROPOUT=0.10 MATCHED PAIRED TESTS (Naive p | Nadeau-Bengio p_NB | Holm p_Holm) ---")
    out["dropout010_holm_tests"] = {}
    cols6 = ["MSE", "MSE@10%", "AUURC", "RankSkill", "MA", "CW_AIW"]
    for pname in ("standard_d2", "decoupled_joint"):
        for cname in ("single_mlp_k1_d010", "indep_ens_m5_d010"):
            pts = [paired_tests_cv(prim_dfs[pname][c], ctrl_dfs[cname][c]) for c in cols6]
            ph = holm_adjust([pt["p_NB"] for pt in pts])
            k = f"{pname}_vs_{cname}"
            out["dropout010_holm_tests"][k] = {c: {**pt, "p_Holm_NB": h} for c, pt, h in zip(cols6, pts, ph)}
            s = " | ".join(f"{c}: Δ={pt['delta']:+.4f} (p={pt['p_naive']:.4f}, NB={pt['p_NB']:.4f}, Holm={h:.4f})" for c, pt, h in zip(cols6, pts, ph))
            print(f"  {k:36s} | {s}")

    out_p = STEP3_OUT / "step3_final_closure_summary.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[ok] STEP 3 FINAL CLOSURE COMPLETE in {(time.time() - t0)/60.0:.1f} min -> {out_p}")


if __name__ == "__main__":
    main()
