# ==============================================================================
# PAPER 1 — ULTRA-LOW-RAM (<3 GB) LIGHTGBM 5-FOLD RESUME (GDSC FP128 COLD-CELL)
# ==============================================================================
# - Auto-loads already-saved Folds 0 & 1 from Drive cache in 0.1s (ZERO lost work!)
# - Uses ONE single max_bin=63 uint8 lgb.Dataset (free_raw_data=True -> ~460 MB RAM)
#   shared across Mean + q05 + q95 (instead of 3 separate 2 GB copies!)
# - Predicts val_cal & test in 8,192-row mini-chunks (<80 MB peak RAM)
# - Exact SAME hyperparameters as Folds 0 & 1 -> 100% consistent 5-fold benchmark!
# - Prints final 5-fold LightGBM table + EXACT 5-fold paired t-tests vs TabM!
# ==============================================================================

import argparse, gc, sys, time, json, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import mean_squared_error
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import resolve_roots, search_roots

warnings.filterwarnings("ignore")

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

DATA_ROOT, BASE_OUT_ROOT = resolve_roots()
GDSC_OUT = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
POL_OUT  = GDSC_OUT / "final_polish_audit"
FOLDS    = [0, 1, 2, 3, 4]

def locate_gdsc_ex_data():
    for root in search_roots(DATA_ROOT):
        for rel in (
            Path("examples/data"),
            Path("ludrp_data/examples/data"),
            Path("ludrp_zenodo_data/examples/data"),
            Path("TabM_DRP_Official/ludrp_zenodo_data/examples/data"),
        ):
            c = root / rel
            if (c / "GDSC" / "drug_fingerprints" / "drug_name_to_demorgan_128_map.npy").exists():
                return c
        for p in root.rglob("drug_name_to_demorgan_128_map.npy"):
            return p.parent.parent.parent
    raise FileNotFoundError("Could not locate GDSC examples/data. Run 01_gdsc_coldcell_benchmark.py first.")

def exact_q(scores, alpha=0.10):
    n = len(scores)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(np.sort(scores)[min(max(k - 1, 0), n - 1)])

def compute_ma(ae, sigma):
    s = np.maximum(np.asarray(sigma, np.float64), 1e-8)
    z = np.asarray(ae, np.float64) / s
    qs = np.linspace(0.0, 1.0, 101)
    emp = np.array([0.0 if q == 0 else (1.0 if q == 1 else np.mean(z <= scipy_stats.norm.ppf((1 + q) / 2))) for q in qs])
    return float(_trapz(np.abs(emp - qs), qs))

def bh_select(pvals, q=0.05):
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order  = np.argsort(p)
    passed = np.where(p[order] <= (np.arange(1, m + 1) / float(m)) * q)[0]
    sel = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        sel[order[:passed[-1] + 1]] = True
    return sel

def predict_chunked(booster, X_ef, X_drug, ci, di, chunk=8192):
    out = np.empty(len(ci), dtype=np.float32)
    for i in range(0, len(ci), chunk):
        xb = np.concatenate([X_ef[ci[i:i+chunk]], X_drug[di[i:i+chunk]]], axis=1)
        out[i:i+chunk] = booster.predict(xb, num_iteration=booster.best_iteration).astype(np.float32)
    return out

def run_lgbm_resume():
    ex_data = locate_gdsc_ex_data()
    splits_dir = ex_data / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices"
    with np.load(GDSC_OUT / "X_expr_aligned_924_arcsinh.npz", allow_pickle=True) as z:
        X_expr_raw = z["X_expr"].astype(np.float32)
        ref_cells  = list(z["cells"])

    f0 = np.load(splits_dir / "drug_response_matrices_cell_lines_cold_start_z_norm_fold0.npy", allow_pickle=True).item()
    ref_drugs   = f0["train"].columns.astype(str).tolist()
    cell_to_idx = {c: i for i, c in enumerate(ref_cells)}
    drug_to_idx = {d: i for i, d in enumerate(ref_drugs)}

    fp_raw = np.load(ex_data / "GDSC" / "drug_fingerprints" / "drug_name_to_demorgan_128_map.npy", allow_pickle=True).item()
    fp_low = {str(k).strip().lower(): np.asarray(v, dtype=np.float32) for k, v in fp_raw.items()}
    X_drug = np.stack([fp_raw[d] if d in fp_raw else fp_low[d.strip().lower()] for d in ref_drugs], axis=0).astype(np.float32)

    def extract_triplets(df_mat):
        df_a = df_mat.copy()
        df_a.index, df_a.columns = df_a.index.astype(str), df_a.columns.astype(str)
        vals = df_a.to_numpy(dtype=np.float32)
        rl, cl = np.where(np.isfinite(vals))
        return (np.array([cell_to_idx[df_a.index[r]] for r in rl], dtype=np.int64),
                np.array([drug_to_idx[df_a.columns[c]] for c in cl], dtype=np.int64),
                vals[rl, cl].astype(np.float32))

    lgb_records = []
    for fold in FOLDS:
        cache_p = POL_OUT / f"lgbm_fp128_fold{fold}_preds.npz"
        fd = np.load(splits_dir / f"drug_response_matrices_cell_lines_cold_start_z_norm_fold{fold}.npy", allow_pickle=True).item()
        tr_ci, tr_di, tr_y = extract_triplets(fd["train"])
        va_ci, va_di, va_y = extract_triplets(fd["validation"] if "validation" in fd else fd["val"])
        te_ci, te_di, te_y = extract_triplets(fd["test"])
        del fd; gc.collect()

        va_sorted = np.array(sorted(set(va_ci.tolist())), dtype=np.int64)
        perm_vc   = np.random.default_rng(42 + 100 * fold + 999).permutation(va_sorted)
        n_es      = max(1, int(round(len(perm_vc) * 0.50)))
        es_set, cal_set = set(perm_vc[:n_es].tolist()), set(perm_vc[n_es:].tolist())
        m_es, m_cal = np.isin(va_ci, list(es_set)), np.isin(va_ci, list(cal_set))
        es_ci, es_di, es_y    = va_ci[m_es],  va_di[m_es],  va_y[m_es]
        cal_ci, cal_di, cal_y = va_ci[m_cal], va_di[m_cal], va_y[m_cal]

        if cache_p.exists():
            with np.load(cache_p) as z:
                p_lgb = {k: z[k] for k in z.files}
            print(f"⚡ [LightGBM | F{fold}] Loaded from Drive cache (MSE={mean_squared_error(te_y, p_lgb['mu_t']):.4f})")
        else:
            t0 = time.time()
            tr_cidx = np.array(sorted(set(tr_ci.tolist())), dtype=np.int64)
            mu_e = X_expr_raw[tr_cidx].mean(axis=0, keepdims=True)
            sd_e = X_expr_raw[tr_cidx].std(axis=0, keepdims=True); sd_e[sd_e < 1e-6] = 1.0
            X_ef = ((X_expr_raw - mu_e) / sd_e).astype(np.float32)

            # Build ONE binned uint8 LightGBM Dataset and immediately free raw float32 X_tr!
            X_tr = np.concatenate([X_ef[tr_ci], X_drug[tr_di]], axis=1)
            X_es = np.concatenate([X_ef[es_ci], X_drug[es_di]], axis=1)
            dtrain = lgb.Dataset(X_tr, label=tr_y, params={"max_bin": 63}, free_raw_data=True).construct()
            dval   = lgb.Dataset(X_es, label=es_y, reference=dtrain, free_raw_data=True).construct()
            del X_tr, X_es
            gc.collect()

            common = dict(
                learning_rate=0.05, num_leaves=63, min_data_in_leaf=50,
                bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.25,
                max_bin=63, force_col_wise=True, num_threads=-1,
                seed=42 + fold, verbosity=-1,
            )

            # 1. Mean model (reuses binned dtrain/dval -> <600 MB RAM!)
            b_mean = lgb.train(
                {**common, "objective": "regression", "metric": "l2"},
                dtrain, num_boost_round=800, valid_sets=[dval],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            mu_c = predict_chunked(b_mean, X_ef, X_drug, cal_ci, cal_di)
            mu_t = predict_chunked(b_mean, X_ef, X_drug, te_ci,  te_di)
            del b_mean; gc.collect()

            # 2. Lower quantile 0.05 (reuses SAME binned dtrain/dval!)
            b_lo = lgb.train(
                {**common, "objective": "quantile", "alpha": 0.05, "metric": "quantile"},
                dtrain, num_boost_round=400, valid_sets=[dval],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            qlo_c = predict_chunked(b_lo, X_ef, X_drug, cal_ci, cal_di)
            qlo_t = predict_chunked(b_lo, X_ef, X_drug, te_ci,  te_di)
            del b_lo; gc.collect()

            # 3. Upper quantile 0.95 (reuses SAME binned dtrain/dval!)
            b_hi = lgb.train(
                {**common, "objective": "quantile", "alpha": 0.95, "metric": "quantile"},
                dtrain, num_boost_round=400, valid_sets=[dval],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            qhi_c = predict_chunked(b_hi, X_ef, X_drug, cal_ci, cal_di)
            qhi_t = predict_chunked(b_hi, X_ef, X_drug, te_ci,  te_di)
            del b_hi, dtrain, dval, X_ef; gc.collect()

            sec = time.time() - t0
            p_lgb = dict(
                mu_c=mu_c, mu_t=mu_t,
                qlo_c=np.minimum(qlo_c, qhi_c), qhi_c=np.maximum(qlo_c, qhi_c),
                qlo_t=np.minimum(qlo_t, qhi_t), qhi_t=np.maximum(qlo_t, qhi_t),
                train_sec=np.array([sec], dtype=np.float64),
            )
            np.savez_compressed(cache_p, **p_lgb)
            print(f"✓ [LightGBM | F{fold}] {sec:5.1f}s | MSE={mean_squared_error(te_y, mu_t):.4f} (saved to Drive!)")

        # Evaluate full metrics
        mu_c, mu_t = p_lgb["mu_c"].astype(np.float64), p_lgb["mu_t"].astype(np.float64)
        qlo_c, qhi_c = p_lgb["qlo_c"].astype(np.float64), p_lgb["qhi_c"].astype(np.float64)
        qlo_t, qhi_t = p_lgb["qlo_t"].astype(np.float64), p_lgb["qhi_t"].astype(np.float64)
        s_t = np.maximum((qhi_t - qlo_t) / (2.0 * 1.6448536), 1e-6)

        y_t = te_y.astype(np.float64)
        ae_t, err2 = np.abs(y_t - mu_t), (y_t - mu_t) ** 2
        n = len(y_t); order = np.argsort(s_t); k10 = max(1, int(round(0.10 * n)))
        mse, mse10 = float(np.mean(err2)), float(np.mean(err2[order[:k10]]))
        fracs = np.arange(1, n + 1) / float(n)
        auurc  = float(_trapz(np.cumsum(err2[order]) / np.arange(1, n + 1), fracs))
        au_orc = float(_trapz(np.cumsum(err2[np.argsort(ae_t)]) / np.arange(1, n + 1), fracs))
        skill  = float((mse - auurc) / max(mse - au_orc, 1e-12))

        df_d = pd.DataFrame({"d": te_di, "y": y_t, "mu": mu_t})
        dw_r = [float(np.corrcoef(g["y"], g["mu"])[0, 1]) for _, g in df_d.groupby("d") if len(g) >= 5 and g["mu"].std() > 1e-12]

        q_glob = exact_q(np.abs(cal_y - mu_c), 0.10)
        cov_sp, aiw_sp = float((ae_t <= q_glob).mean()), float(2.0 * q_glob)
        e_cqr  = np.maximum(qlo_c - cal_y, cal_y - qhi_c)
        q_cqr  = exact_q(e_cqr, 0.10)
        lo_cqr, hi_cqr = qlo_t - q_cqr, qhi_t + q_cqr
        cov_cqr = float(((y_t >= lo_cqr) & (y_t <= hi_cqr)).mean())
        aiw_cqr = float(np.mean(hi_cqr - lo_cqr))
        cell_cov_cqr = float(np.mean([((y_t[te_ci == c] >= lo_cqr[te_ci == c]) & (y_t[te_ci == c] <= hi_cqr[te_ci == c])).mean() for c in np.unique(te_ci)]))

        c_val = float(np.quantile(tr_y, 0.20))
        sc_c, sc_t = c_val - mu_c, c_val - mu_t
        is_act = (y_t < c_val); n_c = len(cal_y)
        null_v = np.sort(sc_c[cal_y >= c_val])
        p_sel  = (1.0 + (len(null_v) - np.searchsorted(null_v, sc_t, side="left"))) / float(n_c + 1)
        null_r = np.sort((-sc_c)[cal_y < c_val])
        p_rem  = (1.0 + (len(null_r) - np.searchsorted(null_r, -sc_t, side="left"))) / float(n_c + 1)
        sel05 = bh_select(p_sel, 0.05); rem05 = bh_select(p_rem, 0.05) & (~sel05)
        sel10 = bh_select(p_sel, 0.10); rem10 = bh_select(p_rem, 0.10) & (~sel10)

        rec = {
            "fold": fold, "MSE": mse, "Pear_Glob": float(np.corrcoef(y_t, mu_t)[0, 1]),
            "Pear_DrugMed": float(np.median(dw_r)), "MSE@10%": mse10, "Red@10%": 100.0 * (mse - mse10) / mse,
            "AUURC": auurc, "RankSkill": skill, "MA": compute_ma(ae_t, s_t),
            "Split_Cov90": cov_sp, "Split_AIW": aiw_sp, "CQR_Cov90": cov_cqr, "CQR_CellCov90": cell_cov_cqr, "CQR_AIW": aiw_cqr,
            "CS_Clip_Pwr05": 100.0 * float((sel05 & is_act).sum()) / max(int(is_act.sum()), 1),
            "CS_Clip_FDP05": float((sel05 & ~is_act).sum()) / max(int(sel05.sum()), 1),
            "CS_Clip_Rem05": 100.0 * float(rem05.mean()), "CS_Clip_Indet05": 100.0 * float((~sel05 & ~rem05).mean()),
            "CS_Clip_Pwr10": 100.0 * float((sel10 & is_act).sum()) / max(int(is_act.sum()), 1),
            "CS_Clip_FDP10": float((sel10 & ~is_act).sum()) / max(int(sel10.sum()), 1),
        }
        lgb_records.append(rec)
        print(f"   -> [LightGBM F{fold}] MSE={mse:.4f} | DrugR={rec['Pear_DrugMed']:.4f} | MSE@10%={mse10:.4f} ({rec['Red@10%']:.1f}%) | "
              f"AUURC={auurc:.4f} | Skill={skill:.4f} | CQR_AIW={aiw_cqr:.4f} | CS_Pwr05={rec['CS_Clip_Pwr05']:.2f}%")

    df_lgb = pd.DataFrame(lgb_records).sort_values("fold")
    print("\n" + "="*110)
    print("LIGHTGBM 5-FOLD COLD-CELL GDSC FP128 SUMMARY (MEAN ± SD)")
    print("="*110)
    for c in ("MSE", "Pear_Glob", "Pear_DrugMed", "MSE@10%", "Red@10%", "AUURC", "RankSkill", "MA",
              "Split_Cov90", "Split_AIW", "CQR_Cov90", "CQR_CellCov90", "CQR_AIW",
              "CS_Clip_Pwr05", "CS_Clip_FDP05", "CS_Clip_Rem05", "CS_Clip_Indet05", "CS_Clip_Pwr10", "CS_Clip_FDP10"):
        print(f"  {c:16s} = {df_lgb[c].mean():.4f} ± {df_lgb[c].std():.4f}")

    # Exact 5-Fold Paired t-test: TabM (standard_d2 & decoupled_joint) vs. LightGBM on identical GDSC splits!
    gdsc_json = GDSC_OUT / "paper1_fp128_coldcell_complete_summary.json"
    if gdsc_json.exists():
        gdata = json.loads(gdsc_json.read_text())["records"]
        print("\n" + "="*110)
        print("EXACT 5-FOLD PAIRED t-TEST ON GDSC FP128: TabM (Ours) vs. LightGBM (EXACT SAME 5 FOLDS!)")
        print("="*110)
        for m in ("standard_d2", "decoupled_joint"):
            sub = pd.DataFrame([r for r in gdata if r["model"] == m]).sort_values("fold")
            aiw_m = np.array([r["cp"]["4_CellWeightedCP_Dunn2022"]["AIW"] for r in sorted([x for x in gdata if x["model"] == m], key=lambda x: x["fold"])])
            parts = []
            for col in ("MSE", "MSE@10%", "AUURC", "RankSkill", "MA"):
                a, b = sub[col].to_numpy(np.float64), df_lgb[col].to_numpy(np.float64)
                _, pv = scipy_stats.ttest_rel(a, b)
                parts.append(f"{col}: Δ={a.mean()-b.mean():+.4f} (p={pv:.4f})")
            _, pv_aiw = scipy_stats.ttest_rel(aiw_m, df_lgb["CQR_AIW"].to_numpy(np.float64))
            parts.append(f"AIW_vs_LGBM_CQR: Δ={aiw_m.mean()-df_lgb['CQR_AIW'].mean():+.4f} (p={pv_aiw:.4f})")
            print(f"  {m:16s} | " + " | ".join(parts))

    out_p = POL_OUT / "lightgbm_gdsc_5fold_summary.json"
    with open(out_p, "w") as f:
        json.dump(lgb_records, f, indent=2)
    print(f"\n✓ SAVED 5-FOLD LIGHTGBM SUMMARY TO: {out_p}")

def main():
    global DATA_ROOT, BASE_OUT_ROOT, GDSC_OUT, POL_OUT
    ap = argparse.ArgumentParser(description="5-Fold Cold-Cell GDSC LightGBM + LightGBM-CQR Baseline (Low-RAM)")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory containing LUDRP GDSC data")
    ap.add_argument("--out-dir", type=str, default=None, help="Root output directory")
    ap.add_argument("--colab", action="store_true", help="Mount Google Drive when running on Colab")
    args = ap.parse_args()
    DATA_ROOT, BASE_OUT_ROOT = resolve_roots(args.data_dir, args.out_dir, mount_colab=args.colab)
    GDSC_OUT = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
    POL_OUT  = GDSC_OUT / "final_polish_audit"
    POL_OUT.mkdir(parents=True, exist_ok=True)
    run_lgbm_resume()

if __name__ == "__main__":
    main()
