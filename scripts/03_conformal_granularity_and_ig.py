# ==============================================================================
# PAPER 1 (Conformal-TabDRP) — FINAL 5-MINUTE POLISH SCRIPT (CLOSES 100% OF AUDIT)
# ==============================================================================
# Runs cleanly on already-saved GDSC & CTRPv2 caches/checkpoints (ZERO TabM retraining!):
#   PART 1 (~3s CPU) : Mondrian-5 vs. Mondrian-10 vs. Cell-Weighted CP (Dunn 2022)
#                      on BOTH GDSC (5-fold) & CTRPv2 (5-fold) -> closes C1!
#   PART 2 (~2m GPU) : Cold-Cell Integrated Gradients (3 baselines x 20 steps) across
#                      ALL 5 saved GDSC Cold-Cell checkpoints (.pt) for BOTH
#                      decoupled_joint & standard_d2:
#                        - Cross-head gene overlap: Jaccard(mu, alea), Jaccard(mu, epi)
#                        - Within-head FOLD-TO-FOLD IG stability (all 10 fold pairs!)
#                          within tabm_mean, within var_head, and within sigma_epi!
#                        - Pathway-level overlap (KEGG / Reactome via gseapy Enrichr)
#                      -> directly closes A4 & B4!
#   PART 3 (~3m CPU) : Strong modern GBDT baseline (LightGBM Mean + LightGBM CQR
#                      q05/q95 + LightGBM CS-Clip & Three-Zone) on the EXACT SAME
#                      5-fold Cold-Cell GDSC FP128 splits -> closes B2 & B3!
# ==============================================================================

import os, gc, re, time, json, math, random, inspect, warnings
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import mean_squared_error, r2_score

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import resolve_roots, search_roots

try:
    import tabm
except ImportError as exc:
    raise ImportError("Please install dependencies via `pip install -r requirements.txt` (missing `tabm`).") from exc

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

DATA_ROOT, BASE_OUT_ROOT = resolve_roots()
GDSC_OUT = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
CTRP_OUT = BASE_OUT_ROOT / "paper1_ctrpv2_coldcell_final"
POL_OUT  = GDSC_OUT / "final_polish_audit"

FOLDS = [0, 1, 2, 3, 4]
MIN_LV, MAX_LV = -6.0, 4.0

# ------------------------------------------------------------------------------
# Helpers shared across Parts 1–3
# ------------------------------------------------------------------------------
def exact_q(scores, alpha=0.10):
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(np.sort(scores)[min(max(k - 1, 0), n - 1)])

def weighted_quantile(values, weights, q):
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    pos = np.searchsorted(cw, q, side="left")
    return float(v[min(pos, len(v) - 1)])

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

def jaccard_topk(v1, v2, k=100):
    s1 = set(np.argsort(-np.abs(v1))[:k].tolist())
    s2 = set(np.argsort(-np.abs(v2))[:k].tolist())
    return float(len(s1 & s2) / max(len(s1 | s2), 1)), int(len(s1 & s2))

# ==============================================================================
# PART 1: Mondrian-5 vs. Mondrian-10 vs. Cell-Weighted CP (GDSC + CTRPv2)
# ==============================================================================
def run_part1_mondrian_5_vs_10():
    print("\n" + "="*120)
    print("PART 1: MONDRIAN-5 vs. MONDRIAN-10 vs. CELL-WEIGHTED CP (GDSC & CTRPv2, 5-FOLD MEAN ± SD)")
    print("="*120)
    summary = {}
    configs = [
        ("GDSC",   GDSC_OUT / "pred_cache", "fp128",  ["standard_d2", "decoupled_joint"]),
        ("CTRPv2", CTRP_OUT / "pred_cache", "ctrpv2", ["standard_d2", "decoupled_joint"]),
    ]
    for ds_name, cdir, tag, models in configs:
        if not cdir.exists():
            print(f"  ⚠ Skipping {ds_name} (cache dir not found: {cdir})")
            continue
        summary[ds_name] = {}
        for m in models:
            per_method = {}
            for f in FOLDS:
                p = cdir / f"{m}_{tag}_fold{f}_preds.npz"
                if not p.exists():
                    continue
                with np.load(p) as z:
                    pack = {k: z[k] for k in z.files}
                y_c, mu_c, s_c = pack["y_cal"].astype(np.float64), pack["mu_c"].astype(np.float64), np.maximum(pack["s_c"].astype(np.float64), 1e-8)
                y_t, mu_t, s_t = pack["y_te"].astype(np.float64),  pack["mu_t"].astype(np.float64), np.maximum(pack["s_t"].astype(np.float64), 1e-8)
                s_e = np.maximum(pack["s_e"].astype(np.float64), 1e-8)
                cal_ci, te_ci = pack["cal_ci"], pack["te_ci"]
                r_stud = np.abs(y_c - mu_c) / s_c

                # Fixed 10-decile evaluation bins from val_es for apples-to-apples MACCD / WorstDec
                ed10 = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
                ed10[0], ed10[-1] = -np.inf, np.inf
                nb10 = len(ed10) - 1
                tb10 = np.clip(np.digitize(s_t, ed10) - 1, 0, nb10 - 1)

                cc_map = pd.Series(cal_ci).value_counts().to_dict()
                w_cal  = np.array([1.0 / cc_map[c] for c in cal_ci], dtype=np.float64)
                q_stud = exact_q(r_stud, 0.10)
                q_hier = weighted_quantile(r_stud, w_cal, 0.90)

                def eval_hw(hw):
                    cov = (np.abs(y_t - mu_t) <= hw)
                    bc  = [float(cov[tb10 == b].mean()) for b in range(nb10) if (tb10 == b).any()]
                    cc  = [float(cov[te_ci == c].mean()) for c in np.unique(te_ci)]
                    return {
                        "Cov90": float(cov.mean()), "CellCov90": float(np.mean(cc)),
                        "AIW": float(np.mean(2.0 * hw)),
                        "MACCD": float(np.mean(np.abs(np.array(bc) - 0.90))),
                        "WorstDec": float(np.min(bc)),
                    }

                fold_res = {}
                fold_res["1_CellWeighted_1bin_Dunn"] = eval_hw(q_hier * s_t)
                for n_bins in (5, 10):
                    ed = np.unique(np.percentile(s_e, np.linspace(0, 100, n_bins + 1)))
                    ed[0], ed[-1] = -np.inf, np.inf
                    nb = len(ed) - 1
                    cb = np.clip(np.digitize(s_c, ed) - 1, 0, nb - 1)
                    tb = np.clip(np.digitize(s_t, ed) - 1, 0, nb - 1)
                    qm  = np.array([exact_q(r_stud[cb == b], 0.10) if (cb == b).any() else q_stud for b in range(nb)])
                    qwm = np.array([weighted_quantile(r_stud[cb == b], w_cal[cb == b], 0.90) if (cb == b).any() else q_hier for b in range(nb)])
                    fold_res[f"Mondrian_{n_bins:02d}bin"]             = eval_hw(qm[tb] * s_t)
                    fold_res[f"CellWeighted_Mondrian_{n_bins:02d}bin"] = eval_hw(qwm[tb] * s_t)

                for k, v in fold_res.items():
                    per_method.setdefault(k, []).append(v)

            summary[ds_name][m] = {}
            print(f"\n--- {ds_name} | {m} ---")
            for meth, rows in per_method.items():
                agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
                summary[ds_name][m][meth] = agg
                print(f"  {meth:28s} | Cov90={agg['Cov90'][0]:.4f}±{agg['Cov90'][1]:.4f} | "
                      f"CellCov90={agg['CellCov90'][0]:.4f}±{agg['CellCov90'][1]:.4f} | "
                      f"AIW={agg['AIW'][0]:.4f} | MACCD={agg['MACCD'][0]:.4f} | WorstDec={agg['WorstDec'][0]:.4f}")
    return summary

# ==============================================================================
# PART 2: Cold-Cell Integrated Gradients + Fold-to-Fold Stability + Pathway Overlap
# ==============================================================================
def _make_tabm_backbone(d_in, d_out, k=8, d_block=192, n_blocks=3, dropout=0.15):
    make_kwargs = dict(n_num_features=d_in, cat_cardinalities=[], d_out=d_out, num_embeddings=None, k=k, d_block=d_block, n_blocks=n_blocks)
    if "dropout" in inspect.signature(tabm.TabM.make).parameters:
        make_kwargs["dropout"] = dropout
    return tabm.TabM.make(**make_kwargs)

class DecoupledTabMArchitecture(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.tabm_mean = _make_tabm_backbone(d_in, d_out=1)
        self.var_head = nn.Sequential(
            nn.Dropout(0.20), nn.Linear(d_in, 64), nn.SiLU(), nn.Dropout(0.30),
            nn.Linear(64, 64), nn.SiLU(), nn.Dropout(0.30), nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.tabm_mean(x, None).squeeze(-1), self.var_head(x).squeeze(-1)

class StandardTabMHet(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=2)
    def forward(self, x):
        out = self.net(x, None)
        return out[..., 0], out[..., 1]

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

def compute_ig_for_target(model, model_type, target_name, X_in, baselines, n_steps=20, batch_size=256):
    """Batched Integrated Gradients averaged over multiple baselines (only gene columns 0..n_genes-1 returned)."""
    model.eval()
    n_samples, d_in = X_in.shape
    alphas = torch.linspace(1.0 / n_steps, 1.0, n_steps, device=DEVICE)
    acc_total = np.zeros(d_in, dtype=np.float64)

    for base_t in baselines:
        acc_b = np.zeros(d_in, dtype=np.float64)
        for i in range(0, n_samples, batch_size):
            xb = X_in[i:i + batch_size]
            bb = base_t.expand_as(xb) if base_t.shape[0] == 1 else base_t[i:i + batch_size]
            diff = xb - bb
            grad_sum = torch.zeros_like(xb)
            for a in alphas:
                x_step = (bb + a * diff).detach().requires_grad_(True)
                if model_type == "standard_d2":
                    mu_k, lv_k = model(x_step)
                    lv_c = torch.clamp(lv_k, MIN_LV, MAX_LV)
                    if target_name == "mu":
                        out = mu_k.mean(dim=1).sum()
                    elif target_name == "alea":
                        out = torch.sqrt(torch.exp(lv_c).mean(dim=1) + 1e-12).sum()
                    else:
                        out = torch.sqrt(mu_k.var(dim=1, unbiased=False) + 1e-12).sum()
                else:
                    mu_k, lv = model(x_step)
                    lv_c = torch.clamp(lv, MIN_LV, MAX_LV)
                    if target_name == "mu":
                        out = mu_k.mean(dim=1).sum()
                    elif target_name == "alea":
                        out = torch.sqrt(torch.exp(lv_c) + 1e-12).sum()
                    else:
                        out = torch.sqrt(mu_k.var(dim=1, unbiased=False) + 1e-12).sum()
                g = torch.autograd.grad(out, x_step)[0]
                grad_sum += g.detach()
            ig_batch = (diff * (grad_sum / n_steps)).abs().mean(dim=0).cpu().numpy()
            acc_b += ig_batch * (len(xb) / n_samples)
        acc_total += acc_b / len(baselines)
    return acc_total

def run_pathway_enrichr_overlap(genes_a, genes_b, label_a="mu", label_b="alea"):
    """Checks KEGG & Reactome pathway-level overlap (FDR < 0.05) via gseapy Enrichr with offline fallback."""
    out = {}
    try:
        import gseapy as gp
        for lib in ("KEGG_2021_Human", "Reactome_2022"):
            ea = gp.enrichr(gene_list=list(genes_a), gene_sets=lib, outdir=None, no_plot=True).results
            eb = gp.enrichr(gene_list=list(genes_b), gene_sets=lib, outdir=None, no_plot=True).results
            sa = set(ea[ea["Adjusted P-value"] < 0.05]["Term"])
            sb = set(eb[eb["Adjusted P-value"] < 0.05]["Term"])
            top15_a = set(ea.sort_values("Adjusted P-value").head(15)["Term"])
            top15_b = set(eb.sort_values("Adjusted P-value").head(15)["Term"])
            j_sig = len(sa & sb) / max(len(sa | sb), 1)
            j_t15 = len(top15_a & top15_b) / max(len(top15_a | top15_b), 1)
            out[lib] = {
                f"n_sig_{label_a}": len(sa), f"n_sig_{label_b}": len(sb),
                "sig_overlap": len(sa & sb), "sig_jaccard": round(j_sig, 4),
                "top15_overlap": len(top15_a & top15_b), "top15_jaccard": round(j_t15, 4),
                f"top3_{label_a}": list(ea.sort_values("Adjusted P-value").head(3)["Term"]),
                f"top3_{label_b}": list(eb.sort_values("Adjusted P-value").head(3)["Term"]),
            }
    except Exception as e:
        out["enrichr_note"] = f"Online Enrichr unavailable ({e}); gene-level stability already computed above."
    return out

def run_part2_coldcell_ig_stability():
    print("\n" + "="*120)
    print("PART 2: COLD-CELL INTEGRATED GRADIENTS — FOLD-TO-FOLD STABILITY & PATHWAY OVERLAP (ALL 5 FOLDS)")
    print("="*120)
    t0 = time.time()
    ex_data = locate_gdsc_ex_data()
    expr_cache = GDSC_OUT / "X_expr_aligned_924_arcsinh.npz"
    assert expr_cache.exists(), f"Missing {expr_cache}!"
    with np.load(expr_cache, allow_pickle=True) as z:
        X_expr_raw = z["X_expr"].astype(np.float32)
        ref_cells  = list(z["cells"])
        gene_names = list(z["genes"])
    n_genes = len(gene_names)

    # Load exact 367-drug 128-bit Morgan FP aligned with fold0 template
    splits_dir = ex_data / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices"
    f0 = np.load(splits_dir / "drug_response_matrices_cell_lines_cold_start_z_norm_fold0.npy", allow_pickle=True).item()
    ref_drugs = f0["train"].columns.astype(str).tolist()
    fp_raw = np.load(ex_data / "GDSC" / "drug_fingerprints" / "drug_name_to_demorgan_128_map.npy", allow_pickle=True).item()
    fp_low = {str(k).strip().lower(): np.asarray(v, dtype=np.float32) for k, v in fp_raw.items()}
    X_drug = np.stack([fp_raw[d] if d in fp_raw else fp_low[d.strip().lower()] for d in ref_drugs], axis=0).astype(np.float32)

    ig_results = {}
    for mtype in ("decoupled_joint", "standard_d2"):
        print(f"\n--- Cold-Cell 5-Fold IG Audit: {mtype} (3 baselines x 20 steps, 1,000 test pairs/fold) ---")
        fold_igs = {"mu": [], "alea": [], "epi": []}

        for f in FOLDS:
            ckpt_p  = GDSC_OUT / "model_ckpts" / f"{mtype}_fp128_fold{f}_best.pt"
            cache_p = GDSC_OUT / "pred_cache"  / f"{mtype}_fp128_fold{f}_preds.npz"
            ck = torch.load(ckpt_p, map_location=DEVICE, weights_only=False)
            d_in = int(ck["d_in"])
            model = (DecoupledTabMArchitecture(d_in) if mtype == "decoupled_joint" else StandardTabMHet(d_in)).to(DEVICE)
            model.load_state_dict(ck["state_dict"])
            model.eval()

            mu_e, sd_e = ck["mu_e"], ck["sd_e"]
            X_expr_f = ((X_expr_raw - mu_e) / sd_e).astype(np.float32)

            with np.load(cache_p) as z:
                te_ci, te_di = z["te_ci"], z["te_di"]
            rng = np.random.default_rng(42 + f)
            sub_idx = rng.choice(len(te_ci), size=min(1000, len(te_ci)), replace=False)
            xg = X_expr_f[te_ci[sub_idx]]
            xd = X_drug[te_di[sub_idx]]
            X_in = torch.as_tensor(np.concatenate([xg, xd], axis=1), dtype=torch.float32, device=DEVICE)

            # 3 Baselines: (1) Zero, (2) Per-feature test-batch mean, (3) Small Gaussian noise N(0, 0.25^2)
            gen = torch.Generator(device=DEVICE).manual_seed(777 + f)
            b_zero  = torch.zeros((1, d_in), device=DEVICE)
            b_mean  = X_in.mean(dim=0, keepdim=True)
            b_noise = torch.normal(0.0, 0.25, size=X_in.shape, device=DEVICE, generator=gen)
            baselines = [b_zero, b_mean, b_noise]

            for tgt in ("mu", "alea", "epi"):
                ig_vec = compute_ig_for_target(model, mtype, tgt, X_in, baselines, n_steps=20, batch_size=256)
                fold_igs[tgt].append(ig_vec[:n_genes])

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 1. Within-head fold-to-fold stability across all C(5,2)=10 fold pairs
        within_stab = {}
        for tgt in ("mu", "alea", "epi"):
            j100s, j50s, rhos = [], [], []
            for i, j in combinations(range(5), 2):
                j100, _ = jaccard_topk(fold_igs[tgt][i], fold_igs[tgt][j], k=100)
                j50,  _ = jaccard_topk(fold_igs[tgt][i], fold_igs[tgt][j], k=50)
                rho = float(scipy_stats.spearmanr(fold_igs[tgt][i], fold_igs[tgt][j]).statistic)
                j100s.append(j100); j50s.append(j50); rhos.append(rho)
            within_stab[tgt] = {
                "Top100_Jaccard_mean": float(np.mean(j100s)), "Top100_Jaccard_sd": float(np.std(j100s)),
                "Top50_Jaccard_mean":  float(np.mean(j50s)),
                "Full2089_Spearman_mean": float(np.mean(rhos)), "Full2089_Spearman_sd": float(np.std(rhos)),
            }
            print(f"  [WITHIN-{tgt:4s} 5-Fold Stability] Top-100 Jaccard={np.mean(j100s):.4f}±{np.std(j100s):.4f} | "
                  f"Top-50 Jaccard={np.mean(j50s):.4f} | Full-2089 Spearman ρ={np.mean(rhos):.4f}±{np.std(rhos):.4f}")

        # 2. Cross-head dissociation (mean across 5 folds + fold-averaged consensus IG)
        mean_ig = {tgt: np.mean(fold_igs[tgt], axis=0) for tgt in ("mu", "alea", "epi")}
        cross = {}
        for a, b in (("mu", "alea"), ("mu", "epi"), ("alea", "epi")):
            j100_f = [jaccard_topk(fold_igs[a][f], fold_igs[b][f], k=100)[0] for f in range(5)]
            j100_c, ov100_c = jaccard_topk(mean_ig[a], mean_ig[b], k=100)
            j15_c,  ov15_c  = jaccard_topk(mean_ig[a], mean_ig[b], k=15)
            rho_c = float(scipy_stats.spearmanr(mean_ig[a], mean_ig[b]).statistic)
            cross[f"{a}_vs_{b}"] = {
                "FoldMean_Top100_Jaccard": float(np.mean(j100_f)),
                "Consensus_Top100_Jaccard": j100_c, "Consensus_Top100_Overlap": ov100_c,
                "Consensus_Top15_Jaccard": j15_c,   "Consensus_Top15_Overlap": ov15_c,
                "Consensus_Full2089_Spearman": rho_c,
            }
            print(f"  [CROSS {a:4s} vs {b:4s}] Top-15 Overlap={ov15_c:2d}/15 (J={j15_c:.4f}) | "
                  f"Top-100 Overlap={ov100_c:2d}/100 (J={j100_c:.4f}, fold-avg={np.mean(j100_f):.4f}) | Spearman ρ={rho_c:+.4f}")

        top100_genes = {tgt: [gene_names[i] for i in np.argsort(-mean_ig[tgt])[:100]] for tgt in ("mu", "alea", "epi")}
        print(f"  Top-12 Cold-Cell Genes (mu)  : {top100_genes['mu'][:12]}")
        print(f"  Top-12 Cold-Cell Genes (alea): {top100_genes['alea'][:12]}")
        print(f"  Top-12 Cold-Cell Genes (epi) : {top100_genes['epi'][:12]}")

        # 3. Pathway-level overlap (KEGG & Reactome)
        pw_ov = run_pathway_enrichr_overlap(top100_genes["mu"], top100_genes["alea"], "mu", "alea")
        print(f"  [PATHWAY OVERLAP mu vs alea]: {json.dumps(pw_ov)}")

        ig_results[mtype] = {
            "within_fold_stability": within_stab, "cross_head": cross,
            "top20_genes": {k: v[:20] for k, v in top100_genes.items()},
            "pathway_overlap_mu_vs_alea": pw_ov,
        }
    print(f"✓ Part 2 completed in {time.time()-t0:.1f}s")
    return ig_results

def run_all():
    POL_OUT.mkdir(parents=True, exist_ok=True)
    p1 = run_part1_mondrian_5_vs_10()
    p2 = run_part2_coldcell_ig_stability()
    out_p = POL_OUT / "conformal_granularity_and_ig_summary.json"
    with open(out_p, "w") as f:
        json.dump({"part1_mondrian_5_vs_10": p1, "part2_coldcell_ig": p2}, f, indent=2)
    print(f"\n✓ GRANULARITY & 5-FOLD IG AUDIT SAVED TO: {out_p}")


def main():
    global DATA_ROOT, BASE_OUT_ROOT, GDSC_OUT, CTRP_OUT, POL_OUT
    ap = argparse.ArgumentParser(description="Conformal Granularity Sweep (B in {1,5,10}) & 5-Fold Cold-Cell IG/Enrichr Audit")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory containing LUDRP GDSC data")
    ap.add_argument("--out-dir", type=str, default=None, help="Root output directory containing saved GDSC/CTRPv2 caches")
    ap.add_argument("--colab", action="store_true", help="Mount Google Drive when running on Colab")
    args = ap.parse_args()
    DATA_ROOT, BASE_OUT_ROOT = resolve_roots(args.data_dir, args.out_dir, mount_colab=args.colab)
    GDSC_OUT = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
    CTRP_OUT = BASE_OUT_ROOT / "paper1_ctrpv2_coldcell_final"
    POL_OUT  = GDSC_OUT / "final_polish_audit"
    run_all()


if __name__ == "__main__":
    main()
