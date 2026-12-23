# ==============================================================================
# PAPER 1 (Conformal-TabDRP) — 100% COLD-CELL ENSEMBLE-SIZE (K) SENSITIVITY AUDIT
# Exact 5-Fold Cold-Cell GDSC FP128 (2,089 genes + 128-bit FP = 2,217)
# ==============================================================================
# Sweeps K in {4, 8, 16, 32} at fixed d_block=192, n_blocks=3, dropout=0.15 for:
#   1. TabM-DRP       (standard_d2)
#   2. Decoupled-TabM (decoupled_joint)
# Key design guarantees:
#   - BIT-FOR-BIT identical splits, val_es/val_cal partition, seeds & scaler as
#     Paper1_Final_FP128_ColdCell_Benchmark.py (ZERO Warm-Start, ZERO leakage!)
#   - Automatically REUSES already-cached K=8 5-fold predictions in 0.1s!
#   - Saves every (model, K, fold) cache on Google Drive immediately after finishing
#   - Evaluates MSE, MSE@10%, RankSkill, MA, Cell-Weighted CP (Cov90, AIW, MACCD,
#     WorstDec), OOD LUDRP-50 & DrugFlip-25 (AUROC_epi, AUROC_alea, WR), runtime,
#     peak VRAM, AND exact 5-fold paired t-tests vs. K=8!
# ==============================================================================

import os, gc, re, time, json, math, random, inspect, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import mean_squared_error, roc_auc_score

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
BASE_OUT  = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
K8_CACHE  = BASE_OUT / "pred_cache"
KS_OUT    = BASE_OUT / "k_sensitivity_coldcell"
KS_CACHE  = KS_OUT / "pred_cache"

# Exact Locked Constants (100% identical to Paper1_Final_FP128_ColdCell_Benchmark.py)
FOLDS            = [0, 1, 2, 3, 4]
KS               = [4, 8, 16, 32]
MODELS           = ["standard_d2", "decoupled_joint"]
FP_BITS          = 128
D_BLOCK          = 192
N_BLOCKS         = 3
BACKBONE_DROPOUT = 0.15
VAR_HID          = 64
VAR_IN_DROPOUT   = 0.20
VAR_HID_DROPOUT  = 0.30
LR               = 5e-4
WD_MEAN          = 1e-3
WD_VAR           = 2e-2
MIN_LV, MAX_LV   = -6.0, 4.0
BATCH_SIZE       = 512
EVAL_BATCH_SIZE  = 4096
MAX_EPOCHS       = 80
MIN_EPOCHS       = 12
PATIENCE         = 15
GRAD_CLIP        = 1.0
ES_CELL_FRAC     = 0.50
SEED_BASE        = 42
USE_ARCSINH      = True


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 3)


def norm_cell_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def clean_cosmic_id(val) -> str:
    s = str(val).strip().replace(",", "")
    if not s or s.lower() == "nan":
        return ""
    m = re.match(r"^(\d+)(?:\.0+)?$", s)
    return m.group(1) if m else ""


def locate_examples_data():
    for root in search_roots(DATA_ROOT):
        for rel in (
            Path("examples/data"),
            Path("ludrp_data/examples/data"),
            Path("ludrp_zenodo_data/examples/data"),
            Path("TabM_DRP_Official/ludrp_zenodo_data/examples/data"),
        ):
            c = root / rel
            if (c / "GDSC" / "Cell_line_RMA_proc_basalExp.txt").exists():
                return c
        for p in root.rglob("Cell_line_RMA_proc_basalExp.txt"):
            return p.parent.parent
    raise FileNotFoundError("Could not locate GDSC examples/data. Run 01_gdsc_coldcell_benchmark.py first.")


def load_fold_dict(splits_dir: Path, fold_idx: int):
    p = splits_dir / f"drug_response_matrices_cell_lines_cold_start_z_norm_fold{fold_idx}.npy"
    if not p.exists():
        p = next(splits_dir.parent.parent.rglob(f"*cell_lines_cold_start_z_norm_fold{fold_idx}.npy"))
    raw = np.load(p, allow_pickle=True)
    return raw.item() if (isinstance(raw, np.ndarray) and raw.ndim == 0) else raw


def get_val_df(fd: dict):
    return fd["validation"] if "validation" in fd else fd["val"]


def load_gene_expression(ex_data: Path, ref_cells: list):
    tag = "arcsinh" if USE_ARCSINH else "raw"
    aligned_cache = BASE_OUT / f"X_expr_aligned_924_{tag}.npz"
    if aligned_cache.exists():
        with np.load(aligned_cache, allow_pickle=True) as z:
            if list(z["cells"]) == ref_cells:
                X_out = z["X_expr"].astype(np.float32)
                print(f"⚡ Loaded cached aligned GDSC gene expression: {X_out.shape}")
                return X_out
    # Fallback parse if cache not present
    gdsc_dir = ex_data / "GDSC"
    gene_path = ex_data / "gene_list_paccmann_network_prop.txt"
    if not gene_path.exists():
        gene_path = next(ex_data.rglob("gene_list_paccmann_network_prop.txt"))
    gene_list = [ln.strip() for ln in gene_path.read_text().splitlines() if ln.strip()]
    rma = pd.read_csv(gdsc_dir / "Cell_line_RMA_proc_basalExp.txt", sep="\t", low_memory=False)
    gcol = rma.columns[0]
    rma[gcol] = rma[gcol].astype(str).str.strip()
    rma = rma[rma[gcol].isin(set(gene_list))].drop_duplicates(subset=[gcol]).set_index(gcol)
    data_cols, col_to_cid = [], {}
    for c in rma.columns:
        m = re.match(r"^DATA\.(\d+)", str(c).strip())
        if m:
            data_cols.append(c); col_to_cid[c] = m.group(1)
    rma = rma[data_cols].T.astype(np.float32)
    rma_cids = set(col_to_cid.values())
    ref_norm_set = {norm_cell_name(c) for c in ref_cells}
    best_cfg = None
    for det_name in ("Cell_Lines_Details.csv", "Cell_Lines_Details_with_origin_information.csv"):
        det_p = gdsc_dir / det_name
        if not det_p.exists(): continue
        det = pd.read_csv(det_p)
        valid_cols = [c for c in det.columns if not str(c).lower().startswith("unnamed")]
        best_n_hit, best_name_col = max(((len({norm_cell_name(v) for v in det[c].dropna().astype(str).str.strip()} & ref_norm_set), c) for c in valid_cols), key=lambda x: x[0])
        best_i_hit, best_id_col   = max(((len({clean_cosmic_id(v) for v in det[c].dropna().astype(str).str.strip() if clean_cosmic_id(v)} & rma_cids), c) for c in valid_cols), key=lambda x: x[0])
        if best_cfg is None or (best_n_hit + best_i_hit) > best_cfg[0]:
            best_cfg = (best_n_hit + best_i_hit, det, best_id_col, best_name_col)
    _, det, id_col, name_col = best_cfg
    cosmic_to_name = {clean_cosmic_id(r[id_col]): str(r[name_col]).strip() for _, r in det[[id_col, name_col]].dropna().iterrows() if clean_cosmic_id(r[id_col])}
    rma.index = [cosmic_to_name.get(col_to_cid[c], f"UNMAPPED_{c}") for c in rma.index]
    rma = rma[~rma.index.str.startswith("UNMAPPED_")].groupby(level=0).mean()
    rma = rma.fillna(rma.median(axis=0)).fillna(0.0)
    ordered_genes = [g for g in gene_list if g in rma.columns]
    rma = rma[ordered_genes]
    norm_to_idx = {norm_cell_name(idx): idx for idx in rma.index}
    X_out = np.zeros((len(ref_cells), rma.shape[1]), dtype=np.float32)
    miss = []
    for i, c in enumerate(ref_cells):
        if c in rma.index: X_out[i] = rma.loc[c].to_numpy(np.float32)
        elif norm_cell_name(c) in norm_to_idx: X_out[i] = rma.loc[norm_to_idx[norm_cell_name(c)]].to_numpy(np.float32)
        else: miss.append(c)
    if miss:
        ms = set(miss)
        cm = X_out[[i for i, c in enumerate(ref_cells) if c not in ms]].mean(axis=0)
        for i, c in enumerate(ref_cells):
            if c in ms: X_out[i] = cm
    if USE_ARCSINH:
        X_out = np.arcsinh(X_out).astype(np.float32)
    np.savez_compressed(aligned_cache, X_expr=X_out, cells=np.array(ref_cells), genes=np.array(ordered_genes))
    return X_out


def load_drug_fingerprints(ex_data: Path, ref_drugs: list):
    fp_path = ex_data / "GDSC" / "drug_fingerprints" / f"drug_name_to_demorgan_{FP_BITS}_map.npy"
    fp_raw = np.load(fp_path, allow_pickle=True).item()
    fp_low = {str(k).strip().lower(): np.asarray(v, dtype=np.float32) for k, v in fp_raw.items()}
    d_drug = len(next(iter(fp_low.values())))
    X_drug = np.zeros((len(ref_drugs), d_drug), dtype=np.float32)
    for j, dname in enumerate(ref_drugs):
        if dname in fp_raw: X_drug[j] = np.asarray(fp_raw[dname], dtype=np.float32)
        elif dname.strip().lower() in fp_low: X_drug[j] = fp_low[dname.strip().lower()]
    return X_drug


def extract_triplets(df_mat: pd.DataFrame, cell_to_idx: dict, drug_to_idx: dict):
    df_a = df_mat.copy()
    df_a.index = df_a.index.astype(str)
    df_a.columns = df_a.columns.astype(str)
    vals = df_a.to_numpy(dtype=np.float32)
    r_local, c_local = np.where(np.isfinite(vals))
    ci = np.array([cell_to_idx[df_a.index[r]] for r in r_local], dtype=np.int64)
    di = np.array([drug_to_idx[df_a.columns[c]] for c in c_local], dtype=np.int64)
    y  = vals[r_local, c_local].astype(np.float32)
    return ci, di, y


# ------------------------------------------------------------------------------
# Exact TabM Models parameterized by K
# ------------------------------------------------------------------------------
def _make_tabm_backbone(d_in, d_out, k):
    make_kwargs = dict(
        n_num_features=d_in, cat_cardinalities=[], d_out=d_out,
        num_embeddings=None, k=k, d_block=D_BLOCK, n_blocks=N_BLOCKS,
    )
    if "dropout" in inspect.signature(tabm.TabM.make).parameters:
        make_kwargs["dropout"] = BACKBONE_DROPOUT
    return tabm.TabM.make(**make_kwargs)


class StandardTabMHet(nn.Module):
    def __init__(self, d_in, k):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=2, k=k)

    def forward(self, x):
        out = self.net(x, None)
        return out[..., 0], out[..., 1]


class DecoupledTabMArchitecture(nn.Module):
    def __init__(self, d_in, k):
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


def make_opt(model):
    bb, vh, nd = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        is_w  = name.endswith(".weight")
        is_ad = ("adapter" in name) or name.endswith(".r") or name.endswith(".s")
        if is_w and ("var_head." in name): vh.append(p)
        elif is_w and (not is_ad) and ("backbone.blocks." in name): bb.append(p)
        else: nd.append(p)
    groups = []
    if bb: groups.append({"params": bb, "weight_decay": WD_MEAN})
    if vh: groups.append({"params": vh, "weight_decay": WD_VAR})
    if nd: groups.append({"params": nd, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=LR)


def cpu_sd(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


@torch.inference_mode()
def predict_pairs(model, model_type, X_cell_t, X_drug_t, ci_np, di_np, noise_mode=None, noise_level=0.0):
    model.eval()
    n = len(ci_np)
    gen = torch.Generator(device=DEVICE).manual_seed(12345)
    outs = []
    # Smaller eval batch at K=32 to keep peak VRAM comfortably low on T4
    eb = EVAL_BATCH_SIZE if noise_mode is None else 2048
    for i in range(0, n, eb):
        ci_b = torch.as_tensor(ci_np[i:i + eb], dtype=torch.long, device=DEVICE)
        di_b = torch.as_tensor(di_np[i:i + eb], dtype=torch.long, device=DEVICE)
        xg, xd = X_cell_t[ci_b].clone(), X_drug_t[di_b].clone()
        if noise_mode == "ludrp_signed" and noise_level > 0:
            xb = torch.cat([xg, xd], dim=1)
            signs = torch.where(torch.rand(xb.shape, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
            mags  = torch.normal(mean=noise_level, std=1e-4, size=xb.shape, device=DEVICE, generator=gen)
            xb = xb + signs * mags
        elif noise_mode == "drugflip25":
            flip_mask = torch.rand(xd.shape, device=DEVICE, generator=gen) < 0.25
            xd = torch.where(flip_mask, 1.0 - xd, xd)
            xb = torch.cat([xg, xd], dim=1)
        else:
            xb = torch.cat([xg, xd], dim=1)

        if model_type == "standard_d2":
            mu_k, lv_k = model(xb)
            lv_c = torch.clamp(lv_k, MIN_LV, MAX_LV)
            mu_b = mu_k.mean(dim=1).float().cpu().numpy()
            s_ep = mu_k.std(dim=1, unbiased=False).float().cpu().numpy()
            s_al = torch.sqrt(torch.exp(lv_c).mean(dim=1)).float().cpu().numpy()
        else:
            mu_k, lv = model(xb)
            lv_c = torch.clamp(lv, MIN_LV, MAX_LV)
            mu_b = mu_k.mean(dim=1).float().cpu().numpy()
            s_ep = mu_k.std(dim=1, unbiased=False).float().cpu().numpy()
            s_al = torch.sqrt(torch.exp(lv_c)).float().cpu().numpy()
        outs.append(np.stack([mu_b, s_ep, s_al], axis=1))
    arr = np.concatenate(outs, axis=0)
    mu_b, s_ep, s_al = arr[:, 0], arr[:, 1], arr[:, 2]
    s_tot = np.maximum(np.sqrt(s_ep**2 + s_al**2), 1e-8)
    return {"mu": mu_b, "s_epi": s_ep, "s_alea": s_al, "s_tot": s_tot}


def train_or_load_fold_k(model_type, k_ens, fold, fpack, X_expr_raw, X_drug_t):
    # Reuse ALREADY-COMPUTED K=8 exact cache from Paper1_Final_FP128_ColdCell_Benchmark.py!
    if k_ens == 8:
        p8 = K8_CACHE / f"{model_type}_fp{FP_BITS}_fold{fold}_preds.npz"
        if p8.exists():
            with np.load(p8) as z:
                res = {k: z[k] for k in z.files}
            print(f"  ⚡ [{model_type:15s} | K={k_ens:2d} | F{fold}] Reused locked K=8 cache (MSE={mean_squared_error(res['y_te'], res['mu_t']):.4f})")
            return res

    cache_path = KS_CACHE / f"{model_type}_K{k_ens}_fp{FP_BITS}_fold{fold}_preds.npz"
    if cache_path.exists():
        with np.load(cache_path) as z:
            res = {k: z[k] for k in z.files}
        print(f"  ⚡ [{model_type:15s} | K={k_ens:2d} | F{fold}] Loaded K-sweep cache (MSE={mean_squared_error(res['y_te'], res['mu_t']):.4f})")
        return res

    seed_everything(SEED_BASE + 100 * fold)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
    t0 = time.time()

    tr_ci, tr_di, tr_y    = fpack["tr_ci"],  fpack["tr_di"],  fpack["tr_y"]
    es_ci, es_di, es_y    = fpack["es_ci"],  fpack["es_di"],  fpack["es_y"]
    cal_ci, cal_di, cal_y = fpack["cal_ci"], fpack["cal_di"], fpack["cal_y"]
    te_ci, te_di, te_y    = fpack["te_ci"],  fpack["te_di"],  fpack["te_y"]

    tr_cell_idx = np.array(sorted(set(tr_ci.tolist())), dtype=np.int64)
    mu_e = X_expr_raw[tr_cell_idx].mean(axis=0, keepdims=True)
    sd_e = X_expr_raw[tr_cell_idx].std(axis=0, keepdims=True)
    sd_e[sd_e < 1e-6] = 1.0
    X_expr_f = ((X_expr_raw - mu_e) / sd_e).astype(np.float32)
    X_cell_t = torch.as_tensor(X_expr_f, dtype=torch.float32, device=DEVICE)
    d_in     = X_expr_f.shape[1] + X_drug_t.shape[1]

    model = StandardTabMHet(d_in, k_ens).to(DEVICE) if model_type == "standard_d2" else DecoupledTabMArchitecture(d_in, k_ens).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt   = make_opt(model)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS, eta_min=1e-5)

    tr_ci_t = torch.as_tensor(tr_ci, dtype=torch.long,    device=DEVICE)
    tr_di_t = torch.as_tensor(tr_di, dtype=torch.long,    device=DEVICE)
    tr_y_t  = torch.as_tensor(tr_y,  dtype=torch.float32, device=DEVICE)
    n_tr    = len(tr_y)

    best_m_loss, best_v_loss = float("inf"), float("inf")
    ep_m, ep_v, pat = 0, 2, 0
    best_m_sd = cpu_sd(model.tabm_mean if hasattr(model, "tabm_mean") else model)
    best_v_sd = cpu_sd(model.var_head) if hasattr(model, "var_head") else None

    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            xb  = torch.cat([X_cell_t[tr_ci_t[idx]], X_drug_t[tr_di_t[idx]]], dim=1)
            yb  = tr_y_t[idx]
            opt.zero_grad(set_to_none=True)
            if model_type == "standard_d2":
                mu_k, lv_k = model(xb)
                lv_c = torch.clamp(lv_k, MIN_LV, MAX_LV)
                loss = 0.5 * (lv_c + torch.exp(-lv_c) * (yb.unsqueeze(1) - mu_k).pow(2)).mean()
            else:
                mu_k, lv = model(xb)
                lv_c = torch.clamp(lv, MIN_LV, MAX_LV).unsqueeze(1)
                loss = 0.5 * (lv_c + torch.exp(-lv_c) * (yb.unsqueeze(1) - mu_k).pow(2)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        sched.step()

        es_p = predict_pairs(model, model_type, X_cell_t, X_drug_t, es_ci, es_di)
        v_m   = float(mean_squared_error(es_y, es_p["mu"]))
        v_var = np.maximum(es_p["s_tot"] ** 2, 1e-8)
        v_v   = float(0.5 * np.mean(((es_y - es_p["mu"]) ** 2) / v_var + np.log(v_var)))
        if v_m < best_m_loss - 1e-5:
            best_m_loss, ep_m, pat = v_m, ep, 0
            best_m_sd = cpu_sd(model.tabm_mean if hasattr(model, "tabm_mean") else model)
        else:
            pat += 1
        if hasattr(model, "var_head") and ep >= 2 and v_v < best_v_loss - 1e-5:
            best_v_loss, ep_v = v_v, ep
            best_v_sd = cpu_sd(model.var_head)
        if ep >= MIN_EPOCHS and pat >= PATIENCE:
            break

    if hasattr(model, "tabm_mean"):
        model.tabm_mean.load_state_dict(best_m_sd)
        model.var_head.load_state_dict(best_v_sd)
    else:
        model.load_state_dict(best_m_sd)

    train_sec = time.time() - t0
    peak_mb   = float(torch.cuda.max_memory_allocated(DEVICE) / (1024**2)) if torch.cuda.is_available() else 0.0

    es_out  = predict_pairs(model, model_type, X_cell_t, X_drug_t, es_ci,  es_di)
    cal_out = predict_pairs(model, model_type, X_cell_t, X_drug_t, cal_ci, cal_di)
    te_out  = predict_pairs(model, model_type, X_cell_t, X_drug_t, te_ci,  te_di)
    o_lud50 = predict_pairs(model, model_type, X_cell_t, X_drug_t, te_ci,  te_di, noise_mode="ludrp_signed", noise_level=0.50)
    o_flip  = predict_pairs(model, model_type, X_cell_t, X_drug_t, te_ci,  te_di, noise_mode="drugflip25",   noise_level=0.25)

    pack = {
        "y_es": es_y.astype(np.float32), "y_cal": cal_y.astype(np.float32), "y_te": te_y.astype(np.float32),
        "es_ci": es_ci.astype(np.int32), "cal_ci": cal_ci.astype(np.int32),
        "te_ci": te_ci.astype(np.int32), "te_di": te_di.astype(np.int32),
        "mu_e": es_out["mu"].astype(np.float32), "s_e": es_out["s_tot"].astype(np.float32),
        "mu_c": cal_out["mu"].astype(np.float32), "s_c": cal_out["s_tot"].astype(np.float32),
        "mu_t": te_out["mu"].astype(np.float32),  "s_t": te_out["s_tot"].astype(np.float32),
        "epi_t": te_out["s_epi"].astype(np.float32), "alea_t": te_out["s_alea"].astype(np.float32),
        "ood_ludrp50_epi": o_lud50["s_epi"].astype(np.float32), "ood_ludrp50_alea": o_lud50["s_alea"].astype(np.float32),
        "ood_flip25_epi":  o_flip["s_epi"].astype(np.float32),  "ood_flip25_alea":  o_flip["s_alea"].astype(np.float32),
        "params": np.array([n_params], dtype=np.int64),
        "train_sec": np.array([train_sec], dtype=np.float64),
        "peak_mb": np.array([peak_mb], dtype=np.float64),
    }
    np.savez_compressed(cache_path, **pack)
    print(f"  ✓ [{model_type:15s} | K={k_ens:2d} | F{fold}] {n_params/1e6:.2f}M | {train_sec:5.1f}s | VRAM={peak_mb:5.0f}MB (ep_m={ep_m}, ep_v={ep_v}) | MSE={mean_squared_error(te_y, te_out['mu']):.4f}")
    del model, opt, sched, X_cell_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return pack


# ------------------------------------------------------------------------------
# Exact Metrics (Accuracy, Selective Risk, Cell-Weighted CP, OOD)
# ------------------------------------------------------------------------------
def compute_ma(ae, sigma):
    s = np.maximum(np.asarray(sigma, np.float64), 1e-8)
    z = np.asarray(ae, np.float64) / s
    qs = np.linspace(0.0, 1.0, 101)
    emp = np.array([0.0 if q == 0 else (1.0 if q == 1 else np.mean(z <= scipy_stats.norm.ppf((1 + q) / 2))) for q in qs])
    return float(_trapz(np.abs(emp - qs), qs))


def weighted_quantile(values, weights, q):
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    pos = np.searchsorted(cw, q, side="left")
    return float(v[min(pos, len(v) - 1)])


def eval_fold_pack(pack):
    y   = pack["y_te"].astype(np.float64)
    mu  = pack["mu_t"].astype(np.float64)
    sig = np.maximum(pack["s_t"].astype(np.float64), 1e-8)
    ae  = np.abs(y - mu)
    e2  = (y - mu) ** 2
    n   = len(y)
    ord_s = np.argsort(sig)
    mse   = float(np.mean(e2))
    k10   = max(1, int(round(0.10 * n)))
    mse10 = float(np.mean(e2[ord_s[:k10]]))
    red10 = 100.0 * (mse - mse10) / mse
    fracs = np.arange(1, n + 1) / float(n)
    auurc = float(_trapz(np.cumsum(e2[ord_s]) / np.arange(1, n + 1), fracs))
    au_or = float(_trapz(np.cumsum(e2[np.argsort(ae)]) / np.arange(1, n + 1), fracs))
    skill = float((mse - auurc) / max(mse - au_or, 1e-12))

    # Cell-Weighted CDF-Pooling CP (B=1) on fixed 10-decile val_es grid
    y_c, mu_c, s_c = pack["y_cal"].astype(np.float64), pack["mu_c"].astype(np.float64), np.maximum(pack["s_c"].astype(np.float64), 1e-8)
    s_e = np.maximum(pack["s_e"].astype(np.float64), 1e-8)
    cal_ci, te_ci = pack["cal_ci"], pack["te_ci"]
    ed = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
    ed[0], ed[-1] = -np.inf, np.inf
    nb = len(ed) - 1
    tb = np.clip(np.digitize(sig, ed) - 1, 0, nb - 1)

    cc = pd.Series(cal_ci).value_counts().to_dict()
    w_cal = np.array([1.0 / cc[c] for c in cal_ci], dtype=np.float64)
    q_cw  = weighted_quantile(np.abs(y_c - mu_c) / s_c, w_cal, 0.90)
    hw    = q_cw * sig
    cov   = (ae <= hw)
    bc    = [float(cov[tb == b].mean()) for b in range(nb) if (tb == b).any()]
    ccov  = [float(cov[te_ci == c].mean()) for c in np.unique(te_ci)]

    # OOD LUDRP-50 & DrugFlip-25
    ep_id, al_id = pack["epi_t"].astype(np.float64), pack["alea_t"].astype(np.float64)
    tot_id = np.sqrt(ep_id**2 + al_id**2)
    lbl = np.concatenate([np.zeros(n), np.ones(n)])
    ood = {}
    for tag in ("ludrp50", "flip25"):
        ep_o, al_o = pack[f"ood_{tag}_epi"].astype(np.float64), pack[f"ood_{tag}_alea"].astype(np.float64)
        tot_o = np.sqrt(ep_o**2 + al_o**2)
        ood[f"{tag}_epi"]  = float(roc_auc_score(lbl, np.concatenate([ep_id,  ep_o])))
        ood[f"{tag}_alea"] = float(roc_auc_score(lbl, np.concatenate([al_id,  al_o])))
        ood[f"{tag}_tot"]  = float(roc_auc_score(lbl, np.concatenate([tot_id, tot_o])))
        ood[f"{tag}_wr"]   = float(tot_o.mean() / max(tot_id.mean(), 1e-8))

    return {
        "Params_M": float(pack["params"][0]) / 1e6,
        "Train_s":  float(pack["train_sec"][0]),
        "MSE": mse, "MSE@10%": mse10, "Red@10%": red10, "AUURC": auurc, "RankSkill": skill,
        "MA": compute_ma(ae, sig),
        "CW_Cov90": float(cov.mean()), "CW_CellCov90": float(np.mean(ccov)),
        "CW_AIW": float(np.mean(2.0 * hw)), "CW_MACCD": float(np.mean(np.abs(np.array(bc) - 0.90))),
        "CW_WorstDec": float(np.min(bc)),
        **ood,
    }


def run_all():
    assert torch.cuda.is_available(), "⚠ Switch Colab Runtime to GPU (Tesla T4) before running!"
    print(f"✓ GPU Active: {torch.cuda.get_device_name(0)}")
    ex_data = locate_examples_data()
    splits_dir = ex_data / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices"

    f0_ref = load_fold_dict(splits_dir, 0)
    ref_cells = f0_ref["train"].index.astype(str).tolist()
    ref_drugs = f0_ref["train"].columns.astype(str).tolist()
    c2i = {c: i for i, c in enumerate(ref_cells)}
    d2i = {d: i for i, d in enumerate(ref_drugs)}

    X_expr_raw = load_gene_expression(ex_data, ref_cells)
    X_drug_all = load_drug_fingerprints(ex_data, ref_drugs)
    X_drug_t   = torch.as_tensor(X_drug_all, dtype=torch.float32, device=DEVICE)

    # Pre-build all 5 exact Cold-Cell fold packs once
    fpacks = {}
    for fold in FOLDS:
        fd = load_fold_dict(splits_dir, fold)
        tr_ci, tr_di, tr_y = extract_triplets(fd["train"],    c2i, d2i)
        va_ci, va_di, va_y = extract_triplets(get_val_df(fd), c2i, d2i)
        te_ci, te_di, te_y = extract_triplets(fd["test"],     c2i, d2i)
        va_sorted = np.array(sorted(set(va_ci.tolist())), dtype=np.int64)
        perm_vc   = np.random.default_rng(SEED_BASE + 100 * fold + 999).permutation(va_sorted)
        n_es      = max(1, int(round(len(perm_vc) * ES_CELL_FRAC)))
        es_set, cal_set = set(perm_vc[:n_es].tolist()), set(perm_vc[n_es:].tolist())
        m_es, m_cal = np.isin(va_ci, list(es_set)), np.isin(va_ci, list(cal_set))
        fpacks[fold] = {
            "tr_ci": tr_ci, "tr_di": tr_di, "tr_y": tr_y,
            "es_ci": va_ci[m_es],   "es_di": va_di[m_es],   "es_y": va_y[m_es],
            "cal_ci": va_ci[m_cal], "cal_di": va_di[m_cal], "cal_y": va_y[m_cal],
            "te_ci": te_ci, "te_di": te_di, "te_y": te_y,
        }

    summary = {}
    for m in MODELS:
        print("\n" + "=" * 124)
        print(f"5-FOLD COLD-CELL GDSC FP128 ENSEMBLE-SIZE (K) SENSITIVITY: {m} (d_block={D_BLOCK}, n_blocks={N_BLOCKS})")
        print("=" * 124)
        by_k = {}
        for k_ens in KS:
            fold_recs = []
            for fold in FOLDS:
                pack = train_or_load_fold_k(m, k_ens, fold, fpacks[fold], X_expr_raw, X_drug_t)
                fold_recs.append(eval_fold_pack(pack))
            by_k[k_ens] = pd.DataFrame(fold_recs)

        print(f"\n--- SUMMARY TABLE FOR {m} (5-Fold Cold-Cell Mean ± SD) ---")
        summary[m] = {}
        for k_ens in KS:
            df = by_k[k_ens]
            agg = {c: {"mean": float(df[c].mean()), "sd": float(df[c].std(ddof=1))} for c in df.columns}
            summary[m][f"K{k_ens}"] = agg
            print(
                f"  K={k_ens:2d} (d/K={D_BLOCK//k_ens:2d} | {agg['Params_M']['mean']:.2f}M | {agg['Train_s']['mean']:5.1f}s) | "
                f"MSE={agg['MSE']['mean']:.4f}±{agg['MSE']['sd']:.4f} | "
                f"MSE@10%={agg['MSE@10%']['mean']:.4f} ({agg['Red@10%']['mean']:.1f}%) | "
                f"Skill={agg['RankSkill']['mean']:.4f} | MA={agg['MA']['mean']:.4f} | "
                f"CW_AIW={agg['CW_AIW']['mean']:.4f} (Cov={agg['CW_Cov90']['mean']:.4f}, WDec={agg['CW_WorstDec']['mean']:.4f}) | "
                f"LUDRP50_epi={agg['ludrp50_epi']['mean']:.4f} (WR={agg['ludrp50_wr']['mean']:.2f}x) | "
                f"Flip25_epi={agg['flip25_epi']['mean']:.4f}"
            )

        print(f"\n--- 5-FOLD PAIRED t-TESTS vs. K=8 FOR {m} (df=4) ---")
        df8 = by_k[8]
        for k_ens in [4, 16, 32]:
            dfk = by_k[k_ens]
            parts = []
            for col in ["MSE", "MSE@10%", "RankSkill", "MA", "CW_AIW", "ludrp50_epi", "flip25_epi"]:
                diff = dfk[col].values - df8[col].values
                _, pval = scipy_stats.ttest_rel(dfk[col].values, df8[col].values)
                parts.append(f"{col}: Δ={diff.mean():+.4f} (p={pval:.4f})")
            print(f"  K={k_ens:2d} vs K=8 | " + " | ".join(parts))

    out_json = KS_OUT / "coldcell_k_sensitivity_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✓ COMPLETE 5-FOLD COLD-CELL K-SENSITIVITY SAVED TO: {out_json}")


def main():
    global DATA_ROOT, BASE_OUT_ROOT, BASE_OUT, K8_CACHE, KS_OUT, KS_CACHE
    ap = argparse.ArgumentParser(description="5-Fold Cold-Cell GDSC Ensemble-Size (K in {4,8,16,32}) Sensitivity Audit")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory containing LUDRP GDSC data")
    ap.add_argument("--out-dir", type=str, default=None, help="Root output directory")
    ap.add_argument("--colab", action="store_true", help="Mount Google Drive when running on Colab")
    args = ap.parse_args()
    DATA_ROOT, BASE_OUT_ROOT = resolve_roots(args.data_dir, args.out_dir, mount_colab=args.colab)
    BASE_OUT  = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
    K8_CACHE  = BASE_OUT / "pred_cache"
    KS_OUT    = BASE_OUT / "k_sensitivity_coldcell"
    KS_CACHE  = KS_OUT / "pred_cache"
    for _d in (BASE_OUT, KS_OUT, KS_CACHE):
        _d.mkdir(parents=True, exist_ok=True)
    run_all()

if __name__ == "__main__":
    main()
