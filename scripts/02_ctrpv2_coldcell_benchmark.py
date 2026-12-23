# ==============================================================================
# PAPER 1 (Conformal-TabDRP) — EXTERNAL DATASET 2: OFFICIAL 5-FOLD CTRPv2 BENCHMARK
# ==============================================================================
# 100% Verbatim Feature & Split Parity with PascalIversen/LUDRP (cross_dataset/ctrpv2_features.py):
#   - Broad CCLE RNA-seq gene expression (Manica/PaccMann 2,082 genes, arcsinh + train-cell z-score)
#   - 128-bit RDKit Morgan fingerprints (radius=2, nBits=128 -> D_in = 2,210)
#   - Target: LN_IC50_curvecurator (train-split z-normalized per fold; zero leakage)
#   - Exact 5-fold Leave-Cell-Line-Out split (default_rng(0) on 823 valid cells, 180,490 pairs)
#   - Exact frozen hyperparameters transferred ZERO-RETUNING from GDSC!
#
# Produces 4 Publication-Grade External-Validation Tables (~10-12 min on Tesla T4):
#   TABLE 1 — Exact 1-to-1 Fold-Aligned Comparison + Paired 5-Fold t-test vs. ALL 7 Official
#             Zenodo CTRPv2 Baselines (GaussNNEns, RandomForest, GaussNN, QuantileNN, EDL, MCD, BR)
#   TABLE 2 — External 7-Method 90% Conformal Interval Benchmark (Raw, Split, Lei 2018,
#             Romano 2019 CQR, Dunn 2022 CDF-Pooling & Subsampling, Decile-Mondrian & Cell-Weighted)
#   TABLE 3 — Conformal Selection + Three-Zone + Drug Diversity (Global q20 & Per-Drug q20(d))
#   TABLE 4 (Panel A) — 5-Fold CTRPv2 OOD Stress-Tests (Canonical Total Variance vs. Aleatoric-Only)
# ==============================================================================

import os, gc, re, sys, time, json, math, random, inspect, zipfile, warnings, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

import argparse
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import resolve_roots, search_roots

try:
    import tabm
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import RDLogger
except ImportError as exc:
    raise ImportError("Please install dependencies via `pip install -r requirements.txt` (missing `tabm` or `rdkit`).") from exc

RDLogger.DisableLog("rdApp.*")

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------------------
# 0. Paths & Exact Frozen Hyperparameters (Zero Retuning from GDSC!)
# ------------------------------------------------------------------------------
DATA_ROOT, BASE_OUT_ROOT = resolve_roots()
ZEN_ROOT    = DATA_ROOT / "ludrp_zenodo_data"
CTRP_RESDIR = ZEN_ROOT / "ctrpv2_benchmark" / "results"
OUT_DIR     = BASE_OUT_ROOT / "paper1_ctrpv2_coldcell_final"
CACHE_DIR   = OUT_DIR / "pred_cache"
CKPT_DIR    = OUT_DIR / "model_ckpts"

FOLDS            = [0, 1, 2, 3, 4]
N_BITS           = 128
MORGAN_RADIUS    = 2
D_BLOCK          = 192
N_BLOCKS         = 3
K_ENSEMBLE       = 8
BACKBONE_DROPOUT = 0.15
VAR_HID          = 64
VAR_IN_DROPOUT   = 0.20
VAR_HID_DROPOUT  = 0.30
LR               = 5e-4
WD_MEAN          = 1e-3
WD_VAR           = 2e-2
MIN_LV           = -6.0
MAX_LV           = 4.0
BATCH_SIZE       = 512
EVAL_BATCH_SIZE  = 4096
MAX_EPOCHS       = 80
MIN_EPOCHS       = 12
PATIENCE         = 15
GRAD_CLIP        = 1.0
ES_CELL_FRAC     = 0.50         # Cell-disjoint 50/50 split of val (~41 val_es / ~41 val_cal cells)
SEED_BASE        = 42
RESPONSE_COL     = "LN_IC50_curvecurator"

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 3)

def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

# ------------------------------------------------------------------------------
# 1. Self-Healing CTRPv2 Downloader (DrEvalPy / Zenodo curl / Drive Cache)
# ------------------------------------------------------------------------------
def locate_manica_genes():
    for root in [ZEN_ROOT] + search_roots(DATA_ROOT):
        for rel in (
            Path("examples/data/gene_list_paccmann_network_prop.txt"),
            Path("ludrp_data/examples/data/gene_list_paccmann_network_prop.txt"),
            Path("gene_list_paccmann_network_prop.txt"),
        ):
            c = root / rel
            if c.exists():
                return c
    # Fallback: fetch directly from PascalIversen/LUDRP GitHub
    import urllib.request
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    dst = DATA_ROOT / "gene_list_paccmann_network_prop.txt"
    if not dst.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/PascalIversen/LUDRP/main/examples/data/gene_list_paccmann_network_prop.txt",
            dst,
        )
    return dst

def _find_ctrp_triple(root: Path):
    """Finds (gene_expression.csv, CTRPv2.csv, drug_smiles.csv) anywhere under root."""
    if not root.exists():
        return None
    expr_hits = list(root.rglob("gene_expression.csv"))
    resp_hits = [p for p in root.rglob("CTRPv2.csv") if "results" not in str(p).lower()]
    smil_hits = list(root.rglob("drug_smiles.csv"))
    if expr_hits and resp_hits and smil_hits:
        return {"expr": expr_hits[0], "resp": resp_hits[0], "smiles": smil_hits[0]}
    return None

def locate_or_download_ctrpv2():
    """
    Locates CTRPv2 (gene_expression.csv, CTRPv2.csv, drug_smiles.csv):
      1) Checks already-extracted folders under /content and MyDrive
      2) Checks ALREADY-DOWNLOADED CTRPv2.zip under /content/drevalpy_data, MyDrive/drevalpy_data, etc.
         and extracts it directly (ZERO network needed!)
      3) Falls back to drevalpy / Zenodo curl only if no local/Drive zip exists.
    """
    local_root = DATA_ROOT / "drevalpy_data"

    # Stage 1: Already extracted
    for root in [local_root, DATA_ROOT / "CTRPv2"] + search_roots(DATA_ROOT):
        found = _find_ctrp_triple(root)
        if found is not None:
            print(f"⚡ Found extracted CTRPv2 features: {found['resp'].parent}")
            return found

    # Stage 2: Check for user-provided / existing CTRPv2.zip BEFORE any network call!
    zip_candidates = [
        local_root / "CTRPv2.zip",
        DATA_ROOT / "CTRPv2.zip",
        Path("drevalpy_data/CTRPv2.zip"),
    ]
    zip_found = None
    for zc in zip_candidates:
        if zc.exists() and zc.stat().st_size > 1_000_000 and zipfile.is_zipfile(zc):
            zip_found = zc
            break
    if zip_found is None:
        for root in search_roots(DATA_ROOT):
            if not root.exists():
                continue
            for zp in root.rglob("*.zip"):
                nm = zp.name.lower()
                if "ctrpv2" in nm and "benchmark" not in nm and zp.stat().st_size > 1_000_000 and zipfile.is_zipfile(zp):
                    zip_found = zp
                    break
            if zip_found is not None:
                break

    local_root.mkdir(parents=True, exist_ok=True)
    if zip_found is not None:
        print(f"⚡ Found existing CTRPv2 archive: {zip_found} ({zip_found.stat().st_size/1e6:.1f} MB) — extracting to {local_root}...")
        with zipfile.ZipFile(zip_found, "r") as zf:
            zf.extractall(local_root)
        found = _find_ctrp_triple(local_root)
        if found is not None:
            print(f"✓ CTRPv2 extracted & ready: {found['resp'].parent}")
            return found
        # Helpful diagnostic if archive has different internal filenames
        all_files = [str(p.relative_to(local_root)) for p in sorted(local_root.rglob("*")) if p.is_file()]
        raise FileNotFoundError(
            f"Extracted {zip_found}, but expected gene_expression.csv + CTRPv2.csv + drug_smiles.csv. "
            f"Files inside archive ({len(all_files)}): {all_files[:30]}"
        )

    # Stage 3: Auto-download fallback only if no zip exists locally or on Drive
    zip_p = local_root / "CTRPv2.zip"
    print("ℹ CTRPv2 raw features & CTRPv2.zip not found locally — trying drevalpy / Zenodo...")
    try:
        from drevalpy.datasets.loader import load_ctrpv2
        load_ctrpv2(path_data=str(local_root))
        found = _find_ctrp_triple(local_root)
        if found is not None:
            print(f"✓ Downloaded CTRPv2 via drevalpy: {found['resp'].parent}")
            return found
    except Exception as e:
        print(f"  ⚠ drevalpy auto-loader fallback note: {e}")

    curl_urls = [
        "https://zenodo.org/records/15090801/files/CTRPv2.zip?download=1",
        "https://zenodo.org/records/14615916/files/CTRPv2.zip?download=1",
        "https://zenodo.org/records/12633909/files/CTRPv2.zip?download=1",
    ]
    got_zip = False
    for url in curl_urls:
        print(f"  Trying curl: {url}")
        r = subprocess.run(["curl", "-fL", "-A", "Mozilla/5.0", "-o", str(zip_p), url], capture_output=True)
        if r.returncode == 0 and zip_p.exists() and zipfile.is_zipfile(zip_p) and zip_p.stat().st_size > 1_000_000:
            got_zip = True
            break

    if not got_zip:
        raise FileNotFoundError(
            "Could not find or download CTRPv2.zip! Download CTRPv2.zip from DrEvalPy Zenodo (DOI 10.5281/zenodo.12633909) into <data-dir>/drevalpy_data/CTRPv2.zip and re-run."
        )

    with zipfile.ZipFile(zip_p, "r") as zf:
        zf.extractall(local_root)
    found = _find_ctrp_triple(local_root)
    if found is not None:
        return found
    all_files = [str(p.relative_to(local_root)) for p in sorted(local_root.rglob("*")) if p.is_file()]
    raise FileNotFoundError(f"Extracted {zip_p}, files found: {all_files[:30]}")

# ------------------------------------------------------------------------------
# 2. Exact PascalIversen/LUDRP (ctrpv2_features.py) Data Builder
# ------------------------------------------------------------------------------
def load_ctrpv2_exact():
    t0 = time.time()
    ctrp_files = locate_or_download_ctrpv2()
    gene_path = locate_manica_genes()
    manica = pd.read_csv(gene_path, header=None)[0].astype(str).str.strip().tolist()

    expr = pd.read_csv(ctrp_files["expr"])
    cell_col = "cell_line_name" if "cell_line_name" in expr.columns else expr.columns[0]
    expr = expr.assign(cl_n=expr[cell_col].map(_norm)).drop_duplicates("cl_n").set_index("cl_n")
    genes = [g for g in manica if g in expr.columns]
    expr = expr[genes].astype(np.float32)

    # Response table
    r_head = pd.read_csv(ctrp_files["resp"], nrows=2)
    resp_col = RESPONSE_COL if RESPONSE_COL in r_head.columns else next(c for c in r_head.columns if "ic50" in c.lower())
    r = pd.read_csv(ctrp_files["resp"], usecols=lambda c: c in ("cell_line_name", "drug_name", resp_col), low_memory=False)
    r = r.dropna(subset=[resp_col]).rename(columns={resp_col: "y"})
    r["cl_n"] = r["cell_line_name"].map(_norm)
    r["dr_n"] = r["drug_name"].map(_norm)

    # Exact RDKit 128-bit Morgan FP (radius=2)
    s_df = pd.read_csv(ctrp_files["smiles"])
    dcol = "drug_name" if "drug_name" in s_df.columns else s_df.columns[0]
    scol = "canonical_smiles" if "canonical_smiles" in s_df.columns else next(c for c in s_df.columns if "smiles" in c.lower())
    fp_map = {}
    for name, sm in zip(s_df[dcol], s_df[scol]):
        if not isinstance(sm, str) or not sm.strip():
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            continue
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=N_BITS)
        fp_map[_norm(name)] = np.frombuffer(bytes(bv.ToBitString(), "ascii"), "u1").astype(np.float32) - ord("0")

    # Exact valid cell set & exact 5-fold seed-0 split from ctrpv2_features.py!
    valid_cells = sorted(set(r["cl_n"]) & set(expr.index))
    folds = [set(a) for a in np.array_split(np.random.default_rng(0).permutation(valid_cells), 5)]

    # Filter response table to valid cells & valid fingerprints once
    r = r[r["cl_n"].isin(expr.index) & r["dr_n"].isin(fp_map)].reset_index(drop=True)
    all_cells = sorted(r["cl_n"].unique())
    all_drugs = sorted(r["dr_n"].unique())
    c2i = {c: i for i, c in enumerate(all_cells)}
    d2i = {d: i for i, d in enumerate(all_drugs)}

    X_expr_arcsinh = np.arcsinh(expr.loc[all_cells].to_numpy(dtype=np.float32)).astype(np.float32)
    X_drug_all     = np.stack([fp_map[d] for d in all_drugs], axis=0).astype(np.float32)

    r["ci"] = r["cl_n"].map(c2i).astype(np.int64)
    r["di"] = r["dr_n"].map(d2i).astype(np.int64)
    print(f"✓ CTRPv2 loaded verbatim in {time.time()-t0:.1f}s | {len(all_cells)} cells x {len(all_drugs)} drugs = {len(r):,} pairs | "
          f"D_in = {len(genes)} genes + {N_BITS} FP = {len(genes) + N_BITS}")
    return r, X_expr_arcsinh, X_drug_all, all_cells, all_drugs, folds

# ------------------------------------------------------------------------------
# 3. Frozen TabM Model Families (Identical to GDSC!)
# ------------------------------------------------------------------------------
def _make_tabm_backbone(d_in, d_out, k=K_ENSEMBLE, d_block=D_BLOCK, n_blocks=N_BLOCKS, dropout=BACKBONE_DROPOUT):
    make_kwargs = dict(
        n_num_features=d_in, cat_cardinalities=[], d_out=d_out,
        num_embeddings=None, k=k, d_block=d_block, n_blocks=n_blocks,
    )
    if "dropout" in inspect.signature(tabm.TabM.make).parameters:
        make_kwargs["dropout"] = dropout
    return tabm.TabM.make(**make_kwargs)

class DecoupledTabMArchitecture(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.tabm_mean = _make_tabm_backbone(d_in, d_out=1)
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

class StandardTabMHet(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=2)

    def forward(self, x):
        out = self.net(x, None)
        return out[..., 0], out[..., 1]

class QuantileTabM(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=3)

    def forward(self, x):
        return self.net(x, None).mean(dim=1)

def make_opt(model):
    bb, vh, nd = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_w  = name.endswith(".weight")
        is_ad = ("adapter" in name) or name.endswith(".r") or name.endswith(".s")
        if is_w and ("var_head." in name):
            vh.append(p)
        elif is_w and (not is_ad) and ("backbone.blocks." in name):
            bb.append(p)
        else:
            nd.append(p)
    groups = []
    if bb: groups.append({"params": bb, "weight_decay": WD_MEAN})
    if vh: groups.append({"params": vh, "weight_decay": WD_VAR})
    if nd: groups.append({"params": nd, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=LR)

def cpu_sd(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

def pinball_loss(preds, y, quantiles=(0.05, 0.50, 0.95)):
    losses = []
    for j, q in enumerate(quantiles):
        e = y - preds[:, j]
        losses.append(torch.maximum(q * e, (q - 1.0) * e).mean())
    return sum(losses) / len(losses)

@torch.inference_mode()
def predict_pairs(model, model_type, X_cell_t, X_drug_t, ci_np, di_np, noise_mode=None, noise_level=0.0):
    model.eval()
    n = len(ci_np)
    gen = torch.Generator(device=DEVICE).manual_seed(12345)
    outs = []
    for i in range(0, n, EVAL_BATCH_SIZE):
        ci_b = torch.as_tensor(ci_np[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
        di_b = torch.as_tensor(di_np[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
        xg, xd = X_cell_t[ci_b].clone(), X_drug_t[di_b].clone()

        if noise_mode == "ludrp_signed" and noise_level > 0:
            xb = torch.cat([xg, xd], dim=1)
            signs = torch.where(torch.rand(xb.shape, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
            mags  = torch.normal(mean=noise_level, std=1e-4, size=xb.shape, device=DEVICE, generator=gen)
            xb = xb + signs * mags
        elif noise_mode == "laplace" and noise_level > 0:
            xb = torch.cat([xg, xd], dim=1)
            u = torch.rand(xb.shape, device=DEVICE, generator=gen).clamp(1e-6, 1.0 - 1e-6) - 0.5
            xb = xb - (noise_level / math.sqrt(2.0)) * torch.sign(u) * torch.log1p(-2.0 * torch.abs(u))
        elif noise_mode == "uniform" and noise_level > 0:
            xb = torch.cat([xg, xd], dim=1)
            xb = xb + (2.0 * torch.rand(xb.shape, device=DEVICE, generator=gen) - 1.0) * (noise_level * math.sqrt(3.0))
        elif noise_mode == "drugflip25":
            flip_mask = torch.rand(xd.shape, device=DEVICE, generator=gen) < 0.25
            xd = torch.where(flip_mask, 1.0 - xd, xd)
            xb = torch.cat([xg, xd], dim=1)
        else:
            xb = torch.cat([xg, xd], dim=1)

        if model_type == "cqr_quantile":
            outs.append(model(xb).float().cpu().numpy())
        elif model_type == "standard_d2":
            mu_k, lv_k = model(xb)
            lv_c = torch.clamp(lv_k, MIN_LV, MAX_LV)
            outs.append(np.stack([
                mu_k.mean(dim=1).float().cpu().numpy(),
                mu_k.std(dim=1, unbiased=False).float().cpu().numpy(),
                torch.sqrt(torch.exp(lv_c).mean(dim=1)).float().cpu().numpy(),
            ], axis=1))
        else:
            mu_k, lv = model(xb)
            lv_c = torch.clamp(lv, MIN_LV, MAX_LV)
            outs.append(np.stack([
                mu_k.mean(dim=1).float().cpu().numpy(),
                mu_k.std(dim=1, unbiased=False).float().cpu().numpy(),
                torch.sqrt(torch.exp(lv_c)).float().cpu().numpy(),
            ], axis=1))

    arr = np.concatenate(outs, axis=0)
    if model_type == "cqr_quantile":
        q_lo, q_med, q_hi = arr[:, 0], arr[:, 1], arr[:, 2]
        q_lo_s, q_hi_s = np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi)
        s_iqr = np.maximum((q_hi_s - q_lo_s) / (2.0 * 1.6448536), 1e-6)
        return {"mu": q_med, "q_lo": q_lo_s, "q_hi": q_hi_s, "s_tot": s_iqr}
    else:
        mu_b, s_ep, s_al = arr[:, 0], arr[:, 1], arr[:, 2]
        return {"mu": mu_b, "s_epi": s_ep, "s_alea": s_al, "s_tot": np.maximum(np.sqrt(s_ep**2 + s_al**2), 1e-8)}

# ------------------------------------------------------------------------------
# 4. Training Loop (Leakage-Free Cell-Disjoint val_es / val_cal)
# ------------------------------------------------------------------------------
def train_or_load_fold(model_type, fold, fpack, X_expr_arcsinh, X_drug_t):
    cache_path = CACHE_DIR / f"{model_type}_ctrpv2_fold{fold}_preds.npz"
    ckpt_path  = CKPT_DIR  / f"{model_type}_ctrpv2_fold{fold}_best.pt"

    if cache_path.exists():
        with np.load(cache_path) as z:
            res = {k: z[k] for k in z.files}
        print(f"  ⚡ [{model_type:15s} | F{fold}] Loaded from cache (MSE={mean_squared_error(res['y_te'], res['mu_t']):.4f})")
        return res

    seed_everything(SEED_BASE + 100 * fold)
    t0 = time.time()

    tr_ci, tr_di, tr_y    = fpack["tr_ci"],  fpack["tr_di"],  fpack["tr_y"]
    es_ci, es_di, es_y    = fpack["es_ci"],  fpack["es_di"],  fpack["es_y"]
    cal_ci, cal_di, cal_y = fpack["cal_ci"], fpack["cal_di"], fpack["cal_y"]
    te_ci, te_di, te_y    = fpack["te_ci"],  fpack["te_di"],  fpack["te_y"]

    # Leakage-free gene z-scoring fit strictly on train cells (matching ctrpv2_features.py!)
    tr_cell_idx = np.array(sorted(set(tr_ci.tolist())), dtype=np.int64)
    mu_e = X_expr_arcsinh[tr_cell_idx].mean(axis=0, keepdims=True)
    sd_e = X_expr_arcsinh[tr_cell_idx].std(axis=0, keepdims=True)
    sd_e[sd_e < 1e-6] = 1.0
    X_expr_f = ((X_expr_arcsinh - mu_e) / sd_e).astype(np.float32)
    X_cell_t = torch.as_tensor(X_expr_f, dtype=torch.float32, device=DEVICE)
    d_in     = X_expr_f.shape[1] + X_drug_t.shape[1]

    if model_type == "standard_d2":
        model = StandardTabMHet(d_in).to(DEVICE)
    elif model_type == "decoupled_joint":
        model = DecoupledTabMArchitecture(d_in).to(DEVICE)
    elif model_type == "cqr_quantile":
        model = QuantileTabM(d_in).to(DEVICE)
    else:
        raise ValueError(model_type)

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

            if model_type == "decoupled_joint":
                mu_k, lv = model(xb)
                lv_c = torch.clamp(lv, MIN_LV, MAX_LV).unsqueeze(1)
                loss = 0.5 * (lv_c + torch.exp(-lv_c) * (yb.unsqueeze(1) - mu_k).pow(2)).mean()
            elif model_type == "standard_d2":
                mu_k, lv_k = model(xb)
                lv_c = torch.clamp(lv_k, MIN_LV, MAX_LV)
                loss = 0.5 * (lv_c + torch.exp(-lv_c) * (yb.unsqueeze(1) - mu_k).pow(2)).mean()
            elif model_type == "cqr_quantile":
                loss = pinball_loss(model(xb), yb)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        sched.step()

        es_p = predict_pairs(model, model_type, X_cell_t, X_drug_t, es_ci, es_di)
        if model_type == "cqr_quantile":
            qp_t = torch.as_tensor(np.stack([es_p["q_lo"], es_p["mu"], es_p["q_hi"]], axis=1), dtype=torch.float32)
            v_m  = float(pinball_loss(qp_t, torch.as_tensor(es_y, dtype=torch.float32)).item())
            v_v  = v_m
        else:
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
    torch.save({
        "model_type": model_type, "state_dict": cpu_sd(model), "d_in": d_in,
        "ep_mean": ep_m, "ep_var": ep_v, "mu_e": mu_e, "sd_e": sd_e,
        "y_mu": fpack["y_mu"], "y_sd": fpack["y_sd"], "params": n_params,
    }, ckpt_path)

    es_out  = predict_pairs(model, model_type, X_cell_t, X_drug_t, es_ci,  es_di)
    cal_out = predict_pairs(model, model_type, X_cell_t, X_drug_t, cal_ci, cal_di)
    te_out  = predict_pairs(model, model_type, X_cell_t, X_drug_t, te_ci,  te_di)

    pack = {
        "y_es": es_y.astype(np.float32), "y_cal": cal_y.astype(np.float32), "y_te": te_y.astype(np.float32),
        "es_ci": es_ci.astype(np.int32), "cal_ci": cal_ci.astype(np.int32), "cal_di": cal_di.astype(np.int32),
        "te_ci": te_ci.astype(np.int32), "te_di": te_di.astype(np.int32),
        "mu_e": es_out["mu"].astype(np.float32), "s_e": es_out["s_tot"].astype(np.float32),
        "mu_c": cal_out["mu"].astype(np.float32), "s_c": cal_out["s_tot"].astype(np.float32),
        "mu_t": te_out["mu"].astype(np.float32),  "s_t": te_out["s_tot"].astype(np.float32),
        "params": np.array([n_params], dtype=np.int64),
        "train_sec": np.array([train_sec], dtype=np.float64),
        "ep_mean": np.array([ep_m], dtype=np.int32),
        "ep_var": np.array([ep_v], dtype=np.int32),
    }

    if model_type == "cqr_quantile":
        pack["qlo_c"] = cal_out["q_lo"].astype(np.float32)
        pack["qhi_c"] = cal_out["q_hi"].astype(np.float32)
        pack["qlo_t"] = te_out["q_lo"].astype(np.float32)
        pack["qhi_t"] = te_out["q_hi"].astype(np.float32)
    else:
        pack["epi_e"],  pack["alea_e"] = es_out["s_epi"].astype(np.float32),  es_out["s_alea"].astype(np.float32)
        pack["epi_c"],  pack["alea_c"] = cal_out["s_epi"].astype(np.float32), cal_out["s_alea"].astype(np.float32)
        pack["epi_t"],  pack["alea_t"] = te_out["s_epi"].astype(np.float32),  te_out["s_alea"].astype(np.float32)
        for tag_n, nm, nl in [
            ("ludrp20", "ludrp_signed", 0.20),
            ("ludrp50", "ludrp_signed", 0.50),
            ("lap30",   "laplace",      0.30),
            ("uni30",   "uniform",      0.30),
            ("flip25",  "drugflip25",   0.00),
        ]:
            oo = predict_pairs(model, model_type, X_cell_t, X_drug_t, te_ci, te_di, noise_mode=nm, noise_level=nl)
            pack[f"ood_{tag_n}_epi"]  = oo["s_epi"].astype(np.float32)
            pack[f"ood_{tag_n}_alea"] = oo["s_alea"].astype(np.float32)

    np.savez_compressed(cache_path, **pack)
    del model, opt, sched, X_cell_t, tr_ci_t, tr_di_t, tr_y_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print(f"  ✓ [{model_type:15s} | F{fold}] {n_params/1e6:.2f}M params | {train_sec:5.1f}s (ep_m={ep_m}, ep_v={ep_v}) | MSE={mean_squared_error(te_y, te_out['mu']):.4f}")
    return pack

# ------------------------------------------------------------------------------
# 5. Exact UQ, 7-Method Conformal Intervals, Conformal Selection & OOD Metrics
# ------------------------------------------------------------------------------
def compute_ma(ae, sigma):
    s = np.maximum(np.asarray(sigma, np.float64), 1e-8)
    z = np.asarray(ae, np.float64) / s
    qs = np.linspace(0.0, 1.0, 101)
    emp = np.array([0.0 if q == 0 else (1.0 if q == 1 else np.mean(z <= scipy_stats.norm.ppf((1 + q) / 2))) for q in qs])
    return float(_trapz(np.abs(emp - qs), qs))

def compute_uq_from_arrays(y, mu, sig, drugs):
    y   = np.asarray(y, np.float64)
    mu  = np.asarray(mu, np.float64)
    sig = np.maximum(np.asarray(sig, np.float64), 1e-8)
    ae  = np.abs(y - mu)
    err2 = (y - mu) ** 2
    n = len(y)
    order = np.argsort(sig)

    mse = float(np.mean(err2))
    k10 = max(1, int(round(0.10 * n)))
    k50 = max(1, int(round(0.50 * n)))
    mse10 = float(np.mean(err2[order[:k10]]))
    mse50 = float(np.mean(err2[order[:k50]]))
    red10 = 100.0 * (mse - mse10) / mse

    fracs  = np.arange(1, n + 1) / float(n)
    auurc  = float(_trapz(np.cumsum(err2[order]) / np.arange(1, n + 1), fracs))
    au_orc = float(_trapz(np.cumsum(err2[np.argsort(ae)]) / np.arange(1, n + 1), fracs))
    rskill = float((mse - auurc) / max(mse - au_orc, 1e-12))
    al10   = float(np.mean(err2[order[-k10:]]) / max(mse, 1e-12))

    df_d = pd.DataFrame({"d": drugs, "y": y, "mu": mu})
    dw_r, dw_mse = [], []
    for _, g in df_d.groupby("d"):
        dw_mse.append(float(np.mean((g["y"] - g["mu"])**2)))
        if len(g) >= 5 and g["mu"].std() > 1e-12 and g["y"].std() > 1e-12:
            dw_r.append(float(np.corrcoef(g["y"], g["mu"])[0, 1]))

    return {
        "MSE": mse, "Pear_Glob": float(np.corrcoef(y, mu)[0, 1]),
        "Drug_MSE": float(np.mean(dw_mse)), "Pear_DrugMed": float(np.median(dw_r)),
        "MSE@10%": mse10, "MSE@50%": mse50, "Red@10%": red10,
        "AUURC": auurc, "RankSkill": rskill,
        "ErrUQ_r": float(np.corrcoef(ae, sig)[0, 1]),
        "MA": compute_ma(ae, sig), "AL_Enrich10%": al10,
    }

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

def dunn_repeated_subsampling_q(scores, cell_ids, alpha=0.10, B=100, seed=42):
    rng = np.random.default_rng(seed)
    by_cell = {}
    for idx, c in enumerate(cell_ids):
        by_cell.setdefault(int(c), []).append(idx)
    cell_lists = [np.array(v, dtype=np.int64) for v in by_cell.values()]
    qs = [exact_q(scores[[arr[rng.integers(0, len(arr))] for arr in cell_lists]], alpha=alpha) for _ in range(B)]
    return float(np.median(qs))

def eval_conformal_intervals(pack, model_type, alpha=0.10):
    y_c, mu_c, s_c = pack["y_cal"].astype(np.float64), pack["mu_c"].astype(np.float64), np.maximum(pack["s_c"].astype(np.float64), 1e-8)
    y_t, mu_t, s_t = pack["y_te"].astype(np.float64),  pack["mu_t"].astype(np.float64), np.maximum(pack["s_t"].astype(np.float64), 1e-8)
    s_e = np.maximum(pack["s_e"].astype(np.float64), 1e-8)
    cal_ci, te_ci = pack["cal_ci"], pack["te_ci"]

    ed = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
    ed[0], ed[-1] = -np.inf, np.inf
    nb = len(ed) - 1
    cb = np.clip(np.digitize(s_c, ed) - 1, 0, nb - 1)
    tb = np.clip(np.digitize(s_t, ed) - 1, 0, nb - 1)

    def summarize(lo, hi):
        cov = (y_t >= lo) & (y_t <= hi)
        bc  = [float(cov[tb == b].mean()) for b in range(nb) if (tb == b).any()]
        cc  = [float(cov[te_ci == c].mean()) for c in np.unique(te_ci)]
        return {
            "Cov90": float(cov.mean()), "CellCov90": float(np.mean(cc)), "CellCov_SD": float(np.std(cc)),
            "AIW": float(np.mean(hi - lo)), "MACCD": float(np.mean(np.abs(np.array(bc) - (1.0 - alpha)))),
            "WorstDec": float(np.min(bc)),
        }

    if model_type == "cqr_quantile":
        e_cal = np.maximum(pack["qlo_c"].astype(np.float64) - y_c, y_c - pack["qhi_c"].astype(np.float64))
        q_cqr = exact_q(e_cal, alpha)
        return {"CQR_Romano2019": summarize(pack["qlo_t"].astype(np.float64) - q_cqr, pack["qhi_t"].astype(np.float64) + q_cqr)}

    out = {}
    ae_c, r_stud = np.abs(y_c - mu_c), np.abs(y_c - mu_c) / s_c
    z = scipy_stats.norm.ppf(1.0 - alpha / 2.0)
    out["1_RawGaussian"]              = summarize(mu_t - z * s_t, mu_t + z * s_t)
    q_glob = exact_q(ae_c, alpha)
    out["2_SplitCP_Global"]           = summarize(mu_t - q_glob, mu_t + q_glob)
    q_stud = exact_q(r_stud, alpha)
    out["3_StudentizedCP_Lei2018"]    = summarize(mu_t - q_stud * s_t, mu_t + q_stud * s_t)

    cell_counts = pd.Series(cal_ci).value_counts().to_dict()
    w_cal  = np.array([1.0 / cell_counts[c] for c in cal_ci], dtype=np.float64)
    q_hier = weighted_quantile(r_stud, w_cal, 1.0 - alpha)
    out["4_CellWeightedCP_Dunn2022"]  = summarize(mu_t - q_hier * s_t, mu_t + q_hier * s_t)

    q_sub = dunn_repeated_subsampling_q(r_stud, cal_ci, alpha=alpha, B=100, seed=42)
    out["5_HierSubsampleCP_Dunn2022"] = summarize(mu_t - q_sub * s_t, mu_t + q_sub * s_t)

    q_mond = np.array([exact_q(r_stud[cb == b], alpha) if (cb == b).any() else q_stud for b in range(nb)])
    out["6_DecileMondrian_Ours"]      = summarize(mu_t - q_mond[tb] * s_t, mu_t + q_mond[tb] * s_t)

    q_wmond = np.array([
        weighted_quantile(r_stud[cb == b], w_cal[cb == b], 1.0 - alpha) if (cb == b).any() else q_hier
        for b in range(nb)
    ])
    out["7_CellWeightedMondrian_Ours"] = summarize(mu_t - q_wmond[tb] * s_t, mu_t + q_wmond[tb] * s_t)
    return out

def bh_select(pvals, q=0.05):
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order  = np.argsort(p)
    passed = np.where(p[order] <= (np.arange(1, m + 1) / float(m)) * q)[0]
    sel = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        sel[order[:passed[-1] + 1]] = True
    return sel

def eval_conformal_selection(tr_di, tr_y, pack, q_fdr=0.05, mode="global_q20"):
    y_c, mu_c, s_c = pack["y_cal"].astype(np.float64), pack["mu_c"].astype(np.float64), np.maximum(pack["s_c"].astype(np.float64), 1e-8)
    y_t, mu_t, s_t = pack["y_te"].astype(np.float64),  pack["mu_t"].astype(np.float64), np.maximum(pack["s_t"].astype(np.float64), 1e-8)
    s_e = np.maximum(pack["s_e"].astype(np.float64), 1e-8)
    cal_di, te_di = pack["cal_di"], pack["te_di"]

    if mode == "global_q20":
        c_val = float(np.quantile(tr_y, 0.20))
        c_cal, c_te = np.full(len(y_c), c_val), np.full(len(y_t), c_val)
    elif mode == "per_drug_q20":
        d_q20 = pd.DataFrame({"d": tr_di, "y": tr_y}).groupby("d")["y"].quantile(0.20).to_dict()
        g_q20 = float(np.quantile(tr_y, 0.20))
        c_cal = np.array([d_q20.get(int(d), g_q20) for d in cal_di], dtype=np.float64)
        c_te  = np.array([d_q20.get(int(d), g_q20) for d in te_di],  dtype=np.float64)
    else:
        raise ValueError(mode)

    med_es     = float(np.median(s_e))
    s_soft_cal = np.sqrt(s_c**2 + med_es**2)
    s_soft_te  = np.sqrt(s_t**2 + med_es**2)
    is_act_te  = (y_t < c_te)
    n_act_te   = max(1, int(is_act_te.sum()))
    n_c        = len(y_c)
    results    = {}

    sel_sh = bh_select(1.0 - scipy_stats.norm.cdf((c_te - mu_t) / s_t), q=q_fdr)
    results["1_Sheridan2015_Param"] = {
        "Power%": 100.0 * float((sel_sh & is_act_te).sum()) / n_act_te,
        "FDP": float((sel_sh & ~is_act_te).sum()) / max(int(sel_sh.sum()), 1),
    }

    for name, sc_cal, sc_te in [
        ("2_CS_Clip_Bai2025",  c_cal - mu_c,  c_te - mu_t),
        ("3_CS_UQ_Raw",       (c_cal - mu_c) / s_c,        (c_te - mu_t) / s_t),
        ("4_CS_SoftFl_q50",   (c_cal - mu_c) / s_soft_cal, (c_te - mu_t) / s_soft_te),
    ]:
        null_v = np.sort(sc_cal[y_c >= c_cal])
        p_sel  = (1.0 + (len(null_v) - np.searchsorted(null_v, sc_te, side="left"))) / float(n_c + 1)
        sel    = bh_select(p_sel, q=q_fdr)
        n_sel  = int(sel.sum())

        if n_sel > 0:
            vc = pd.Series(te_di[sel]).value_counts()
            n_uniq, top10 = int(len(vc)), float(vc.iloc[:10].sum() / n_sel)
        else:
            n_uniq, top10 = 0, 0.0

        null_rem = np.sort((-sc_cal)[y_c < c_cal])
        p_rem    = (1.0 + (len(null_rem) - np.searchsorted(null_rem, -sc_te, side="left"))) / float(n_c + 1)
        rem      = bh_select(p_rem, q=q_fdr) & (~sel)
        n_rem    = int(rem.sum())
        results[name] = {
            "Power%": 100.0 * float((sel & is_act_te).sum()) / n_act_te,
            "FDP": float((sel & ~is_act_te).sum()) / max(n_sel, 1),
            "Removed%": 100.0 * n_rem / len(y_t),
            "FOR": float((rem & is_act_te).sum()) / max(n_rem, 1),
            "Indeterminate%": 100.0 * float((~sel & ~rem).mean()),
            "UniqueDrugs": n_uniq, "Top10DrugShare": top10,
        }
    return results

def eval_ood_suite_with_conformal_cost(pack, lambdas=(0.0, 1.0)):
    s_ep_id, s_al_id = pack["epi_t"].astype(np.float64), pack["alea_t"].astype(np.float64)
    s_ep_c,  s_al_c  = pack["epi_c"].astype(np.float64), pack["alea_c"].astype(np.float64)
    ae_c = np.abs(pack["y_cal"].astype(np.float64) - pack["mu_c"].astype(np.float64))
    y_lbl = np.concatenate([np.zeros(len(s_ep_id)), np.ones(len(s_ep_id))])

    # Compute TRUE recalibrated Conformal ID AIW at each lambda (absorbs global scale!)
    id_aiw = {}
    for lam in lambdas:
        sc_l = np.maximum(np.sqrt(s_al_c**2 + lam * s_ep_c**2), 1e-8)
        st_l = np.maximum(np.sqrt(s_al_id**2 + lam * s_ep_id**2), 1e-8)
        q_l  = exact_q(ae_c / sc_l, alpha=0.10)
        id_aiw[lam] = float(np.mean(2.0 * q_l * st_l))

    out = {"Conformal_ID_AIW_lam1": id_aiw[1.0]}
    for tag in ("ludrp20", "ludrp50", "lap30", "uni30", "flip25"):
        if f"ood_{tag}_epi" not in pack:
            continue
        ep_o, al_o = pack[f"ood_{tag}_epi"].astype(np.float64), pack[f"ood_{tag}_alea"].astype(np.float64)
        rec = {
            "AUROC_epi":  float(roc_auc_score(y_lbl, np.concatenate([s_ep_id, ep_o]))),
            "AUROC_alea": float(roc_auc_score(y_lbl, np.concatenate([s_al_id, al_o]))),
        }
        for lam in lambdas:
            sid  = np.maximum(np.sqrt(s_al_id**2 + lam * s_ep_id**2), 1e-8)
            sood = np.maximum(np.sqrt(al_o**2    + lam * ep_o**2),    1e-8)
            rec[f"HW_AUROC_lam{lam}"]   = float(roc_auc_score(y_lbl, np.concatenate([sid, sood])))
            rec[f"WidthRatio_lam{lam}"] = float(sood.mean() / sid.mean())
        out[tag] = rec
    return out

# ------------------------------------------------------------------------------
# 6. Load ALL 7 Official Zenodo CTRPv2 Baselines (Exact Fold-by-Fold Verification)
# ------------------------------------------------------------------------------
def load_zenodo_ctrpv2_baselines():
    MODELS = {
        "cv_pnne_ctrpv2_z_norm": "GaussNNEns",
        "cv_pnn_ctrpv2_z_norm":  "GaussNN",
        "cv_rf_ctrpv2_z_norm":   "RandomForest",
        "cv_qfn_ctrpv2_z_norm":  "QuantileNN",
        "cv_edl_ctrpv2_z_norm":  "EvidentialDL",
        "cv_mcd_ctrpv2_z_norm":  "MCDropout",
        "cv_br_ctrpv2_z_norm":   "BayesianRidge",
    }
    out = {}
    if not CTRP_RESDIR.exists():
        return out
    for folder, nice in MODELS.items():
        d = CTRP_RESDIR / folder
        if not d.exists():
            continue
        fold_dict = {}
        for f in FOLDS:
            fp = d / f"results_{f}.csv"
            if not fp.exists():
                continue
            df = pd.read_csv(fp)
            y   = df["response"].to_numpy(np.float64)
            mu  = df["y_preds"].to_numpy(np.float64)
            u   = np.maximum(df["y_uncertainty"].to_numpy(np.float64), 1e-12)
            # Handle variance vs std cleanly (select whichever minimizes MA, except QFN which outputs interval width)
            if nice == "QuantileNN":
                sig = u / (2.0 * 1.6448536)
            else:
                ma_raw, ma_sqrt = compute_ma(np.abs(y - mu), u), compute_ma(np.abs(y - mu), np.sqrt(u))
                sig = np.sqrt(u) if ma_sqrt < ma_raw else u
            met = compute_uq_from_arrays(y, mu, sig, df["drugs"].values)
            fold_dict[f] = {
                "metrics": met,
                "cells": set(df["cell_lines"].astype(str).map(_norm)),
                "n_rows": len(df),
                "df_ref": df[["cell_lines", "drugs", "response"]] if nice == "GaussNNEns" else None,
            }
        if len(fold_dict) == 5:
            out[nice] = fold_dict
    return out

# ------------------------------------------------------------------------------
# 7. Master Runner
# ------------------------------------------------------------------------------
def run_all():
    assert torch.cuda.is_available(), "⚠ Switch Colab Runtime to GPU (Tesla T4) before running!"
    print(f"✓ GPU Active: {torch.cuda.get_device_name(0)}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output & checkpoint directory: {OUT_DIR}")

    resp_df, X_expr_arcsinh, X_drug_all, all_cells, all_drugs, folds = load_ctrpv2_exact()
    X_drug_t = torch.as_tensor(X_drug_all, dtype=torch.float32, device=DEVICE)
    zen_baselines = load_zenodo_ctrpv2_baselines()
    print(f"✓ Loaded {len(zen_baselines)} official Zenodo CTRPv2 5-fold baselines: {list(zen_baselines.keys())}\n")

    models_to_run = ["standard_d2", "decoupled_joint", "cqr_quantile"]
    all_records = []

    for fold in FOLDS:
        print(f"\n{'='*94}\nCTRPv2 FOLD {fold} — Exact PascalIversen/LUDRP Cold-Cell Protocol (Zero Retuning)\n{'='*94}")
        test_cells = folds[fold]
        pool = sorted(set().union(*[f for i, f in enumerate(folds) if i != fold]))
        pool = np.random.default_rng(100 + fold).permutation(pool)
        n_val = max(1, len(pool) // 8)
        val_cells_all = list(pool[:n_val])
        train_cells   = set(pool[n_val:])

        # Strictly cell-disjoint 50/50 split of val_cells into val_es and val_cal
        perm_vc = np.random.default_rng(SEED_BASE + 100 * fold + 999).permutation(sorted(val_cells_all))
        n_es = max(1, int(round(len(perm_vc) * ES_CELL_FRAC)))
        es_cells, cal_cells = set(perm_vc[:n_es]), set(perm_vc[n_es:])

        assert len(train_cells & es_cells) == 0 and len(train_cells & cal_cells) == 0
        assert len(train_cells & test_cells) == 0 and len(es_cells & cal_cells) == 0 and len(es_cells & test_cells) == 0

        df_tr  = resp_df[resp_df["cl_n"].isin(train_cells)]
        df_es  = resp_df[resp_df["cl_n"].isin(es_cells)]
        df_cal = resp_df[resp_df["cl_n"].isin(cal_cells)]
        df_te  = resp_df[resp_df["cl_n"].isin(test_cells)]

        # Leakage-free z-scaling of response strictly on train split (ddof=0, StandardScaler)
        y_mu = float(df_tr["y"].mean())
        y_sd = float(df_tr["y"].std(ddof=0))
        fpack = {
            "tr_ci": df_tr["ci"].to_numpy(np.int64),   "tr_di": df_tr["di"].to_numpy(np.int64),   "tr_y": ((df_tr["y"].to_numpy(np.float64) - y_mu) / y_sd).astype(np.float32),
            "es_ci": df_es["ci"].to_numpy(np.int64),   "es_di": df_es["di"].to_numpy(np.int64),   "es_y": ((df_es["y"].to_numpy(np.float64) - y_mu) / y_sd).astype(np.float32),
            "cal_ci": df_cal["ci"].to_numpy(np.int64), "cal_di": df_cal["di"].to_numpy(np.int64), "cal_y": ((df_cal["y"].to_numpy(np.float64) - y_mu) / y_sd).astype(np.float32),
            "te_ci": df_te["ci"].to_numpy(np.int64),   "te_di": df_te["di"].to_numpy(np.int64),   "te_y": ((df_te["y"].to_numpy(np.float64) - y_mu) / y_sd).astype(np.float32),
            "y_mu": y_mu, "y_sd": y_sd,
        }

        # Audit 1-to-1 alignment against official Zenodo GaussNNEns fold CSV!
        align_msg = ""
        if "GaussNNEns" in zen_baselines:
            z_cells = zen_baselines["GaussNNEns"][fold]["cells"]
            ov_cells = len(test_cells & z_cells)
            ref_df = zen_baselines["GaussNNEns"][fold]["df_ref"].copy()
            ref_df["cl_n"] = ref_df["cell_lines"].astype(str).map(_norm)
            ref_df["dr_n"] = ref_df["drugs"].astype(str).map(_norm)
            ours_chk = pd.DataFrame({"cl_n": df_te["cl_n"].values, "dr_n": df_te["dr_n"].values, "y_ours": fpack["te_y"]})
            mrg = ours_chk.merge(ref_df[["cl_n", "dr_n", "response"]], on=["cl_n", "dr_n"])
            max_ydiff = float(np.max(np.abs(mrg["y_ours"] - mrg["response"]))) if len(mrg) > 0 else float("nan")
            align_msg = f" | Zenodo Alignment: cells={ov_cells}/{len(z_cells)}, pairs={len(mrg):,}/{len(ref_df):,}, max|Δy|={max_ydiff:.5f}"

        print(f"Cells: tr={len(train_cells)} | es={len(es_cells)} | cal={len(cal_cells)} | te={len(test_cells)} "
              f"| Pairs: tr={len(fpack['tr_y']):,}, te={len(fpack['te_y']):,}{align_msg}")

        for mtype in models_to_run:
            pack = train_or_load_fold(mtype, fold, fpack, X_expr_arcsinh, X_drug_t)
            uq   = compute_uq_from_arrays(pack["y_te"], pack["mu_t"], pack["s_t"], pack["te_di"])
            cp   = eval_conformal_intervals(pack, mtype, alpha=0.10)
            rec  = {
                "fold": fold, "model": mtype,
                "params": int(pack["params"][0]), "train_sec": float(pack["train_sec"][0]),
                "ep_m": int(pack["ep_mean"][0]), "ep_v": int(pack["ep_var"][0]),
                **uq, "cp": cp,
            }
            if mtype != "cqr_quantile":
                rec["sel_global_q20_q05"]  = eval_conformal_selection(fpack["tr_di"], fpack["tr_y"], pack, q_fdr=0.05, mode="global_q20")
                rec["sel_global_q20_q10"]  = eval_conformal_selection(fpack["tr_di"], fpack["tr_y"], pack, q_fdr=0.10, mode="global_q20")
                rec["sel_perdrug_q20_q10"] = eval_conformal_selection(fpack["tr_di"], fpack["tr_y"], pack, q_fdr=0.10, mode="per_drug_q20")
                rec["ood"]                 = eval_ood_suite_with_conformal_cost(pack)

            all_records.append(rec)
            print(f"    -> [{mtype:15s}] MSE={uq['MSE']:.4f} | DrugR={uq['Pear_DrugMed']:.4f} | "
                  f"MSE@10%={uq['MSE@10%']:.4f} ({uq['Red@10%']:.1f}%) | AUURC={uq['AUURC']:.4f} | "
                  f"Skill={uq['RankSkill']:.4f} | MA={uq['MA']:.4f}")

    # --------------------------------------------------------------------------
    # 8. Print Complete External-Validation Tables + Exact 5-Fold Paired t-tests
    # --------------------------------------------------------------------------
    df_all = pd.DataFrame(all_records)
    print("\n" + "="*135)
    print("TABLE 1 (CTRPv2 — 180,490 PAIRS): 1-TO-1 5-FOLD COLD-CELL COMPARISON vs. ALL 7 OFFICIAL ZENODO BASELINES")
    print("="*135)
    cols = ["MSE", "Pear_Glob", "Pear_DrugMed", "MSE@10%", "Red@10%", "AUURC", "RankSkill", "ErrUQ_r", "MA"]
    for mtype in models_to_run:
        sub = df_all[df_all["model"] == mtype].sort_values("fold")
        parts = [f"{c}={sub[c].mean():.4f}±{sub[c].std():.4f}" for c in cols]
        print(f"OURS | {mtype:15s} ({sub['params'].iloc[0]/1e6:.2f}M, {sub['train_sec'].mean():.0f}s) | " + " | ".join(parts))
    print("-"*135)
    for bname, fdict in zen_baselines.items():
        bdf = pd.DataFrame([fdict[f]["metrics"] for f in FOLDS])
        parts = [f"{c}={bdf[c].mean():.4f}±{bdf[c].std():.4f}" for c in cols]
        print(f"REF  | {bname:15s} (Zenodo raw)     | " + " | ".join(parts))

    if "GaussNNEns" in zen_baselines and "RandomForest" in zen_baselines:
        print("\n--- EXACT 5-FOLD PAIRED t-TESTS ON CTRPv2 (SAME 180,490 PAIRS & EXACT SAME 5 FOLDS) ---")
        for mtype in ("standard_d2", "decoupled_joint"):
            sub = df_all[df_all["model"] == mtype].sort_values("fold")
            for ref_name in ("GaussNNEns", "RandomForest"):
                ref_df = pd.DataFrame([zen_baselines[ref_name][f]["metrics"] for f in FOLDS])
                line_parts = []
                for mcol in ("MSE", "MSE@10%", "AUURC", "RankSkill", "MA"):
                    a, b = sub[mcol].to_numpy(np.float64), ref_df[mcol].to_numpy(np.float64)
                    _, pval = scipy_stats.ttest_rel(a, b)
                    diff = a.mean() - b.mean()
                    line_parts.append(f"{mcol}: Δ={diff:+.4f} (p={pval:.4f})")
                print(f"  {mtype:15s} vs {ref_name:12s} | " + " | ".join(line_parts))

    print("\n" + "="*135)
    print("TABLE 2 (CTRPv2): EXTERNAL 7-METHOD 90% CONFORMAL INTERVAL BENCHMARK (5-FOLD MEAN ± SD)")
    print("="*135)
    for mtype in models_to_run:
        sub = [r["cp"] for r in all_records if r["model"] == mtype]
        for method in sub[0].keys():
            vals = {k: [s[method][k] for s in sub] for k in sub[0][method].keys()}
            print(f"[{mtype:15s}] {method:28s} | Cov90={np.mean(vals['Cov90']):.4f}±{np.std(vals['Cov90']):.4f} | "
                  f"CellCov90={np.mean(vals['CellCov90']):.4f} (SD={np.mean(vals['CellCov_SD']):.4f}) | "
                  f"AIW={np.mean(vals['AIW']):.4f} | MACCD={np.mean(vals['MACCD']):.4f} | WorstDec={np.mean(vals['WorstDec']):.4f}")

    print("\n" + "="*135)
    print("TABLE 3 (CTRPv2): CONFORMAL SELECTION + THREE-ZONE + DRUG DIVERSITY")
    print("="*135)
    for mtype in ("standard_d2", "decoupled_joint"):
        for skey in ("sel_global_q20_q05", "sel_global_q20_q10", "sel_perdrug_q20_q10"):
            print(f"\n--- {mtype} | {skey} ---")
            sub = [r[skey] for r in all_records if r["model"] == mtype]
            for meth in sub[0].keys():
                d0 = sub[0][meth]
                pwr, fdp = np.mean([s[meth]["Power%"] for s in sub]), np.mean([s[meth]["FDP"] for s in sub])
                if "Removed%" in d0:
                    rem, efor = np.mean([s[meth]["Removed%"] for s in sub]), np.mean([s[meth]["FOR"] for s in sub])
                    ind = np.mean([s[meth]["Indeterminate%"] for s in sub])
                    ud, t10 = np.mean([s[meth]["UniqueDrugs"] for s in sub]), 100.0 * np.mean([s[meth]["Top10DrugShare"] for s in sub])
                    print(f"  {meth:22s} | Power={pwr:5.2f}% | FDP={fdp:.4f} | Removed={rem:5.2f}% (FOR={efor:.4f}) | Indet={ind:5.2f}% | UniqDrugs={ud:5.1f} | Top10%={t10:4.1f}%")
                else:
                    print(f"  {meth:22s} | Power={pwr:5.2f}% | FDP={fdp:.4f}")

    print("\n" + "="*135)
    print("TABLE 4 (CTRPv2, Panel A): 5-FOLD OOD STRESS-TESTS (CANONICAL TOTAL VARIANCE vs. ALEATORIC-ONLY)")
    print("="*135)
    for mtype in ("standard_d2", "decoupled_joint"):
        sub = [r["ood"] for r in all_records if r["model"] == mtype]
        for otag in ("ludrp20", "ludrp50", "lap30", "uni30", "flip25"):
            a_ep = np.mean([s[otag]["AUROC_epi"] for s in sub])
            a_al = np.mean([s[otag]["AUROC_alea"] for s in sub])
            h0, r0 = np.mean([s[otag]["HW_AUROC_lam0.0"] for s in sub]), np.mean([s[otag]["WidthRatio_lam0.0"] for s in sub])
            h1, r1 = np.mean([s[otag]["HW_AUROC_lam1.0"] for s in sub]), np.mean([s[otag]["WidthRatio_lam1.0"] for s in sub])
            print(f"    {otag:8s} | AUROC_epi={a_ep:.4f} | AUROC_alea={a_al:.4f} | AleaOnly: {h0:.4f} ({r0:.2f}x) | TotalVar: {h1:.4f} ({r1:.2f}x)")

    out_json = OUT_DIR / "paper1_ctrpv2_coldcell_complete_summary.json"
    with open(out_json, "w") as f:
        json.dump({"records": all_records}, f, indent=2)
    print(f"\n✓ ALL CTRPv2 TABLES & CHECKPOINTS SAVED TO: {out_json}")

def main():
    global DATA_ROOT, BASE_OUT_ROOT, ZEN_ROOT, CTRP_RESDIR, OUT_DIR, CACHE_DIR, CKPT_DIR
    ap = argparse.ArgumentParser(description="External 5-Fold Cold-Cell CTRPv2 Benchmark (Zero Retuning)")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory containing DrEvalPy CTRPv2 & LUDRP Zenodo files")
    ap.add_argument("--out-dir", type=str, default=None, help="Root output directory")
    ap.add_argument("--zenodo-dir", type=str, default=None, help="Optional path to LUDRP CTRPv2 baseline results folder")
    ap.add_argument("--colab", action="store_true", help="Mount Google Drive when running on Colab")
    args = ap.parse_args()
    DATA_ROOT, BASE_OUT_ROOT = resolve_roots(args.data_dir, args.out_dir, mount_colab=args.colab)
    ZEN_ROOT    = DATA_ROOT / "ludrp_zenodo_data"
    CTRP_RESDIR = Path(args.zenodo_dir).resolve() if args.zenodo_dir else (ZEN_ROOT / "ctrpv2_benchmark" / "results")
    OUT_DIR     = BASE_OUT_ROOT / "paper1_ctrpv2_coldcell_final"
    CACHE_DIR   = OUT_DIR / "pred_cache"
    CKPT_DIR    = OUT_DIR / "model_ckpts"
    run_all()

if __name__ == "__main__":
    main()
