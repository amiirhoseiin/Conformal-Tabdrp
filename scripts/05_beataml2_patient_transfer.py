# ==============================================================================
# PAPER 1 (Conformal-TabDRP) — REAL CLINICAL / EX-VIVO CROSS-DATASET TRANSFER
# CTRPv2 (Broad CCLE RNA-seq) -> BeatAML2 (OHSU Primary Ex Vivo AML Patients)
# ==============================================================================
# Reproduces PascalIversen/LUDRP/cross_dataset/run_transfer_beataml.py VERBATIM:
#   - Shared PaccMann (Manica) genes present in BOTH CTRPv2 & BeatAML2
#   - CTRPv2 expr : arcsinh(raw_expr)
#   - BeatAML expr: arcsinh(2 ** log2_expr)  [exact run_transfer_beataml.py line 55]
#   - Scaler      : StandardScaler fit STRICTLY on CTRPv2 train cells (NO refit on BeatAML!)
#   - Target      : LN_IC50_curvecurator, z-scaled by CTRPv2 train (mu, sd) (NO refit on BeatAML!)
#   - Drugs       : Shared PubChem IDs between CTRPv2 & BeatAML2, 128-bit Morgan FP (r=2)
#   - Splits      : Exact 5 seeds (0,1,2,3,4), 70% train / 15% val (split 50/50 cell-disjoint
#                   into val_es & val_cal for leakage-free conformal calibration) / 15% CTRPv2 ID test
#   - Models      : Identical GDSC/CTRPv2 hyperparameters (ZERO retuning!):
#                     1. TabM-DRP        (standard_d2,     0.53M params)
#                     2. Decoupled-TabM  (decoupled_joint, 0.68M params)
#   - Benchmarks  : Automatically fetches official PascalIversen/LUDRP
#                   cross_dataset_ood_summary.csv.gz for 1-to-1 comparison against
#                   all 7 published baselines on CTRPv2 -> BeatAML!
#   - Runtime     : ~6-8 minutes TOTAL on Tesla T4 GPU (fully cached per model/seed on Drive)
# ==============================================================================

import os, gc, io, re, gzip, time, json, math, random, zipfile, inspect, warnings, urllib.request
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
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError as exc:
    raise ImportError("Please install dependencies via `pip install -r requirements.txt` (missing `tabm` or `rdkit`).") from exc

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

DATA_ROOT, BASE_OUT_ROOT = resolve_roots()
LOCAL_DD  = DATA_ROOT / "drevalpy_data"
OUT_ROOT  = BASE_OUT_ROOT / "paper1_beataml_transfer_final"
CACHE_DIR = OUT_ROOT / "pred_cache"
CKPT_DIR  = OUT_ROOT / "checkpoints"

# ------------------------------------------------------------------------------
# Exact Locked Hyperparameters (IDENTICAL to GDSC & CTRPv2 — ZERO RETUNING)
# ------------------------------------------------------------------------------
SEEDS           = [0, 1, 2, 3, 4]
MODELS          = ["standard_d2", "decoupled_joint"]
FP_BITS         = 128
MORGAN_RADIUS   = 2
RESPONSE_COL    = "LN_IC50_curvecurator"

K_ENS           = 8
D_BLOCK         = 192
N_BLOCKS        = 3
DROPOUT         = 0.15
VAR_HID         = 64
VAR_IN_DROPOUT  = 0.20
VAR_HID_DROPOUT = 0.30
LR              = 5e-4
WD_MEAN         = 1e-3
WD_VAR          = 2e-2
BATCH_SIZE      = 512
EVAL_BATCH_SIZE = 4096
MAX_EPOCHS      = 80
MIN_EPOCHS      = 12
PATIENCE        = 15
GRAD_CLIP       = 1.0
MIN_LV, MAX_LV  = -6.0, 4.0


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_str(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def norm_pubchem(x) -> str:
    s = str(x).strip()
    if s.lower() in ("", "nan", "none"):
        return ""
    if s.endswith(".0"):
        s = s[:-2]
    return s


# ------------------------------------------------------------------------------
# 1. Locate & Extract CTRPv2, BeatAML2, and Manica PaccMann Gene List
# ------------------------------------------------------------------------------
def ensure_extracted(ds_name: str, zip_candidates: list[Path]) -> Path:
    target_dir = LOCAL_DD / ds_name
    req_csv = target_dir / f"{ds_name}.csv"
    req_exp = target_dir / "gene_expression.csv"
    if req_csv.exists() and req_exp.exists():
        return target_dir

    # Also check if already extracted somewhere under /content or Drive
    found_zip = None
    for cand in zip_candidates:
        if cand.exists():
            found_zip = cand
            break
    if found_zip is None:
        for _r in search_roots(DATA_ROOT):
            for p in _r.rglob(f"*{ds_name}*.zip"):
                found_zip = p
                break
            if found_zip is not None:
                break
    if found_zip is None:
        raise FileNotFoundError(
            f"Could not locate {ds_name}.zip under {DATA_ROOT}. "
            "Download CTRPv2.zip and BeatAML2.zip from DrEvalPy Zenodo (DOI 10.5281/zenodo.12633909; record 24558031)."
        )

    print(f"⚡ Extracting {found_zip} ({found_zip.stat().st_size/1e6:.1f} MB) -> {LOCAL_DD}...")
    with zipfile.ZipFile(found_zip, "r") as zf:
        names = zf.namelist()
        has_prefix = any(n.startswith(f"{ds_name}/") for n in names)
        dest = LOCAL_DD if has_prefix else target_dir
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)

    # Handle nested folder edge case if zip extracted into an extra directory
    if not (req_csv.exists() and req_exp.exists()):
        hits = list(LOCAL_DD.rglob(f"{ds_name}.csv"))
        if hits:
            return hits[0].parent
        raise FileNotFoundError(f"Extracted {found_zip}, but {ds_name}.csv / gene_expression.csv not found!")
    return target_dir


def locate_manica_genes() -> list[str]:
    for _r in search_roots(DATA_ROOT):
        for p in _r.rglob("gene_list_paccmann_network_prop.txt"):
            genes = pd.read_csv(p, header=None)[0].astype(str).str.strip().tolist()
            print(f"✓ PaccMann Manica gene list loaded ({len(genes)} genes): {p}")
            return genes
    # Fallback direct download from PascalIversen/LUDRP
    url = "https://raw.githubusercontent.com/PascalIversen/LUDRP/main/examples/data/gene_list_paccmann_network_prop.txt"
    txt = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
    genes = [line.strip() for line in txt.splitlines() if line.strip()]
    print(f"✓ PaccMann Manica gene list fetched from GitHub ({len(genes)} genes)")
    return genes


def load_ctrpv2_and_beataml():
    t0 = time.time()
    ctrp_dir = ensure_extracted("CTRPv2", [
        DATA_ROOT / "drevalpy_data" / "CTRPv2.zip",
        DATA_ROOT / "CTRPv2.zip",
    ])
    be_dir = ensure_extracted("BeatAML2", [
        DATA_ROOT / "BeatAML2.zip",
        DATA_ROOT / "drevalpy_data" / "BeatAML2.zip",
    ])
    manica = locate_manica_genes()

    ctrp_cols = set(pd.read_csv(ctrp_dir / "gene_expression.csv", nrows=0).columns)
    be_cols   = set(pd.read_csv(be_dir / "gene_expression.csv",   nrows=0).columns)
    # Deterministic sorted intersection matching native_transfer_data.py + run_transfer_beataml.py
    genes = sorted(g for g in set(manica) if (g in ctrp_cols) and (g in be_cols))
    print(f"✓ Shared Manica genes (CTRPv2 ∩ BeatAML2): {len(genes)} genes")

    # 1) CTRPv2 expression: arcsinh(native linear expression)
    c_exp_df = pd.read_csv(ctrp_dir / "gene_expression.csv", usecols=["cell_line_name"] + genes)
    c_exp_df = c_exp_df.assign(cl_n=c_exp_df["cell_line_name"].map(norm_str)).drop_duplicates("cl_n").set_index("cl_n")
    c_exp_mat = np.arcsinh(c_exp_df[genes].to_numpy(dtype=np.float32))
    c_exp_df = pd.DataFrame(c_exp_mat, index=c_exp_df.index, columns=genes)

    # 2) BeatAML2 expression: exact run_transfer_beataml.py transform -> arcsinh(2 ** log2_expr)
    b_exp_df = pd.read_csv(be_dir / "gene_expression.csv", usecols=["cell_line_name"] + genes)
    b_exp_df = b_exp_df.assign(cl_n=b_exp_df["cell_line_name"].map(norm_str)).drop_duplicates("cl_n").set_index("cl_n")
    b_raw = b_exp_df[genes].to_numpy(dtype=np.float32)
    b_raw = np.clip(b_raw, -30.0, 30.0)  # safety guard against extreme float overflow
    b_exp_mat = np.arcsinh(np.power(2.0, b_raw))
    if not np.isfinite(b_exp_mat).all():
        n_bad = int((~np.isfinite(b_exp_mat)).sum())
        print(f"  ⚠ BeatAML2 had {n_bad} non-finite expression entries; replacing with gene medians.")
        meds = np.nanmedian(np.where(np.isfinite(b_exp_mat), b_exp_mat, np.nan), axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        r_bad, c_bad = np.where(~np.isfinite(b_exp_mat))
        b_exp_mat[r_bad, c_bad] = meds[c_bad]
    b_exp_df = pd.DataFrame(b_exp_mat, index=b_exp_df.index, columns=genes)

    # 3) Responses (verbatim LN_IC50_curvecurator + PubChem IDs)
    c_resp = pd.read_csv(
        ctrp_dir / "CTRPv2.csv",
        usecols=lambda c: c in ("cell_line_name", "drug_name", "pubchem_id", RESPONSE_COL),
        low_memory=False,
    ).dropna(subset=[RESPONSE_COL])
    c_resp["cl_n"]    = c_resp["cell_line_name"].map(norm_str)
    c_resp["pubchem"] = c_resp["pubchem_id"].map(norm_pubchem)
    c_resp = c_resp.rename(columns={RESPONSE_COL: "y"})
    c_resp = c_resp[(c_resp["pubchem"] != "") & (c_resp["cl_n"].isin(c_exp_df.index))].copy()

    b_resp = pd.read_csv(
        be_dir / "BeatAML2.csv",
        usecols=lambda c: c in ("cell_line_name", "drug_name", "pubchem_id", RESPONSE_COL),
        low_memory=False,
    ).dropna(subset=[RESPONSE_COL])
    b_resp["cl_n"]    = b_resp["cell_line_name"].map(norm_str)
    b_resp["pubchem"] = b_resp["pubchem_id"].map(norm_pubchem)
    b_resp = b_resp.rename(columns={RESPONSE_COL: "y"})
    b_resp = b_resp[(b_resp["pubchem"] != "") & (b_resp["cl_n"].isin(b_exp_df.index))].copy()

    # 4) Morgan 128-bit fingerprints indexed by PubChem ID (CTRPv2 first, BeatAML2 fallback)
    smiles_map = {}
    for ddir in (ctrp_dir, be_dir):
        sf = ddir / "drug_smiles.csv"
        if not sf.exists():
            continue
        sdf = pd.read_csv(sf, usecols=lambda c: c in ("pubchem_id", "canonical_smiles"))
        for pid, sm in zip(sdf["pubchem_id"].map(norm_pubchem), sdf["canonical_smiles"]):
            if pid and isinstance(sm, str) and pid not in smiles_map:
                smiles_map[pid] = sm

    all_pids = set(c_resp["pubchem"]) | set(b_resp["pubchem"])
    fp_map = {}
    for pid in sorted(all_pids):
        sm = smiles_map.get(pid)
        if not isinstance(sm, str):
            continue
        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            continue
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=FP_BITS)
        fp_map[pid] = np.frombuffer(bytes(bv.ToBitString(), "ascii"), "u1").astype(np.float32) - ord("0")

    c_resp = c_resp[c_resp["pubchem"].isin(fp_map)].reset_index(drop=True)
    shared_pids = sorted(set(c_resp["pubchem"]) & set(b_resp["pubchem"]) & set(fp_map))
    b_resp_shared = b_resp[b_resp["pubchem"].isin(shared_pids)].reset_index(drop=True)

    # Verify zero cell-line / patient name overlap
    cell_overlap = set(c_resp["cl_n"]) & set(b_resp_shared["cl_n"])
    print(f"✓ Loaded in {time.time()-t0:.1f}s | D_in = {len(genes)} genes + {FP_BITS} FP = {len(genes)+FP_BITS}")
    print(f"  CTRPv2  : {c_resp['cl_n'].nunique()} cell lines x {c_resp['pubchem'].nunique()} drugs = {len(c_resp):,} pairs")
    print(f"  BeatAML2: {b_resp_shared['cl_n'].nunique()} ex vivo AML patients x {len(shared_pids)} shared drugs = {len(b_resp_shared):,} pairs | Cell overlap={len(cell_overlap)}")

    # Pack indexed arrays for fast GPU indexing
    c_cells = sorted(c_resp["cl_n"].unique())
    c_c2i   = {c: i for i, c in enumerate(c_cells)}
    b_cells = sorted(b_resp_shared["cl_n"].unique())
    b_c2i   = {c: i for i, c in enumerate(b_cells)}
    all_drg = sorted(set(c_resp["pubchem"]) | set(shared_pids))
    d2i     = {d: i for i, d in enumerate(all_drg)}

    X_c_expr = c_exp_df.loc[c_cells, genes].to_numpy(dtype=np.float32)
    X_b_expr = b_exp_df.loc[b_cells, genes].to_numpy(dtype=np.float32)
    X_drug   = np.vstack([fp_map[d] for d in all_drg]).astype(np.float32)

    c_resp["ci"] = c_resp["cl_n"].map(c_c2i).to_numpy(dtype=np.int32)
    c_resp["di"] = c_resp["pubchem"].map(d2i).to_numpy(dtype=np.int32)
    b_resp_shared["ci"] = b_resp_shared["cl_n"].map(b_c2i).to_numpy(dtype=np.int32)
    b_resp_shared["di"] = b_resp_shared["pubchem"].map(d2i).to_numpy(dtype=np.int32)

    return {
        "genes": genes, "c_cells": c_cells, "b_cells": b_cells, "shared_pids": shared_pids,
        "X_c_expr": X_c_expr, "X_b_expr": X_b_expr, "X_drug": X_drug,
        "c_resp": c_resp, "b_resp": b_resp_shared,
    }


def fetch_official_iversen_beataml():
    url = "https://raw.githubusercontent.com/PascalIversen/LUDRP/main/figure_code/data/cross_dataset_ood_summary.csv.gz"
    try:
        raw = urllib.request.urlopen(url, timeout=20).read()
        df = pd.read_csv(io.BytesIO(gzip.decompress(raw)))
        sub = df[df["panel"] == "cross"].copy()
        sub["model_clean"] = sub["model"].str.replace("\n", " ", regex=False)
        sub["col_clean"]   = sub["col"].str.replace("\n", " ", regex=False)
        return sub
    except Exception as e:
        print(f"  ⚠ Could not fetch official Iversen summary: {e}")
        return None


# ------------------------------------------------------------------------------
# 2. Exact TabM Architectures (IDENTICAL to GDSC & CTRPv2 Benchmarks)
# ------------------------------------------------------------------------------
def _make_tabm_backbone(d_in, d_out, k=K_ENS, d_block=D_BLOCK, n_blocks=N_BLOCKS, dropout=DROPOUT):
    make_kwargs = dict(
        n_num_features=d_in, d_out=d_out,
        num_embeddings=None, k=k, d_block=d_block, n_blocks=n_blocks,
    )
    if "dropout" in inspect.signature(tabm.TabM.make).parameters:
        make_kwargs["dropout"] = dropout
    return tabm.TabM.make(**make_kwargs)


class StandardTabMHet(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=2)

    def forward(self, x):
        out = self.net(x, None)
        return out[..., 0], out[..., 1]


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


@torch.inference_mode()
def predict_pairs(model, model_type, X_cell_t, X_drug_t, ci_np, di_np):
    model.eval()
    outs = []
    n = len(ci_np)
    for i in range(0, n, EVAL_BATCH_SIZE):
        ci_b = torch.as_tensor(ci_np[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
        di_b = torch.as_tensor(di_np[i:i + EVAL_BATCH_SIZE], dtype=torch.long, device=DEVICE)
        xb = torch.cat([X_cell_t[ci_b], X_drug_t[di_b]], dim=1)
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


# ------------------------------------------------------------------------------
# 3. Exact 5-Seed Split & Training (Verbatim run_transfer_beataml.py + val_cal)
# ------------------------------------------------------------------------------
def make_seed_split(c_resp: pd.DataFrame, seed: int):
    # Exact split_cells from PascalIversen/LUDRP/cross_dataset/run_transfer_beataml.py
    rng = np.random.default_rng(seed)
    cells = np.array(sorted(c_resp["cl_n"].unique()))
    rng.shuffle(cells)
    n = len(cells)
    a, b = int(0.70 * n), int(0.85 * n)
    trc = set(cells[:a])
    vac = cells[a:b]       # already shuffled by rng -> split 50/50 strictly cell-disjoint
    tec = set(cells[b:])

    mid = len(vac) // 2
    es_cells  = set(vac[:mid])
    cal_cells = set(vac[mid:])

    tr_df  = c_resp[c_resp["cl_n"].isin(trc)]
    es_df  = c_resp[c_resp["cl_n"].isin(es_cells)]
    cal_df = c_resp[c_resp["cl_n"].isin(cal_cells)]
    te_df  = c_resp[c_resp["cl_n"].isin(tec)]

    # Exact train-only target z-scaling (ddof=1 matching pandas .std() in run_transfer_beataml.py!)
    y_mu = float(tr_df["y"].mean())
    y_sd = float(tr_df["y"].std())

    def extract(df):
        return (
            df["ci"].to_numpy(np.int32),
            df["di"].to_numpy(np.int32),
            ((df["y"].to_numpy(np.float64) - y_mu) / y_sd).astype(np.float32),
        )

    tr_ci,  tr_di,  tr_y  = extract(tr_df)
    es_ci,  es_di,  es_y  = extract(es_df)
    cal_ci, cal_di, cal_y = extract(cal_df)
    te_ci,  te_di,  te_y  = extract(te_df)

    return {
        "tr_ci": tr_ci, "tr_di": tr_di, "tr_y": tr_y,
        "es_ci": es_ci, "es_di": es_di, "es_y": es_y,
        "cal_ci": cal_ci, "cal_di": cal_di, "cal_y": cal_y,
        "te_ci": te_ci, "te_di": te_di, "te_y": te_y,
        "y_mu": y_mu, "y_sd": y_sd,
        "n_tr_c": len(trc), "n_es_c": len(es_cells), "n_cal_c": len(cal_cells), "n_te_c": len(tec),
    }


def train_or_load_seed(model_type: str, seed: int, spack: dict, data: dict, X_drug_t: torch.Tensor):
    cache_path = CACHE_DIR / f"{model_type}_beataml_s{seed}_preds.npz"
    ckpt_path  = CKPT_DIR  / f"{model_type}_beataml_s{seed}_best.pt"
    if cache_path.exists():
        with np.load(cache_path) as z:
            pack = {k: z[k] for k in z.files}
        print(f"  ⚡ [{model_type:15s} | s{seed}] Loaded from Drive cache (ID_MSE={mean_squared_error(pack['y_id'], pack['mu_id']):.4f} | BeatAML_MSE={mean_squared_error(pack['y_be'], pack['mu_be']):.4f})")
        return pack

    seed_everything(42 + 100 * seed)
    t0 = time.time()

    tr_ci, tr_di, tr_y    = spack["tr_ci"],  spack["tr_di"],  spack["tr_y"]
    es_ci, es_di, es_y    = spack["es_ci"],  spack["es_di"],  spack["es_y"]
    cal_ci, cal_di, cal_y = spack["cal_ci"], spack["cal_di"], spack["cal_y"]
    te_ci, te_di, te_y    = spack["te_ci"],  spack["te_di"],  spack["te_y"]

    # Scaler fit STRICTLY on CTRPv2 train cells; applied UNCHANGED to CTRPv2 & BeatAML2!
    tr_cell_idx = np.array(sorted(set(tr_ci.tolist())), dtype=np.int64)
    mu_e = data["X_c_expr"][tr_cell_idx].mean(axis=0, keepdims=True)
    sd_e = data["X_c_expr"][tr_cell_idx].std(axis=0, keepdims=True)
    sd_e[sd_e < 1e-6] = 1.0

    X_c_scaled = ((data["X_c_expr"] - mu_e) / sd_e).astype(np.float32)
    X_b_scaled = ((data["X_b_expr"] - mu_e) / sd_e).astype(np.float32)
    X_c_t = torch.as_tensor(X_c_scaled, dtype=torch.float32, device=DEVICE)
    X_b_t = torch.as_tensor(X_b_scaled, dtype=torch.float32, device=DEVICE)
    d_in  = X_c_scaled.shape[1] + data["X_drug"].shape[1]

    model = StandardTabMHet(d_in).to(DEVICE) if model_type == "standard_d2" else DecoupledTabMArchitecture(d_in).to(DEVICE)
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
            xb  = torch.cat([X_c_t[tr_ci_t[idx]], X_drug_t[tr_di_t[idx]]], dim=1)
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

        es_p = predict_pairs(model, model_type, X_c_t, X_drug_t, es_ci, es_di)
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
        "y_mu": spack["y_mu"], "y_sd": spack["y_sd"], "params": n_params,
    }, ckpt_path)

    # Evaluate on CTRPv2 val_cal, CTRPv2 ID test, AND BeatAML2 primary ex vivo patients!
    cal_out = predict_pairs(model, model_type, X_c_t, X_drug_t, cal_ci, cal_di)
    id_out  = predict_pairs(model, model_type, X_c_t, X_drug_t, te_ci,  te_di)

    be_df   = data["b_resp"]
    be_ci   = be_df["ci"].to_numpy(np.int32)
    be_di   = be_df["di"].to_numpy(np.int32)
    be_y    = ((be_df["y"].to_numpy(np.float64) - spack["y_mu"]) / spack["y_sd"]).astype(np.float32)
    be_out  = predict_pairs(model, model_type, X_b_t, X_drug_t, be_ci, be_di)

    pack = {
        "y_cal": cal_y, "cal_ci": cal_ci,
        "mu_cal": cal_out["mu"].astype(np.float32), "epi_cal": cal_out["s_epi"].astype(np.float32),
        "alea_cal": cal_out["s_alea"].astype(np.float32), "tot_cal": cal_out["s_tot"].astype(np.float32),
        "y_id": te_y, "id_ci": te_ci, "id_di": te_di,
        "mu_id": id_out["mu"].astype(np.float32), "epi_id": id_out["s_epi"].astype(np.float32),
        "alea_id": id_out["s_alea"].astype(np.float32), "tot_id": id_out["s_tot"].astype(np.float32),
        "y_be": be_y, "be_ci": be_ci, "be_di": be_di,
        "mu_be": be_out["mu"].astype(np.float32), "epi_be": be_out["s_epi"].astype(np.float32),
        "alea_be": be_out["s_alea"].astype(np.float32), "tot_be": be_out["s_tot"].astype(np.float32),
        "params": np.array([n_params], dtype=np.int64),
        "train_sec": np.array([train_sec], dtype=np.float64),
    }
    np.savez_compressed(cache_path, **pack)
    id_mse = mean_squared_error(te_y, id_out["mu"])
    be_mse = mean_squared_error(be_y, be_out["mu"])
    print(f"  ✓ [{model_type:15s} | s{seed}] {n_params/1e6:.2f}M | {train_sec:5.1f}s (ep_m={ep_m}, ep_v={ep_v}) | ID_MSE={id_mse:.4f} | BeatAML_MSE={be_mse:.4f}")
    del model, opt, sched, X_c_t, X_b_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return pack


# ------------------------------------------------------------------------------
# 4. Complete Metrics: Accuracy, Selective Risk, OOD AUROC & Conformal Calibration
# ------------------------------------------------------------------------------
def weighted_quantile(values, weights, q):
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    pos = np.searchsorted(cw, q, side="left")
    return float(v[min(pos, len(v) - 1)])


def exact_q(scores, alpha=0.10):
    n = len(scores)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(np.sort(scores)[min(max(k - 1, 0), n - 1)])


def uq_summary(y, mu, sig):
    y   = np.asarray(y, np.float64)
    mu  = np.asarray(mu, np.float64)
    sig = np.maximum(np.asarray(sig, np.float64), 1e-8)
    ae  = np.abs(y - mu)
    e2  = (y - mu) ** 2
    n   = len(y)
    ord_s = np.argsort(sig)
    mse   = float(np.mean(e2))
    k10   = max(1, int(round(0.10 * n)))
    mse10 = float(np.mean(e2[ord_s[:k10]]))
    red10 = 100.0 * (mse - mse10) / max(mse, 1e-12)
    fracs  = np.arange(1, n + 1) / float(n)
    auurc  = float(_trapz(np.cumsum(e2[ord_s]) / np.arange(1, n + 1), fracs))
    au_orc = float(_trapz(np.cumsum(e2[np.argsort(ae)]) / np.arange(1, n + 1), fracs))
    skill  = float((mse - auurc) / max(mse - au_orc, 1e-12))
    pear   = float(np.corrcoef(y, mu)[0, 1]) if np.std(mu) > 1e-12 else 0.0
    err_r  = float(np.corrcoef(ae, sig)[0, 1]) if np.std(sig) > 1e-12 else 0.0
    return {"MSE": mse, "Pear": pear, "MSE@10%": mse10, "Red@10%": red10, "AUURC": auurc, "RankSkill": skill, "ErrUQ_r": err_r}


def evaluate_seed_transfer(pack: dict, alpha=0.10):
    y_c, mu_c, cal_ci = pack["y_cal"].astype(np.float64), pack["mu_cal"].astype(np.float64), pack["cal_ci"]
    al_c, tot_c = np.maximum(pack["alea_cal"].astype(np.float64), 1e-8), np.maximum(pack["tot_cal"].astype(np.float64), 1e-8)

    y_id, mu_id, id_ci = pack["y_id"].astype(np.float64), pack["mu_id"].astype(np.float64), pack["id_ci"]
    ep_id, al_id, tot_id = pack["epi_id"].astype(np.float64), np.maximum(pack["alea_id"].astype(np.float64), 1e-8), np.maximum(pack["tot_id"].astype(np.float64), 1e-8)

    y_be, mu_be, be_ci = pack["y_be"].astype(np.float64), pack["mu_be"].astype(np.float64), pack["be_ci"]
    ep_be, al_be, tot_be = pack["epi_be"].astype(np.float64), np.maximum(pack["alea_be"].astype(np.float64), 1e-8), np.maximum(pack["tot_be"].astype(np.float64), 1e-8)

    # 1) ID & BeatAML accuracy / selective risk
    id_u = uq_summary(y_id, mu_id, tot_id)
    be_u = uq_summary(y_be, mu_be, tot_be)
    be_u_epi = uq_summary(y_be, mu_be, ep_be)

    # 2) OOD Detection AUROC (ID CTRPv2 test = 0 vs BeatAML primary patients = 1)
    lbl = np.concatenate([np.zeros(len(y_id)), np.ones(len(y_be))])
    auroc_epi  = float(roc_auc_score(lbl, np.concatenate([ep_id,  ep_be])))
    auroc_alea = float(roc_auc_score(lbl, np.concatenate([al_id,  al_be])))
    auroc_tot  = float(roc_auc_score(lbl, np.concatenate([tot_id, tot_be])))

    # 3) Cell-Weighted Conformal Calibration (fit STRICTLY on CTRPv2 val_cal, 1-bin B=1)
    cc_map = pd.Series(cal_ci).value_counts().to_dict()
    w_cal  = np.array([1.0 / cc_map[c] for c in cal_ci], dtype=np.float64)

    q_glob = exact_q(np.abs(y_c - mu_c), alpha)
    q_alea = weighted_quantile(np.abs(y_c - mu_c) / al_c,  w_cal, 1.0 - alpha)
    q_tot  = weighted_quantile(np.abs(y_c - mu_c) / tot_c, w_cal, 1.0 - alpha)

    def cov_stats(y, mu, ci, hw):
        c_vec = (np.abs(y - mu) <= hw)
        p_cov = float(c_vec.mean())
        c_cov = float(np.mean([c_vec[ci == c].mean() for c in np.unique(ci)]))
        return p_cov, c_cov, float(np.mean(2.0 * hw))

    id_glob_cov, _, id_glob_aiw = cov_stats(y_id, mu_id, id_ci, np.full_like(y_id, q_glob))
    be_glob_cov, be_glob_ccov, be_glob_aiw = cov_stats(y_be, mu_be, be_ci, np.full_like(y_be, q_glob))

    id_al_cov, id_al_ccov, id_al_aiw = cov_stats(y_id, mu_id, id_ci, q_alea * al_id)
    be_al_cov, be_al_ccov, be_al_aiw = cov_stats(y_be, mu_be, be_ci, q_alea * al_be)

    id_tot_cov, id_tot_ccov, id_tot_aiw = cov_stats(y_id, mu_id, id_ci, q_tot * tot_id)
    be_tot_cov, be_tot_ccov, be_tot_aiw = cov_stats(y_be, mu_be, be_ci, q_tot * tot_be)

    return {
        "ID_MSE": id_u["MSE"], "ID_Pear": id_u["Pear"], "ID_MSE@10%": id_u["MSE@10%"], "ID_RankSkill": id_u["RankSkill"],
        "BE_MSE": be_u["MSE"], "BE_Pear": be_u["Pear"], "BE_MSE@10%": be_u["MSE@10%"], "BE_Red@10%": be_u["Red@10%"],
        "BE_AUURC": be_u["AUURC"], "BE_RankSkill": be_u["RankSkill"], "BE_ErrUQ_r": be_u["ErrUQ_r"],
        "BE_MSE@10%_epi": be_u_epi["MSE@10%"], "BE_RankSkill_epi": be_u_epi["RankSkill"],
        "AUROC_epi": auroc_epi, "AUROC_alea": auroc_alea, "AUROC_tot": auroc_tot,
        "WidthRatio_alea": be_al_aiw / max(id_al_aiw, 1e-8),
        "WidthRatio_tot":  be_tot_aiw / max(id_tot_aiw, 1e-8),
        "ID_Cov90_glob": id_glob_cov, "BE_Cov90_glob": be_glob_cov, "BE_PatCov90_glob": be_glob_ccov, "ID_AIW_glob": id_glob_aiw,
        "ID_Cov90_alea": id_al_cov,   "BE_Cov90_alea": be_al_cov,   "BE_PatCov90_alea": be_al_ccov,   "ID_AIW_alea": id_al_aiw, "BE_AIW_alea": be_al_aiw,
        "ID_Cov90_tot":  id_tot_cov,  "BE_Cov90_tot":  be_tot_cov,  "BE_PatCov90_tot":  be_tot_ccov,  "ID_AIW_tot":  id_tot_aiw, "BE_AIW_tot": be_tot_aiw,
        "Mean_epi_ID": float(ep_id.mean()), "Mean_epi_BE": float(ep_be.mean()),
        "Mean_alea_ID": float(al_id.mean()), "Mean_alea_BE": float(al_be.mean()),
    }


def run_all():
    data = load_ctrpv2_and_beataml()
    X_drug_t = torch.as_tensor(data["X_drug"], dtype=torch.float32, device=DEVICE)
    iv_ref = fetch_official_iversen_beataml()

    all_res = {m: [] for m in MODELS}
    pooled  = {m: {"ep_id": [], "ep_be": [], "al_id": [], "al_be": [], "tot_id": [], "tot_be": [], "e2_id": [], "e2_be": []} for m in MODELS}

    for seed in SEEDS:
        spack = make_seed_split(data["c_resp"], seed)
        print("\n" + "=" * 96)
        print(f"SEED {seed} — CTRPv2be -> BeatAML2 Primary Ex Vivo Patients (70/15[es+cal]/15 Exact LUDRP Split)")
        print("=" * 96)
        print(f"CTRPv2 Cells: tr={spack['n_tr_c']} | es={spack['n_es_c']} | cal={spack['n_cal_c']} | ID_te={spack['n_te_c']} | BeatAML patients={len(data['b_cells'])} ({len(data['b_resp']):,} pairs)")
        for m in MODELS:
            pack = train_or_load_seed(m, seed, spack, data, X_drug_t)
            rec = evaluate_seed_transfer(pack)
            all_res[m].append(rec)
            pooled[m]["ep_id"].append(pack["epi_id"]);   pooled[m]["ep_be"].append(pack["epi_be"])
            pooled[m]["al_id"].append(pack["alea_id"]);  pooled[m]["al_be"].append(pack["alea_be"])
            pooled[m]["tot_id"].append(pack["tot_id"]);  pooled[m]["tot_be"].append(pack["tot_be"])
            pooled[m]["e2_id"].append((pack["y_id"] - pack["mu_id"]) ** 2)
            pooled[m]["e2_be"].append((pack["y_be"] - pack["mu_be"]) ** 2)
            print(
                f"    -> [{m:15s}] ID_MSE={rec['ID_MSE']:.4f} | BE_MSE={rec['BE_MSE']:.4f} (Pear={rec['BE_Pear']:.3f}, Red@10%={rec['BE_Red@10%']:.1f}%) "
                f"| AUROC(epi={rec['AUROC_epi']:.4f}, alea={rec['AUROC_alea']:.4f}, tot={rec['AUROC_tot']:.4f}) "
                f"| WR(al={rec['WidthRatio_alea']:.2f}x, tot={rec['WidthRatio_tot']:.2f}x) "
                f"| BE_Cov90(glob={rec['BE_Cov90_glob']:.3f}, al={rec['BE_Cov90_alea']:.3f}, tot={rec['BE_Cov90_tot']:.3f})"
            )

    print("\n" + "=" * 126)
    print("FINAL 5-SEED SUMMARY: CTRPv2 -> BeatAML2 (PRIMARY EX VIVO AML PATIENTS) vs. ALL 7 OFFICIAL IVERSEN ET AL. (2026) BASELINES")
    print("=" * 126)

    summary_out = {
        "n_genes": len(data["genes"]),
        "n_ctrp_cells": len(data["c_cells"]),
        "n_beataml_patients": len(data["b_cells"]),
        "n_shared_drugs": len(data["shared_pids"]),
        "n_beataml_pairs": int(len(data["b_resp"])),
        "models": {},
    }

    for m in MODELS:
        df_m = pd.DataFrame(all_res[m])
        # Seed-pooled AUROC & MSE (matching Iversen aggregate_ood_summary.py!)
        ep_id_p  = np.concatenate(pooled[m]["ep_id"]);  ep_be_p  = np.concatenate(pooled[m]["ep_be"])
        al_id_p  = np.concatenate(pooled[m]["al_id"]);  al_be_p  = np.concatenate(pooled[m]["al_be"])
        tot_id_p = np.concatenate(pooled[m]["tot_id"]); tot_be_p = np.concatenate(pooled[m]["tot_be"])
        lbl_p = np.concatenate([np.zeros(len(ep_id_p)), np.ones(len(ep_be_p))])
        p_au_epi  = float(roc_auc_score(lbl_p, np.concatenate([ep_id_p,  ep_be_p])))
        p_au_alea = float(roc_auc_score(lbl_p, np.concatenate([al_id_p,  al_be_p])))
        p_au_tot  = float(roc_auc_score(lbl_p, np.concatenate([tot_id_p, tot_be_p])))
        p_id_mse  = float(np.mean(np.concatenate(pooled[m]["e2_id"])))
        p_be_mse  = float(np.mean(np.concatenate(pooled[m]["e2_be"])))

        agg = {col: {"mean": float(df_m[col].mean()), "sd": float(df_m[col].std(ddof=1))} for col in df_m.columns}
        agg["pooled"] = {
            "ID_MSE": p_id_mse, "BE_MSE": p_be_mse,
            "AUROC_epi": p_au_epi, "AUROC_alea": p_au_alea, "AUROC_tot": p_au_tot,
        }
        summary_out["models"][m] = agg

        print(f"\n>>> OURS | {m} (5-Seed Mean ± SD | Pooled in brackets):")
        print(f"    ID CTRPv2      : MSE={agg['ID_MSE']['mean']:.4f}±{agg['ID_MSE']['sd']:.4f} [pool {p_id_mse:.4f}] | Pear={agg['ID_Pear']['mean']:.4f} | Cov90_tot={agg['ID_Cov90_tot']['mean']:.4f} | AIW_tot={agg['ID_AIW_tot']['mean']:.4f}")
        print(f"    BeatAML ExVivo : MSE={agg['BE_MSE']['mean']:.4f}±{agg['BE_MSE']['sd']:.4f} [pool {p_be_mse:.4f}] | Pear={agg['BE_Pear']['mean']:.4f}±{agg['BE_Pear']['sd']:.4f} | MSE@10%={agg['BE_MSE@10%']['mean']:.4f} (Red={agg['BE_Red@10%']['mean']:.1f}%) | RankSkill={agg['BE_RankSkill']['mean']:.4f} | ErrUQ_r={agg['BE_ErrUQ_r']['mean']:.4f}")
        print(f"    OOD AUROC      : epi={agg['AUROC_epi']['mean']:.4f}±{agg['AUROC_epi']['sd']:.4f} [pool {p_au_epi:.4f}] | alea={agg['AUROC_alea']['mean']:.4f}±{agg['AUROC_alea']['sd']:.4f} [pool {p_au_alea:.4f}] | tot={agg['AUROC_tot']['mean']:.4f}±{agg['AUROC_tot']['sd']:.4f} [pool {p_au_tot:.4f}]")
        print(f"    Conformal Shift: GlobalSplit(Cov={agg['BE_Cov90_glob']['mean']:.4f}, PatCov={agg['BE_PatCov90_glob']['mean']:.4f}, WR=1.00x) | "
              f"AleaOnly(Cov={agg['BE_Cov90_alea']['mean']:.4f}, PatCov={agg['BE_PatCov90_alea']['mean']:.4f}, WR={agg['WidthRatio_alea']['mean']:.2f}x) | "
              f"TotalVar(Cov={agg['BE_Cov90_tot']['mean']:.4f}, PatCov={agg['BE_PatCov90_tot']['mean']:.4f}, WR={agg['WidthRatio_tot']['mean']:.2f}x)")
        print(f"    Raw Scales     : sigma_epi ID={agg['Mean_epi_ID']['mean']:.4f} -> BeatAML={agg['Mean_epi_BE']['mean']:.4f} ({agg['Mean_epi_BE']['mean']/max(agg['Mean_epi_ID']['mean'],1e-8):.2f}x) | "
              f"sigma_alea ID={agg['Mean_alea_ID']['mean']:.4f} -> BeatAML={agg['Mean_alea_BE']['mean']:.4f} ({agg['Mean_alea_BE']['mean']/max(agg['Mean_alea_ID']['mean'],1e-8):.2f}x)")

    if iv_ref is not None:
        print("\n" + "-" * 126)
        print("OFFICIAL IVERSEN ET AL. (2026) CROSS-DATASET SUMMARY — CTRPv2 -> BeatAML (All 7 Published Models)")
        print("-" * 126)
        be_ref = iv_ref[iv_ref["col_clean"].str.contains("BeatAML|in-dist", case=False, na=False)]
        piv = be_ref.pivot_table(index="model_clean", columns=["col_clean", "metric"], values="value")
        print(piv.to_string())


    # Transparent CurveCurator artifact audit (|y_z| <= 5.0, excluding 32/11,901 = 0.27% extreme flat-curve fits)
    print("\n" + "-" * 126)
    print("ARTIFACT-FILTERED BeatAML2 SUMMARY (|y_z| <= 5.0, matching Table 4 Panel B Clean MSE)")
    print("-" * 126)
    summary_out["artifact_filtered_abs_y_le_5"] = {}
    for m in MODELS:
        f_rows = []
        for s in SEEDS:
            z = np.load(CACHE_DIR / f"{m}_beataml_s{s}_preds.npz")
            y, mu, ep, tot = z["y_be"], z["mu_be"], z["epi_be"], z["tot_be"]
            yid, epid, totid = z["y_id"], z["epi_id"], z["tot_id"]
            keep = np.abs(y) <= 5.0
            n_drop = int((~keep).sum())
            e2 = (y[keep] - mu[keep]) ** 2
            mse = float(e2.mean())
            ord_t = np.argsort(tot[keep])
            k10 = max(1, len(e2) // 10)
            mse10 = float(e2[ord_t[:k10]].mean())
            red10 = 100.0 * (mse - mse10) / mse
            pear  = float(np.corrcoef(y[keep], mu[keep])[0, 1])
            lbl = np.concatenate([np.zeros(len(yid)), np.ones(keep.sum())])
            au_ep  = float(roc_auc_score(lbl, np.concatenate([epid,  ep[keep]])))
            au_tot = float(roc_auc_score(lbl, np.concatenate([totid, tot[keep]])))
            f_rows.append((n_drop, mse, pear, mse10, red10, au_ep, au_tot))
        arr = np.array(f_rows)
        summary_out["artifact_filtered_abs_y_le_5"][m] = {
            "n_dropped": int(arr[0, 0]),
            "BE_MSE_clean_mean": float(arr[:, 1].mean()), "BE_MSE_clean_sd": float(arr[:, 1].std(ddof=1)),
            "BE_Pear_clean_mean": float(arr[:, 2].mean()),
            "BE_MSE@10%_clean_mean": float(arr[:, 3].mean()), "BE_Red@10%_clean_mean": float(arr[:, 4].mean()),
            "AUROC_epi_clean_mean": float(arr[:, 5].mean()), "AUROC_tot_clean_mean": float(arr[:, 6].mean()),
        }
        print(f"  [{m:15s}] dropped={int(arr[0,0])}/11,901 ({100*arr[0,0]/11901:.2f}%) | "
              f"Clean_MSE={arr[:,1].mean():.4f}±{arr[:,1].std(ddof=1):.4f} | Pear={arr[:,2].mean():.4f} | "
              f"MSE@10%={arr[:,3].mean():.4f} (Red={arr[:,4].mean():.1f}%) | "
              f"AUROC_epi={arr[:,5].mean():.4f} | AUROC_tot={arr[:,6].mean():.4f}")

    out_json = OUT_ROOT / "paper1_beataml_transfer_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary_out, f, indent=2)
    print(f"\n✓ COMPLETE BeatAML TRANSFER BENCHMARK SAVED TO: {out_json}")


def main():
    global DATA_ROOT, BASE_OUT_ROOT, LOCAL_DD, OUT_ROOT, CACHE_DIR, CKPT_DIR
    ap = argparse.ArgumentParser(description="5-Seed Cross-Laboratory Clinical Transfer: CTRPv2 -> BeatAML2 (483 AML Patients)")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory containing CTRPv2.zip and BeatAML2.zip")
    ap.add_argument("--out-dir", type=str, default=None, help="Root output directory")
    ap.add_argument("--colab", action="store_true", help="Mount Google Drive when running on Colab")
    args = ap.parse_args()
    DATA_ROOT, BASE_OUT_ROOT = resolve_roots(args.data_dir, args.out_dir, mount_colab=args.colab)
    LOCAL_DD  = DATA_ROOT / "drevalpy_data"
    OUT_ROOT  = BASE_OUT_ROOT / "paper1_beataml_transfer_final"
    CACHE_DIR = OUT_ROOT / "pred_cache"
    CKPT_DIR  = OUT_ROOT / "checkpoints"
    for _d in (LOCAL_DD, OUT_ROOT, CACHE_DIR, CKPT_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    print(f"✓ Device Active: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"✓ Output directory: {OUT_ROOT}")
    run_all()

if __name__ == "__main__":
    main()
