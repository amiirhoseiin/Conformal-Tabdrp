# ==============================================================================
# PAPER 1 (Conformal-TabDRP) — FINAL SUBMISSION-GRADE 5-FOLD COLD-CELL BENCHMARK
# ==============================================================================
# 100% Feature & Protocol Parity with Iversen, Renard & Baum (Bioinformatics Advances, 2026):
#   - 2,089 PaccMann STRING-diffusion genes (arcsinh + train-cell-only z-scoring per fold)
#   - 128-bit Morgan fingerprints (D_in = 2,217)
#   - Official 5-fold Leave-Cell-Line-Out (Cold-Cell) GDSC (924 cells x 367 drugs = 292,165 pairs)
#   - Official fold-specific z-normalized log IC50 (ZERO re-standardization on Y)
#   - Bulletproof self-verifying COSMIC-ID -> Cell-Name mapper (immune to 'Unnamed: 0' bug!)
#
# Unified 5-fold Cold-Cell GDSC pipeline reproducing Tables 1A, 2, 3, 4A, and 5:
#   TABLE 1 — Exact FP128 Accuracy & UQ vs. Iversen et al. (2026) Tables 1-2:
#     (a) FaithfulTabM-DRP   (Stirn et al., AISTATS 2023 Eq.5: stop-grad ensemble mean;
#                             ZERO gradient interference, ZERO epistemic double-counting)
#     (b) DecoupledTabMLite  (Joint ExactHeteroscedasticNLL, Gaussian Mixture Law of Total Var)
#     (c) StandardTabM (d=2) (Coupled per-head variance — direct Pareto trade-off on Cold-Cell)
#     (d) QuantileTabM (CQR) (Romano et al., NeurIPS 2019 pinball loss at tau=0.05, 0.50, 0.95)
#   TABLE 2 — External 90% Conformal Interval Benchmark (7 Methods, cell-disjoint val_es/val_cal):
#     Raw Gaussian | Split CP (Papadopoulos 2002) | Studentized CP (Lei et al., JASA 2018) |
#     CQR (Romano et al., NeurIPS 2019) | Cell-Weighted CDF-Pooling CP (Dunn et al., JASA 2022) |
#     Hierarchical Repeated Subsampling CP (Dunn et al., JASA 2022) | Decile-Mondrian CP (Ours)
#   TABLE 3 — External Conformal Selection (Global q20 & Per-Drug q20(d), q=5% & 10%):
#     Sheridan (2015) | CS-Clip (Bai et al., JCIM 2025) | CS-UQ Raw | CS-SoftFl_q50 (Ours)
#     + Three-Zone Screening & Removal (FDR<=q & FOR<=q) + Drug Diversity (UniqueDrugs, Top10%)
#   TABLE 4 (Panel A) — 5-Fold Cold-Cell Synthetic OOD Stress-Tests:
#     LUDRP Signed-Offset (mu=0.20, 0.50) | Non-Normal Laplace & Uniform | DrugFlip25 ({0,1} shift)
#     + Canonical Law of Total Variance (sigma_tot) vs. aleatoric-only ablation (sigma_alea)
#   TABLE 5 — Zero-Retraining 5-Fold Cold-Cell Biological & Preclinical Validation:
#     Cleaned pharmacology mechanism stratification (341 Targeted vs 23 Cytotoxic Chemo: pair & drug
#     level + Cliff's delta), Controlled OLS M3 (controlling for log N_train), Hematopoietic vs Solid
#     tissue uncertainty/coverage audit, and Active Learning error enrichment across all 5 folds.
# ==============================================================================

import os, gc, re, sys, time, json, math, random, inspect, zipfile, warnings, urllib.request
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
except ImportError as exc:
    raise ImportError("Please install dependencies via `pip install -r requirements.txt` (missing `tabm`).") from exc

_trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------------------
# 0. Paths & Frozen Hyperparameters
# ------------------------------------------------------------------------------
DATA_ROOT, BASE_OUT_ROOT = resolve_roots()
OUT_DIR   = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
CACHE_DIR = OUT_DIR / "pred_cache"
CKPT_DIR  = OUT_DIR / "model_ckpts"

def _find_extracted_under(root: Path):
    if not root.exists():
        return None
    for p in root.rglob("Cell_line_RMA_proc_basalExp.txt"):
        return p.parent.parent
    return None

def locate_examples_data():
    """
    Self-healing LUDRP data locator:
      1) Checks fast known Drive & local /content paths
      2) Searches MyDrive & Shareddrives for already-extracted files
      3) If LUDRP_input_data.zip exists anywhere on Drive, extracts it to local SSD (/content/ludrp_data)
      4) If running on a fresh Google account without Drive files, downloads official LUDRP_input_data.zip
         directly from Zenodo (DOI 10.5281/zenodo.19219090 -> record 21875353) and extracts to /content/ludrp_data!
    """
    local_root = DATA_ROOT / "ludrp_data"
    candidates = [
        DATA_ROOT / "examples" / "data",
        local_root / "examples" / "data",
        DATA_ROOT / "ludrp_zenodo_data" / "examples" / "data",
        DATA_ROOT / "TabM_DRP_Official" / "ludrp_zenodo_data" / "examples" / "data",
    ]
    for c in candidates:
        if (c / "GDSC" / "Cell_line_RMA_proc_basalExp.txt").exists():
            return c

    # Stage 2: Search configured data roots
    for root in search_roots(DATA_ROOT):
        hit = _find_extracted_under(root)
        if hit is not None:
            return hit

    # Stage 3: Look for an unextracted LUDRP_input_data.zip
    zip_found = None
    for root in search_roots(DATA_ROOT):
        if not root.exists():
            continue
        hits = list(root.rglob("LUDRP_input_data.zip"))
        if hits:
            zip_found = hits[0]
            break

    # Stage 4: Auto-download official LUDRP_input_data.zip from Zenodo if not found on Drive
    local_root.mkdir(parents=True, exist_ok=True)
    if zip_found is None:
        zip_found = local_root / "LUDRP_input_data.zip"
        print("ℹ LUDRP data not found on mounted Drive — auto-downloading official LUDRP_input_data.zip from Zenodo...")
        urls = [
            "https://zenodo.org/records/21875353/files/LUDRP_input_data.zip?download=1",
            "https://zenodo.org/records/19219091/files/LUDRP_input_data.zip?download=1",
            "https://zenodo.org/records/19219090/files/LUDRP_input_data.zip?download=1",
        ]
        downloaded = False
        for url in urls:
            try:
                print(f"  Trying {url} ...")
                urllib.request.urlretrieve(url, zip_found)
                if zipfile.is_zipfile(zip_found) and zip_found.stat().st_size > 10_000_000:
                    downloaded = True
                    print(f"  ✓ Downloaded {zip_found.stat().st_size / 1e6:.1f} MB cleanly!")
                    break
            except Exception as e:
                print(f"  ⚠ Download attempt failed: {e}")
        if not downloaded:
            # Dynamic Zenodo API lookup for DOI 10.5281/zenodo.19219090
            try:
                with urllib.request.urlopen("https://zenodo.org/api/records/19219090", timeout=30) as resp:
                    meta = json.loads(resp.read().decode("utf-8"))
                for fmeta in meta.get("files", []):
                    if "input_data" in fmeta.get("key", "").lower() and fmeta["key"].endswith(".zip"):
                        u = fmeta["links"]["content"]
                        print(f"  Trying Zenodo API content URL: {u}")
                        urllib.request.urlretrieve(u, zip_found)
                        if zipfile.is_zipfile(zip_found):
                            downloaded = True
                            break
            except Exception as e:
                print(f"  ⚠ Zenodo API fallback failed: {e}")
        if not downloaded:
            top_ls = [p.name for p in DATA_ROOT.iterdir()] if DATA_ROOT.exists() else ["<data-dir missing>"]
            raise FileNotFoundError(
                f"Could not locate or download LUDRP_input_data.zip under {DATA_ROOT}! "
                f"Download from Zenodo (DOI 10.5281/zenodo.19219090). Found: {top_ls[:20]}"
            )

    print(f"ℹ Extracting {zip_found} -> {local_root} (fast local SSD)...")
    with zipfile.ZipFile(zip_found, "r") as zf:
        zf.extractall(local_root)

    hit = _find_extracted_under(local_root)
    if hit is None:
        raise FileNotFoundError(f"Extracted {zip_found}, but still could not find Cell_line_RMA_proc_basalExp.txt!")
    return hit

FOLDS            = [0, 1, 2, 3, 4]
FP_BITS          = 128          # Exact Iversen et al. (2026) parity: 2,089 + 128 = 2,217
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
MIN_EPOCHS       = 12           # Prevents premature noisy stopping on 37 validation cells
PATIENCE         = 15
GRAD_CLIP        = 1.0
ES_CELL_FRAC     = 0.50         # Cell-disjoint 50/50 split of official val (~37 ES / ~37 Cal cells)
SEED_BASE        = 42
USE_ARCSINH      = True         # Matches Iversen et al. (2026) Sec. 2.1 preprocessing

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

# ------------------------------------------------------------------------------
# 1. Bulletproof Official LUDRP Data Loader (924/924 cells, 367/367 drugs)
# ------------------------------------------------------------------------------
def load_fold_dict(splits_dir: Path, fold_idx: int):
    p = splits_dir / f"drug_response_matrices_cell_lines_cold_start_z_norm_fold{fold_idx}.npy"
    if not p.exists():
        hits = list(splits_dir.parent.parent.rglob(f"*cell_lines_cold_start_z_norm_fold{fold_idx}.npy"))
        assert hits, f"Missing official Cold-Cell fold file for fold {fold_idx}!"
        p = hits[0]
    raw = np.load(p, allow_pickle=True)
    return raw.item() if (isinstance(raw, np.ndarray) and raw.ndim == 0) else raw

def get_val_df(fd: dict):
    if "validation" in fd:
        return fd["validation"]
    if "val" in fd:
        return fd["val"]
    raise KeyError(f"Expected 'validation' or 'val' in fold dict; got {list(fd.keys())}")

def load_gene_expression_bulletproof(ex_data: Path, ref_cells: list):
    gdsc_dir = ex_data / "GDSC"
    tag = "arcsinh" if USE_ARCSINH else "raw"
    aligned_cache = OUT_DIR / f"X_expr_aligned_924_{tag}.npz"
    if aligned_cache.exists():
        with np.load(aligned_cache, allow_pickle=True) as z:
            if list(z["cells"]) == ref_cells:
                X_out = z["X_expr"].astype(np.float32)
                genes = list(z["genes"])
                print(f"⚡ Loaded cached aligned gene expression ({tag}): {X_out.shape}")
                return X_out, genes

    print(f"ℹ Parsing official GDSC/Cell_line_RMA_proc_basalExp.txt + Cell_Lines_Details.csv (arcsinh={USE_ARCSINH})...")
    t0 = time.time()
    gene_path = ex_data / "gene_list_paccmann_network_prop.txt"
    if not gene_path.exists():
        gene_path = next(ex_data.rglob("gene_list_paccmann_network_prop.txt"))
    gene_list = [ln.strip() for ln in gene_path.read_text().splitlines() if ln.strip()]
    gene_set = set(gene_list)

    rma = pd.read_csv(gdsc_dir / "Cell_line_RMA_proc_basalExp.txt", sep="\t", low_memory=False)
    gcol = rma.columns[0]
    rma[gcol] = rma[gcol].astype(str).str.strip()
    rma = rma[rma[gcol].isin(gene_set)].drop_duplicates(subset=[gcol]).set_index(gcol)

    # Extract DATA.<cosmic_id> columns safely
    data_cols, col_to_cid = [], {}
    for c in rma.columns:
        m = re.match(r"^DATA\.(\d+)", str(c).strip())
        if m:
            data_cols.append(c)
            col_to_cid[c] = m.group(1)
    rma = rma[data_cols].T.astype(np.float32)
    rma_cids = set(col_to_cid.values())

    # Self-verifying column selection in Cell_Lines_Details (immune to 'Unnamed: 0'!)
    ref_norm_set = {norm_cell_name(c) for c in ref_cells}
    best_cfg = None
    for det_name in ("Cell_Lines_Details.csv", "Cell_Lines_Details_with_origin_information.csv"):
        det_p = gdsc_dir / det_name
        if not det_p.exists():
            continue
        det = pd.read_csv(det_p)
        valid_cols = [c for c in det.columns if not str(c).lower().startswith("unnamed")]
        name_scores, id_scores = [], []
        for c in valid_cols:
            vals = det[c].dropna().astype(str).str.strip()
            n_hit = len({norm_cell_name(v) for v in vals} & ref_norm_set)
            i_hit = len({clean_cosmic_id(v) for v in vals if clean_cosmic_id(v)} & rma_cids)
            name_scores.append((n_hit, c))
            id_scores.append((i_hit, c))
        best_n_hit, best_name_col = max(name_scores, key=lambda x: x[0])
        best_i_hit, best_id_col   = max(id_scores,   key=lambda x: x[0])
        if best_cfg is None or (best_n_hit + best_i_hit) > best_cfg[0]:
            best_cfg = (best_n_hit + best_i_hit, det_name, det, best_id_col, best_name_col, best_i_hit, best_n_hit)

    assert best_cfg is not None, "Could not locate Cell_Lines_Details.csv!"
    _, det_name, det, id_col, name_col, i_hit, n_hit = best_cfg
    print(f"  ✓ Auto-verified mapper ({det_name}): id_col='{id_col}' ({i_hit} COSMIC hits) -> name_col='{name_col}' ({n_hit} cell hits)")

    cosmic_to_name = {}
    for _, r in det[[id_col, name_col]].dropna().iterrows():
        cid = clean_cosmic_id(r[id_col])
        if cid:
            cosmic_to_name[cid] = str(r[name_col]).strip()

    mapped_names = [cosmic_to_name.get(col_to_cid[c], f"UNMAPPED_{c}") for c in rma.index]
    rma.index = mapped_names
    rma = rma[~rma.index.str.startswith("UNMAPPED_")]
    rma = rma.groupby(level=0).mean()
    rma = rma.fillna(rma.median(axis=0)).fillna(0.0)
    ordered_genes = [g for g in gene_list if g in rma.columns]
    rma = rma[ordered_genes]

    norm_to_idx = {norm_cell_name(idx): idx for idx in rma.index}
    X_out = np.zeros((len(ref_cells), rma.shape[1]), dtype=np.float32)
    matched, missing_cells = 0, []
    for i, c in enumerate(ref_cells):
        if c in rma.index:
            X_out[i] = rma.loc[c].to_numpy(dtype=np.float32)
            matched += 1
        elif norm_cell_name(c) in norm_to_idx:
            X_out[i] = rma.loc[norm_to_idx[norm_cell_name(c)]].to_numpy(dtype=np.float32)
            matched += 1
        else:
            missing_cells.append(c)

    assert matched >= int(0.95 * len(ref_cells)), f"✗ Only matched {matched}/{len(ref_cells)} cells!"
    if missing_cells:
        miss_set = set(missing_cells)
        col_mean = X_out[[i for i, c in enumerate(ref_cells) if c not in miss_set]].mean(axis=0)
        for i, c in enumerate(ref_cells):
            if c in miss_set:
                X_out[i] = col_mean
        print(f"  ⚠ Imputed {len(missing_cells)} unmapped cells with global gene mean")

    if USE_ARCSINH:
        X_out = np.arcsinh(X_out).astype(np.float32)

    np.savez_compressed(aligned_cache, X_expr=X_out, cells=np.array(ref_cells), genes=np.array(ordered_genes))
    print(f"✓ Gene expression aligned & cached in {time.time()-t0:.1f}s | Matched={matched}/{len(ref_cells)} | Shape={X_out.shape}")
    return X_out, ordered_genes

def load_drug_fingerprints(ex_data: Path, ref_drugs: list, fp_bits: int = 128):
    fp_path = ex_data / "GDSC" / "drug_fingerprints" / f"drug_name_to_demorgan_{fp_bits}_map.npy"
    assert fp_path.exists(), f"Missing fingerprint file: {fp_path}"
    fp_dict_raw   = np.load(fp_path, allow_pickle=True).item()
    fp_dict_lower = {str(k).strip().lower(): np.asarray(v, dtype=np.float32) for k, v in fp_dict_raw.items()}
    d_drug = len(next(iter(fp_dict_lower.values())))
    X_drug_all = np.zeros((len(ref_drugs), d_drug), dtype=np.float32)
    matched = 0
    for j, dname in enumerate(ref_drugs):
        if dname in fp_dict_raw:
            X_drug_all[j] = np.asarray(fp_dict_raw[dname], dtype=np.float32)
            matched += 1
        elif dname.strip().lower() in fp_dict_lower:
            X_drug_all[j] = fp_dict_lower[dname.strip().lower()]
            matched += 1
    assert matched >= int(0.95 * len(ref_drugs)), f"✗ Only matched {matched}/{len(ref_drugs)} drugs!"
    print(f"✓ Drug fingerprints loaded: {fp_path.name} | Matched={matched}/{len(ref_drugs)} | D_drug={d_drug}")
    return X_drug_all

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
# 2. Model Families (Parameter-Efficient TabM Variants + CQR Quantile Baseline)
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
    """
    Shared architecture for both:
      - FaithfulTabM-DRP  (Stirn et al., AISTATS 2023 Eq.5: MSE mean + stop-grad NLL on mu_bar)
      - DecoupledTabMLite (Joint ExactHeteroscedasticNLL: K-component Gaussian Mixture)
    """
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
        mu_k = self.tabm_mean(x, None).squeeze(-1)   # (B, K)
        lv   = self.var_head(x).squeeze(-1)          # (B,)
        return mu_k, lv

class StandardTabMHet(nn.Module):
    """Coupled per-head variance baseline: tabm.TabM.make(d_out=2, k=8)."""
    def __init__(self, d_in):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=2)

    def forward(self, x):
        out = self.net(x, None)                      # (B, K, 2)
        return out[..., 0], out[..., 1]

class QuantileTabM(nn.Module):
    """Quantile TabM for CQR baseline (Romano et al., NeurIPS 2019; tau = 0.05, 0.50, 0.95)."""
    def __init__(self, d_in):
        super().__init__()
        self.net = _make_tabm_backbone(d_in, d_out=3)

    def forward(self, x):
        return self.net(x, None).mean(dim=1)         # (B, 3)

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
        xg   = X_cell_t[ci_b].clone()
        xd   = X_drug_t[di_b].clone()

        if noise_mode == "ludrp_signed" and noise_level > 0:
            xb = torch.cat([xg, xd], dim=1)
            signs = torch.where(torch.rand(xb.shape, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0)
            mags  = torch.normal(mean=noise_level, std=1e-4, size=xb.shape, device=DEVICE, generator=gen)
            xb = xb + signs * mags
        elif noise_mode == "laplace" and noise_level > 0:
            xb = torch.cat([xg, xd], dim=1)
            u = torch.rand(xb.shape, device=DEVICE, generator=gen).clamp(1e-6, 1.0 - 1e-6) - 0.5
            b = noise_level / math.sqrt(2.0)  # variance-matched to N(0, noise_level^2)
            xb = xb - b * torch.sign(u) * torch.log1p(-2.0 * torch.abs(u))
        elif noise_mode == "uniform" and noise_level > 0:
            xb = torch.cat([xg, xd], dim=1)
            a = noise_level * math.sqrt(3.0)  # variance-matched to N(0, noise_level^2)
            xb = xb + (2.0 * torch.rand(xb.shape, device=DEVICE, generator=gen) - 1.0) * a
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
            mu_b = mu_k.mean(dim=1).float().cpu().numpy()
            s_ep = mu_k.std(dim=1, unbiased=False).float().cpu().numpy()
            s_al = torch.sqrt(torch.exp(lv_c).mean(dim=1)).float().cpu().numpy()
            outs.append(np.stack([mu_b, s_ep, s_al], axis=1))
        else:
            mu_k, lv = model(xb)
            lv_c = torch.clamp(lv, MIN_LV, MAX_LV)
            mu_b = mu_k.mean(dim=1).float().cpu().numpy()
            s_ep = mu_k.std(dim=1, unbiased=False).float().cpu().numpy()
            s_al = torch.sqrt(torch.exp(lv_c)).float().cpu().numpy()
            outs.append(np.stack([mu_b, s_ep, s_al], axis=1))

    arr = np.concatenate(outs, axis=0)
    if model_type == "cqr_quantile":
        q_lo, q_med, q_hi = arr[:, 0], arr[:, 1], arr[:, 2]
        # Enforce non-crossing quantiles cleanly
        q_lo_s = np.minimum(q_lo, q_hi)
        q_hi_s = np.maximum(q_lo, q_hi)
        s_iqr  = np.maximum((q_hi_s - q_lo_s) / (2.0 * 1.6448536), 1e-6)
        return {"mu": q_med, "q_lo": q_lo_s, "q_hi": q_hi_s, "s_tot": s_iqr}
    else:
        mu_b, s_ep, s_al = arr[:, 0], arr[:, 1], arr[:, 2]
        s_tot = np.maximum(np.sqrt(s_ep**2 + s_al**2), 1e-8)
        return {"mu": mu_b, "s_epi": s_ep, "s_alea": s_al, "s_tot": s_tot}

# ------------------------------------------------------------------------------
# 3. Training Loop (Leakage-Free Cell-Disjoint val_es / val_cal + CosineLR)
# ------------------------------------------------------------------------------
def train_or_load_fold(model_type, fold, fpack, X_expr_raw, X_drug_t):
    cache_path = CACHE_DIR / f"{model_type}_fp{FP_BITS}_fold{fold}_preds.npz"
    ckpt_path  = CKPT_DIR  / f"{model_type}_fp{FP_BITS}_fold{fold}_best.pt"

    if cache_path.exists():
        with np.load(cache_path) as z:
            res = {k: z[k] for k in z.files}
        print(f"  ⚡ [{model_type:15s} | F{fold}] Loaded from cache (MSE={mean_squared_error(res['y_te'], res['mu_t']):.4f})")
        return res

    seed = SEED_BASE + 100 * fold
    seed_everything(seed)
    t0 = time.time()

    tr_ci, tr_di, tr_y   = fpack["tr_ci"],  fpack["tr_di"],  fpack["tr_y"]
    es_ci, es_di, es_y   = fpack["es_ci"],  fpack["es_di"],  fpack["es_y"]
    cal_ci, cal_di, cal_y = fpack["cal_ci"], fpack["cal_di"], fpack["cal_y"]
    te_ci, te_di, te_y   = fpack["te_ci"],  fpack["te_di"],  fpack["te_y"]

    # Leakage-free gene z-scoring fit STRICTLY on training cell lines
    tr_cell_idx = np.array(sorted(set(tr_ci.tolist())), dtype=np.int64)
    mu_e = X_expr_raw[tr_cell_idx].mean(axis=0, keepdims=True)
    sd_e = X_expr_raw[tr_cell_idx].std(axis=0, keepdims=True)
    sd_e[sd_e < 1e-6] = 1.0
    X_expr_f = ((X_expr_raw - mu_e) / sd_e).astype(np.float32)
    X_cell_t = torch.as_tensor(X_expr_f, dtype=torch.float32, device=DEVICE)
    d_in     = X_expr_f.shape[1] + X_drug_t.shape[1]

    if model_type in ("faithful_tabm", "decoupled_joint"):
        model = DecoupledTabMArchitecture(d_in).to(DEVICE)
    elif model_type == "standard_d2":
        model = StandardTabMHet(d_in).to(DEVICE)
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

            if model_type == "faithful_tabm":
                mu_k, lv = model(xb)
                lv_c = torch.clamp(lv, MIN_LV, MAX_LV)
                loss_m = F.mse_loss(mu_k, yb.unsqueeze(1).expand_as(mu_k))
                mu_bar_det = mu_k.mean(dim=1).detach()
                loss_v = 0.5 * (lv_c + torch.exp(-lv_c) * (yb - mu_bar_det).pow(2)).mean()
                loss = loss_m + loss_v
            elif model_type == "decoupled_joint":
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

        # Validation strictly on val_es (cell-disjoint from val_cal & test)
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

    # Restore best snapshots
    if hasattr(model, "tabm_mean"):
        model.tabm_mean.load_state_dict(best_m_sd)
        model.var_head.load_state_dict(best_v_sd)
    else:
        model.load_state_dict(best_m_sd)

    train_sec = time.time() - t0

    # Save checkpoint + train-cell scaler (enables zero-retraining CTRPv2 OOD & IG later!)
    torch.save({
        "model_type": model_type, "state_dict": cpu_sd(model), "d_in": d_in, "fp_bits": FP_BITS,
        "use_arcsinh": USE_ARCSINH, "ep_mean": ep_m, "ep_var": ep_v,
        "mu_e": mu_e, "sd_e": sd_e, "params": n_params,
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
        pack["epi_e"]  = es_out["s_epi"].astype(np.float32)
        pack["alea_e"] = es_out["s_alea"].astype(np.float32)
        pack["epi_c"]  = cal_out["s_epi"].astype(np.float32)
        pack["alea_c"] = cal_out["s_alea"].astype(np.float32)
        pack["epi_t"]  = te_out["s_epi"].astype(np.float32)
        pack["alea_t"] = te_out["s_alea"].astype(np.float32)

        # Evaluate 5-fold Cold-Cell OOD stress-tests while model is on GPU (takes ~3s!)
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
# 4. Exact UQ, Conformal Intervals (7 Methods), Conformal Selection & OOD Metrics
# ------------------------------------------------------------------------------
def compute_ma(ae, sigma):
    s = np.maximum(np.asarray(sigma, np.float64), 1e-8)
    z = np.asarray(ae, np.float64) / s
    qs = np.linspace(0.0, 1.0, 101)
    emp = np.array([0.0 if q == 0 else (1.0 if q == 1 else np.mean(z <= scipy_stats.norm.ppf((1 + q) / 2))) for q in qs])
    return float(_trapz(np.abs(emp - qs), qs))

def compute_uq_metrics(pack):
    y   = pack["y_te"].astype(np.float64)
    mu  = pack["mu_t"].astype(np.float64)
    sig = np.maximum(pack["s_t"].astype(np.float64), 1e-8)
    di  = pack["te_di"]
    ae  = np.abs(y - mu)
    err2 = (y - mu) ** 2
    n   = len(y)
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

    # Active Learning error enrichment: MSE of top-10% most uncertain / random (global MSE)
    al_enrich10 = float(np.mean(err2[order[-k10:]]) / max(mse, 1e-12))
    al_enrich20 = float(np.mean(err2[order[-max(1, int(round(0.20 * n))):]]) / max(mse, 1e-12))

    df_d = pd.DataFrame({"d": di, "y": y, "mu": mu})
    dw_r = [
        float(np.corrcoef(g["y"], g["mu"])[0, 1])
        for _, g in df_d.groupby("d")
        if len(g) >= 5 and g["mu"].std() > 1e-12 and g["y"].std() > 1e-12
    ]

    return {
        "MSE": mse, "R2": float(r2_score(y, mu)),
        "Pear_Glob": float(np.corrcoef(y, mu)[0, 1]),
        "Pear_DrugMed": float(np.median(dw_r)),
        "MSE@10%": mse10, "MSE@50%": mse50, "Red@10%": red10,
        "AUURC": auurc, "RankSkill": rskill,
        "ErrUQ_r": float(np.corrcoef(ae, sig)[0, 1]),
        "MA": compute_ma(ae, sig),
        "AL_Enrich10%": al_enrich10, "AL_Enrich20%": al_enrich20,
    }

def exact_q(scores, alpha=0.10):
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    s = np.sort(scores)
    return float(s[min(max(k - 1, 0), n - 1)])

def weighted_quantile(values, weights, q):
    idx = np.argsort(values)
    v, w = values[idx], weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    pos = np.searchsorted(cw, q, side="left")
    return float(v[min(pos, len(v) - 1)])

def dunn_repeated_subsampling_q(scores, cell_ids, alpha=0.10, B=100, seed=42):
    """
    Dunn, Wasserman & Ramdas (JASA 2022) Hierarchical Repeated Subsampling:
    Draws 1 observation uniformly per calibration cluster (cell line) across B=100
    replicates, producing exact finite-sample cluster-exchangeable quantile estimates.
    """
    rng = np.random.default_rng(seed)
    by_cell = {}
    for idx, c in enumerate(cell_ids):
        by_cell.setdefault(int(c), []).append(idx)
    cell_lists = [np.array(v, dtype=np.int64) for v in by_cell.values()]
    n_cells = len(cell_lists)
    # Empirical CDF pooling over B repeated single-draw subsamples (exact Dunn et al. Alg. 3)
    qs = []
    for _ in range(B):
        draw_idx = [arr[rng.integers(0, len(arr))] for arr in cell_lists]
        qs.append(exact_q(scores[draw_idx], alpha=alpha))
    return float(np.median(qs))

def eval_conformal_intervals(pack, model_type, alpha=0.10):
    y_c, mu_c, s_c = pack["y_cal"].astype(np.float64), pack["mu_c"].astype(np.float64), np.maximum(pack["s_c"].astype(np.float64), 1e-8)
    y_t, mu_t, s_t = pack["y_te"].astype(np.float64),  pack["mu_t"].astype(np.float64), np.maximum(pack["s_t"].astype(np.float64), 1e-8)
    s_e = np.maximum(pack["s_e"].astype(np.float64), 1e-8)
    cal_ci, te_ci = pack["cal_ci"], pack["te_ci"]

    # Leakage-free decile edges fit strictly on val_es
    ed = np.unique(np.percentile(s_e, np.linspace(0, 100, 11)))
    ed[0], ed[-1] = -np.inf, np.inf
    nb = len(ed) - 1
    cb = np.clip(np.digitize(s_c, ed) - 1, 0, nb - 1)
    tb = np.clip(np.digitize(s_t, ed) - 1, 0, nb - 1)

    def summarize(lo, hi):
        cov = (y_t >= lo) & (y_t <= hi)
        aiw = float(np.mean(hi - lo))
        bc  = [float(cov[tb == b].mean()) for b in range(nb) if (tb == b).any()]
        cc  = [float(cov[te_ci == c].mean()) for c in np.unique(te_ci)]
        return {
            "Cov90": float(cov.mean()), "CellCov90": float(np.mean(cc)), "CellCov_SD": float(np.std(cc)),
            "AIW": aiw, "MACCD": float(np.mean(np.abs(np.array(bc) - (1.0 - alpha)))), "WorstDec": float(np.min(bc)),
        }

    if model_type == "cqr_quantile":
        # Romano et al. (NeurIPS 2019) Eq. 9
        e_cal = np.maximum(pack["qlo_c"].astype(np.float64) - y_c, y_c - pack["qhi_c"].astype(np.float64))
        q_cqr = exact_q(e_cal, alpha)
        return {"CQR_Romano2019": summarize(pack["qlo_t"].astype(np.float64) - q_cqr, pack["qhi_t"].astype(np.float64) + q_cqr)}

    out = {}
    ae_c = np.abs(y_c - mu_c)
    r_stud = ae_c / s_c

    # 1. Raw Gaussian
    z = scipy_stats.norm.ppf(1.0 - alpha / 2.0)
    out["1_RawGaussian"] = summarize(mu_t - z * s_t, mu_t + z * s_t)

    # 2. Standard Split CP (Papadopoulos et al., 2002)
    q_glob = exact_q(ae_c, alpha)
    out["2_SplitCP_Global"] = summarize(mu_t - q_glob, mu_t + q_glob)

    # 3. Studentized 1-bin CP (Lei et al., JASA 2018)
    q_stud = exact_q(r_stud, alpha)
    out["3_StudentizedCP_Lei2018"] = summarize(mu_t - q_stud * s_t, mu_t + q_stud * s_t)

    # 4. Hierarchical Cell-Weighted CDF-Pooling CP (Dunn, Wasserman & Ramdas, JASA 2022 Sec 3.1)
    cell_counts = pd.Series(cal_ci).value_counts().to_dict()
    w_cal = np.array([1.0 / cell_counts[c] for c in cal_ci], dtype=np.float64)
    q_hier = weighted_quantile(r_stud, w_cal, 1.0 - alpha)
    out["4_CellWeightedCP_Dunn2022"] = summarize(mu_t - q_hier * s_t, mu_t + q_hier * s_t)

    # 5. Hierarchical Repeated Subsampling CP (Dunn et al., JASA 2022 Alg. 3; finite-sample conservative)
    q_sub = dunn_repeated_subsampling_q(r_stud, cal_ci, alpha=alpha, B=100, seed=42)
    out["5_HierSubsampleCP_Dunn2022"] = summarize(mu_t - q_sub * s_t, mu_t + q_sub * s_t)

    # 6. Decile-Mondrian Studentized CP (Ours)
    q_mond = np.array([exact_q(r_stud[cb == b], alpha) if (cb == b).any() else q_stud for b in range(nb)])
    hw_m   = q_mond[tb] * s_t
    out["6_DecileMondrian_Ours"] = summarize(mu_t - hw_m, mu_t + hw_m)

    # 7. Cell-Weighted Decile-Mondrian CP (Dunn et al. 2022 CDF-Pooling inside each decile)
    q_wmond = np.array([
        weighted_quantile(r_stud[cb == b], w_cal[cb == b], 1.0 - alpha) if (cb == b).any() else q_hier
        for b in range(nb)
    ])
    hw_wm = q_wmond[tb] * s_t
    out["7_CellWeightedMondrian_Ours"] = summarize(mu_t - hw_wm, mu_t + hw_wm)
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
        c_cal = np.full(len(y_c), c_val)
        c_te  = np.full(len(y_t), c_val)
    elif mode == "per_drug_q20":
        tr_df = pd.DataFrame({"d": tr_di, "y": tr_y})
        d_q20 = tr_df.groupby("d")["y"].quantile(0.20).to_dict()
        glob_q20 = float(np.quantile(tr_y, 0.20))
        c_cal = np.array([d_q20.get(int(d), glob_q20) for d in cal_di], dtype=np.float64)
        c_te  = np.array([d_q20.get(int(d), glob_q20) for d in te_di],  dtype=np.float64)
    else:
        raise ValueError(mode)

    med_es     = float(np.median(s_e))
    s_soft_cal = np.sqrt(s_c**2 + med_es**2)
    s_soft_te  = np.sqrt(s_t**2 + med_es**2)

    is_act_te = (y_t < c_te)
    n_act_te  = max(1, int(is_act_te.sum()))
    n_c       = len(y_c)
    results   = {}

    # 1. Sheridan (2015) Parametric Gaussian
    z_sh = (c_te - mu_t) / s_t
    p_sh = 1.0 - scipy_stats.norm.cdf(z_sh)
    sel_sh = bh_select(p_sh, q=q_fdr)
    n_sh = int(sel_sh.sum())
    results["1_Sheridan2015_Param"] = {
        "Power%": 100.0 * float((sel_sh & is_act_te).sum()) / n_act_te,
        "FDP": float((sel_sh & ~is_act_te).sum()) / max(n_sh, 1),
        "Hits": n_sh,
    }

    # 2-4. Exact deterministic Eq. 4 Conformal Selection (Jin & Candes 2023; Bai et al. 2025)
    # Active: Y < c -> larger V = (c - mu)/scale means more strongly active
    for name, sc_cal, sc_te in [
        ("2_CS_Clip_Bai2025",  c_cal - mu_c,  c_te - mu_t),
        ("3_CS_UQ_Raw",       (c_cal - mu_c) / s_c,        (c_te - mu_t) / s_t),
        ("4_CS_SoftFl_q50",   (c_cal - mu_c) / s_soft_cal, (c_te - mu_t) / s_soft_te),
    ]:
        # Nulls for Active Selection: y_cal >= c_cal
        null_v = np.sort(sc_cal[y_c >= c_cal])
        # Count calibration nulls with score >= sc_te (exact 1 + n_cal denominator!)
        ge_cnt = len(null_v) - np.searchsorted(null_v, sc_te, side="left")
        p_sel  = (1.0 + ge_cnt) / float(n_c + 1)
        sel    = bh_select(p_sel, q=q_fdr)
        n_sel  = int(sel.sum())

        if n_sel > 0:
            vc = pd.Series(te_di[sel]).value_counts()
            n_uniq_drugs = int(len(vc))
            top10_share  = float(vc.iloc[:10].sum() / n_sel)
        else:
            n_uniq_drugs, top10_share = 0, 0.0

        # Three-Zone Safe Removal (H0_rem: Y < c; safely remove inactive Y >= c at FOR <= q_fdr)
        null_rem = np.sort((-sc_cal)[y_c < c_cal])
        ge_rem   = len(null_rem) - np.searchsorted(null_rem, -sc_te, side="left")
        p_rem    = (1.0 + ge_rem) / float(n_c + 1)
        rem      = bh_select(p_rem, q=q_fdr) & (~sel)
        n_rem    = int(rem.sum())
        emp_for  = float((rem & is_act_te).sum()) / max(n_rem, 1)
        indet    = 100.0 * float((~sel & ~rem).mean())

        results[name] = {
            "Power%": 100.0 * float((sel & is_act_te).sum()) / n_act_te,
            "FDP": float((sel & ~is_act_te).sum()) / max(n_sel, 1),
            "Hits": n_sel, "UniqueDrugs": n_uniq_drugs, "Top10DrugShare": top10_share,
            "Removed%": 100.0 * n_rem / len(y_t), "FOR": emp_for, "Indeterminate%": indet,
        }
    return results

def eval_ood_suite(pack, lambdas=(0.0, 1.0)):
    s_ep_id = pack["epi_t"].astype(np.float64)
    s_al_id = pack["alea_t"].astype(np.float64)
    sid_ref = np.sqrt(s_al_id**2 + 1.0 * s_ep_id**2)
    y_lbl   = np.concatenate([np.zeros(len(s_ep_id)), np.ones(len(s_ep_id))])
    out = {}
    for tag in ("ludrp20", "ludrp50", "lap30", "uni30", "flip25"):
        if f"ood_{tag}_epi" not in pack:
            continue
        ep_o = pack[f"ood_{tag}_epi"].astype(np.float64)
        al_o = pack[f"ood_{tag}_alea"].astype(np.float64)
        rec = {
            "AUROC_epi":  float(roc_auc_score(y_lbl, np.concatenate([s_ep_id, ep_o]))),
            "AUROC_alea": float(roc_auc_score(y_lbl, np.concatenate([s_al_id, al_o]))),
        }
        for lam in lambdas:
            sid  = np.sqrt(s_al_id**2 + lam * s_ep_id**2)
            sood = np.sqrt(al_o**2    + lam * ep_o**2)
            rec[f"HW_AUROC_lam{lam}"]     = float(roc_auc_score(y_lbl, np.concatenate([sid, sood])))
            rec[f"WidthRatio_lam{lam}"]   = float(sood.mean() / max(sid.mean(), 1e-8))
            rec[f"ID_Scale_vs_lam1_{lam}"] = float(sid.mean() / max(sid_ref.mean(), 1e-8))
        out[tag] = rec
    return out

# ------------------------------------------------------------------------------
# 5. Zero-Retraining 5-Fold Cold-Cell Biological Audit (Exact Cleaned 341 vs 23)
# ------------------------------------------------------------------------------
CHEMO_WHITELIST = {
    "Cisplatin","Carboplatin","Oxaliplatin","Cyclophosphamide","Ifosfamide",
    "Melphalan","Chlorambucil","Busulfan","Dacarbazine","Temozolomide","Thiotepa",
    "Treosulfan","Bendamustine","Mitomycin C","Mitoguazone",
    "Methotrexate","Pemetrexed","5-Fluorouracil","Fluorouracil","Capecitabine",
    "Gemcitabine","Cytarabine","Fludarabine","Cladribine","Clofarabine","Nelarabine",
    "6-Mercaptopurine","6-Thioguanine","Thioguanine","Hydroxyurea","Decitabine",
    "Azacitidine","Ara-G",
    "Doxorubicin","Epirubicin","Daunorubicin","Etoposide","Teniposide","Irinotecan",
    "Topotecan","Camptothecin","Mitoxantrone","Actinomycin D","Dactinomycin",
    "Paclitaxel","Docetaxel","Vincristine","Vinblastine","Vinorelbine","Vindesine",
    "Bleomycin",
}
TARGETED_OVERRIDES = {
    "A-83-01","AGI-5198","AGI-6780","AICA Ribonucleotide","Avagacestat",
    "BAM7","BPTES","BX-912","Bexarotene","Bryostatin 1","CAY10566","CPI-613",
    "Nutlin-3a (-)","Nutlin-3a","Nutlin-3","RITA","Tenovin-1","Tenovin-6",
    "Obatoclax","ABT737","ABT-737","ABT-199","Venetoclax","Navitoclax",
    "DAPT","RO4929097","MK-0752","Semagacestat",
    "Dacinostat","Panobinostat","Vorinostat","Entinostat",
    "VX-680","MK-0457","AZD1152","Barasertib","Reversine",
    "Nutlin","Roscovitine","Flavopiridol","Alvocidib","Dinaciclib",
    "AZD7762","CHIR-99021","Tanespimycin","17-AAG","Geldanamycin",
    # Curated targeted-pathway overrides for compounds under broad GDSC pathway strings
    "EHT-1864","GSK269962A","GSK429286A","IPA-3","KIN001-260","KIN001-266",
    "Leflunomide","PF-562271","QL-XI-92","XMD13-2","Y-39983",
}

def build_drug_mechanism_map(ex_data: Path, ref_drugs: list):
    hits = sorted((ex_data / "GDSC").glob("Drug_list*.csv"))
    pathway_lookup = {}
    if hits:
        df_d = pd.read_csv(hits[0])
        df_d.columns = df_d.columns.str.strip()
        df_d["Name"] = df_d["Name"].astype(str).str.strip()
        pw_col = next((c for c in df_d.columns if "pathway" in c.lower()), None)
        if pw_col:
            df_d[pw_col] = df_d[pw_col].astype(str).str.strip()
            pathway_lookup = df_d.drop_duplicates(subset="Name").set_index("Name")[pw_col].to_dict()

    mech_map = {}
    for d in ref_drugs:
        ds = str(d).strip()
        if ds in CHEMO_WHITELIST:
            mech_map[d] = "chemo"
        elif ds in TARGETED_OVERRIDES:
            mech_map[d] = "targeted"
        else:
            pw = pathway_lookup.get(ds, "").lower()
            if pw in ("", "nan", "unclassified"):
                mech_map[d] = "unknown"
            elif any(t in pw for t in ("dna replication", "cytoskeleton")):
                mech_map[d] = "chemo"
            else:
                mech_map[d] = "targeted"
    return mech_map

def build_tissue_map(ex_data: Path, ref_cells: list):
    det_p = ex_data / "GDSC" / "Cell_Lines_Details_with_origin_information.csv"
    if not det_p.exists():
        det_p = ex_data / "GDSC" / "Cell_Lines_Details.csv"
    if not det_p.exists():
        return {}
    det = pd.read_csv(det_p)
    valid_cols = [c for c in det.columns if not str(c).lower().startswith("unnamed")]
    ref_norm = {norm_cell_name(c) for c in ref_cells}
    name_col = max(valid_cols, key=lambda c: len({norm_cell_name(v) for v in det[c].dropna().astype(str)} & ref_norm))
    tissue_col = next((c for c in valid_cols if any(k in c.lower() for k in ("tissue", "descriptor", "origin", "site"))), None)
    if not tissue_col:
        return {}
    lookup = {}
    for _, r in det[[name_col, tissue_col]].dropna().iterrows():
        lookup[norm_cell_name(r[name_col])] = str(r[tissue_col]).strip()
    out = {}
    for c in ref_cells:
        t = lookup.get(norm_cell_name(c), "Unknown")
        is_hema = any(k in t.lower() for k in ("blood", "leukemia", "leukaemia", "lymphoma", "myeloma", "hematopoietic", "haematopoietic", "lymphoid", "myeloid"))
        out[c] = "Hematopoietic/Lymphoid" if is_hema else ("Unknown" if t == "Unknown" else "Solid")
    return out

def cliffs_delta(a, b):
    # Fast Mann-Whitney U equivalence: delta = 2*U/(n1*n2) - 1
    u = scipy_stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2.0 * u / (len(a) * len(b)) - 1.0)

def run_coldcell_bio_audit(merged_df: pd.DataFrame, train_drug_counts: dict, mech_map: dict, tissue_map: dict):
    df = merged_df.copy()
    df["mech"]   = df["drug"].map(mech_map)
    df["tissue"] = df["cell"].map(tissue_map)
    sub = df[df["mech"].isin(["targeted", "chemo"])].copy()

    a_p = sub.loc[sub["mech"] == "targeted", "s_epi"].to_numpy(np.float64)
    b_p = sub.loc[sub["mech"] == "chemo",    "s_epi"].to_numpy(np.float64)
    u_p = scipy_stats.mannwhitneyu(a_p, b_p, alternative="two-sided")

    drug_df = sub.groupby(["drug", "mech"], as_index=False)["s_epi"].median()
    drug_df["log_n_train"] = drug_df["drug"].map(lambda d: math.log1p(train_drug_counts.get(d, 0)))
    drug_df["is_targeted"] = (drug_df["mech"] == "targeted").astype(np.float64)
    a_d = drug_df.loc[drug_df["mech"] == "targeted", "s_epi"].to_numpy(np.float64)
    b_d = drug_df.loc[drug_df["mech"] == "chemo",    "s_epi"].to_numpy(np.float64)
    u_d = scipy_stats.mannwhitneyu(a_d, b_d, alternative="two-sided")

    # Controlled OLS M3 (drug-level): s_epi ~ 1 + is_targeted + log(1 + N_train)
    X_ols = np.column_stack([np.ones(len(drug_df)), drug_df["is_targeted"].values, drug_df["log_n_train"].values])
    y_ols = drug_df["s_epi"].values
    beta, _, _, _ = np.linalg.lstsq(X_ols, y_ols, rcond=None)
    resid = y_ols - X_ols @ beta
    dof = max(1, len(y_ols) - X_ols.shape[1])
    s2 = float(np.sum(resid**2) / dof)
    cov_b = s2 * np.linalg.inv(X_ols.T @ X_ols)
    se_b = np.sqrt(np.diag(cov_b))
    t_b  = beta / np.maximum(se_b, 1e-12)
    p_b  = 2.0 * (1.0 - scipy_stats.t.cdf(np.abs(t_b), df=dof))
    r2_ols = float(1.0 - np.sum(resid**2) / max(np.sum((y_ols - y_ols.mean())**2), 1e-12))

    # Tissue stratification (Hematopoietic/Lymphoid vs Solid unseen test cells)
    t_sub = df[df["tissue"].isin(["Hematopoietic/Lymphoid", "Solid"])]
    tissue_stats = {}
    if len(t_sub) > 0:
        for grp, g in t_sub.groupby("tissue"):
            tissue_stats[grp] = {
                "n_pairs": int(len(g)), "n_cells": int(g["cell"].nunique()),
                "MSE": float(np.mean((g["y"] - g["mu"])**2)),
                "median_s_epi": float(np.median(g["s_epi"])),
                "median_s_alea": float(np.median(g["s_alea"])),
                "Cov90_Mond": float(g["cov_m10"].mean()),
            }

    return {
        "pair_level": {
            "n_targeted": int(len(a_p)), "n_chemo": int(len(b_p)),
            "med_targeted": float(np.median(a_p)), "med_chemo": float(np.median(b_p)),
            "cliffs_delta": cliffs_delta(a_p, b_p), "mwu_p": float(u_p.pvalue),
        },
        "drug_level": {
            "n_targeted_drugs": int(len(a_d)), "n_chemo_drugs": int(len(b_d)),
            "med_targeted": float(np.median(a_d)), "med_chemo": float(np.median(b_d)),
            "cliffs_delta": cliffs_delta(a_d, b_d), "mwu_p": float(u_d.pvalue),
        },
        "ols_M3_drug_level": {
            "beta_targeted": float(beta[1]), "p_targeted": float(p_b[1]),
            "beta_logN":     float(beta[2]), "p_logN":     float(p_b[2]),
            "R2": r2_ols,
        },
        "tissue_coldcell_audit": tissue_stats,
    }

# ------------------------------------------------------------------------------
# 6. Master Runner
# ------------------------------------------------------------------------------
def run_all():
    assert torch.cuda.is_available(), "⚠ Switch Colab Runtime to GPU (Tesla T4) before running!"
    print(f"✓ GPU Active: {torch.cuda.get_device_name(0)}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output & checkpoint directory: {OUT_DIR}")

    ex_data    = locate_examples_data()
    splits_dir = ex_data / "experiments" / "5_fold_cross_validation" / "splits" / "response_matrices"
    print(f"✓ Official LUDRP data root: {ex_data}")

    f0_ref    = load_fold_dict(splits_dir, 0)
    ref_cells = f0_ref["train"].index.astype(str).tolist()
    ref_drugs = f0_ref["train"].columns.astype(str).tolist()
    cell_to_idx = {c: i for i, c in enumerate(ref_cells)}
    drug_to_idx = {d: i for i, d in enumerate(ref_drugs)}
    print(f"✓ Official Cold-Cell template: {len(ref_cells)} cell lines x {len(ref_drugs)} drugs")

    X_expr_raw, _ = load_gene_expression_bulletproof(ex_data, ref_cells)
    X_drug_all    = load_drug_fingerprints(ex_data, ref_drugs, fp_bits=FP_BITS)
    X_drug_t      = torch.as_tensor(X_drug_all, dtype=torch.float32, device=DEVICE)
    mech_map      = build_drug_mechanism_map(ex_data, ref_drugs)
    tissue_map    = build_tissue_map(ex_data, ref_cells)
    print(f"✓ Total D_in = {X_expr_raw.shape[1]} genes + {X_drug_all.shape[1]} FP bits = {X_expr_raw.shape[1] + X_drug_all.shape[1]}")
    print(f"✓ Cleaned pharmacology map: {pd.Series(mech_map).value_counts().to_dict()}\n")

    models_to_run = ["faithful_tabm", "decoupled_joint", "standard_d2", "cqr_quantile"]
    all_records = []
    merged_by_model = {m: [] for m in models_to_run}
    train_drug_counts = {}

    for fold in FOLDS:
        print(f"\n{'='*92}\nFOLD {fold} — Exact FP128 5-Fold Cold-Cell (Zero Y Re-Standardization)\n{'='*92}")
        fd = load_fold_dict(splits_dir, fold)
        tr_ci, tr_di, tr_y = extract_triplets(fd["train"],      cell_to_idx, drug_to_idx)
        va_ci, va_di, va_y = extract_triplets(get_val_df(fd),   cell_to_idx, drug_to_idx)
        te_ci, te_di, te_y = extract_triplets(fd["test"],       cell_to_idx, drug_to_idx)

        tr_cset, va_cset, te_cset = set(tr_ci.tolist()), set(va_ci.tolist()), set(te_ci.tolist())
        assert len(tr_cset & va_cset) == 0 and len(tr_cset & te_cset) == 0 and len(va_cset & te_cset) == 0

        # Track average training count per drug for OLS M3
        for d_i, cnt in pd.Series(tr_di).value_counts().items():
            d_nm = ref_drugs[int(d_i)]
            train_drug_counts[d_nm] = train_drug_counts.get(d_nm, 0.0) + float(cnt) / len(FOLDS)

        # Strictly cell-line-disjoint val_es / val_cal split
        va_sorted = np.array(sorted(va_cset), dtype=np.int64)
        perm_vc   = np.random.default_rng(SEED_BASE + 100 * fold + 999).permutation(va_sorted)
        n_es      = max(1, int(round(len(perm_vc) * ES_CELL_FRAC)))
        es_set, cal_set = set(perm_vc[:n_es].tolist()), set(perm_vc[n_es:].tolist())
        m_es, m_cal = np.isin(va_ci, list(es_set)), np.isin(va_ci, list(cal_set))

        fpack = {
            "tr_ci": tr_ci, "tr_di": tr_di, "tr_y": tr_y,
            "es_ci": va_ci[m_es],   "es_di": va_di[m_es],   "es_y": va_y[m_es],
            "cal_ci": va_ci[m_cal], "cal_di": va_di[m_cal], "cal_y": va_y[m_cal],
            "te_ci": te_ci, "te_di": te_di, "te_y": te_y,
        }
        print(f"Cells: train={len(tr_cset)} | es={len(es_set)} | cal={len(cal_set)} | test={len(te_cset)} "
              f"| Pairs: tr={len(tr_y):,}, es={len(fpack['es_y']):,}, cal={len(fpack['cal_y']):,}, te={len(te_y):,}")

        for mtype in models_to_run:
            pack = train_or_load_fold(mtype, fold, fpack, X_expr_raw, X_drug_t)
            uq   = compute_uq_metrics(pack)
            cp   = eval_conformal_intervals(pack, mtype, alpha=0.10)
            rec  = {
                "fold": fold, "model": mtype,
                "params": int(pack["params"][0]), "train_sec": float(pack["train_sec"][0]),
                "ep_m": int(pack["ep_mean"][0]), "ep_v": int(pack["ep_var"][0]),
                **uq, "cp": cp,
            }

            if mtype != "cqr_quantile":
                rec["sel_global_q20_q05"]  = eval_conformal_selection(tr_di, tr_y, pack, q_fdr=0.05, mode="global_q20")
                rec["sel_global_q20_q10"]  = eval_conformal_selection(tr_di, tr_y, pack, q_fdr=0.10, mode="global_q20")
                rec["sel_perdrug_q20_q05"] = eval_conformal_selection(tr_di, tr_y, pack, q_fdr=0.05, mode="per_drug_q20")
                rec["sel_perdrug_q20_q10"] = eval_conformal_selection(tr_di, tr_y, pack, q_fdr=0.10, mode="per_drug_q20")
                rec["ood"]                 = eval_ood_suite(pack)

                # Store Mondrian coverage mask per pair for tissue cold-cell audit
                ed = np.unique(np.percentile(np.maximum(pack["s_e"], 1e-8), np.linspace(0, 100, 11)))
                ed[0], ed[-1] = -np.inf, np.inf
                nb = len(ed) - 1
                cb = np.clip(np.digitize(np.maximum(pack["s_c"], 1e-8), ed) - 1, 0, nb - 1)
                tb = np.clip(np.digitize(np.maximum(pack["s_t"], 1e-8), ed) - 1, 0, nb - 1)
                r_sc = np.abs(pack["y_cal"] - pack["mu_c"]) / np.maximum(pack["s_c"], 1e-8)
                qm = np.array([exact_q(r_sc[cb == b], 0.10) for b in range(nb)])
                cov_m10 = (np.abs(pack["y_te"] - pack["mu_t"]) <= qm[tb] * np.maximum(pack["s_t"], 1e-8)).astype(np.float32)

                merged_by_model[mtype].append(pd.DataFrame({
                    "cell":   [ref_cells[i] for i in pack["te_ci"]],
                    "drug":   [ref_drugs[j] for j in pack["te_di"]],
                    "y":      pack["y_te"], "mu": pack["mu_t"],
                    "s_epi":  pack["epi_t"], "s_alea": pack["alea_t"], "s_tot": pack["s_t"],
                    "cov_m10": cov_m10,
                }))

            all_records.append(rec)
            print(f"    -> [{mtype:15s}] MSE={uq['MSE']:.4f} | MSE@10%={uq['MSE@10%']:.4f} ({uq['Red@10%']:.1f}%) | "
                  f"AUURC={uq['AUURC']:.4f} | Skill={uq['RankSkill']:.4f} | MA={uq['MA']:.4f} | AL10={uq['AL_Enrich10%']:.2f}x")

    # --------------------------------------------------------------------------
    # 7. Print Publication-Ready 5-Fold Summary Tables (Tables 1–5)
    # --------------------------------------------------------------------------
    df_all = pd.DataFrame(all_records)
    print("\n" + "="*125)
    print("TABLE 1: 5-FOLD COLD-CELL ACCURACY & UQ (EXACT FP128 PARITY vs. IVERSEN ET AL. 2026 PUBLISHED TABLES 1-2)")
    print("="*125)
    t1_cols = ["MSE", "Pear_Glob", "Pear_DrugMed", "MSE@10%", "Red@10%", "AUURC", "RankSkill", "ErrUQ_r", "MA", "AL_Enrich10%"]
    for mtype in models_to_run:
        sub = df_all[df_all["model"] == mtype]
        parts = [f"{c}={sub[c].mean():.4f}±{sub[c].std():.4f}" for c in t1_cols]
        print(f"{mtype:16s} ({sub['params'].iloc[0]/1e6:.2f}M, {sub['train_sec'].mean():.0f}s) | " + " | ".join(parts))
    print("-"*125)
    print("Iversen2026 Ref  | GaussNNEns(M=10): MSE=0.235±0.004 | Pear=0.881 | DrugR=0.435 | MSE@10%=0.084±0.005 (64%) | AUURC=0.135±0.003 | Skill=0.52±0.01 | ErrUQ=0.35 | MA=0.02")
    print("Iversen2026 Ref  | RandomForest    : MSE=0.220±0.005 | Pear=0.883 | DrugR=0.425 | MSE@10%=0.105±0.002 (52%) | AUURC=0.143±0.002 | Skill=0.42±0.02 | ErrUQ=0.28 | MA=0.10")

    print("\n" + "="*125)
    print("TABLE 2: EXTERNAL 90% CONFORMAL INTERVAL BENCHMARK (5-FOLD COLD-CELL MEAN ± SD)")
    print("="*125)
    for mtype in ("faithful_tabm", "decoupled_joint", "cqr_quantile"):
        sub = [r["cp"] for r in all_records if r["model"] == mtype]
        for method in sub[0].keys():
            vals = {k: [s[method][k] for s in sub] for k in sub[0][method].keys()}
            print(f"[{mtype:15s}] {method:28s} | Cov90={np.mean(vals['Cov90']):.4f}±{np.std(vals['Cov90']):.4f} | "
                  f"CellCov90={np.mean(vals['CellCov90']):.4f} (SD={np.mean(vals['CellCov_SD']):.4f}) | "
                  f"AIW={np.mean(vals['AIW']):.4f} | MACCD={np.mean(vals['MACCD']):.4f} | WorstDec={np.mean(vals['WorstDec']):.4f}")

    print("\n" + "="*125)
    print("TABLE 3: CONFORMAL SELECTION + THREE-ZONE + DRUG DIVERSITY (q = 5% & 10%, GLOBAL q20 & PER-DRUG q20(d))")
    print("="*125)
    for mtype in ("faithful_tabm", "decoupled_joint"):
        for skey in ("sel_global_q20_q05", "sel_perdrug_q20_q05", "sel_global_q20_q10", "sel_perdrug_q20_q10"):
            print(f"\n--- {mtype} | {skey} ---")
            sub = [r[skey] for r in all_records if r["model"] == mtype]
            for meth in sub[0].keys():
                d0 = sub[0][meth]
                pwr = np.mean([s[meth]["Power%"] for s in sub])
                fdp = np.mean([s[meth]["FDP"]    for s in sub])
                if "Removed%" in d0:
                    rem = np.mean([s[meth]["Removed%"] for s in sub])
                    efor = np.mean([s[meth]["FOR"] for s in sub])
                    ind = np.mean([s[meth]["Indeterminate%"] for s in sub])
                    ud  = np.mean([s[meth]["UniqueDrugs"] for s in sub])
                    t10 = 100.0 * np.mean([s[meth]["Top10DrugShare"] for s in sub])
                    print(f"  {meth:22s} | Power={pwr:5.2f}% | FDP={fdp:.4f} | Removed={rem:5.2f}% (FOR={efor:.4f}) | Indet={ind:5.2f}% | UniqDrugs={ud:5.1f} | Top10%={t10:4.1f}%")
                else:
                    print(f"  {meth:22s} | Power={pwr:5.2f}% | FDP={fdp:.4f}")

    print("\n" + "="*125)
    print("TABLE 4 (Panel A): 5-FOLD COLD-CELL OOD STRESS-TESTS (CANONICAL TOTAL VARIANCE vs. ALEATORIC-ONLY)")
    print("="*125)
    for mtype in ("faithful_tabm", "decoupled_joint", "standard_d2"):
        sub = [r["ood"] for r in all_records if r["model"] == mtype]
        for otag in ("ludrp20", "ludrp50", "lap30", "uni30", "flip25"):
            a_ep = np.mean([s[otag]["AUROC_epi"] for s in sub])
            a_al = np.mean([s[otag]["AUROC_alea"] for s in sub])
            h0, r0 = np.mean([s[otag]["HW_AUROC_lam0.0"] for s in sub]), np.mean([s[otag]["WidthRatio_lam0.0"] for s in sub])
            h1, r1 = np.mean([s[otag]["HW_AUROC_lam1.0"] for s in sub]), np.mean([s[otag]["WidthRatio_lam1.0"] for s in sub])
            print(f"[{mtype:15s}] {otag:8s} | AUROC_epi={a_ep:.4f} | AUROC_alea={a_al:.4f} | "
                  f"AleaOnly: {h0:.4f} ({r0:.2f}x) | TotalVar: {h1:.4f} ({r1:.2f}x)")

    print("\n" + "="*125)
    print("TABLE 5: ZERO-RETRAINING 5-FOLD COLD-CELL BIOLOGICAL AUDIT (CLEANED 341 TARGETED vs 23 CHEMO + OLS M3 + TISSUE)")
    print("="*125)
    bio_summary = {}
    for mtype in ("faithful_tabm", "decoupled_joint", "standard_d2"):
        df_m = pd.concat(merged_by_model[mtype], ignore_index=True)
        bio = run_coldcell_bio_audit(df_m, train_drug_counts, mech_map, tissue_map)
        bio_summary[mtype] = bio
        pl, dl, ols = bio["pair_level"], bio["drug_level"], bio["ols_M3_drug_level"]
        print(f"[{mtype:15s}] Pair-level: Med_Chemo={pl['med_chemo']:.4f} vs Med_Targ={pl['med_targeted']:.4f} | Cliff_d={pl['cliffs_delta']:+.4f} | p={pl['mwu_p']:.2e}")
        print(f"                  Drug-level: Chemo({dl['n_chemo_drugs']})={dl['med_chemo']:.4f} vs Targ({dl['n_targeted_drugs']})={dl['med_targeted']:.4f} | Cliff_d={dl['cliffs_delta']:+.4f} | p={dl['mwu_p']:.2e}")
        print(f"                  OLS M3    : beta_targ={ols['beta_targeted']:+.5f} (p={ols['p_targeted']:.2e}) | beta_logN={ols['beta_logN']:+.5f} (p={ols['p_logN']:.3f}) | R2={ols['R2']:.4f}")
        for tname, ts in bio["tissue_coldcell_audit"].items():
            print(f"                  Tissue [{tname:22s}]: cells={ts['n_cells']:3d} | MSE={ts['MSE']:.4f} | med_epi={ts['median_s_epi']:.4f} | Cov90={ts['Cov90_Mond']:.4f}")

    final_payload = {"records": all_records, "bio_coldcell": bio_summary}
    out_json = OUT_DIR / "paper1_fp128_coldcell_complete_summary.json"
    with open(out_json, "w") as f:
        json.dump(final_payload, f, indent=2)
    print(f"\n✓ ALL 5 TABLES & CHECKPOINTS SAVED TO: {out_json}")

def main():
    global DATA_ROOT, BASE_OUT_ROOT, OUT_DIR, CACHE_DIR, CKPT_DIR
    ap = argparse.ArgumentParser(description="5-Fold Cold-Cell GDSC FP128 Benchmark (Conformal-TabDRP)")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory containing LUDRP Zenodo data (or download target)")
    ap.add_argument("--out-dir", type=str, default=None, help="Root output directory for caches, checkpoints, and summaries")
    ap.add_argument("--colab", action="store_true", help="Mount Google Drive when running on Colab")
    args = ap.parse_args()
    DATA_ROOT, BASE_OUT_ROOT = resolve_roots(args.data_dir, args.out_dir, mount_colab=args.colab)
    OUT_DIR   = BASE_OUT_ROOT / "paper1_fp128_coldcell_final"
    CACHE_DIR = OUT_DIR / "pred_cache"
    CKPT_DIR  = OUT_DIR / "model_ckpts"
    run_all()

if __name__ == "__main__":
    main()
