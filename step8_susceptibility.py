"""
step8_susceptibility.py — Landslide Risk Susceptibility Model
==============================================================
Two-stage pipeline:
  Stage 1 : U-Net detection mask (from step4)  ← existing landslides
  Stage 2 : Random Forest susceptibility model  ← where landslides WILL occur

The U-Net mask is used as one of the input features (historical occurrence),
combined with terrain + environmental factors to predict:
    0 = Low Risk
    1 = Medium Risk
    2 = High Risk

Output:  ./predictions/susceptibility/risk_map.tif   (class 0/1/2)
         ./predictions/susceptibility/risk_prob.tif  (continuous 0–1)
         ./predictions/susceptibility/report.json    (area statistics)
"""

import os
import json
import numpy as np
from pathlib import Path

try:
    import rasterio
    from rasterio.transform import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
import joblib

# ── Paths ─────────────────────────────────────────────────────────────────────
FEAT_DIR  = Path("./data/features")
PRED_DIR  = Path("./predictions/susceptibility")
PRED_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR  = Path("./checkpoints")

# ── Risk thresholds (probability → class) ────────────────────────────────────
# Tuned for Himalayan terrain — adjust based on local expertise
RISK_LOW_MAX    = 0.35
RISK_MEDIUM_MAX = 0.65
# > 0.65 → High Risk


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def load_feature_stack() -> tuple[np.ndarray, list, dict | None]:
    """
    Returns:
      stack       : (H, W, C) float32 feature array
      feat_names  : list of band names
      meta        : rasterio metadata (or None)
    """
    feat_tif = FEAT_DIR / "feature_stack.tif"
    feat_npy = FEAT_DIR / "feature_stack.npy"
    names_f  = FEAT_DIR / "feature_names.json"

    with open(names_f) as f:
        feat_names = json.load(f)

    if HAS_RASTERIO and feat_tif.exists():
        with rasterio.open(feat_tif) as src:
            stack = src.read().astype(np.float32)  # (C, H, W)
            meta  = src.meta.copy()
        stack = np.transpose(stack, (1, 2, 0))     # → (H, W, C)
        return stack, feat_names, meta
    elif feat_npy.exists():
        stack = np.load(feat_npy).astype(np.float32)
        stack = np.transpose(stack, (1, 2, 0))
        return stack, feat_names, None
    else:
        raise FileNotFoundError("No feature stack found. Run step7_features.py first.")


def load_unet_mask(shape_hw: tuple) -> np.ndarray:
    """
    Load U-Net binary detection mask as an additional feature.
    Falls back to zeros if no predictions exist yet.
    """
    mask_dir = Path("./predictions/labels/")
    if not mask_dir.exists() or not list(mask_dir.glob("*.tif")):
        print("  [INFO] No U-Net predictions found — using zeros for detection feature.")
        return np.zeros(shape_hw, dtype=np.float32)

    # Mosaic all test tile predictions into one array (simplified: mean)
    tiles = []
    for f in sorted(mask_dir.glob("*.tif")):
        if HAS_RASTERIO:
            with rasterio.open(f) as src:
                tiles.append(src.read(1).astype(np.float32))
        else:
            from PIL import Image
            tiles.append(np.array(Image.open(f)).astype(np.float32))

    if not tiles:
        return np.zeros(shape_hw, dtype=np.float32)

    # Stack and average — gives a detection density map
    stacked = np.stack(tiles, axis=0)
    mean_mask = stacked.mean(axis=0)
    # Resize to feature stack shape
    from scipy.ndimage import zoom
    zy = shape_hw[0] / mean_mask.shape[0]
    zx = shape_hw[1] / mean_mask.shape[1]
    return zoom(mean_mask, (zy, zx), order=1)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. GENERATE TRAINING LABELS
# ═══════════════════════════════════════════════════════════════════════════════

def generate_training_labels(stack: np.ndarray,
                             feat_names: list,
                             inventory_path: str | None = None
                             ) -> tuple[np.ndarray, np.ndarray]:
    """
    Creates pixel-level training labels.

    Priority:
      1. Uses historical landslide inventory shapefile (best)
      2. Falls back to rule-based labelling from terrain features (demo mode)

    Returns:
      X : (N, C) feature matrix
      y : (N,)   labels  0=Low  1=Medium  2=High
    """
    H, W, C = stack.shape
    pixels   = stack.reshape(-1, C)      # (H*W, C)

    # ── Option 1: Inventory-based labels (if shapefile available) ────────────
    if inventory_path and os.path.exists(inventory_path):
        print("  Using historical inventory for training labels …")
        try:
            import geopandas as gpd
            inventory = gpd.read_file(inventory_path)
            # Rasterise inventory points/polygons onto grid
            # (requires rasterio.features — simplified version)
            from rasterio.features import rasterize
            from rasterio.transform import from_bounds
            with open("./data/shimla_config.json") as f:
                cfg = json.load(f)
            bb = cfg["bbox"]
            transform = from_bounds(bb["lon_min"], bb["lat_min"],
                                    bb["lon_max"], bb["lat_max"], W, H)
            burned = rasterize(
                [(geom, 1) for geom in inventory.geometry],
                out_shape=(H, W), transform=transform, fill=0, dtype=np.uint8
            )
            y_map = burned.ravel()
            # Expand: buffer around known landslides = Medium risk
            from scipy.ndimage import binary_dilation
            medium = binary_dilation(burned, iterations=10).ravel()
            y = np.zeros(H * W, dtype=np.int64)
            y[medium == 1]  = 1   # Medium
            y[y_map == 1]   = 2   # High (actual inventory points)
            print(f"  Labels: Low={( y==0).sum()} Medium={(y==1).sum()} High={(y==2).sum()}")
            return pixels, y
        except Exception as e:
            print(f"  [WARN] Inventory rasterisation failed ({e}). Using rule-based labels.")

    # ── Option 2: Rule-based labels from terrain (demo / fallback) ──────────
    print("  Generating rule-based training labels from terrain features …")
    print("  (Replace with inventory data for better accuracy)")

    # Build risk score from available features
    # (inline loop avoids Python closure scoping issue with += in nested func)
    risk_score = np.zeros(H * W, dtype=np.float32)
    name2idx   = {n: i for i, n in enumerate(feat_names)}

    WEIGHTS = [
        ("slope",          0.30),
        ("twi",            0.15),
        ("curvature",      0.10),
        ("tpi",           -0.08),
        ("rainfall",       0.20),
        ("landcover_risk", 0.10),
        ("ndvi",          -0.07),
    ]
    for fname, weight in WEIGHTS:
        if fname in name2idx:
            risk_score = risk_score + weight * pixels[:, name2idx[fname]]

    # Normalise 0–1
    rs_min, rs_max = np.percentile(risk_score, 2), np.percentile(risk_score, 98)
    risk_norm = np.clip((risk_score - rs_min) / (rs_max - rs_min + 1e-8), 0, 1)

    # Discretise into 3 classes
    y = np.zeros(H * W, dtype=np.int64)
    y[risk_norm >= RISK_LOW_MAX]    = 1   # Medium
    y[risk_norm >= RISK_MEDIUM_MAX] = 2   # High

    print(f"  Labels: Low={(y==0).sum()} Medium={(y==1).sum()} High={(y==2).sum()}")
    return pixels, y


# ═══════════════════════════════════════════════════════════════════════════════
# 3. MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def build_model() -> Pipeline:
    """
    Random Forest inside a sklearn Pipeline with StandardScaler.
    RF chosen because:
      - Handles mixed feature types (terrain, categorical land cover)
      - Built-in feature importance for academic reporting
      - No GPU needed
      - Robust to small training sets
    """
    rf = RandomForestClassifier(
        n_estimators   = 300,
        max_depth       = 15,
        min_samples_leaf= 10,
        max_features    = "sqrt",
        class_weight    = "balanced",   # handles imbalanced risk classes
        n_jobs          = -1,
        random_state    = 42,
        oob_score       = True,
    )
    return Pipeline([("scaler", StandardScaler()), ("rf", rf)])


def train_model(X: np.ndarray, y: np.ndarray) -> Pipeline:
    """
    Sample pixels (fitting all pixels is slow for large areas),
    train model, cross-validate, save checkpoint.
    """
    # Stratified sampling — max 200 k pixels
    MAX_SAMPLES = 200_000
    if len(X) > MAX_SAMPLES:
        rng = np.random.default_rng(42)
        idx = []
        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0]
            n       = min(len(cls_idx), MAX_SAMPLES // len(np.unique(y)))
            idx.extend(rng.choice(cls_idx, n, replace=False).tolist())
        X_s, y_s = X[idx], y[idx]
    else:
        X_s, y_s = X, y

    print(f"  Training on {len(X_s):,} samples …")

    model = build_model()
    model.fit(X_s, y_s)

    # OOB score (free internal validation for RF)
    oob = model.named_steps["rf"].oob_score_
    print(f"  OOB accuracy: {oob:.4f}")

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_s, y_s, cv=cv, scoring="f1_macro", n_jobs=-1)
    print(f"  5-fold CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Feature importances
    feat_imp = model.named_steps["rf"].feature_importances_
    print("  Feature importances:")

    # Save model
    CKPT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, CKPT_DIR / "susceptibility_rf.pkl")
    print(f"  ✓ Model saved → {CKPT_DIR}/susceptibility_rf.pkl")

    return model, feat_imp


# ═══════════════════════════════════════════════════════════════════════════════
# 4. INFERENCE & RISK MAP
# ═══════════════════════════════════════════════════════════════════════════════

def predict_risk_map(model: Pipeline,
                     stack: np.ndarray,
                     meta: dict | None,
                     feat_names: list):
    """
    Run model on every pixel → risk class map + probability map.
    Saves GeoTIFFs and a JSON report.
    """
    H, W, C  = stack.shape
    pixels   = stack.reshape(-1, C)

    # Predict in chunks to avoid memory issues
    CHUNK    = 500_000
    classes  = np.empty(H * W, dtype=np.uint8)
    probs    = np.empty(H * W, dtype=np.float32)

    for start in range(0, len(pixels), CHUNK):
        end          = min(start + CHUNK, len(pixels))
        chunk_proba  = model.predict_proba(pixels[start:end])
        classes[start:end] = chunk_proba.argmax(axis=1).astype(np.uint8)
        probs[start:end]   = chunk_proba[:, 2]   # P(High Risk)

    risk_map   = classes.reshape(H, W)
    prob_map   = probs.reshape(H, W)

    # ── Save GeoTIFFs ────────────────────────────────────────────────────────
    def save_tif(arr, path, dtype, nodata=None):
        if HAS_RASTERIO and meta:
            out_meta = meta.copy()
            out_meta.update(count=1, dtype=dtype)
            # Remove inherited nodata — source may have nodata=-32767 (int16)
            # which is outside the valid range of uint8 or float32 outputs.
            out_meta.pop("nodata", None)
            if nodata is not None:
                out_meta["nodata"] = nodata
            with rasterio.open(path, "w", **out_meta) as dst:
                dst.write(arr.astype(dtype), 1)
        else:
            np.save(str(path).replace(".tif", ".npy"), arr)

    save_tif(risk_map, PRED_DIR / "risk_map.tif",  "uint8")
    save_tif(prob_map, PRED_DIR / "risk_prob.tif", "float32")
    print(f"  ✓ Risk map saved   → {PRED_DIR}/risk_map.tif")
    print(f"  ✓ Risk prob saved  → {PRED_DIR}/risk_prob.tif")

    # ── Area statistics ──────────────────────────────────────────────────────
    total  = risk_map.size
    report = {
        "study_area": "Shimla, Himachal Pradesh, India",
        "model": "Random Forest (300 trees)",
        "risk_distribution": {
            "low_risk_pct":    float(round((risk_map == 0).sum() / total * 100, 2)),
            "medium_risk_pct": float(round((risk_map == 1).sum() / total * 100, 2)),
            "high_risk_pct":   float(round((risk_map == 2).sum() / total * 100, 2)),
        },
        "feature_count": C,
        "features_used": feat_names,
        "pixel_resolution_m": 30,
        "risk_classes": {"0": "Low", "1": "Medium", "2": "High"},
    }
    with open(PRED_DIR / "report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Risk Distribution:")
    print(f"    Low    : {report['risk_distribution']['low_risk_pct']:5.1f}%")
    print(f"    Medium : {report['risk_distribution']['medium_risk_pct']:5.1f}%")
    print(f"    High   : {report['risk_distribution']['high_risk_pct']:5.1f}%")

    return risk_map, prob_map, report


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_susceptibility(inventory_path: str | None = None,
                       load_existing_model: bool   = False):
    print("\n── Loading feature stack ───────────────────────────────────────────")
    stack, feat_names, meta = load_feature_stack()
    H, W, C = stack.shape
    print(f"  Stack shape: {stack.shape}  Features: {feat_names}")

    # [FIX #2] U-Net detection mask removed from RF training features.
    # Feeding current detection into susceptibility model causes circular logic:
    # the RF would learn "if landslide visible → high risk" rather than learning
    # terrain instability from environmental factors.
    # Detection is used only as a separate visualisation layer (step16).
    print("  [INFO] U-Net detection excluded from RF features (circular logic fix).")

    # Load or train model
    model_path = CKPT_DIR / "susceptibility_rf.pkl"
    if load_existing_model and model_path.exists():
        print("\n── Loading existing model ──────────────────────────────────────────")
        model = joblib.load(model_path)
        feat_imp = model.named_steps["rf"].feature_importances_
    else:
        print("\n── Generating training labels ──────────────────────────────────────")
        X, y = generate_training_labels(stack, feat_names, inventory_path)

        print("\n── Training susceptibility model ───────────────────────────────────")
        model, feat_imp = train_model(X, y)

    # Print feature importances
    print("\n  Feature importances (top features):")
    imp_pairs = sorted(zip(feat_names, feat_imp), key=lambda x: -x[1])
    for name, imp in imp_pairs:
        bar = "█" * int(imp * 40)
        print(f"    {name:20s} {imp:.4f}  {bar}")

    print("\n── Predicting risk map ─────────────────────────────────────────────")
    risk_map, prob_map, report = predict_risk_map(model, stack, meta, feat_names)

    return risk_map, prob_map, report


if __name__ == "__main__":
    # Set inventory_path to your shapefile if you downloaded it from BHUVAN/USGS
    run_susceptibility(
        inventory_path = "./data/raw/inventory/landslide_inventory.shp",  # optional
        load_existing_model = False,
    )