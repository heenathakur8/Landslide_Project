"""
step16_map_detection.py — Integrated Point Report (v2)
=======================================================
Fixes applied:
  [#2]  U-Net detection NOT fed into RF — separate detection module only
  [#6]  RF output labelled "model_confidence" not "probability"
  [#8]  Cloud cover shown in satellite metadata
  [#9]  Three modules (Detection / Susceptibility / Trigger) kept independent
  [#10] Clear disclaimer: demonstrational prototype
  [#11] Feature contribution % added to RF output
  [GEE]  GEE_AVAILABLE flag — pipeline never crashes if GEE not set up
"""

import json
import datetime
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# ── Step 15 (GEE) — optional dependency ──────────────────────────────────────
# If earthengine-api is not installed or not authenticated, GEE features
# degrade gracefully: estimated NDVI + placeholder thumbnail used instead.
try:
    from step15_gee_point import (fetch_point_ndvi,
                                   fetch_satellite_thumbnail,
                                   fetch_inference_chip)
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False
    print("  [INFO] step15_gee_point not available — GEE features disabled.")

CKPT_DIR  = Path("./checkpoints")
UNET_CKPT = CKPT_DIR / "best_model.pth"
RF_CKPT   = CKPT_DIR / "susceptibility_rf.pkl"
FEAT_DIR  = Path("./data/features")

_unet_model = None
_rf_model   = None
_device     = None

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

_img_tf = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(IMG_MEAN, IMG_STD),
])


def _get_device():
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LOADERS
# ═══════════════════════════════════════════════════════════════════════════════

def load_unet():
    global _unet_model
    if _unet_model:
        return _unet_model
    if not UNET_CKPT.exists():
        return None
    try:
        from step4_train import UNet
        device = _get_device()
        ckpt   = torch.load(UNET_CKPT, map_location=device)
        cfg    = ckpt.get("cfg", {})
        m      = UNet(in_channels=cfg.get("in_channels", 3),
                      num_classes=cfg.get("num_classes", 2)).to(device)
        m.load_state_dict(ckpt["model"])
        m.eval()
        _unet_model = m
        print(f"  [U-Net] Loaded epoch={ckpt.get('epoch','?')} "
              f"val_iou={ckpt.get('val_iou',0):.3f}")
        return m
    except Exception as e:
        print(f"  [U-Net] Load failed: {e}")
        return None


def load_rf():
    global _rf_model
    if _rf_model:
        return _rf_model
    if not RF_CKPT.exists():
        return None
    try:
        import joblib
        _rf_model = joblib.load(RF_CKPT)
        print("  [RF] Loaded susceptibility model.")
        return _rf_model
    except Exception as e:
        print(f"  [RF] Load failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE A — U-NET DETECTION (standalone — NOT fed into RF) [#2][#9]
# ═══════════════════════════════════════════════════════════════════════════════

def run_unet_detection(chip_array: np.ndarray) -> dict:
    """
    [#9] Detection module — completely independent of susceptibility scoring.
    [#2] Output is ONLY used for visualisation and alert badge, NOT as RF input.
    Result includes:
      - overlay_b64: satellite image with red mask overlay
      - landslide_pct: % chip classified as landslide
      - has_landslide: bool (threshold 2%)
      - acquisition note: reminder this is current imagery, not future risk
    """
    model = load_unet()
    if model is None:
        return {
            "module":          "Detection (U-Net)",     # [#9]
            "has_landslide":   None,
            "landslide_pct":   None,
            "confidence":      None,
            "overlay_b64":     "",
            "mask_b64":        "",
            "detection_note":  "U-Net unavailable — run step4_train.py first.",
            "interpretation":  (                        # [#1][#2]
                "Detection identifies EXISTING landslide scars in current imagery. "
                "It does NOT indicate future landslide occurrence."
            ),
        }

    device = _get_device()
    img    = Image.fromarray(chip_array).convert("RGB")
    tensor = _img_tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)
        pred   = logits.argmax(dim=1).squeeze().cpu().numpy()
        lp     = probs[0, 1].cpu().numpy()

    land_pct  = float(pred.mean() * 100)
    conf      = float(lp[pred == 1].mean()) if pred.any() else 0.0
    detected  = land_pct > 2.0

    overlay   = _make_overlay(chip_array, pred)
    mask_vis  = np.zeros((*pred.shape, 3), dtype=np.uint8)
    mask_vis[pred == 1] = [0, 230, 100]

    return {
        "module":         "Detection (U-Net)",           # [#9]
        "has_landslide":  detected,
        "landslide_pct":  round(land_pct, 2),
        "confidence":     round(conf, 3),
        "overlay_b64":    _arr_to_b64(overlay),
        "mask_b64":       _arr_to_b64(mask_vis),
        "model":          "U-Net trained on Shimla satellite imagery",

        # [#1][#2] Explicit interpretation note
        "interpretation": (
            "Detects EXISTING landslide scars visible in the Sentinel-2 image. "
            "A scar indicates past activity. "
            "This does NOT predict whether a new landslide will occur."
        ),
        "detected_at":    datetime.datetime.utcnow().isoformat(),   # [#4]
    }


def _make_overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    from PIL import Image as PILImage
    base    = PILImage.fromarray(rgb).resize((512,512)).convert("RGBA")
    overlay = PILImage.new("RGBA", (512,512), (0,0,0,0))
    px      = overlay.load()
    for y in range(512):
        for x in range(512):
            if mask[y, x] == 1:
                px[x, y] = (220, 50, 50, 155)
    return np.array(PILImage.alpha_composite(base, overlay).convert("RGB"))


def _arr_to_b64(arr: np.ndarray) -> str:
    import io, base64
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE B — RF SUSCEPTIBILITY (without U-Net input) [#2][#6][#11]
# ═══════════════════════════════════════════════════════════════════════════════

def run_rf_susceptibility(terrain: dict, rainfall: dict, ndvi: dict) -> dict | None:
    """
    [#2]  unet_detection_pct NOT included — removes circular logic.
    [#6]  Output labelled model_confidence, not probability.
    [#11] Returns feature_contributions as % of total score (explainability).
    """
    rf = load_rf()
    if rf is None:
        return None

    names_f = FEAT_DIR / "feature_names.json"
    if not names_f.exists():
        return None

    with open(names_f) as f:
        feat_names = json.load(f)

    def _zone_lc(zone):
        return {"valley":.3,"slope":.6,"ridge":.45,"urban":.55}.get(zone, .5)

    feat_map = {
        "elevation":      terrain.get("elevation_m", 1800)  / 4000,
        "slope":          terrain.get("slope_deg",   20.0)  / 90,
        "aspect":         terrain.get("aspect_deg",  180)   / 360,
        "curvature":      (terrain.get("curvature",  0) + 0.1) / 0.2,
        "twi":            terrain.get("twi",         6.0)   / 15,
        "tpi":            (terrain.get("tpi",        0) + 100) / 200,
        "rainfall":       min(1, rainfall.get("rainfall_7day_mm", 0) / 300),
        "landcover_risk": _zone_lc(terrain.get("zone","slope")),
        "ndvi":           (ndvi.get("ndvi_mean", 0.35) + 0.2) / 1.2,
        "soil_clay":      0.35,
        "soil_silt":      0.30,
        "soil_sand":      0.35,
        # [#2] unet_detection intentionally excluded
    }

    vec = np.array([feat_map.get(n, 0.5) for n in feat_names
                    if n != "unet_detection"],     # [#2] skip if in training
                   dtype=np.float32).reshape(1, -1)

    # Trim to match RF expected features
    n_features = rf.named_steps["rf"].n_features_in_
    if vec.shape[1] > n_features:
        vec = vec[:, :n_features]
    elif vec.shape[1] < n_features:
        pad = np.full((1, n_features - vec.shape[1]), 0.5)
        vec = np.concatenate([vec, pad], axis=1)

    try:
        proba = rf.predict_proba(vec)[0]   # [P(Low), P(Med), P(High)]
        cls   = int(proba.argmax())
        labels= ["LOW", "MEDIUM", "HIGH"]
        colors= ["#22c55e", "#f59e0b", "#ef4444"]

        # [#11] Feature contributions as % of RF feature importance × input value
        importances = rf.named_steps["rf"].feature_importances_
        rf_feat_names = [n for n in feat_names if n != "unet_detection"]
        contribs = {}
        for i, name in enumerate(rf_feat_names[:len(importances)]):
            contribs[name] = round(float(importances[i] * abs(vec[0, i])), 4)
        total_contrib = sum(contribs.values()) or 1
        contribs_pct  = {k: round(v/total_contrib*100, 1) for k, v in contribs.items()}

        advice_map = {
            "LOW":    "Terrain and rainfall conditions indicate low susceptibility.",
            "MEDIUM": "Moderate susceptibility — elevated terrain instability during current rainfall window.",
            "HIGH":   "High susceptibility — steep terrain and rainfall accumulation indicate elevated instability.",
        }

        return {
            "module":               "Susceptibility Assessment (RF)",  # [#9]
            "risk_level":           labels[cls],
            "risk_color":           colors[cls],
            "susceptibility_score": round(float(proba[2]*0.5 + proba[1]*0.25), 3),
            "model_confidence":     f"{round(proba[cls]*100)}%",    # [#6] correct label
            "prob_low":             round(float(proba[0]), 3),
            "prob_medium":          round(float(proba[1]), 3),
            "prob_high":            round(float(proba[2]), 3),
            "score_interpretation": (                               # [#6] disclaimer
                "Susceptibility score reflects terrain and rainfall conditions "
                "correlated with historical landslide occurrence. "
                "This is NOT a real-world probability of landslide occurrence."
            ),
            "advice":               advice_map[labels[cls]],
            "feature_contributions":contribs_pct,                  # [#11]
            "dominant_factor":      max(contribs_pct, key=contribs_pct.get),
            "model":                "Random Forest (trained on Shimla district)",
            "note":                 (                               # [#10]
                "Demonstrational prototype. Accuracy depends on "
                "validated landslide inventory training data."
            ),
        }
    except Exception as e:
        print(f"  [RF Predict] Failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# MASTER FUNCTION — assembles all three modules [#9]
# ═══════════════════════════════════════════════════════════════════════════════

def full_point_report(lat: float, lon: float, location_name: str = "") -> dict:
    """
    Assembles three independent modules:
      A. Detection    — U-Net on current satellite chip
      B. Susceptibility — RF or formula on terrain + rainfall + NDVI
      C. Trigger      — rainfall threshold analysis
    [#2] Modules are independent — detection does NOT feed susceptibility.
    [#4] All timestamps included.
    """
    from step13_point_query import query_point, BBOX

    if not (BBOX["lat_min"] <= lat <= BBOX["lat_max"] and
            BBOX["lon_min"] <= lon <= BBOX["lon_max"]):
        return {"error": "Outside Shimla district bounds"}

    # Base query (formula susceptibility + trigger + rainfall)
    base = query_point(lat, lon, location_name)

    # Override NDVI with GEE point-specific 50m buffer value [#3]
    if GEE_AVAILABLE:
        print(f"  → Fetching GEE NDVI (50m buffer) …")
        ndvi_gee = fetch_point_ndvi(lat, lon)
        base["ndvi"] = ndvi_gee
    else:
        print(f"  → GEE unavailable — using estimated NDVI from step13.")
        ndvi_gee = base["ndvi"]   # estimated NDVI already set by query_point

    # Satellite thumbnail [#7][#8]
    if GEE_AVAILABLE:
        print(f"  → Fetching satellite thumbnail …")
        thumb = fetch_satellite_thumbnail(lat, lon)
    else:
        thumb = {
            "image_b64":  "",
            "image_date": "N/A",
            "cloud_pct":  None,
            "sensor":     "N/A",
            "source":     "GEE not available — authenticate with earthengine",
            "chip_size_m": 1280,
        }

    # [#8] Add cloud cover warning if high
    cloud_warning = None
    if thumb.get("cloud_pct") is not None and thumb["cloud_pct"] > 15:
        cloud_warning = (
            f"Note: image has {thumb['cloud_pct']}% cloud cover. "
            "Detection results may be affected by cloud/shadow."
        )

    # U-Net detection on chip [#2][#9]
    if GEE_AVAILABLE:
        print(f"  → Fetching inference chip for U-Net …")
        chip = fetch_inference_chip(lat, lon)
    else:
        chip = None

    if chip is not None:
        print(f"  → Running U-Net detection …")
        detection = run_unet_detection(chip)
    else:
        detection = {
            "module": "Detection (U-Net)", "has_landslide": None,
            "landslide_pct": None, "confidence": None,
            "overlay_b64": "", "mask_b64": "",
            "interpretation": (
                "Satellite chip unavailable — GEE authentication required. "
                "Run: earthengine authenticate  (one-time setup). "
                "Detection identifies existing scars, not future landslides."
            ),
        }

    # RF susceptibility — WITHOUT U-Net input [#2]
    print(f"  → Running RF susceptibility model …")
    rf_result = run_rf_susceptibility(
        terrain  = base["terrain"],
        rainfall = base["rainfall"],
        ndvi     = ndvi_gee,
        # [#2] unet_detection deliberately not passed
    )

    # Use RF result if available, else keep formula result from step13
    if rf_result:
        # Merge trigger info into susceptibility result
        rf_result["imd_alert"]     = base["susceptibility"].get("imd_alert", "")
        rf_result["factor_scores"] = {
            k: round(v/100, 3)
            for k, v in rf_result["feature_contributions"].items()
        }
        base["susceptibility"] = rf_result

    # [#4] Complete data timeline
    data_timeline = {
        "satellite_image":    thumb.get("image_date", "N/A"),
        "rainfall_fetched":   base["rainfall"].get("acquired_at"),
        "terrain_source":     base["terrain"].get("acquired_at", "static"),
        "ndvi_image":         ndvi_gee.get("image_date", "estimated"),
        "detection_run":      detection.get("detected_at",
                              datetime.datetime.utcnow().isoformat()),
        "report_generated":   datetime.datetime.utcnow().isoformat(),
        "note": (
            "Satellite image may be up to 45 days old (cloud-free constraint). "
            "Rainfall is from last 24–168 hours. "
            "Terrain is static (SRTM 2000). "
            "Mixing of timestamps is acknowledged — see methodology."
        ),
    }

    base["detection"]       = detection     # [#9] Module A
    # base["susceptibility"]  already set   # [#9] Module B
    # base["trigger"]         already set   # [#9] Module C

    base["satellite"]       = {
        "thumbnail_b64": thumb.get("image_b64", ""),
        "image_date":    thumb.get("image_date", "N/A"),
        "cloud_pct":     thumb.get("cloud_pct"),   # [#8]
        "cloud_warning": cloud_warning,            # [#8]
        "sensor":        thumb.get("sensor", "Sentinel-2"),
        "source":        thumb.get("source", ""),
        "chip_size_m":   thumb.get("chip_size_m", 1280),
    }
    base["data_timeline"]   = data_timeline         # [#4]

    print(f"  → Done: {base['susceptibility']['risk_level']} | "
          f"Detection: {detection.get('has_landslide')} | "
          f"Trigger: {base['trigger']['trigger_status']}")
    return base


if __name__ == "__main__":
    import sys
    lat  = float(sys.argv[1]) if len(sys.argv) > 1 else 31.2667
    lon  = float(sys.argv[2]) if len(sys.argv) > 2 else 77.4500
    name = sys.argv[3]        if len(sys.argv) > 3 else "Narkanda"
    print(f"\nFull report: {name} ({lat}, {lon})\n")
    r  = full_point_report(lat, lon, name)
    s  = r.get("susceptibility", {})
    d  = r.get("detection",      {})
    t  = r.get("trigger",        {})
    tl = r.get("data_timeline",  {})
    print(f"\n[A] DETECTION MODULE")
    print(f"  Landslide found : {d.get('has_landslide')}")
    print(f"  Coverage        : {d.get('landslide_pct')}%")
    print(f"  Note            : {d.get('interpretation','')[:80]}…")
    print(f"\n[B] SUSCEPTIBILITY MODULE (RF)")
    print(f"  Risk Level      : {s.get('risk_level')}")
    print(f"  Score           : {s.get('susceptibility_score')}")
    print(f"  Confidence      : {s.get('model_confidence')}")        # [#6]
    print(f"  Disclaimer      : {s.get('score_interpretation','')[:70]}…")
    print(f"  Top contributor : {s.get('dominant_factor')}")
    if s.get("feature_contributions"):                               # [#11]
        print(f"  Contributions   :")
        for k,v in sorted(s["feature_contributions"].items(), key=lambda x:-x[1])[:5]:
            print(f"    {k:30s}: {v}%")
    print(f"\n[C] TRIGGER MODULE")
    print(f"  Status          : {t.get('trigger_status')}")
    for tr in t.get("active_triggers", []):
        print(f"  ⚡ {tr}")
    print(f"\n[DATA TIMELINE]")                                       # [#4]
    for k,v in tl.items():
        if k != "note":
            print(f"  {k:25s}: {v}")
    print(f"\n  ℹ  {tl.get('note','')}")