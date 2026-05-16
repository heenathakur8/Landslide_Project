"""
step15_gee_point.py — Point-Specific GEE Data Fetcher (v2)
===========================================================
Fixes applied:
  [#3]  NDVI uses 50m buffer mean — not single pixel
  [#4]  Every result timestamped with satellite acquisition date
  [#7]  Thumbnail and inference chip use same georeferenced extent
  [#8]  Cloud cover % returned and shown on dashboard
"""

import io
import base64
import datetime
import json
import requests
import numpy as np
from pathlib import Path

_ee_ready = False

def _init_ee():
    global _ee_ready
    if _ee_ready:
        return True
    try:
        import ee
        
        ee.Initialize(project="landslide-project-77")
        _ee_ready = True
        return True
    except Exception as e:
        print(f"  [GEE] Not available: {e}")
        return False

CHIP_SIZE_M   = 1280      # 1.28 km chip — same extent for display + inference [#7]
CHIP_SIZE_PX  = 512       # pixels — same for both thumbnail + U-Net chip [#7]
MAX_CLOUD_PCT = 25
LOOKBACK_DAYS = 45

CACHE_DIR = Path("./data/gee_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_key(lat, lon, kind):
    return CACHE_DIR / f"{kind}_{lat:.4f}_{lon:.4f}.json"

def _load_cache(lat, lon, kind, max_age_h=6):
    p = _cache_key(lat, lon, kind)
    if not p.exists():
        return None
    try:
        with open(p) as f:
            data = json.load(f)
        age = (datetime.datetime.utcnow() -
               datetime.datetime.fromisoformat(data["cached_at"])).seconds / 3600
        return data if age < max_age_h else None
    except Exception:
        return None

def _save_cache(lat, lon, kind, data):
    data["cached_at"] = datetime.datetime.utcnow().isoformat()
    with open(_cache_key(lat, lon, kind), "w") as f:
        json.dump(data, f)


# ── Get best available Sentinel-2 image for a point ──────────────────────────

def _get_best_s2_image(lat, lon):
    """
    Returns (ee.Image, metadata_dict) for latest cloud-free S2 image.
    Metadata includes: acquisition date, cloud cover %. [#4][#8]
    """
    import ee
    point  = ee.Geometry.Point([lon, lat])
    end    = datetime.date.today().isoformat()
    start  = (datetime.date.today() - datetime.timedelta(days=LOOKBACK_DAYS)).isoformat()

    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(point)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .sort("system:time_start", False)
    )

    img   = col.first()
    props = img.getInfo()["properties"]

    acq_ts   = props.get("system:time_start", 0)
    acq_date = datetime.datetime.fromtimestamp(acq_ts / 1000).strftime("%Y-%m-%d")
    cloud_pct= round(props.get("CLOUDY_PIXEL_PERCENTAGE", -1), 1)

    meta = {
        "image_date":  acq_date,           # [#4]
        "cloud_pct":   cloud_pct,          # [#8]
        "sensor":      "Sentinel-2 L2A",
        "resolution":  "10m",
        "lookback":    f"Last {LOOKBACK_DAYS} days",
    }
    return img, meta


# ═══════════════════════════════════════════════════════════════════════════════
# A. POINT-SPECIFIC NDVI with 50m buffer [#3]
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_point_ndvi(lat: float, lon: float) -> dict:
    """
    NDVI computed as mean over 50m buffer around clicked point. [#3]
    Returns acquisition date and cloud cover. [#4][#8]
    """
    cached = _load_cache(lat, lon, "ndvi")
    if cached:
        return cached

    if not _init_ee():
        return _estimate_ndvi_fallback(lat, lon)

    try:
        import ee
        point  = ee.Geometry.Point([lon, lat])
        # [#3] 50m buffer — robust against single-pixel noise
        buffer = point.buffer(50)

        img, meta = _get_best_s2_image(lat, lon)

        ndvi  = img.normalizedDifference(["B8", "B4"]).rename("NDVI")

        # [#3] Mean + std dev over 50m buffer
        stats = ndvi.reduceRegion(
            reducer  = ee.Reducer.mean().combine(
                           ee.Reducer.stdDev(), sharedInputs=True),
            geometry = buffer,
            scale    = 10,
            maxPixels= 1000,
        ).getInfo()

        result = {
            "ndvi_mean":   round(stats.get("NDVI_mean",   0.35), 4),
            "ndvi_std":    round(stats.get("NDVI_stdDev", 0.0),  4),
            "ndvi_buffer": "50m radius mean (Sentinel-2 10m)",    # [#3]
            "image_date":  meta["image_date"],                    # [#4]
            "cloud_pct":   meta["cloud_pct"],                     # [#8]
            "sensor":      meta["sensor"],
            "source":      "GEE Sentinel-2 — point-specific 50m buffer",
            "acquired_at": meta["image_date"],                    # [#4]
        }
        _save_cache(lat, lon, "ndvi", result)
        return result

    except Exception as e:
        print(f"  [GEE NDVI] Failed: {e}")
        return _estimate_ndvi_fallback(lat, lon)


def _estimate_ndvi_fallback(lat: float, lon: float) -> dict:
    month = datetime.date.today().month
    ndvi  = min(0.85, 0.25 + (lat-30.7)/(31.6-30.7)*0.35 +
                {6:.05,7:.10,8:.12,9:.10,10:.05}.get(month, 0))
    return {
        "ndvi_mean":   round(ndvi, 3),
        "ndvi_std":    None,
        "ndvi_buffer": "50m radius (estimated — GEE unavailable)",  # [#3]
        "image_date":  "estimated",
        "cloud_pct":   None,
        "sensor":      "N/A",
        "source":      "heuristic fallback",
        "acquired_at": "estimated",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# B. SATELLITE THUMBNAIL — same georeferenced extent as U-Net chip [#7]
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_satellite_thumbnail(lat: float, lon: float) -> dict:
    """
    True-colour PNG at CHIP_SIZE_PX resolution.
    Uses SAME extent as inference chip — no overlay distortion. [#7]
    Returns cloud cover and acquisition date. [#4][#8]
    """
    cached = _load_cache(lat, lon, "thumb")
    if cached:
        return cached

    if _init_ee():
        result = _gee_thumbnail(lat, lon)
        if result:
            _save_cache(lat, lon, "thumb", result)
            return result

    return _placeholder_thumbnail(lat, lon)


def _gee_thumbnail(lat: float, lon: float) -> dict | None:
    try:
        import ee
        from PIL import Image

        point  = ee.Geometry.Point([lon, lat])
        # [#7] Same georeferenced region for both thumbnail and inference chip
        region = point.buffer(CHIP_SIZE_M / 2).bounds()

        img, meta = _get_best_s2_image(lat, lon)

        # True colour: B4=Red B3=Green B2=Blue
        url = img.select(["B4","B3","B2"]).getThumbURL({
            "region":     region,
            "dimensions": CHIP_SIZE_PX,   # [#7] same pixel size as inference
            "format":     "png",
            "min": 0, "max": 3000, "gamma": 1.4,
        })

        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        img_pil = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img_pil = img_pil.resize((CHIP_SIZE_PX, CHIP_SIZE_PX), Image.BILINEAR)
        buf     = io.BytesIO()
        img_pil.save(buf, format="PNG")
        b64     = base64.b64encode(buf.getvalue()).decode()

        return {
            "image_b64":   b64,
            "image_date":  meta["image_date"],   # [#4]
            "cloud_pct":   meta["cloud_pct"],    # [#8]
            "sensor":      meta["sensor"],
            "chip_size_px":CHIP_SIZE_PX,
            "chip_size_m": CHIP_SIZE_M,
            "source":      "GEE Sentinel-2 true colour",
            "acquired_at": meta["image_date"],
        }
    except Exception as e:
        print(f"  [GEE Thumb] Failed: {e}")
        return None


def _placeholder_thumbnail(lat: float, lon: float) -> dict:
    try:
        from PIL import Image, ImageDraw
        img  = Image.new("RGB", (CHIP_SIZE_PX, CHIP_SIZE_PX), (13, 17, 23))
        draw = ImageDraw.Draw(img)
        draw.rectangle([8,8,CHIP_SIZE_PX-9,CHIP_SIZE_PX-9],
                       outline=(30,50,80), width=1)
        cx, cy = CHIP_SIZE_PX//2, CHIP_SIZE_PX//2
        draw.text((cx, cy-30), "⛰",        fill=(60,100,140), anchor="mm")
        draw.text((cx, cy+10), f"{lat:.4f}°N", fill=(80,110,140), anchor="mm")
        draw.text((cx, cy+28), f"{lon:.4f}°E", fill=(80,110,140), anchor="mm")
        draw.text((cx, cy+60), "GEE required", fill=(40,65,90), anchor="mm")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return {
            "image_b64":   base64.b64encode(buf.getvalue()).decode(),
            "image_date":  "N/A",
            "cloud_pct":   None,
            "sensor":      "N/A",
            "chip_size_px":CHIP_SIZE_PX,
            "source":      "placeholder — authenticate GEE for real imagery",
            "acquired_at": "N/A",
        }
    except ImportError:
        return {"image_b64":"","image_date":"N/A","cloud_pct":None,
                "sensor":"N/A","source":"Pillow not installed","acquired_at":"N/A"}


# ═══════════════════════════════════════════════════════════════════════════════
# C. INFERENCE CHIP — same extent as thumbnail [#7]
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_inference_chip(lat: float, lon: float,
                         chip_size_px: int = CHIP_SIZE_PX) -> np.ndarray | None:
    """
    Returns (H, W, 3) uint8 array for U-Net inference.
    [#7] Identical georeferenced region as thumbnail — overlays align exactly.
    """
    if not _init_ee():
        return None
    try:
        import ee
        from PIL import Image

        point  = ee.Geometry.Point([lon, lat])
        region = point.buffer(CHIP_SIZE_M / 2).bounds()   # [#7] same region

        img, meta = _get_best_s2_image(lat, lon)

        url = img.select(["B4","B3","B2"]).getThumbURL({
            "region":     region,
            "dimensions": chip_size_px,
            "format":     "png",
            "min": 0, "max": 3000,
        })
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        chip = np.array(
            Image.open(io.BytesIO(resp.content))
                 .convert("RGB")
                 .resize((chip_size_px, chip_size_px), Image.BILINEAR),
            dtype=np.uint8
        )
        return chip

    except Exception as e:
        print(f"  [GEE Chip] Failed: {e}")
        return None


if __name__ == "__main__":
    import sys
    lat = float(sys.argv[1]) if len(sys.argv) > 1 else 31.1048
    lon = float(sys.argv[2]) if len(sys.argv) > 2 else 77.1734
    print(f"\nFetching GEE data for ({lat}, {lon}) …\n")
    ndvi  = fetch_point_ndvi(lat, lon)
    print(f"  NDVI (50m buf): {ndvi['ndvi_mean']} ± {ndvi.get('ndvi_std','?')}")
    print(f"  Image date    : {ndvi['image_date']}")
    print(f"  Cloud cover   : {ndvi['cloud_pct']}%")   # [#8]
    thumb = fetch_satellite_thumbnail(lat, lon)
    print(f"  Thumbnail     : {thumb['source']} ({len(thumb.get('image_b64',''))} chars)")
    chip  = fetch_inference_chip(lat, lon)
    print(f"  Inference chip: {chip.shape if chip is not None else 'unavailable'}")
