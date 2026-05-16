"""
step7_features.py — Feature Engineering for Shimla Susceptibility Model
========================================================================
Reads raw GeoTIFFs, computes derived terrain / environmental features,
aligns all layers to the same grid (30 m, UTM Zone 44N), and saves a
multi-band feature stack ready for model training.

Input  (./data/raw/):   dem/, rainfall/, landcover/, ndvi/, soil/
Output (./data/features/): feature_stack.tif  +  feature_names.json
"""

import json
import numpy as np
from pathlib import Path

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject
    from rasterio.mask import mask as rio_mask
    from scipy.ndimage import generic_filter
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("[WARN] rasterio not installed. Run: pip install rasterio scipy")

# ── Config ────────────────────────────────────────────────────────────────────
with open("./data/shimla_config.json") as f:
    CONFIG = json.load(f)

BBOX       = CONFIG["bbox"]              # lon/lat bounds
TARGET_CRS = CONFIG["target_crs"]       # EPSG:32644  (UTM 44N)
RES        = CONFIG["target_resolution_m"]  # 30 m

RAW        = Path("./data/raw")
FEAT_DIR   = Path("./data/features")
FEAT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def reproject_to_utm(src_path: Path, dst_path: Path,
                     resampling=Resampling.bilinear):
    """
    STEP 1 — Crop to Shimla bounding box in the source CRS.
    STEP 2 — Reproject the small cropped raster to UTM 44N at 30 m.

    This avoids the 5.94 TB problem caused by reprojecting a global
    GeoTIFF (e.g. CHIRPS) at 30 m resolution over the entire Earth.
    Always crop first, then reproject.
    """
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds

    PROC = Path("./data/processed")
    PROC.mkdir(parents=True, exist_ok=True)
    cropped_path = PROC / ("cropped_" + src_path.name)

    with rasterio.open(src_path) as src:
        src_crs = src.crs

        # ── Convert Shimla bbox from WGS84 → source CRS ───────────────────
        # (handles both geographic and projected source files)
        bbox_in_src = transform_bounds(
            "EPSG:4326", src_crs,
            BBOX["lon_min"], BBOX["lat_min"],
            BBOX["lon_max"], BBOX["lat_max"],
        )

        # Add a small buffer (~0.5 degree) so edge pixels aren't lost
        buf = 0.5
        window_bounds = (
            bbox_in_src[0] - buf,
            bbox_in_src[1] - buf,
            bbox_in_src[2] + buf,
            bbox_in_src[3] + buf,
        )

        # ── Step 1: crop to Shimla window ─────────────────────────────────
        from rasterio.windows import from_bounds as window_from_bounds
        win = window_from_bounds(*window_bounds, transform=src.transform)
        win = win.intersection(
            rasterio.windows.Window(0, 0, src.width, src.height)
        )

        cropped_data = src.read(window=win)
        cropped_transform = src.window_transform(win)

        cropped_meta = src.meta.copy()
        cropped_meta.update({
            "height": cropped_data.shape[1],
            "width":  cropped_data.shape[2],
            "transform": cropped_transform,
        })

        with rasterio.open(cropped_path, "w", **cropped_meta) as tmp:
            tmp.write(cropped_data)

    # ── Step 2: reproject the small cropped file to UTM 44N at 30 m ──────
    with rasterio.open(cropped_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, TARGET_CRS,
            src.width, src.height,
            *src.bounds,
            resolution=RES,
        )

        # Safety check — print output size before writing
        size_mb = width * height * src.count * 4 / 1e6
        print(f"    Output size: {width}×{height} px = {size_mb:.1f} MB")
        if size_mb > 500:
            print(f"    [WARN] Output > 500 MB — check BBOX or RES setting.")

        kwargs = src.meta.copy()
        kwargs.update(
            crs=TARGET_CRS, transform=transform,
            width=width, height=height, driver="GTiff",
        )

        with rasterio.open(dst_path, "w", **kwargs) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=TARGET_CRS,
                    resampling=resampling,
                )

    return dst_path


def read_band(path: Path) -> tuple[np.ndarray, dict]:
    """Read first band of a GeoTIFF, return array + meta."""
    with rasterio.open(path) as src:
        arr  = src.read(1).astype(np.float32)
        meta = src.meta.copy()
    return arr, meta


def nodata_to_nan(arr: np.ndarray, nodata) -> np.ndarray:
    if nodata is not None:
        arr = arr.astype(np.float32)
        arr[arr == nodata] = np.nan
    return arr


# ═══════════════════════════════════════════════════════════════════════════════
# TERRAIN FEATURES  (derived from DEM)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_slope_aspect(dem: np.ndarray, res_m: float = 30.0):
    """
    Compute slope (degrees) and aspect (degrees) from DEM.
    Uses central-difference gradient.
    """
    dy, dx = np.gradient(dem, res_m, res_m)

    slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
    slope_deg = np.degrees(slope_rad)

    aspect_rad = np.arctan2(-dx, dy)          # N=0, clockwise
    aspect_deg = np.degrees(aspect_rad) % 360

    return slope_deg, aspect_deg


def compute_curvature(dem: np.ndarray, res_m: float = 30.0):
    """
    Plan curvature (indicates convergence/divergence of flow).
    Positive = convex (ridges), Negative = concave (valleys).
    """
    dy, dx    = np.gradient(dem, res_m)
    ddy, _    = np.gradient(dy,  res_m)
    _,   ddx  = np.gradient(dx,  res_m)
    return ddy + ddx          # Laplacian approximation


def compute_twi(dem: np.ndarray, slope_deg: np.ndarray, res_m: float = 30.0):
    """
    Topographic Wetness Index = ln(A / tan(β))
    A  = upslope contributing area (approximated per-pixel here)
    β  = slope in radians
    High TWI → water accumulation → higher landslide risk.
    """
    slope_rad  = np.radians(np.clip(slope_deg, 0.1, 89.9))
    # Simplified: use pixel area as proxy for upslope area
    upslope_area = res_m ** 2
    twi = np.log(upslope_area / np.tan(slope_rad) + 1e-6)
    return twi


def compute_tpi(dem: np.ndarray, radius_px: int = 5):
    """
    Topographic Position Index — elevation relative to neighbourhood mean.
    Positive = hilltop, Negative = valley.
    """
    def mean_filter(arr):
        return generic_filter(arr, np.nanmean, size=radius_px * 2 + 1)
    return dem - mean_filter(dem)


# ═══════════════════════════════════════════════════════════════════════════════
# NDVI  (computed from Sentinel-2 bands if raw bands provided)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_ndvi_from_bands(red_path: Path, nir_path: Path) -> np.ndarray:
    red, _ = read_band(red_path)
    nir, _ = read_band(nir_path)
    ndvi   = (nir - red) / (nir + red + 1e-8)
    return np.clip(ndvi, -1, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# LAND COVER ENCODING
# ═══════════════════════════════════════════════════════════════════════════════

# ESA WorldCover class → risk weight
# Tree cover=0.1 (stabilising), Shrubland=0.3, Grassland=0.4,
# Cropland=0.5, Built-up=0.6, Bare/sparse=0.8, Water=0.0
ESA_RISK_MAP = {
    10: 0.1,   # Tree cover
    20: 0.3,   # Shrubland
    30: 0.4,   # Grassland
    40: 0.5,   # Cropland
    50: 0.6,   # Built-up
    60: 0.8,   # Bare / sparse vegetation
    70: 0.2,   # Snow and ice
    80: 0.0,   # Permanent water
    90: 0.7,   # Herbaceous wetland
    95: 0.5,   # Mangroves
    100: 0.4,  # Moss and lichen
}

def encode_landcover(lc_arr: np.ndarray) -> np.ndarray:
    encoded = np.zeros_like(lc_arr, dtype=np.float32)
    for cls, weight in ESA_RISK_MAP.items():
        encoded[lc_arr == cls] = weight
    return encoded


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def build_feature_stack():
    if not HAS_RASTERIO:
        print("[ERROR] rasterio required. Run: pip install rasterio scipy")
        return

    print("Building feature stack for Shimla …\n")
    proc = Path("./data/processed")
    proc.mkdir(exist_ok=True)

    features = {}   # name → 2D numpy array
    ref_meta = None

    # ── 1. DEM → elevation + terrain derivatives ───────────────────────────
    dem_raw  = list((RAW / "dem").glob("*.tif"))
    if dem_raw:
        print(f"  Processing DEM: {dem_raw[0].name}")
        dem_utm  = proc / "dem_utm.tif"
        reproject_to_utm(dem_raw[0], dem_utm)
        dem, meta = read_band(dem_utm)
        dem        = nodata_to_nan(dem, meta.get("nodata"))
        ref_meta   = meta

        slope, aspect      = compute_slope_aspect(dem, RES)
        curvature          = compute_curvature(dem, RES)
        twi                = compute_twi(dem, slope, RES)
        tpi                = compute_tpi(dem)

        features["elevation"]  = dem
        features["slope"]      = slope
        features["aspect"]     = aspect
        features["curvature"]  = curvature
        features["twi"]        = twi
        features["tpi"]        = tpi
        print("    ✓ elevation, slope, aspect, curvature, TWI, TPI")
    else:
        print("  [SKIP] No DEM found in ./data/raw/dem/ — add SRTM tiles.")

    # ── 2. Rainfall ────────────────────────────────────────────────────────
    rain_raw = list((RAW / "rainfall").glob("*.tif"))
    if rain_raw:
        print(f"  Processing rainfall: {rain_raw[0].name}")
        rain_utm = proc / "rainfall_utm.tif"
        reproject_to_utm(rain_raw[0], rain_utm, Resampling.bilinear)
        rain, _  = read_band(rain_utm)
        features["rainfall"] = rain
        print("    ✓ rainfall (annual mean mm)")
    else:
        print("  [SKIP] No rainfall data found in ./data/raw/rainfall/")

    # ── 3. Land Cover ──────────────────────────────────────────────────────
    lc_raw = list((RAW / "landcover").glob("*.tif"))
    if lc_raw:
        print(f"  Processing land cover: {lc_raw[0].name}")
        lc_utm  = proc / "landcover_utm.tif"
        reproject_to_utm(lc_raw[0], lc_utm, Resampling.nearest)
        lc, _   = read_band(lc_utm)
        features["landcover_risk"] = encode_landcover(lc.astype(np.int32))
        print("    ✓ land cover (risk-encoded)")
    else:
        print("  [SKIP] No land cover found in ./data/raw/landcover/")

    # ── 4. NDVI ────────────────────────────────────────────────────────────
    ndvi_dir = RAW / "ndvi"
    red_files = list(ndvi_dir.glob("*B04*.tif")) or list(ndvi_dir.glob("*red*.tif"))
    nir_files = list(ndvi_dir.glob("*B08*.tif")) or list(ndvi_dir.glob("*nir*.tif"))
    ndvi_files= list(ndvi_dir.glob("*ndvi*.tif")) or list(ndvi_dir.glob("*NDVI*.tif"))

    if ndvi_files:
        print(f"  Processing NDVI (pre-computed): {ndvi_files[0].name}")
        ndvi_utm = proc / "ndvi_utm.tif"
        reproject_to_utm(ndvi_files[0], ndvi_utm)
        ndvi, _  = read_band(ndvi_utm)
        features["ndvi"] = ndvi
        print("    ✓ NDVI")
    elif red_files and nir_files:
        print(f"  Computing NDVI from Sentinel-2 bands …")
        red_utm  = proc / "red_utm.tif";  reproject_to_utm(red_files[0], red_utm)
        nir_utm  = proc / "nir_utm.tif";  reproject_to_utm(nir_files[0], nir_utm)
        ndvi     = compute_ndvi_from_bands(red_utm, nir_utm)
        features["ndvi"] = ndvi
        print("    ✓ NDVI (computed from B04/B08)")
    else:
        print("  [SKIP] No NDVI / Sentinel-2 bands found in ./data/raw/ndvi/")

    # ── 5. Soil ────────────────────────────────────────────────────────────
    soil_dir = RAW / "soil"
    for soil_var in ["clay", "silt", "sand"]:
        soil_files = list(soil_dir.glob(f"*{soil_var}*.tif"))
        if soil_files:
            print(f"  Processing soil {soil_var}: {soil_files[0].name}")
            soil_utm = proc / f"{soil_var}_utm.tif"
            reproject_to_utm(soil_files[0], soil_utm)
            arr, _   = read_band(soil_utm)
            features[f"soil_{soil_var}"] = arr
            print(f"    ✓ soil {soil_var}")
        else:
            print(f"  [SKIP] No soil {soil_var} found in ./data/raw/soil/")

    if not features:
        print("\n[ERROR] No input data found. Run step6_download_data.py first.")
        return None, None

    # ── Align all bands to reference grid ──────────────────────────────────
    if ref_meta is None:
        # Use first available feature as reference
        ref_shape = next(iter(features.values())).shape
    else:
        ref_shape  = (ref_meta["height"], ref_meta["width"])

    aligned = {}
    for name, arr in features.items():
        if arr.shape != ref_shape:
            # Simple resize via zoom
            from scipy.ndimage import zoom
            zy = ref_shape[0] / arr.shape[0]
            zx = ref_shape[1] / arr.shape[1]
            arr = zoom(arr, (zy, zx), order=1)
        # Normalise to [0, 1]
        a_min, a_max = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
        arr_norm = np.clip((arr - a_min) / (a_max - a_min + 1e-8), 0, 1)
        arr_norm = np.nan_to_num(arr_norm, nan=0.0)
        aligned[name] = arr_norm

    # ── Save feature stack ─────────────────────────────────────────────────
    feature_names = list(aligned.keys())
    stack         = np.stack(list(aligned.values()), axis=0)  # (C, H, W)

    out_tif = FEAT_DIR / "feature_stack.tif"
    if ref_meta:
        out_meta = ref_meta.copy()
        out_meta.update(count=len(feature_names), dtype="float32")
        with rasterio.open(out_tif, "w", **out_meta) as dst:
            for i, (name, arr) in enumerate(aligned.items(), start=1):
                dst.write(arr.astype(np.float32), i)
                dst.update_tags(i, name=name)
    else:
        np.save(FEAT_DIR / "feature_stack.npy", stack)
        print("  (Saved as .npy — no spatial reference available)")

    # Save feature names
    with open(FEAT_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f, indent=2)

    print(f"\n✓ Feature stack saved → {out_tif}")
    print(f"  Bands ({len(feature_names)}): {feature_names}")
    print(f"  Shape: {stack.shape}")

    return stack, feature_names


if __name__ == "__main__":
    build_feature_stack()
