"""
step6_download_data.py — Open Data Downloader for Shimla, Himachal Pradesh
=============================================================================
Bounding box for Shimla district:
  Longitude : 77.0°E – 78.2°E
  Latitude  : 30.7°N – 31.6°N

This script provides:
  A) Automated download for datasets available via direct API/URL
  B) Step-by-step manual instructions for datasets requiring registration

All data is saved to: ./data/raw/{factor}/
"""

import os
import urllib.request
import zipfile
import json
from pathlib import Path

# ── Shimla Bounding Box ───────────────────────────────────────────────────────
BBOX = {
    "lon_min": 77.0,
    "lat_min": 30.7,
    "lon_max": 78.2,
    "lat_max": 31.6,
}

DATA_ROOT = Path("./data/raw")

# ═══════════════════════════════════════════════════════════════════════════════
# AUTOMATED DOWNLOADS
# ═══════════════════════════════════════════════════════════════════════════════

def download_chirps_rainfall():
    """
    CHIRPS v2.0 — Monthly rainfall climatology (1981–2023 mean).
    Free, no login needed.
    Resolution: ~5 km
    """
    out_dir = DATA_ROOT / "rainfall"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download annual mean rainfall (global GeoTIFF, ~40 MB)
    url  = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/chirps-v2.0.2023.tif"
    dest = out_dir / "chirps_2023_annual.tif"

    if dest.exists():
        print(f"  [SKIP] {dest.name} already downloaded.")
        return

    print(f"  Downloading CHIRPS rainfall … (this may take a minute)")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"  ✓ Saved → {dest}")
    except Exception as e:
        print(f"  [WARN] CHIRPS auto-download failed: {e}")
        print("  → Manual: https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_annual/tifs/")


def download_esa_worldcover():
    """
    ESA WorldCover 2021 — 10 m land cover.
    Free tile download via VITO portal or AWS S3.
    Shimla falls in tile: N30E077
    """
    out_dir = DATA_ROOT / "landcover"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ESA WorldCover on AWS (no auth needed)
    tile    = "N30E077"
    url     = (f"https://esa-worldcover.s3.amazonaws.com/v200/2021/map/"
               f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
    dest    = out_dir / f"ESA_WorldCover_{tile}.tif"

    if dest.exists():
        print(f"  [SKIP] {dest.name} already downloaded.")
        return

    print(f"  Downloading ESA WorldCover tile {tile} … (~200 MB)")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"  ✓ Saved → {dest}")
    except Exception as e:
        print(f"  [WARN] WorldCover auto-download failed: {e}")
        print("  → Manual: https://esa-worldcover.org/en/data-access")


# ═══════════════════════════════════════════════════════════════════════════════
# MANUAL DOWNLOAD INSTRUCTIONS (printed to console)
# ═══════════════════════════════════════════════════════════════════════════════

MANUAL_INSTRUCTIONS = {

    "SRTM DEM (Elevation / Slope / Aspect)": """
    Source  : USGS EarthExplorer  →  https://earthexplorer.usgs.gov
    Steps   :
      1. Create a free account at earthexplorer.usgs.gov
      2. Under "Search Criteria" → enter coordinates:
             N: 31.6   S: 30.7   E: 78.2   W: 77.0
      3. Click "Data Sets" → Digital Elevation → SRTM → SRTM 1 Arc-Second Global
      4. Click "Results" → download tiles covering Shimla (N30E077, N31E077)
      5. Save .tif files to:  ./data/raw/dem/
    Alternative (no login):
      https://dwtkns.com/srtm30m/  → click tile N30E077 and N31E077
    """,

    "NDVI / Sentinel-2 (Vegetation Index)": """
    Source  : Copernicus Browser  →  https://browser.dataspace.copernicus.eu
    Steps   :
      1. Create free account at dataspace.copernicus.eu
      2. Select "Sentinel-2 L2A" product
      3. Draw bounding box over Shimla district
      4. Filter dates: post-monsoon clear sky (Oct–Nov 2023 recommended)
      5. Download B04 (Red) and B08 (NIR) bands
      6. NDVI = (B08 - B04) / (B08 + B04)  ← step7_features.py does this for you
      7. Save bands to:  ./data/raw/ndvi/

    Alternative (easiest — no code):
      https://earthengine.google.com → use Code Editor with this snippet:
        var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
                   .filterBounds(ee.Geometry.Rectangle([77.0,30.7,78.2,31.6]))
                   .filterDate('2023-10-01','2023-11-30')
                   .median();
        var ndvi = s2.normalizedDifference(['B8','B4']).rename('NDVI');
        Export.image.toDrive({image: ndvi, scale: 10, region: ...});
    """,

    "SoilGrids (Lithology / Soil Type)": """
    Source  : ISRIC SoilGrids  →  https://soilgrids.org
    Steps   :
      1. Go to https://files.isric.org/soilgrids/latest/data/
      2. Download:  clay/  silt/  sand/  at 250 m resolution
      3. Crop to Shimla bbox in step7_features.py
      4. Save to:  ./data/raw/soil/
    Direct REST API (no login):
      https://rest.isric.org/soilgrids/v2.0/properties/query
      ?lon=77.6&lat=31.1&property=clay&depth=0-5cm&value=mean
    """,

    "Historical Landslide Inventory (Training Labels)": """
    Source 1: BHUVAN (ISRO)  →  https://bhuvan.nrsc.gov.in
      - Search "Landslide Atlas of India" for Himachal Pradesh
      - Free shapefile download of historical landslide locations

    Source 2: USGS Landslide Hazard Program
      →  https://landslides.usgs.gov/hazards/inventories.php

    Source 3: Global Landslide Catalog (NASA)
      →  https://maps.nccs.nasa.gov/arcgis/apps/MapAndAppGallery/index.html?appid=574f26408683485799d02e857e5d9521

    Save shapefiles to:  ./data/raw/inventory/
    """,
}


def print_manual_instructions():
    print("\n" + "=" * 70)
    print("MANUAL DOWNLOAD INSTRUCTIONS FOR SHIMLA, HIMACHAL PRADESH")
    print("=" * 70)
    for name, instructions in MANUAL_INSTRUCTIONS.items():
        print(f"\n── {name} {'─' * (60 - len(name))}")
        print(instructions)
    print("=" * 70)


def create_directory_structure():
    dirs = [
        DATA_ROOT / "dem",
        DATA_ROOT / "rainfall",
        DATA_ROOT / "landcover",
        DATA_ROOT / "ndvi",
        DATA_ROOT / "soil",
        DATA_ROOT / "inventory",
        Path("./data/processed"),
        Path("./data/features"),
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("✓ Directory structure created.")
    print("\n  ./data/raw/")
    for d in dirs[:6]:
        print(f"    {d.name}/")


def save_bbox_config():
    """Save Shimla bbox for use in other steps."""
    config = {
        "study_area": "Shimla, Himachal Pradesh, India",
        "bbox": BBOX,
        "crs": "EPSG:4326",
        "target_crs": "EPSG:32644",   # UTM Zone 44N — best for Shimla
        "target_resolution_m": 30,    # match SRTM resolution
    }
    path = Path("./data/shimla_config.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"✓ Shimla config saved → {path}")


if __name__ == "__main__":
    print("Setting up data directories for Shimla Landslide Susceptibility …\n")
    create_directory_structure()
    save_bbox_config()

    print("\n── Automated Downloads ──────────────────────────────────────────────")
    print("Attempting CHIRPS rainfall …")
    download_chirps_rainfall()
    print("\nAttempting ESA WorldCover land cover …")
    download_esa_worldcover()

    print_manual_instructions()
    print("\nOnce all data is downloaded, run:  python step7_features.py")
