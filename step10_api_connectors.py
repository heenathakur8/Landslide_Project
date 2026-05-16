"""
step10_api_connectors.py — Real-Time Data Fetchers (v2)
========================================================
Fetches live / near-real-time data for Shimla district:
  A) Open-Meteo Archive API  → last 7 days historical rainfall (no API key)
  B) Open-Meteo Forecast API → today + 3-day forecast rainfall (no API key)
  C) Google Earth Engine     → Sentinel-2 NDVI (requires free GEE account)

NASA POWER removed: it returns -999 sentinel values for missing data which
caused impossible rainfall totals (-1995 mm) and anomaly values (-28896%).
Open-Meteo returns clean values with no sentinels, higher spatial resolution
(~1 km vs ~50 km), and a simpler consistent API structure.

All fetched data is saved to ./data/realtime/latest_state.json,
ready to be picked up by the scheduler (step11_scheduler.py).
"""

import json
import time
import datetime
import requests
import numpy as np
from pathlib import Path

# ── Shimla district centroids & bbox ─────────────────────────────────────────
SHIMLA = {
    "lat":     31.1048,
    "lon":     77.1734,
    "lat_min": 30.7,
    "lat_max": 31.6,
    "lon_min": 77.0,
    "lon_max": 78.2,
    "name":    "Shimla, Himachal Pradesh",
}

RT_DIR = Path("./data/realtime")
RT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = RT_DIR / "fetch_log.json"


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def log_fetch(source: str, status: str, value=None, error: str = None):
    log = []
    if LOG_FILE.exists():
        with open(LOG_FILE) as f:
            try:
                log = json.load(f)
            except Exception:
                log = []
    log.append({
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "source":    source,
        "status":    status,
        "value":     value,
        "error":     str(error) if error else None,
    })
    # Keep last 500 entries
    log = log[-500:]
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)


def save_realtime_state(data: dict):
    """Save merged latest state for the dashboard."""
    state_path = RT_DIR / "latest_state.json"
    existing   = {}
    if state_path.exists():
        with open(state_path) as f:
            try:
                existing = json.load(f)
            except Exception:
                existing = {}
    existing.update(data)
    existing["last_updated"] = datetime.datetime.now(datetime.UTC).isoformat()
    with open(state_path, "w") as f:
        json.dump(existing, f, indent=2)
    return existing


# ═══════════════════════════════════════════════════════════════════════════════
# A. Open-Meteo Archive — Historical Rainfall (last 7 days)
# Replaces NASA POWER which returned -999 sentinel values for missing data,
# producing impossible totals like -1995 mm and -28896% anomaly.
# ═══════════════════════════════════════════════════════════════════════════════

# Shimla district monthly rainfall climatology (mm) — IMD normals
MONTHLY_NORMAL_MM = {
    1: 65, 2: 70, 3: 75, 4: 40,  5:  30, 6:  80,
    7:280, 8:310, 9:175,10: 45, 11:  15,12:  50,
}


def _clean_rain_value(v) -> float:
    """
    Sanitise a single rainfall value.
    - None / null  → 0.0
    - Negative     → 0.0  (catches NASA POWER -999 style sentinels if ever used)
    - Otherwise    → float rounded to 2 dp
    """
    if v is None:
        return 0.0
    v = float(v)
    return round(max(0.0, v), 2)


def fetch_open_meteo_historical(days_back: int = 7) -> dict | None:
    """
    Open-Meteo Archive API — clean daily rainfall for last N days.
    No API key needed. Returns None values as 0, never -999.
    Produces the full 5-field schema used by step13 / step16.
    """
    end   = datetime.date.today() - datetime.timedelta(days=1)
    start = end - datetime.timedelta(days=days_back - 1)

    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={SHIMLA['lat']}"
        f"&longitude={SHIMLA['lon']}"
        f"&daily=precipitation_sum"
        f"&start_date={start.isoformat()}"
        f"&end_date={end.isoformat()}"
        f"&timezone=Asia%2FKolkata"
    )

    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw  = resp.json()

        dates = raw["daily"]["time"]
        vals  = [_clean_rain_value(v) for v in raw["daily"]["precipitation_sum"]]

        yesterday = vals[-1]
        total_3d  = sum(vals[-3:])
        total_7d  = sum(vals)
        max_day   = max(vals)

        month        = datetime.date.today().month
        monthly_norm = MONTHLY_NORMAL_MM.get(month, 100)
        # Scale 7-day to monthly equivalent then compare to climatology
        monthly_equiv = total_7d * (30 / days_back)
        anomaly_pct   = round((monthly_equiv - monthly_norm) / monthly_norm * 100, 1)

        result = {
            "source":               "Open-Meteo Archive",
            "rainfall_yesterday_mm": yesterday,
            "rainfall_3day_mm":      round(total_3d, 2),
            "rainfall_7day_mm":      round(total_7d, 2),
            "rainfall_max_daily_mm": round(max_day,  2),
            "rainfall_anomaly_pct":  anomaly_pct,
            "daily_series":          {dates[i]: vals[i] for i in range(len(dates))},
            "fetched_at":            datetime.datetime.now(datetime.UTC).isoformat(),
        }

        save_realtime_state({"rainfall": result})
        log_fetch("Open-Meteo-Archive", "success", value=yesterday)
        print(f"  [Open-Meteo Archive]  Yesterday: {yesterday:.1f} mm | "
              f"3-day: {total_3d:.1f} mm | 7-day: {total_7d:.1f} mm | "
              f"Peak: {max_day:.1f} mm | Anomaly: {anomaly_pct:+.0f}%")
        return result

    except Exception as e:
        log_fetch("Open-Meteo-Archive", "error", error=e)
        print(f"  [Open-Meteo Archive] Failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# B. Open-Meteo Forecast — Today + 3-day forecast
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_open_meteo_forecast(forecast_days: int = 4) -> dict | None:
    """
    Open-Meteo Forecast API — today + upcoming days for Shimla.
    No API key needed. Includes rain probability per day.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={SHIMLA['lat']}"
        f"&longitude={SHIMLA['lon']}"
        f"&daily=precipitation_sum,precipitation_probability_max"
        f"&forecast_days={forecast_days}"
        f"&timezone=Asia%2FKolkata"
    )

    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        raw  = resp.json()

        dates = raw["daily"]["time"]
        rain  = [_clean_rain_value(v) for v in raw["daily"]["precipitation_sum"]]
        prob  = [int(v or 0) for v in raw["daily"]["precipitation_probability_max"]]

        result = {
            "source":        "Open-Meteo Forecast",
            "today_rain_mm": rain[0],
            "forecast": [
                {"date": dates[i], "rain_mm": rain[i], "prob_pct": prob[i]}
                for i in range(len(dates))
            ],
            "fetched_at": datetime.datetime.now(datetime.UTC).isoformat(),
        }

        save_realtime_state({"forecast": result})
        log_fetch("Open-Meteo-Forecast", "success", value=rain[0])
        print(f"  [Open-Meteo Forecast] Today: {rain[0]:.1f} mm | "
              f"Next 3 days: {rain[1:4]} mm")
        return result

    except Exception as e:
        log_fetch("Open-Meteo-Forecast", "error", error=e)
        print(f"  [Open-Meteo Forecast] Failed: {e}")
        return None


# Keep old name as alias so any external code calling fetch_open_meteo still works
def fetch_open_meteo(forecast_days: int = 3) -> dict | None:
    return fetch_open_meteo_forecast(forecast_days)


# ═══════════════════════════════════════════════════════════════════════════════
# C. Google Earth Engine — Sentinel-2 NDVI
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_gee_ndvi() -> dict | None:
    """
    Fetches latest Sentinel-2 NDVI for Shimla via Google Earth Engine Python API.

    SETUP (one-time):
      pip install earthengine-api
      earthengine authenticate        ← opens browser, uses your Google account
      (free tier: unlimited for research)

    Returns mean NDVI for Shimla district from the latest cloud-free image.
    """
    try:
        import ee
        
        ee.Initialize(project="landslide-project-77")

        bbox   = ee.Geometry.Rectangle(
            [SHIMLA["lon_min"], SHIMLA["lat_min"],
             SHIMLA["lon_max"], SHIMLA["lat_max"]]
        )

        # Latest Sentinel-2 L2A, cloud cover < 20%, last 30 days
        end_date   = datetime.date.today().isoformat()
        start_date = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()

        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(bbox)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
            .sort("system:time_start", False)   # newest first
            .first()
        )

        ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")

        # Get mean NDVI over Shimla district
        stats = ndvi.reduceRegion(
            reducer  = ee.Reducer.mean().combine(ee.Reducer.stdDev(), "", True),
            geometry = bbox,
            scale    = 100,
            maxPixels= 1e9,
        ).getInfo()

        image_date = datetime.datetime.fromtimestamp(
            s2.get("system:time_start").getInfo() / 1000
        ).strftime("%Y-%m-%d")

        result = {
            "source":      "Google Earth Engine / Sentinel-2",
            "image_date":  image_date,
            "ndvi_mean":   round(stats.get("NDVI_mean", 0), 4),
            "ndvi_std":    round(stats.get("NDVI_stdDev", 0), 4),
            "fetched_at":  datetime.datetime.now(datetime.UTC).isoformat(),
        }

        save_realtime_state({"ndvi": result})
        log_fetch("GEE_NDVI", "success", value=result["ndvi_mean"])
        print(f"  [GEE NDVI] Image: {image_date} | Mean NDVI: {result['ndvi_mean']:.3f}")
        return result

    except ImportError:
        msg = "earthengine-api not installed. Run: pip install earthengine-api && earthengine authenticate"
        log_fetch("GEE_NDVI", "skipped", error=msg)
        print(f"  [GEE NDVI] Skipped — {msg}")
        return None

    except Exception as e:
        log_fetch("GEE_NDVI", "error", error=e)
        print(f"  [GEE NDVI] Failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# D. Compute Dynamic Risk Score from Latest Data
# ═══════════════════════════════════════════════════════════════════════════════

# Thresholds calibrated for Shimla / Himalayan terrain
# based on IMD (India Meteorological Department) alert levels
RAINFALL_THRESHOLDS = {
    "low":    15,    # < 15 mm/day  → no significant trigger
    "medium": 40,    # 15–40 mm/day → elevated risk
    "high":   65,    # > 65 mm/day  → IMD heavy rain alert threshold
}

NDVI_THRESHOLDS = {
    "good_vegetation": 0.4,   # NDVI > 0.4 → stable, reduces risk slightly
    "sparse":          0.2,   # NDVI < 0.2 → bare soil, increases risk
}


def compute_dynamic_risk(state: dict) -> dict:
    """
    District-level dynamic trigger assessment using the updated 5-field
    rainfall schema (matches step13_point_query output).
    Used by the scheduler (step11) for district-wide alerts.
    Per-location risk is handled by step13/step16 for the map dashboard.
    """
    score = 0.0

    rainfall = state.get("rainfall", {})

    # [UPDATED] Use 5-field schema from step13 / upgraded NASA POWER fetch
    r_3day = rainfall.get("rainfall_3day_mm",     0)
    r_7day = rainfall.get("rainfall_7day_mm",     0)
    r_max  = rainfall.get("rainfall_max_daily_mm",0)
    r_yest = rainfall.get("rainfall_yesterday_mm",0)
    anom   = rainfall.get("rainfall_anomaly_pct", 0)

    # 3-day cumulative (primary trigger window)
    if r_3day > 150:   score += 0.30
    elif r_3day > 80:  score += 0.20
    elif r_3day > 40:  score += 0.10
    elif r_3day > 15:  score += 0.05

    # 7-day antecedent saturation
    score += min(0.20, r_7day / 200.0 * 0.20)

    # Peak daily intensity
    if r_max > RAINFALL_THRESHOLDS["high"]:   score += 0.25
    elif r_max > RAINFALL_THRESHOLDS["medium"]:score += 0.15
    elif r_max > RAINFALL_THRESHOLDS["low"]:   score += 0.05

    # Rainfall anomaly
    if anom > 150:  score += 0.10
    elif anom > 50: score += 0.05

    # NDVI (vegetation stabilisation)
    ndvi_mean = state.get("ndvi", {}).get("ndvi_mean", 0.35)
    if ndvi_mean < NDVI_THRESHOLDS["sparse"]:
        score += 0.10
    elif ndvi_mean > NDVI_THRESHOLDS["good_vegetation"]:
        score -= 0.05

    # Forecast (upcoming rainfall)
    forecast = state.get("forecast", {}).get("forecast", [])
    if forecast:
        upcoming = sum(d.get("rain_mm", 0) for d in forecast[:3])
        if upcoming > 80:  score += 0.10
        elif upcoming > 40:score += 0.05

    score = max(0.0, min(1.0, score))

    # Map score to risk level
    if score < 0.35:
        risk_level = "LOW"
        risk_color = "#2ecc71"
        advice     = "Normal conditions. No immediate landslide concern."
    elif score < 0.65:
        risk_level = "MEDIUM"
        risk_color = "#f39c12"
        advice     = "Elevated risk. Avoid steep slopes during rainfall. Monitor IMD alerts."
    else:
        risk_level = "HIGH"
        risk_color = "#e74c3c"
        advice     = "HIGH RISK. Avoid travel on mountain roads. Stay away from slopes. Follow district authority advisories."

    return {
        "risk_level":           risk_level,
        "susceptibility_score": round(score, 3),
        "model_confidence":     f"{round(score*100)}%",   # [#6] correct label
        "risk_color":           risk_color,
        "advice":               advice,
        "score_interpretation": (
            "District-level trigger score based on rainfall accumulation and NDVI. "
            "NOT a probability that a landslide will occur."
        ),
        "computed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "factors": {
            "rainfall_3day_mm":      r_3day,    # [UPDATED]
            "rainfall_7day_mm":      r_7day,
            "rainfall_max_daily_mm": r_max,     # [UPDATED]
            "rainfall_anomaly_pct":  anom,      # [UPDATED]
            "rainfall_yesterday_mm": r_yest,
            "ndvi_mean":             ndvi_mean,
        }
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_fetch_all() -> dict:
    print(f"\n[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}] Fetching real-time data for Shimla …")

    fetch_open_meteo_historical(days_back=7)   # replaces NASA POWER
    time.sleep(1)
    fetch_open_meteo_forecast(forecast_days=4)
    time.sleep(1)
    fetch_gee_ndvi()   # skipped gracefully if GEE not set up

    # Load merged state and compute dynamic risk
    state_path = RT_DIR / "latest_state.json"
    if state_path.exists():
        with open(state_path) as f:
            state = json.load(f)
    else:
        state = {}

    risk = compute_dynamic_risk(state)
    save_realtime_state({"current_risk": risk})

    print(f"\n  → Current Risk Level: {risk['risk_level']} (confidence: {risk.get('model_confidence', risk.get('susceptibility_score','?'))})")
    print(f"  → {risk['advice']}")
    return risk


if __name__ == "__main__":
    run_fetch_all()