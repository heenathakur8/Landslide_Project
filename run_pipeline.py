"""
run_pipeline.py — Master Orchestrator (All 12 Steps)
=====================================================
Usage:
  python run_pipeline.py              # full pipeline (steps 1-12)
  python run_pipeline.py --from 6    # resume from data download
  python run_pipeline.py --from 10   # resume from real-time fetch
  python run_pipeline.py --only 12   # launch dashboard only
  python run_pipeline.py --live      # scheduler + dashboard together
"""

import argparse
import sys
import threading

def step1():
    print_header(1, "Sliding-Window Crop")
    from step1_crop import run_crop_all; run_crop_all()

def step2():
    print_header(2, "Train / Val / Test Split")
    from step2_split import run_split; run_split()

def step3():
    print_header(3, "Label Conversion")
    from step3_label_conversion import run_conversion; run_conversion()

def step4():
    print_header(4, "U-Net Training")
    from step4_train import main; main()

def step5():
    print_header(5, "Inference + Tile Stitching")
    from step5_inference import run_inference; run_inference()

def step6():
    print_header(6, "Download Open Data for Shimla")
    from step6_download_data import (create_directory_structure, save_bbox_config,
                                     download_chirps_rainfall, download_esa_worldcover,
                                     print_manual_instructions)
    create_directory_structure(); save_bbox_config()
    download_chirps_rainfall(); download_esa_worldcover()
    print_manual_instructions()

def step7():
    print_header(7, "Feature Engineering")
    from step7_features import build_feature_stack; build_feature_stack()

def step8():
    print_header(8, "Susceptibility Model + Risk Map")
    from step8_susceptibility import run_susceptibility
    run_susceptibility(inventory_path="./data/raw/inventory/landslide_inventory.shp")

def step9():
    print_header(9, "Visualise Risk Map + HTML Report")
    from step9_visualise import run_visualise; run_visualise()

def step10():
    print_header(10, "Fetch Real-Time Data (NASA POWER + Open-Meteo + GEE)")
    from step10_api_connectors import run_fetch_all; run_fetch_all()

def step11():
    print_header(11, "Start Automated Scheduler (every 6h, with alerts)")
    from step11_scheduler import run_scheduler_simple
    print("  Scheduler running. Press Ctrl+C to stop.")
    run_scheduler_simple()

def step12():
    print_header(12, "Launch Final GIS Dashboard at http://localhost:5000")
    from step17_final_dashboard import app
    print("  Open: http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)

def run_live_mode():
    print("\n  LIVE MODE -- Scheduler + Dashboard running together")
    print("  Dashboard: http://localhost:5000  |  Ctrl+C to stop\n")
    def _scheduler():
        from step11_scheduler import run_scheduler_manual
        run_scheduler_manual()
    t = threading.Thread(target=_scheduler, daemon=True)
    t.start()
    from step17_final_dashboard import app
    app.run(host="0.0.0.0", port=5000, debug=False)

DESCRIPTIONS = {
    1:  "Sliding-window crop (512x512, stride 256)",
    2:  "Train/val/test split (70/15/15)",
    3:  "Label conversion (RGB <-> int mask)",
    4:  "U-Net training + metrics",
    5:  "Inference + tile stitching",
    6:  "Download open data (CHIRPS, WorldCover + SRTM instructions)",
    7:  "Feature engineering (slope, TWI, NDVI, rainfall, soil)",
    8:  "Random Forest susceptibility model + risk map",
    9:  "Visualise risk map + HTML report",
    10: "Fetch real-time data (NASA POWER + Open-Meteo + GEE)",
    11: "Automated scheduler (every 6h, Telegram/email alerts)",
    12: "Live dashboard at localhost:5000",
}

STEPS = {1:step1,2:step2,3:step3,4:step4,5:step5,
         6:step6,7:step7,8:step8,9:step9,
         10:step10,11:step11,12:step12}

def print_header(n, title):
    print(f"\n{'='*60}\n  STEP {n} -- {title}\n{'='*60}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--from", dest="from_step", type=int, default=1)
    group.add_argument("--only", dest="only_step", type=int)
    group.add_argument("--live", action="store_true")
    args = parser.parse_args()

    if args.live:
        run_live_mode(); sys.exit(0)

    steps_to_run = (
        [args.only_step] if args.only_step
        else list(range(args.from_step, 13))
    )

    print("\n  Shimla Landslide Pipeline -- Detection + Susceptibility + Live Risk")
    for s in steps_to_run:
        print(f"  [{s:2d}] {DESCRIPTIONS[s]}")

    for s in steps_to_run:
        if s == 11 and 12 in steps_to_run:
            print("\n  [INFO] Step 11 is blocking. Use --live to run 11+12 together. Skipping.")
            continue
        try:
            STEPS[s]()
        except KeyboardInterrupt:
            print(f"\n  Stopped at step {s}."); sys.exit(0)
        except Exception as e:
            print(f"\n[ERROR] Step {s} failed: {e}")
            import traceback; traceback.print_exc(); sys.exit(1)

    print("\n  Done. Run:  python run_pipeline.py --live  to start the live system.")
