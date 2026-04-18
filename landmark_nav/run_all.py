"""
run_all.py — Full Pipeline Runner
===================================
Landmark Nav Mini Capstone
Katia Gwaneza Nkurunziza · Minerva University · 2026

Runs all four modules in sequence:
  01 → Extract / build dataset
  02 → Score landmarks (baseline + salience)
  03 → Regression analysis (RQ1)
  04 → Spatial distinctiveness analysis (RQ2)

Usage:
  cd landmark_nav/
  python run_all.py            # runs full pipeline
  python run_all.py --from 3   # starts from module 3 (if 01/02 already done)
"""

import sys
import os
import argparse
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

def banner(title):
    w = 65
    print(f"\n{'═'*w}")
    pad = (w - len(title) - 2) // 2
    print(f"{'═'*pad} {title} {'═'*(w - pad - len(title) - 2)}")
    print(f"{'═'*w}\n")

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", type=int, default=1,
                        help="Start from module number (1-4)")
    args = parser.parse_args()

    start = args.start
    t0 = time.time()

    print("\n" + "═"*65)
    print("  LANDMARK NAV MINI CAPSTONE — FULL PIPELINE")
    print("  Katia Gwaneza Nkurunziza · Minerva University · 2026")
    print("═"*65)

    # ── MODULE 1: Dataset ─────────────────────────────────────────────────
    if start <= 1:
        banner("MODULE 1: OSM DATA EXTRACTION")
        import importlib.util
        spec = importlib.util.spec_from_file_location("m1", "01_extract_osm.py")
        m1 = importlib.util.load_from_spec(spec)
        spec.loader.exec_module(m1)
        m1.os.makedirs("data", exist_ok=True)
        m1.os.makedirs("outputs", exist_ok=True)
        df = m1.build_synthetic_dataset()
        m1.save_outputs(df)

    # ── MODULE 2: Scoring ─────────────────────────────────────────────────
    if start <= 2:
        banner("MODULE 2: BASELINE & SALIENCE SCORING")
        import importlib.util
        spec = importlib.util.spec_from_file_location("m2", "02_scoring.py")
        m2 = importlib.util.load_from_spec(spec)
        spec.loader.exec_module(m2)
        df_scored, rankings, sens = m2.main()

    # ── MODULE 3: Regression ──────────────────────────────────────────────
    if start <= 3:
        banner("MODULE 3: REGRESSION ANALYSIS (RQ1)")
        import importlib.util
        spec = importlib.util.spec_from_file_location("m3", "03_regression.py")
        m3 = importlib.util.load_from_spec(spec)
        spec.loader.exec_module(m3)
        reg_results = m3.main()

    # ── MODULE 4: Distinctiveness ─────────────────────────────────────────
    if start <= 4:
        banner("MODULE 4: SPATIAL DISTINCTIVENESS (RQ2)")
        import importlib.util
        spec = importlib.util.spec_from_file_location("m4", "04_distinctiveness.py")
        m4 = importlib.util.load_from_spec(spec)
        spec.loader.exec_module(m4)
        dist_results = m4.main()

    elapsed = time.time() - t0
    print(f"\n{'═'*65}")
    print(f"  PIPELINE COMPLETE  ({elapsed:.1f}s)")
    print(f"{'═'*65}")
    print("\nOutputs:")
    for f in sorted(os.listdir("outputs")):
        size = os.path.getsize(f"outputs/{f}")
        print(f"  outputs/{f:<45} ({size:,} bytes)")
    print()


if __name__ == "__main__":
    run()
