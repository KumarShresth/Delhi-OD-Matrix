"""Rebuild every output from the raw data:  python run_pipeline.py  (about 4-5 minutes on a laptop)."""
import os, subprocess, sys, time

STEPS = ["s01_stops_zones", "s02_bus_match", "s03_metro", "s04_bus_model", "s05_estimate", "s06_outputs", "s07_figures", "s08_app"]
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")

if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]
    for s in STEPS[STEPS.index(start):]:
        t = time.time(); print(f"=== {s}", flush=True)
        subprocess.run([sys.executable, f"{s}.py"], cwd=SRC, check=True)
        print(f"    {time.time() - t:.0f}s", flush=True)
