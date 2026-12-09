"""Extract the raw zips in data/raw into data/raw/{bus,dmrc,oct}/ (cross-platform).

Optionally download the public October-2026 bus e-ticket zip if it is missing:
    python scripts/prepare_data.py --download-bus
"""
import os, sys, zipfile, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("OD_DATA", os.path.join(ROOT, "data", "raw"))
BUS_URL = "https://pub-091bd9e794bb4877b10b29e6df80f065.r2.dev/2026-10/October-Delhi.csv.zip"
ZIPS = {"delhi_buses_static_gtfs_v1.zip": "bus", "dmrc_static_gtfs_v1.zip": "dmrc", "October-Delhi.csv.zip": "oct"}
PLAIN = ["OD_Flow_Apr23.csv", "stationwise_hourly_entry_exit_february_2024.xlsx"]


def extract(zpath, dest):
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            name = m.filename
            if name.startswith("__MACOSX") or m.is_dir() or os.path.basename(name).startswith("._"):
                continue
            target = os.path.join(dest, os.path.basename(name))      # flatten: GTFS files live at the top level
            with z.open(m) as src, open(target, "wb") as out:
                out.write(src.read())


def main():
    os.makedirs(RAW, exist_ok=True)
    bus_zip = os.path.join(RAW, "October-Delhi.csv.zip")
    if "--download-bus" in sys.argv and not os.path.exists(bus_zip):
        print("downloading", BUS_URL)
        urllib.request.urlretrieve(BUS_URL, bus_zip)
    missing = [f for f in list(ZIPS) + PLAIN if not os.path.exists(os.path.join(RAW, f))]
    if missing:
        sys.exit("Missing in %s:\n  %s\nSee data/README.md for where to get them." % (RAW, "\n  ".join(missing)))
    for f, sub in ZIPS.items():
        print("extracting", f, "->", sub + "/")
        extract(os.path.join(RAW, f), os.path.join(RAW, sub))
    print("data ready in", RAW)


if __name__ == "__main__":
    main()
