"""Shared constants and helpers for the Delhi transit OD pipeline."""
import os, re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("OD_DATA", os.path.join(ROOT, "data", "raw"))   # raw files + extracted bus/ dmrc/ oct/ folders
METRO_HOURLY_XLSX = os.path.join(RAW, "stationwise_hourly_entry_exit_february_2024.xlsx")
METRO_OD_CSV = os.path.join(RAW, "OD_Flow_Apr23.csv")
CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "figures")
for _d in (CACHE, OUT, FIG):
    os.makedirs(_d, exist_ok=True)

RES_FINE, RES_COARSE = 8, 7          # H3 resolutions (fine = deliverable, coarse = reporting/map)

# time-of-day bands (hour of day, start inclusive, end exclusive)
BANDS = {
    "EARLY_05_08": (5, 8),
    "AM_PEAK_08_11": (8, 11),
    "MIDDAY_11_16": (11, 16),
    "PM_PEAK_16_20": (16, 20),
    "EVENING_20_05": (20, 29),      # 20..24 and 0..5 (wraps)
}
BAND_ORDER = list(BANDS)
PEAK = ["AM_PEAK_08_11", "PM_PEAK_16_20"]


def hour_to_band(h):
    h = np.asarray(h)
    out = np.full(h.shape, "EVENING_20_05", dtype=object)
    for b, (a, z) in BANDS.items():
        if b == "EVENING_20_05":
            continue
        out[(h >= a) & (h < z)] = b
    return out


# bus control totals (see TECHNICAL_NOTE): avg daily passengers, all days
BUS_CONTROL = {
    "DTC": 2_429_000,        # Economic Survey of Delhi 2025-26: 24.29 lakh/day
    "CLUSTER": 1_530_000,    # Economic Survey of Delhi 2025-26 (FY24-25): 15.3 lakh/day
}
BUS_CONTROL_TOTAL = sum(BUS_CONTROL.values())      # ~3.96 M passenger boardings / day
BUS_CONTROL_REL_SD = 0.08                          # 1-sigma on the control total used in Monte Carlo

# Oct-2026 calendar
HOLIDAYS_2026 = {"2026-10-02", "2026-10-20"}       # Gandhi Jayanti, Dussehra (very low e-ticket counts)
def day_type(ts):
    d = ts.dt.dayofweek
    s = ts.dt.strftime("%Y-%m-%d")
    out = np.where(d == 5, "SAT", np.where(d == 6, "SUN", "WEEKDAY"))
    out = np.where(s.isin(HOLIDAYS_2026), "HOLIDAY", out)
    return out

# weekday = Tue-Thu only for the headline matrix (least affected by Mon/Fri weekend effects)
def is_core_weekday(ts):
    return (ts.dt.dayofweek.isin([1, 2, 3])) & (~ts.dt.strftime("%Y-%m-%d").isin(HOLIDAYS_2026))


def norm_name(s):
    s = str(s).lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = s.replace("&", " and ")
    s = re.sub(r"\b(sec|sector)\b", "sector", s)
    s = re.sub(r"\b(nd|n d)\b", "nd", s)
    s = s.replace("s.j.", "sj").replace("g.t.k", "gtk").replace("g.t.b", "gtb").replace("p.s.", "ps")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\bxing\b", "crossing", s)
    s = re.sub(r"\b(hosp|hospl)\b", "hospital", s)
    s = re.sub(r"\b(metro station|metro stn|metro)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()
