"""Step 3: metro stations -> physical stations -> H3 zones; hourly gate counts -> bands; station-to-station OD by band
(iterative proportional fitting of the Apr-2023 OD seed to the hourly entry / exit counts)."""
import re, json
import numpy as np, pandas as pd, h3
from common import *

XL = METRO_HOURLY_XLSX
GROWTH_2024_TO_2026 = 1.027      # DMRC average daily journeys: 62.39 lakh (2024) -> 64.06 lakh (2026 YTD)

g = pd.read_csv(f"{RAW}/dmrc/stops.txt")
mm = pd.read_csv(f"{CACHE}/metro_station_match_raw.csv")
override = {"GHEM": "Ghevra Metro station", "JLNS": "Jawahar Lal Nehru Stadium", "JB": "Jorbagh", "SLAP": "Seelam Pur",
            "Phase 1": "Phase-I (Rapid Metro)", "PVE": "Paschim Vihar (East)", "PVW": "Paschim Vihar (West)"}
for c, nm in override.items():
    r = g[g.stop_name == nm].iloc[0]
    mm.loc[mm.code == c, ["gtfs_name", "lat", "lon", "score"]] = [nm, r.stop_lat, r.stop_lon, 100]
# stations opened after the 2023 GTFS: approximate coordinates (documented)
mm.loc[mm.code == "KPEN", ["gtfs_name", "lat", "lon"]] = ["Krishna Park Extension (approx.)", 28.6368, 77.0945]
mm["phys"] = mm.gtfs_name
phys = mm.groupby("phys").agg(lat=("lat", "first"), lon=("lon", "first"), codes=("code", lambda x: ";".join(x)),
                             line=("line", "first")).reset_index()
phys["sid"] = np.arange(len(phys))
phys["h8"] = [h3.latlng_to_cell(a, b, RES_FINE) for a, b in zip(phys.lat, phys.lon)]
phys["h7"] = [h3.cell_to_parent(c, RES_COARSE) for c in phys.h8]
code2sid = {}
for _, r in phys.iterrows():
    for c in r.codes.split(";"):
        code2sid[c] = r.sid
phys.to_csv(f"{CACHE}/metro_stations.csv", index=False)
print("physical stations:", len(phys), " index codes:", len(code2sid))

# --- OD-code alias -> station
special = {"IT0": "ITO", "BCGN": "BCGN-8", "KNR.": "KNR-5", "MVPI": "MVP1"}
def od_code_to_sid(c):
    c = special.get(c, c)
    if c in code2sid: return code2sid[c]
    base = re.sub(r"\s*-\s*\w+$", "", c)
    return code2sid.get(base, code2sid.get(base + "-7", None))

seed_raw = pd.read_csv(METRO_OD_CSV, index_col=0)
rsid = [od_code_to_sid(c) for c in seed_raw.index]
csid = [od_code_to_sid(c) for c in seed_raw.columns]
print("OD rows unmapped:", [c for c, s in zip(seed_raw.index, rsid) if s is None])
n = len(phys)
S = np.zeros((n, n))
vals = seed_raw.fillna(0).values
tot_all = vals.sum()
for i, si in enumerate(rsid):
    if si is None: continue
    for j, sj in enumerate(csid):
        if sj is None: continue
        S[int(si), int(sj)] += vals[i, j]
print("seed total %.0f, mapped %.0f (%.2f%%)" % (tot_all, S.sum(), 100 * S.sum() / tot_all))
np.save(f"{CACHE}/metro_seed.npy", S)

# --- hourly gate counts (Oct-2024), median over day-type days
def load(kind):
    d = pd.read_excel(XL, sheet_name=f"october_2024_{kind}")
    d["sid"] = d["station code"].map(code2sid)
    hrs = [c for c in d.columns if str(c).startswith("HR")]
    d["date"] = pd.to_datetime(d.businessday)
    return d, hrs
ent, hrs = load("entry"); ext, _ = load("exit")
print("gate rows with unmapped station:", ent.sid.isna().sum(), ent[ent.sid.isna()]["station code"].unique()[:10])
def hnum(c): return int(str(c)[2:]) % 24
def bandsum(d):
    d = d.dropna(subset=["sid"]).copy()
    long = d.melt(id_vars=["sid", "date"], value_vars=hrs, var_name="h", value_name="n")
    long["hour"] = long.h.map(hnum)
    long["band"] = hour_to_band(long.hour.values)
    return long.groupby(["sid", "date", "band"]).n.sum().reset_index(), long.groupby(["date", "hour"]).n.sum().reset_index()
eb, eh = bandsum(ent); xb, xh = bandsum(ext)
HOL = pd.to_datetime(["2024-10-02", "2024-10-12", "2024-10-31", "2024-11-01"])
def pick(dt, which):
    d = which.date
    dow = d.dt.dayofweek
    if dt == "WEEKDAY": m = dow.isin([1, 2, 3]) & ~d.isin(HOL)
    elif dt == "SAT": m = (dow == 5) & ~d.isin(HOL)
    else: m = (dow == 6) & ~d.isin(HOL)
    return which[m]
res = {}
hourly_prof = {}
for dt in ["WEEKDAY", "SAT", "SUN"]:
    e = pick(dt, eb).groupby(["sid", "band"]).n.median().unstack().reindex(columns=BAND_ORDER).fillna(0)
    x = pick(dt, xb).groupby(["sid", "band"]).n.median().unstack().reindex(columns=BAND_ORDER).fillna(0)
    e = e.reindex(range(n)).fillna(0) * GROWTH_2024_TO_2026
    x = x.reindex(range(n)).fillna(0) * GROWTH_2024_TO_2026
    res[dt] = (e, x)
    eh_d = pick(dt, eh).groupby("hour").n.median() * GROWTH_2024_TO_2026
    hourly_prof[dt] = eh_d.reindex(range(24)).fillna(0).tolist()
    print(dt, "entries/day %.0f exits/day %.0f" % (e.values.sum(), x.values.sum()))
json.dump(hourly_prof, open(f"{CACHE}/metro_hourly_entries.json", "w"))

# --- gravity fallback for stations with no seed row/column (opened after Apr-2023)
lat = phys.lat.values; lon = phys.lon.values
dist = 111.0 * np.sqrt((lat[:, None] - lat[None, :]) ** 2 + (np.cos(np.radians(28.6)) * (lon[:, None] - lon[None, :])) ** 2)
def fit(seed, e, x, iters=60):
    e = e.copy(); x = x.copy()
    x = x * (e.sum() / max(x.sum(), 1))
    M = seed.copy()
    rowzero = (M.sum(1) == 0) & (e > 0); colzero = (M.sum(0) == 0) & (x > 0)
    grav = np.exp(-dist / 12.0)
    for i in np.where(rowzero)[0]: M[i] = grav[i] * (x + 1e-9)
    for j in np.where(colzero)[0]: M[:, j] = grav[:, j] * (e + 1e-9)
    np.fill_diagonal(M, 0)
    for _ in range(iters):
        r = M.sum(1); f = np.divide(e, r, out=np.zeros_like(r), where=r > 0); M = M * f[:, None]
        c = M.sum(0); f = np.divide(x, c, out=np.zeros_like(c), where=c > 0); M = M * f[None, :]
    return M
out = {}
for dt in ["WEEKDAY", "SAT", "SUN"]:
    e, x = res[dt]
    for b in BAND_ORDER:
        M = fit(S, e[b].values, x[b].values)
        out[f"{dt}|{b}"] = M.astype(np.float32)
        rowerr = np.abs(M.sum(1) - e[b].values).sum() / max(e[b].sum(), 1)
        if dt == "WEEKDAY": print(b, "total %.0f" % M.sum(), "row fit err %.3f" % rowerr)
np.savez_compressed(f"{CACHE}/metro_od_station.npz", **out)
for dt in res:
    res[dt][0].to_csv(f"{CACHE}/metro_entries_{dt}.csv"); res[dt][1].to_csv(f"{CACHE}/metro_exits_{dt}.csv")
# validation numbers for the note
seed_daily = S.sum() / 30
print("seed (Apr-2023) mean per-day %.0f  vs Oct-2024 weekday gate entries %.0f" % (seed_daily, res["WEEKDAY"][0].values.sum() / GROWTH_2024_TO_2026))
