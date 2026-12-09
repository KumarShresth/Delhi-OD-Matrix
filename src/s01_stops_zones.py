"""Step 1: bus stops, route->stop lists, metro stations, H3 zones, supply by route/band."""
import re, json
import numpy as np, pandas as pd, h3
from rapidfuzz import process, fuzz
from common import *

# ---------- bus GTFS ----------
st = pd.read_csv(f"{RAW}/bus/stops.txt")
# keep points inside the Delhi-NCR window (GTFS has a few erroneous coordinates)
ok = st.stop_lat.between(28.30, 28.95) & st.stop_lon.between(76.80, 77.60)
print("bus stops outside window:", (~ok).sum())
st = st[ok].copy()
st["nname"] = st.stop_name.map(norm_name)
st["h8"] = [h3.latlng_to_cell(a, b, RES_FINE) for a, b in zip(st.stop_lat, st.stop_lon)]
st["h7"] = [h3.cell_to_parent(c, RES_COARSE) for c in st.h8]

routes = pd.read_csv(f"{RAW}/bus/routes.txt")
trips = pd.read_csv(f"{RAW}/bus/trips.txt", usecols=["route_id", "trip_id"])
stt = pd.read_csv(f"{RAW}/bus/stop_times.txt", usecols=["trip_id", "stop_id", "stop_sequence", "departure_time"])
stt = stt.merge(trips, on="trip_id")
first = stt[stt.stop_sequence == stt.groupby("trip_id").stop_sequence.transform("min")]
first = first.assign(hour=first.departure_time.str.slice(0, 2).astype(int) % 24)
first["band"] = hour_to_band(first.hour.values)
nst = stt.groupby("trip_id").size().rename("n_stops")
first = first.merge(nst, on="trip_id")
sup = first.groupby(["route_id", "band"]).agg(trips=("trip_id", "size"), stop_visits=("n_stops", "sum")).reset_index()
sup = sup.merge(routes[["route_id", "route_short_name"]], on="route_id")
sup.to_parquet(f"{CACHE}/bus_supply_route_band.parquet")
print("supply rows", len(sup), "routes", sup.route_short_name.nunique())

# route -> ordered stop list (use the longest trip of each route; union of other trips' stops appended)
stt = stt.merge(routes[["route_id", "route_short_name"]], on="route_id")
rs = (stt.sort_values(["route_short_name", "stop_id", "stop_sequence"])
         .groupby(["route_short_name", "stop_id"]).stop_sequence.median().reset_index())
rs = rs.merge(st[["stop_id", "stop_name", "nname", "stop_lat", "stop_lon", "h8"]], on="stop_id")
rs.to_parquet(f"{CACHE}/bus_route_stops.parquet")
st.to_parquet(f"{CACHE}/bus_stops.parquet")
print("route-stop pairs", len(rs))

# ---------- metro ----------
g = pd.read_csv(f"{RAW}/dmrc/stops.txt")
g["nname"] = g.stop_name.map(norm_name)
idx = pd.read_excel(METRO_HOURLY_XLSX, sheet_name="Index")
idx["nname"] = idx["station name"].map(norm_name)
rows = []
gn = g.nname.tolist()
for _, r in idx.iterrows():
    cands = []
    for col in ["station name", "sitename"]:
        m = process.extractOne(norm_name(r[col]), gn, scorer=fuzz.token_sort_ratio)
        cands.append(m)
    m = max(cands, key=lambda x: x[1])
    rows.append((r["station code"], r["station name"], r.linename, g.iloc[m[2]].stop_name, g.iloc[m[2]].stop_lat,
                 g.iloc[m[2]].stop_lon, m[1]))
mm = pd.DataFrame(rows, columns=["code", "name", "line", "gtfs_name", "lat", "lon", "score"])
print("metro stations:", len(mm), " low-score matches (<85):", (mm.score < 85).sum())
print(mm[mm.score < 90].to_string())
mm.to_csv(f"{CACHE}/metro_station_match_raw.csv", index=False)
