"""Step 2: clean Oct-2026 e-ticket records and map boarding / alighting stop names to GTFS stops and H3 zones.

Matching cascade (per unique (route, stop-name) pair):
  1. exact normalised name among the stops that route actually serves (GTFS stop_times)
  2. fuzzy (token-set >= 88) among that route's stops
  3. exact normalised name anywhere in the GTFS stop table (nearest to the route's stop centroid if several)
  4. fuzzy (>= 92) anywhere
Unmatched tickets are kept in a log and reported (they are dropped from the OD, but counted in the
expansion so that totals stay consistent).
"""
import numpy as np, pandas as pd, h3, time
from rapidfuzz import process, fuzz
from common import *

t0 = time.time()
b = pd.read_csv(f"{RAW}/oct/October-Delhi.csv")
n0 = len(b)
ts = pd.to_datetime(b.created_at, format="ISO8601").dt.tz_convert("Asia/Kolkata")
b["date"] = ts.dt.strftime("%Y-%m-%d")
b["hour"] = ts.dt.hour
b["dow"] = ts.dt.dayofweek
b["daytype"] = day_type(ts)
b["core_weekday"] = is_core_weekday(ts)
b["band"] = hour_to_band(b.hour.values)
print("loaded", n0, "tickets", round(time.time() - t0), "s")

stops = pd.read_parquet(f"{CACHE}/bus_stops.parquet")
rs = pd.read_parquet(f"{CACHE}/bus_route_stops.parquet")
stops_by_id = stops.set_index("stop_id")

# lookup structures
route_stops = {r: g for r, g in rs.groupby("route_short_name")}
glob = stops.groupby("nname").apply(lambda g: list(zip(g.stop_id, g.stop_lat, g.stop_lon)), include_groups=False).to_dict()
glob_names = list(glob)

pairs = pd.concat([
    b[["route", "start_stop_name"]].rename(columns={"start_stop_name": "name"}).assign(side="s"),
    b[["route", "end_stop_name"]].rename(columns={"end_stop_name": "name"}).assign(side="e"),
]).drop_duplicates(["route", "name", "side"])
print("unique (route,name,side) pairs:", len(pairs))

fuzzy_glob_cache = {}
def glob_fuzzy(n):
    if n not in fuzzy_glob_cache:
        m = process.extractOne(n, glob_names, scorer=fuzz.token_sort_ratio, score_cutoff=92)
        fuzzy_glob_cache[n] = m[0] if m else None
    return fuzzy_glob_cache[n]

res = []
for route, name, side in zip(pairs.route, pairs.name, pairs.side):
    n = norm_name(name)
    sid, stage = None, 0
    g = route_stops.get(route)
    if g is not None:
        hit = g[g.nname == n]
        if len(hit):
            hit = hit.sort_values("stop_sequence")
            sid = int(hit.stop_id.iloc[0] if side == "s" else hit.stop_id.iloc[-1]); stage = 1
        else:
            m = process.extractOne(n, g.nname.tolist(), scorer=fuzz.token_set_ratio, score_cutoff=88)
            if m is not None:
                cand = g[g.nname == m[0]].sort_values("stop_sequence")
                sid = int(cand.stop_id.iloc[0] if side == "s" else cand.stop_id.iloc[-1]); stage = 2
    if sid is None:
        key = n if n in glob else glob_fuzzy(n)
        if key is not None:
            cands = glob[key]
            if g is not None and len(cands) > 1:
                clat, clon = g.stop_lat.mean(), g.stop_lon.mean()
                cands = sorted(cands, key=lambda c: (c[1] - clat) ** 2 + (c[2] - clon) ** 2)
            sid = int(cands[0][0]); stage = 3 if key == n else 4
    res.append((route, name, side, sid, stage))
mt = pd.DataFrame(res, columns=["route", "name", "side", "stop_id", "stage"])
print(mt.groupby("side").stage.value_counts(normalize=True).round(3).unstack())

ms = mt[mt.side == "s"].rename(columns={"stop_id": "o_stop", "stage": "o_stage"}).drop(columns="side")
me = mt[mt.side == "e"].rename(columns={"stop_id": "d_stop", "stage": "d_stage"}).drop(columns="side")
b = b.merge(ms, left_on=["route", "start_stop_name"], right_on=["route", "name"], how="left").drop(columns="name")
b = b.merge(me, left_on=["route", "end_stop_name"], right_on=["route", "name"], how="left").drop(columns="name")
for c in ["o_stop", "d_stop"]:
    b[c] = b[c].astype("Int64")
loc = stops.set_index("stop_id")[["h8", "h7", "stop_lat", "stop_lon"]]
b["o_h8"] = b.o_stop.map(loc.h8); b["d_h8"] = b.d_stop.map(loc.h8)
b["o_h7"] = b.o_stop.map(loc.h7); b["d_h7"] = b.d_stop.map(loc.h7)
b["matched"] = b.o_h8.notna() & b.d_h8.notna()
b["route_in_gtfs"] = b.route.isin(route_stops)
print("tickets with both ends matched: %.3f (pax-weighted %.3f)" % (b.matched.mean(), (b.matched * b.passenger_count).sum() / b.passenger_count.sum()))
print("route found in GTFS: %.3f" % b.route_in_gtfs.mean())

keep = ["route", "date", "hour", "dow", "daytype", "core_weekday", "band", "passenger_count", "amount", "is_ac",
        "o_stop", "d_stop", "o_h8", "d_h8", "o_h7", "d_h7", "matched", "route_in_gtfs", "o_stage", "d_stage"]
b["veh_missing"] = b.vehicle_number.isna()
b[keep + ["veh_missing"]].to_parquet(f"{CACHE}/tickets_matched.parquet")
mt.to_parquet(f"{CACHE}/stop_match_table.parquet")
# quality notes
q = {"tickets": int(n0), "match_both_ends": float(b.matched.mean()),
     "match_pax_weighted": float((b.matched * b.passenger_count).sum() / b.passenger_count.sum()),
     "route_in_gtfs": float(b.route_in_gtfs.mean()),
     "same_zone_h8": float((b.o_h8 == b.d_h8)[b.matched].mean()),
     "free_ticket_share": float((b.amount == 0).mean())}
import json; json.dump(q, open(f"{CACHE}/bus_match_quality.json", "w"), indent=1); print(q)
print("done", round(time.time() - t0), "s")
