"""Step 4: build the bus scaling model inputs.

For every day type (WEEKDAY = Tue-Thu excl. holidays, SAT, SUN) and time band:
  * S  : e-ticket passengers / day by (route, band)          (all tickets)
  * Sm : same, tickets whose both ends could be mapped to GTFS stops
  * V  : scheduled supply (stop-visits) by (route, band)    (GTFS)
  * sparse count matrices  X[pair, route]  for zone OD (res-7), bus->metro access legs, metro->bus egress legs
The expansion weights themselves are computed in expansion() so the Monte Carlo can re-draw them.
"""
import pickle, json
import numpy as np, pandas as pd, h3
from scipy import sparse
from scipy.spatial import cKDTree
from common import *

t = pd.read_parquet(f"{CACHE}/tickets_matched.parquet")
sup = pd.read_parquet(f"{CACHE}/bus_supply_route_band.parquet")
stops = pd.read_parquet(f"{CACHE}/bus_stops.parquet").set_index("stop_id")
stn = pd.read_csv(f"{CACHE}/metro_stations.csv")

# ---- bus stop -> nearest metro station within 500 m (catchment for access/egress)
CATCH_M = 500
def xy(lat, lon):
    return np.c_[(lat - 28.6) * 111_000.0, (lon - 77.2) * 111_000.0 * np.cos(np.radians(28.6))]
tree = cKDTree(xy(stn.lat.values, stn.lon.values))
dist, nn = tree.query(xy(stops.stop_lat.values, stops.stop_lon.values))
stop2stn = pd.Series(np.where(dist <= CATCH_M, nn, -1), index=stops.index)
print("bus stops within %d m of a metro station: %d of %d" % (CATCH_M, (stop2stn >= 0).sum(), len(stops)))
t["o_stn"] = t.o_stop.map(stop2stn).fillna(-1).astype(int)
t["d_stn"] = t.d_stop.map(stop2stn).fillna(-1).astype(int)

# ---- zones (res-7 primary / res-8 detail)
z7 = sorted(set(t.o_h7.dropna()) | set(t.d_h7.dropna()) | set(stn.h7))
z7i = {z: i for i, z in enumerate(z7)}
Z = len(z7)
t["o7"] = t.o_h7.map(z7i); t["d7"] = t.d_h7.map(z7i)
stn["z7"] = stn.h7.map(z7i)
print("res-7 zones:", Z)

routes = sorted(t.route.unique()); ridx = {r: i for i, r in enumerate(routes)}; R = len(routes)
t["ri"] = t.route.map(ridx)
bidx = {b: i for i, b in enumerate(BAND_ORDER)}; B = len(BAND_ORDER)
t["bi"] = t.band.map(bidx)
Vmat = np.zeros((R, B))
sp = sup.copy(); sp["ri"] = sp.route_short_name.map(ridx); sp = sp.dropna(subset=["ri"])
for r_, b_, v in zip(sp.ri.astype(int), sp.band.map(bidx), sp.stop_visits):
    Vmat[r_, b_] += v

DT = {"WEEKDAY": t.core_weekday.values, "SAT": (t.daytype == "SAT").values, "SUN": (t.daytype == "SUN").values}
all_days_mean_pax = t.passenger_count.sum() / t.date.nunique()

model = {"routes": routes, "bands": BAND_ORDER, "z7": z7, "V": Vmat, "dt": {}}
for dt, mask in DT.items():
    d = t[mask]
    nd = d.date.nunique()
    S = np.zeros((R, B)); Sm = np.zeros((R, B))
    g_all = d.groupby(["ri", "bi"]).passenger_count.sum()
    S[g_all.index.get_level_values(0), g_all.index.get_level_values(1)] = g_all.values / nd
    dm = d[d.matched & d.o7.notna() & d.d7.notna()]
    g_m = dm.groupby(["ri", "bi"]).passenger_count.sum()
    Sm[g_m.index.get_level_values(0), g_m.index.get_level_values(1)] = g_m.values / nd
    daily_pax = d.passenger_count.sum() / nd
    entry = {"ndays": nd, "S": S, "Sm": Sm, "control": BUS_CONTROL_TOTAL * daily_pax / all_days_mean_pax,
             "sample_pax_day": daily_pax, "X7": {}, "XA": {}, "XE": {}, "keys7": {}, "keysA": {}, "keysE": {},
             "raw7": {}, "ticket_hour": d.groupby("hour").passenger_count.sum().reindex(range(24)).fillna(0).div(nd).tolist()}
    for b in BAND_ORDER:
        db = dm[dm.band == b]
        def build(df, k1, k2, n2):
            key = df[k1].astype(np.int64).values * n2 + df[k2].astype(np.int64).values
            u, inv = np.unique(key, return_inverse=True)
            M = sparse.coo_matrix((df.passenger_count.values.astype(float) / nd, (inv, df.ri.values)), shape=(len(u), R)).tocsr()
            return u, M
        u, M = build(db, "o7", "d7", Z); entry["keys7"][b] = u; entry["X7"][b] = M
        # access: bus legs ending near station s ; key = (o7, d7, s).  egress: legs starting near station t ; key = (o7, d7, t)
        def build3(df, scol):
            key = (df.o7.astype(np.int64).values * Z + df.d7.astype(np.int64).values) * len(stn) + df[scol].astype(np.int64).values
            u, inv = np.unique(key, return_inverse=True)
            M = sparse.coo_matrix((df.passenger_count.values.astype(float) / nd, (inv, df.ri.values)), shape=(len(u), R)).tocsr()
            return u, M
        a = db[db.d_stn >= 0]; u, M = build3(a, "d_stn"); entry["keysA"][b] = u; entry["XA"][b] = M
        e = db[db.o_stn >= 0]; u, M = build3(e, "o_stn"); entry["keysE"][b] = u; entry["XE"][b] = M
        entry["raw7"][b] = np.asarray(entry["X7"][b].sum(1)).ravel() * nd   # raw ticket-passengers per pair (all days)
    model["dt"][dt] = entry
    print(dt, "days", nd, "sample pax/day %.0f" % daily_pax, "control %.0f" % entry["control"],
          "sample rate %.2f%%" % (100 * daily_pax / entry["control"]))
pickle.dump(model, open(f"{CACHE}/bus_model.pkl", "wb"))
stn.to_csv(f"{CACHE}/metro_stations_z.csv", index=False)

# store the matched ticket table (slim) for base-weight point estimates at res-8 and hourly profiles
t[["route", "ri", "bi", "band", "hour", "daytype", "core_weekday", "passenger_count", "o_h8", "d_h8", "o7", "d7", "matched",
   "o_stn", "d_stn", "date"]].to_parquet(f"{CACHE}/tickets_slim.parquet")
print("saved")
