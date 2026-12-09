"""Step 6: write deliverables (OD tables, zones GeoJSON), validation checks, sensitivity, worked example."""
import pickle, json, re
import numpy as np, pandas as pd, h3
from scipy.stats import spearmanr
from common import *
from expansion import expansion

M = pickle.load(open(f"{CACHE}/bus_model.pkl", "rb"))
E = pickle.load(open(f"{CACHE}/estimates.pkl", "rb"))
stn = pd.read_csv(f"{CACHE}/metro_stations_z.csv")
stops = pd.read_parquet(f"{CACHE}/bus_stops.parquet")
tm = pd.read_parquet(f"{CACHE}/tickets_matched.parquet", columns=["o_stop", "d_stop", "passenger_count", "core_weekday", "matched"])
z7 = M["z7"]; Z = len(z7); N = len(stn)
BANDS_ALL = BAND_ORDER + ["ALL_DAY", "PEAK", "OFFPEAK"]
MODES = ["bus", "metro", "bus_metro", "all", "bus_to_metro", "metro_to_bus", "bus_metro_bus"]
V = {}

# ---------------- zones ----------------
cnt = pd.concat([tm.groupby("o_stop").passenger_count.sum(), tm.groupby("d_stop").passenger_count.sum()], axis=1).fillna(0).sum(axis=1)
sp = stops.set_index("stop_id").join(cnt.rename("pax"), how="left").fillna({"pax": 0})
top_stop = sp.sort_values("pax", ascending=False).groupby("h7").first()
ent_wd = pd.read_csv(f"{CACHE}/metro_entries_WEEKDAY.csv", index_col=0).sum(axis=1)
stn["entries"] = stn.sid.map(ent_wd).fillna(0)
top_stn = stn.sort_values("entries", ascending=False).groupby("h7").first()
rows = []
bus_pax_zone = sp.groupby("h7").pax.sum()
for i, z in enumerate(z7):
    la, lo = h3.cell_to_latlng(z)
    nm_stop = top_stop.stop_name.get(z, None)
    ss = stn[stn.h7 == z].sort_values("entries", ascending=False)
    if len(ss) and ss.entries.iloc[0] > 3000:
        nm = [re.sub(r"\s*\(.*?\)|\s*Metro station", "", n_).strip() for n_ in ss.phys.tolist()[:3]]
        name = " / ".join(nm) + " (Metro)"
    else:
        name = str(nm_stop) if nm_stop else (ss.phys.iloc[0] if len(ss) else z)
    rows.append(dict(zone=z, zid=i, name=name, lat=la, lon=lo, n_bus_stops=int((stops.h7 == z).sum()),
                     metro_stations="; ".join(stn[stn.h7 == z].phys.tolist()), raw_tickets_total=float(bus_pax_zone.get(z, 0))))
zones = pd.DataFrame(rows)
# disambiguate duplicate names
dup = zones.name.duplicated(keep=False)
second = sp.sort_values("pax", ascending=False).groupby("h7").nth(1).set_index("h7").stop_name
def _alt(r):
    s2 = second.get(r["zone"], None)
    return f"{r['name']} ({s2})" if isinstance(s2, str) and s2.lower() not in r["name"].lower() else f"{r['name']} (zone {r['zid']})"
zones.loc[dup, "name"] = zones.loc[dup].apply(_alt, axis=1)
zones.loc[zones.name.duplicated(keep=False), "name"] = zones.loc[zones.name.duplicated(keep=False)].apply(lambda r: f"{r['name']} #{r['zid']}", axis=1)
zones.to_csv(f"{OUT}/zones_res7.csv", index=False)
def poly(z):
    b = h3.cell_to_boundary(z)
    ring = [[lng, lat] for lat, lng in b]; ring.append(ring[0])
    return {"type": "Polygon", "coordinates": [ring]}
feats = []
for r in zones.to_dict("records"):
    feats.append({"type": "Feature", "geometry": poly(r["zone"]),
                  "properties": {"zone_id": r["zone"], "zone_index": r["zid"], "name": r["name"], "centroid_lat": r["lat"], "centroid_lon": r["lon"],
                                 "n_bus_stops": r["n_bus_stops"], "metro_stations": r["metro_stations"], "h3_resolution": RES_COARSE}})
json.dump({"type": "FeatureCollection", "features": feats}, open(f"{OUT}/zones_res7.geojson", "w"))
zname = zones.name.tolist()

# ---------------- OD tables ----------------
def table(dt):
    res = E[dt]; frames = []
    raw = {b: dict(zip(M["dt"][dt]["keys7"][b], M["dt"][dt]["raw7"][b])) for b in BAND_ORDER}
    for (bnd, m), mat in res["base"].items():
        if m not in MODES: continue
        flat = mat.ravel()
        idx = np.where(flat >= 1.0)[0]
        if len(idx) == 0: continue
        df = pd.DataFrame({"day_type": dt, "band": bnd, "mode": m, "o": idx // Z, "d": idx % Z, "trips_per_day": flat[idx].astype(np.float32)})
        q = res["q"].get((bnd, m))
        if q is not None:
            sel = res["sel"][(bnd, m)]
            qq = pd.DataFrame({"i": sel, "p10": q[0], "p50": q[1], "p90": q[2]}).set_index("i")
            df = df.join(qq, on=pd.Series(idx, index=df.index).rename("i"))
        else:
            df["p10"] = df["p50"] = df["p90"] = np.nan
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["origin_zone"] = out.o.map(lambda i: z7[i]); out["destination_zone"] = out.d.map(lambda i: z7[i])
    out["origin_name"] = out.o.map(lambda i: zname[i]); out["destination_name"] = out.d.map(lambda i: zname[i])
    # raw e-ticket passengers behind a bus-containing cell (sample size indicator)
    key = out.o.astype(np.int64) * Z + out.d
    rc = np.zeros(len(out), np.float32)
    for b in BAND_ORDER:
        sel_ = (out.band == b).values
        rc[sel_] = key[sel_].map(raw[b]).fillna(0).values
    for agg, bl in {"ALL_DAY": BAND_ORDER, "PEAK": PEAK, "OFFPEAK": [b for b in BAND_ORDER if b not in PEAK]}.items():
        sel_ = (out.band == agg).values
        tot = np.zeros(sel_.sum())
        for b in bl:
            tot += key[sel_].map(raw[b]).fillna(0).values
        rc[sel_] = tot
    out["raw_bus_ticket_pax"] = rc
    out["interval_available"] = out.p10.notna()
    return out.drop(columns=["o", "d"])
tabs = {}
for dt in ["WEEKDAY", "SAT", "SUN"]:
    t = table(dt); tabs[dt] = t
    t.to_parquet(f"{OUT}/od_res7_{dt.lower()}.parquet")
    print(dt, len(t), "rows")
for dt in ["WEEKDAY", "SAT", "SUN"]:
    x_ = tabs[dt]; x_ = x_[(x_.trips_per_day >= 3) & x_["mode"].isin(["bus", "metro", "bus_metro", "all"]) & x_.band.isin(BANDS_ALL)]
    x_.round(1).to_csv(f"{OUT}/od_res7_{dt.lower()}.csv", index=False)
# square matrices (all-day, weekday)
for m in ["all", "bus", "metro", "bus_metro"]:
    mat = pd.DataFrame(E["WEEKDAY"]["base"][("ALL_DAY", m)].round(2), index=z7, columns=z7)
    mat.to_csv(f"{OUT}/od_matrix_weekday_allday_{m}.csv")

# ---------------- res-8 point estimates (bus legs and metro) ----------------
ts = pd.read_parquet(f"{CACHE}/tickets_slim.parquet")
ts = ts[ts.matched & ts.o_h8.notna()]
res8 = []
for dt, mask in {"WEEKDAY": ts.core_weekday, "SAT": ts.daytype == "SAT", "SUN": ts.daytype == "SUN"}.items():
    W = expansion(M, dt, 0.5, 0.25, np.zeros(len(M["routes"])), 1.0)
    d = ts[mask].copy(); nd = M["dt"][dt]["ndays"]
    d["w"] = d.passenger_count.values * W[d.ri.astype(int).values, d.bi.astype(int).values] / nd
    g = d.groupby(["band", "o_h8", "d_h8"]).agg(trips_per_day=("w", "sum"), raw_ticket_pax=("passenger_count", "sum")).reset_index()
    g["day_type"] = dt; res8.append(g)
res8 = pd.concat(res8); res8 = res8[res8.trips_per_day >= 0.5]
res8.rename(columns={"o_h8": "origin_zone", "d_h8": "destination_zone"}).to_parquet(f"{OUT}/od_res8_bus_legs.parquet")
print("res8 bus rows", len(res8))
z8 = sorted(set(res8.o_h8) | set(res8.d_h8))
json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": poly(z), "properties": {"zone_id": z, "h3_resolution": 8}} for z in z8]},
          open(f"{OUT}/zones_res8.geojson", "w"))

# ---------------- validation ----------------
val = {}
# 1. totals
for dt in ["WEEKDAY", "SAT", "SUN"]:
    e = M["dt"][dt]; b = E[dt]["base"]
    val[f"{dt}_control_total"] = float(e["control"])
    val[f"{dt}_bus_legs_expanded"] = float(b[("ALL_DAY", "bus_legs_raw")].sum())
    val[f"{dt}_bus_only"] = float(b[("ALL_DAY", "bus")].sum()); val[f"{dt}_metro_only"] = float(b[("ALL_DAY", "metro")].sum())
    val[f"{dt}_bus_metro"] = float(b[("ALL_DAY", "bus_metro")].sum())
    ent = pd.read_csv(f"{CACHE}/metro_entries_{dt}.csv", index_col=0)
    val[f"{dt}_metro_gate_entries"] = float(ent.values.sum())
    val[f"{dt}_metro_od_total"] = float(b[("ALL_DAY", "metro")].sum() + b[("ALL_DAY", "bus_metro")].sum())
    val[f"{dt}_total_journeys"] = float(b[("ALL_DAY", "all")].sum())
    tt = E[dt]["tot"]
    val[f"{dt}_total_journeys_p10_p90"] = [float(tt["all"].quantile(.1)), float(tt["all"].quantile(.9))]
    val[f"{dt}_bus_only_p10_p90"] = [float(tt["bus"].quantile(.1)), float(tt["bus"].quantile(.9))]
    val[f"{dt}_metro_only_p10_p90"] = [float(tt["metro"].quantile(.1)), float(tt["metro"].quantile(.9))]
    val[f"{dt}_bus_metro_p10_p90"] = [float(tt["bus_metro"].quantile(.1)), float(tt["bus_metro"].quantile(.9))]
# metro OD vs gate counts
ent = pd.read_csv(f"{CACHE}/metro_entries_WEEKDAY.csv", index_col=0).reindex(range(N)).fillna(0).sum(axis=1).values
ext = pd.read_csv(f"{CACHE}/metro_exits_WEEKDAY.csv", index_col=0).reindex(range(N)).fillna(0).sum(axis=1).values
ent_z = np.zeros(Z); ex_z = np.zeros(Z)
np.add.at(ent_z, stn.z7.values.astype(int), ent); np.add.at(ex_z, stn.z7.values.astype(int), ext)
npz = np.load(f"{CACHE}/metro_od_station.npz")
fe = []
ent_b = pd.read_csv(f"{CACHE}/metro_entries_WEEKDAY.csv", index_col=0).reindex(range(N)).fillna(0)
ex_b = pd.read_csv(f"{CACHE}/metro_exits_WEEKDAY.csv", index_col=0).reindex(range(N)).fillna(0)
for b_ in BAND_ORDER:
    m_ = npz[f"WEEKDAY|{b_}"].astype(float)
    fe.append(np.abs(m_.sum(1) - ent_b[b_].values).sum() / ent_b[b_].sum())
val["metro_station_row_fit_error_vs_entries"] = float(np.mean(fe))
val["metro_exits_scaled_to_entries_factor"] = float(ent_b.values.sum() / ex_b.values.sum())
val["metro_zone_level_entries_total"] = float(ent_z.sum())
# 2. split-half reliability of bus OD (even vs odd core weekdays)
w = ts[ts.core_weekday].copy()
days = sorted(w.date.unique()); half = {d: i % 2 for i, d in enumerate(days)}
w["h"] = w.date.map(half)
W = expansion(M, "WEEKDAY", 0.5, 0.25, np.zeros(len(M["routes"])), 1.0)
w["w"] = w.passenger_count.values * W[w.ri.astype(int).values, w.bi.astype(int).values]
rel = {}
for res, (oc, dc) in {"res7": ("o7", "d7"), "res8": ("o_h8", "d_h8")}.items():
    for label, mask in {"ALL_DAY": slice(None), "AM_PEAK_08_11": w.band == "AM_PEAK_08_11", "MIDDAY_11_16": w.band == "MIDDAY_11_16"}.items():
        ww = w if label == "ALL_DAY" else w[mask]
        a = ww[ww.h == 0].groupby([oc, dc]).w.sum(); bb = ww[ww.h == 1].groupby([oc, dc]).w.sum()
        j = pd.concat([a, bb], axis=1, keys=["a", "b"]).fillna(0)
        both = j[(j.a > 0) & (j.b > 0)]
        rel[f"{res}_{label}"] = dict(pairs_nonempty=int(len(j)), pairs_in_both_halves=int(len(both)), corr_log=float(np.corrcoef(np.log1p(j.a), np.log1p(j.b))[0, 1]),
                                    corr_top_flows=float(np.corrcoef(j.sort_values("a", ascending=False).head(500).a, j.loc[j.sort_values("a", ascending=False).head(500).index, "b"])[0, 1]),
                                    share_flow_in_cells_seen_in_both_halves=float((both.a.sum() + both.b.sum()) / (j.a.sum() + j.b.sum())))
val["split_half_reliability"] = rel
# 3. sensitivity to the scaling assumptions
sens = []
e = M["dt"]["WEEKDAY"]
def bus_unsmoothed(lr, lt):
    Wx = expansion(M, "WEEKDAY", lr, lt, np.zeros(len(M["routes"])), 1.0)
    allbus = np.zeros((Z, Z)); band_tot = {}
    for bi, b in enumerate(BAND_ORDER):
        est = e["X7"][b] @ Wx[:, bi]; mat = np.zeros((Z, Z)); k = e["keys7"][b]; mat[k // Z, k % Z] = est
        band_tot[b] = mat.sum(); allbus += mat
    return allbus, band_tot
ref, _ = bus_unsmoothed(0.5, 0.25)
top = np.argsort(-ref.ravel())[:200]
for lr, lt in [(0, 0), (0.25, 0), (0.5, 0.25), (0.75, 0.5), (1.0, 0.5), (1.0, 1.0)]:
    allbus, band_tot = bus_unsmoothed(lr, lt)
    msk = (ref > 0) | (allbus > 0)
    sens.append(dict(lam_route=lr, lam_time=lt, am_peak_share=band_tot["AM_PEAK_08_11"] / allbus.sum(), midday_share=band_tot["MIDDAY_11_16"] / allbus.sum(),
                     spearman_vs_base=float(spearmanr(ref[msk], allbus[msk])[0]),
                     top200_overlap=float(len(set(top) & set(np.argsort(-allbus.ravel())[:200])) / 200)))
pd.DataFrame(sens).round(3).to_csv(f"{OUT}/sensitivity_scaling.csv", index=False)
val["sensitivity"] = sens
w_ = tabs["WEEKDAY"]
for b_ in ["ALL_DAY", "AM_PEAK_08_11", "MIDDAY_11_16"]:
    x_ = w_[(w_.band == b_) & (w_["mode"] == "bus")]
    val[f"bus_only_share_in_unsampled_cells_{b_}"] = float(x_.loc[x_.raw_bus_ticket_pax == 0, "trips_per_day"].sum() / x_.trips_per_day.sum())
x_ = w_[(w_.band == "AM_PEAK_08_11") & (w_["mode"] == "all") & w_.interval_available]
val["am_peak_all_pairs_with_interval"] = int(len(x_))
val["am_peak_all_share_of_trips_with_interval"] = float(x_.trips_per_day.sum() / w_[(w_.band == "AM_PEAK_08_11") & (w_["mode"] == "all")].trips_per_day.sum())
# independent consistency checks
fd = json.load(open(f"{CACHE}/feeder_diag.json"))
seedm = np.load(f"{CACHE}/metro_seed.npy"); npz2 = np.load(f"{CACHE}/metro_od_station.npz")
fit_all = sum(npz2[f"WEEKDAY|{b_}"].astype(float) for b_ in BAND_ORDER)
mk = (seedm > 0) | (fit_all > 0)
val["metro_fit_vs_apr2023_seed_corr_log_pairs"] = float(np.corrcoef(np.log1p(seedm[mk]), np.log1p(fit_all[mk]))[0, 1])
val["metro_fit_vs_apr2023_seed_corr_station_attraction"] = float(np.corrcoef(seedm.sum(0), fit_all.sum(0))[0, 1])
# do stations with more bus alightings nearby (scaled) also have more metro entries?  (independent signal; not forced by the model)
ts_ = pd.read_parquet(f"{CACHE}/tickets_slim.parquet"); ts_ = ts_[ts_.core_weekday & ts_.matched & (ts_.d_stn >= 0)]
Wb = expansion(M, "WEEKDAY", 0.5, 0.25, np.zeros(len(M["routes"])), 1.0)
al = (ts_.passenger_count.values * Wb[ts_.ri.astype(int).values, ts_.bi.astype(int).values] / M["dt"]["WEEKDAY"]["ndays"])
alight = np.bincount(ts_.d_stn.values, weights=al, minlength=N)
entv = ent_b.sum(axis=1).values
okk = (entv > 0) & (alight > 0)
val["corr_bus_alightings_near_station_vs_metro_entries_log"] = float(np.corrcoef(np.log(alight[okk]), np.log(entv[okk]))[0, 1])
val["stations_with_bus_alightings"] = int(okk.sum())
val["feeder_diag"] = json.load(open(f"{CACHE}/feeder_diag.json"))["WEEKDAY"]
val["bus_match"] = json.load(open(f"{CACHE}/bus_match_quality.json"))
json.dump(val, open(f"{OUT}/validation_summary.json", "w"), indent=1, default=float)

# ---------------- worked example: Rajouri Garden -> Nehru Place, weekday 08-10 ----------------
def zone_of(name):
    r = stn[stn.phys.str.lower().str.contains(name.lower())]
    return int(r.z7.iloc[0]), r.phys.iloc[0]
zo, so = zone_of("Rajouri Garden"); zd, sd = zone_of("Nehru Place")
hp_b = np.array(M["dt"]["WEEKDAY"]["ticket_hour"]); hp_m = np.array(json.load(open(f"{CACHE}/metro_hourly_entries.json"))["WEEKDAY"])
f_bus = hp_b[8:10].sum() / hp_b[8:11].sum(); f_met = hp_m[8:10].sum() / hp_m[8:11].sum()
ex = []
tw = tabs["WEEKDAY"]
for (o, d) in [(zo, zd), (zd, zo)]:
    for m in ["bus", "metro", "bus_metro", "all"]:
        r = tw[(tw.band == "AM_PEAK_08_11") & (tw["mode"] == m) & (tw.origin_zone == z7[o]) & (tw.destination_zone == z7[d])]
        f = f_met if m == "metro" else (f_bus if m == "bus" else (f_bus + f_met) / 2)
        if len(r):
            r = r.iloc[0]
            ex.append(dict(origin=zname[o], destination=zname[d], mode=m, window="08-10 weekday", trips=round(r.trips_per_day * f, 0),
                           p10=round(r.p10 * f, 0) if r.p10 == r.p10 else None, p90=round(r.p90 * f, 0) if r.p90 == r.p90 else None,
                           raw_bus_ticket_pax_08_11=float(r.raw_bus_ticket_pax)))
        else:
            ex.append(dict(origin=zname[o], destination=zname[d], mode=m, window="08-10 weekday", trips=0, p10=None, p90=None, raw_bus_ticket_pax_08_11=0))
pd.DataFrame(ex).to_csv(f"{OUT}/example_rajouri_garden_to_nehru_place.csv", index=False)
print(pd.DataFrame(ex).to_string())
print(json.dumps({k: v for k, v in val.items() if k not in ("sensitivity",)}, indent=1, default=float)[:4500])
print(pd.DataFrame(sens).round(3).to_string())
