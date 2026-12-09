"""Step 8: build the self-contained interactive map (no external libraries or tiles -> works offline)."""
import json, h3
import numpy as np, pandas as pd
from common import *

zones = pd.read_csv(f"{OUT}/zones_res7.csv")
z2i = {z: i for i, z in enumerate(zones.zone)}
stn = pd.read_csv(f"{CACHE}/metro_stations_z.csv")
shp = pd.read_csv(f"{RAW}/dmrc/shapes.txt")
val = json.load(open(f"{OUT}/validation_summary.json"))
ex = pd.read_csv(f"{OUT}/example_rajouri_garden_to_nehru_place.csv")
BANDS = BAND_ORDER + ["ALL_DAY", "PEAK", "OFFPEAK"]
MODES = ["all", "bus", "metro", "bus_metro"]
TOPK = 8

def enc(v):
    return -1 if v != v else int(round(v))

data = {}
for dt in ["WEEKDAY", "SAT", "SUN"]:
    t = pd.read_parquet(f"{OUT}/od_res7_{dt.lower()}.parquet", columns=["band", "mode", "origin_zone", "destination_zone", "trips_per_day", "p10", "p90", "raw_bus_ticket_pax"])
    t = t[t["mode"].isin(MODES) & (t.origin_zone != t.destination_zone)]
    t["o"] = t.origin_zone.map(z2i); t["d"] = t.destination_zone.map(z2i)
    t = t[t.trips_per_day >= 2]
    for (b, m), g in t.groupby(["band", "mode"]):
        g = g.sort_values("trips_per_day", ascending=False)
        outl = [[] for _ in range(len(zones))]; inl = [[] for _ in range(len(zones))]
        for k, gg in g.groupby("o"):
            for r in gg.head(TOPK).itertuples():
                outl[k] += [int(r.d), enc(r.trips_per_day), enc(r.p10), enc(r.p90), int(round(r.raw_bus_ticket_pax))]
        for k, gg in g.groupby("d"):
            for r in gg.head(TOPK).itertuples():
                inl[k] += [int(r.o), enc(r.trips_per_day), enc(r.p10), enc(r.p90), int(round(r.raw_bus_ticket_pax))]
        # totals include intra-zone trips: use the full table
        tot_o = np.zeros(len(zones)); tot_d = np.zeros(len(zones))
        np.add.at(tot_o, g.o.values, g.trips_per_day.values); np.add.at(tot_d, g.d.values, g.trips_per_day.values)
        top = [[int(r.o), int(r.d), enc(r.trips_per_day), enc(r.p10), enc(r.p90), int(round(r.raw_bus_ticket_pax))] for r in g.head(160).itertuples()]
        data[f"{dt}|{b}|{m}"] = dict(out=outl, inn=inl, to=[int(x) for x in tot_o], td=[int(x) for x in tot_d], top=top)
    print(dt, "combos", len(data))

def poly(z):
    return [[round(lng, 4), round(lt, 4)] for lt, lng in h3.cell_to_boundary(z)]
Z = dict(names=zones.name.tolist(), lat=[round(x, 4) for x in zones.lat], lon=[round(x, 4) for x in zones.lon],
         poly=[poly(z) for z in zones.zone], stops=zones.n_bus_stops.tolist())
lines = []
for sid, g in shp.groupby("shape_id"):
    g = g.sort_values("shape_pt_sequence").iloc[::4]
    lines.append([[round(a, 4), round(b, 4)] for a, b in zip(g.shape_pt_lon, g.shape_pt_lat)])
S = dict(lon=[round(x, 4) for x in stn.lon], lat=[round(x, 4) for x in stn.lat], name=stn.phys.tolist())
summary = {dt: dict(total=val[f"{dt}_total_journeys"], tp=val[f"{dt}_total_journeys_p10_p90"], bus=val[f"{dt}_bus_only"], bp=val[f"{dt}_bus_only_p10_p90"],
                    metro=val[f"{dt}_metro_only"], mp=val[f"{dt}_metro_only_p10_p90"], bm=val[f"{dt}_bus_metro"], bmp=val[f"{dt}_bus_metro_p10_p90"]) for dt in ["WEEKDAY", "SAT", "SUN"]}
exl = ex.fillna(-1).to_dict("records")
blob = json.dumps(dict(Z=Z, S=S, L=lines, D=data, SUM=summary, EX=exl), separators=(",", ":"))
tpl = open(f"{ROOT}/app/template.html").read()
html = tpl.replace("/*__DATA__*/null", blob)
open(f"{ROOT}/app/index.html", "w").write(html)
print("app size MB", round(len(html) / 1e6, 1))
