"""Step 7: static figures for the technical note / slides."""
import json, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from sklearn.cluster import KMeans
import h3
from common import *

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "figure.facecolor": "white"})
C = {"bus": "#D1495B", "metro": "#2E6F9E", "bus_metro": "#EDAE49", "all": "#3D3D3D", "grey": "#9AA0A6"}
zones = pd.read_csv(f"{OUT}/zones_res7.csv")
wk = pd.read_parquet(f"{OUT}/od_res7_weekday.parquet")
val = json.load(open(f"{OUT}/validation_summary.json"))
M = pickle.load(open(f"{CACHE}/bus_model.pkl", "rb"))
z2i = {z: i for i, z in enumerate(zones.zone)}
lat = zones.lat.values; lon = zones.lon.values
shp = pd.read_csv(f"{RAW}/dmrc/shapes.txt")

def basemap(ax, shade=None, cmap="Greys", lw=0.3, metro=True):
    polys = []
    for z in zones.zone:
        b = h3.cell_to_boundary(z); polys.append([(lng, lt) for lt, lng in b])
    pc = PolyCollection(polys, facecolors="#F3F4F6" if shade is None else plt.get_cmap(cmap)(shade), edgecolors="white", linewidths=lw)
    ax.add_collection(pc)
    if metro:
        for sid, g in shp.groupby("shape_id"):
            g = g.sort_values("shape_pt_sequence"); ax.plot(g.shape_pt_lon, g.shape_pt_lat, color="#B8BEC6", lw=0.6, zorder=2)
    ax.set_xlim(76.88, 77.47); ax.set_ylim(28.35, 28.90); ax.set_aspect(1 / np.cos(np.radians(28.6))); ax.axis("off")

def flows(ax, df, color, top=300, scale=6.0, alpha=0.55):
    df = df.sort_values("trips_per_day", ascending=False).head(top)
    df = df[df.origin_zone != df.destination_zone]
    o = df.origin_zone.map(z2i).values; d = df.destination_zone.map(z2i).values
    seg = np.stack([np.c_[lon[o], lat[o]], np.c_[lon[d], lat[d]]], axis=1)
    w = df.trips_per_day.values; lw = 0.4 + scale * (w / w.max()) ** 0.8
    ax.add_collection(LineCollection(seg, colors=color, linewidths=lw, alpha=alpha, zorder=3, capstyle="round"))

def get(df, band, mode):
    return df[(df.band == band) & (df["mode"] == mode)]

# ---------- F1: city-wide flow map by mode ----------
fig, axs = plt.subplots(1, 3, figsize=(17, 6.6))
for ax, (m, ttl) in zip(axs, [("bus", "Bus-only"), ("metro", "Metro-only"), ("bus_metro", "Bus + metro (inferred)")]):
    d = get(wk, "ALL_DAY", m)
    prod = d.groupby("origin_zone").trips_per_day.sum().reindex(zones.zone).fillna(0).values
    basemap(ax, shade=np.clip(prod / np.percentile(prod[prod > 0], 95), 0, 1) * 0.55, cmap="Greys")
    flows(ax, d, C[m], top=260)
    ax.set_title(f"{ttl}: {d.trips_per_day.sum() / 1e6:.2f} M trips/day", loc="left")
fig.suptitle("Delhi public-transit origin-destination flows, typical weekday (Tue-Thu), H3 res-7 zones, top 260 flows per mode; shading = trips produced", y=0.99, fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/F1_flow_maps_by_mode.png", dpi=200); plt.close(fig)

# ---------- F2: time-of-day maps ----------
fig, axs = plt.subplots(1, 3, figsize=(17, 6.6))
for ax, (b, ttl) in zip(axs, [("AM_PEAK_08_11", "AM peak 08-11"), ("MIDDAY_11_16", "Midday 11-16"), ("PM_PEAK_16_20", "PM peak 16-20")]):
    d = get(wk, b, "all")
    basemap(ax)
    flows(ax, d, "#7A2E8E", top=240)
    ax.set_title(f"{ttl}: {d.trips_per_day.sum() / 1e6:.2f} M journeys", loc="left")
fig.suptitle("All public-transit journeys by time of day, typical weekday (top 240 flows)", y=0.99, fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/F2_flow_maps_by_time_of_day.png", dpi=200); plt.close(fig)

# ---------- F3: busiest OD pairs with intervals ----------
fig, axs = plt.subplots(1, 2, figsize=(17, 6.8))
for ax, (b, ttl) in zip(axs, [("AM_PEAK_08_11", "AM peak (08-11)"), ("PM_PEAK_16_20", "PM peak (16-20)")]):
    d = get(wk, b, "all"); d = d[d.origin_zone != d.destination_zone].sort_values("trips_per_day", ascending=False).head(15).iloc[::-1]
    lab = [f"{a.split(' / ')[0].replace(' (Metro)','')} -> {c.split(' / ')[0].replace(' (Metro)','')}" for a, c in zip(d.origin_name, d.destination_name)]
    y = np.arange(len(d))
    ax.barh(y, d.trips_per_day, color="#7A2E8E", alpha=0.85)
    lo = (d.trips_per_day - d.p10.fillna(d.trips_per_day)).clip(lower=0); hi = (d.p90.fillna(d.trips_per_day) - d.trips_per_day).clip(lower=0)
    ax.errorbar(d.trips_per_day, y, xerr=[lo, hi], fmt="none", ecolor="k", capsize=3, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=8.5); ax.set_xlabel("journeys in the time band (central estimate; bars = 10-90 % range)")
    ax.set_title(f"Busiest zone pairs, {ttl}", loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/F3_top_pairs_by_band.png", dpi=200); plt.close(fig)

# ---------- F4: mode composition by band ----------
bands = BAND_ORDER; lab = ["05-08", "08-11", "11-16", "16-20", "20-05"]
fig, ax = plt.subplots(figsize=(9, 5))
bot = np.zeros(len(bands))
for m, nm in [("bus", "Bus only"), ("metro", "Metro only"), ("bus_metro", "Bus + metro")]:
    v = np.array([get(wk, b, m).trips_per_day.sum() for b in bands]) / 1e3
    ax.bar(lab, v, bottom=bot, color=C[m], label=nm); bot += v
ax.set_ylabel("journeys per weekday band ('000)"); ax.legend(frameon=False); ax.set_title("Weekday public-transit journeys by time band and mode", loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/F4_mode_by_band.png", dpi=200); plt.close(fig)

# ---------- F5: hourly profiles ----------
hp_b = np.array(M["dt"]["WEEKDAY"]["ticket_hour"]); hp_b = hp_b / hp_b.sum()
hp_m = np.array(json.load(open(f"{CACHE}/metro_hourly_entries.json"))["WEEKDAY"]); hp_m = hp_m / hp_m.sum()
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(range(24), hp_b * 100, color=C["bus"], lw=2, label="Bus e-tickets (Oct 2026, raw sample)")
ax.plot(range(24), hp_m * 100, color=C["metro"], lw=2, label="Metro gate entries (Oct 2024 pattern)")
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("hour of day"); ax.set_ylabel("% of daily total"); ax.legend(frameon=False)
ax.set_title("Time-of-day profile: bus e-tickets are far more AM-peaked than metro", loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/F5_hourly_profiles.png", dpi=200); plt.close(fig)

# ---------- F6: scaling diagnostics ----------
from expansion import expansion
e = M["dt"]["WEEKDAY"]; V = M["V"]
fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
tb = e["S"].sum(0); sb = V.sum(0)
x = np.arange(5)
axs[0].bar(x - 0.2, tb / tb.sum() * 100, 0.4, color=C["bus"], label="share of e-tickets")
axs[0].bar(x + 0.2, sb / sb.sum() * 100, 0.4, color=C["grey"], label="share of scheduled bus stop-visits (GTFS)")
axs[0].set_xticks(x); axs[0].set_xticklabels(lab); axs[0].set_ylabel("%"); axs[0].legend(frameon=False, fontsize=8)
axs[0].set_title("Tickets vs supply by time band", loc="left")
W0 = expansion(M, "WEEKDAY", 0.0, 0.0, np.zeros(len(M["routes"])), 1.0); W1 = expansion(M, "WEEKDAY", 0.5, 0.25, np.zeros(len(M["routes"])), 1.0)
for W, c, nm in [(W0, C["grey"], "uniform scaling (lam=0)"), (W1, C["bus"], "supply-informed (central)")]:
    m = e["Sm"] > 0.01
    axs[1].hist(np.log10(W[m]), bins=50, alpha=0.6, color=c, label=nm)
axs[1].set_xlabel("log10 expansion factor per sampled passenger (route x band)"); axs[1].set_ylabel("route-bands"); axs[1].legend(frameon=False, fontsize=8)
axs[1].set_title("Expansion factors", loc="left")
sens = pd.read_csv(f"{OUT}/sensitivity_scaling.csv")
axs[2].plot(range(len(sens)), sens.am_peak_share * 100, "o-", color=C["bus"], label="AM-peak share of bus legs (%)")
axs[2].plot(range(len(sens)), sens.midday_share * 100, "o-", color=C["metro"], label="midday share (%)")
axs[2].set_xticks(range(len(sens))); axs[2].set_xticklabels([f"{a:g}/{b:g}" for a, b in zip(sens.lam_route, sens.lam_time)], fontsize=8)
axs[2].set_xlabel("scaling strength (route / time-of-day)"); axs[2].legend(frameon=False, fontsize=8)
axs[2].set_title("Sensitivity of time profile to assumptions", loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/F6_scaling_diagnostics.png", dpi=200); plt.close(fig)

# ---------- F7: validation ----------
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
labs = ["Weekday", "Saturday", "Sunday"]; dts = ["WEEKDAY", "SAT", "SUN"]
ctrl = [val[f"{d}_control_total"] / 1e6 for d in dts]; legs = [val[f"{d}_bus_legs_expanded"] / 1e6 for d in dts]
mg = [val[f"{d}_metro_gate_entries"] / 1e6 for d in dts]; mo = [val[f"{d}_metro_od_total"] / 1e6 for d in dts]
x = np.arange(3)
axs[0].bar(x - 0.3, ctrl, 0.2, color=C["grey"], label="bus control total"); axs[0].bar(x - 0.1, legs, 0.2, color=C["bus"], label="bus OD total")
axs[0].bar(x + 0.1, mg, 0.2, color="#9CB9D1", label="metro gate entries"); axs[0].bar(x + 0.3, mo, 0.2, color=C["metro"], label="metro OD total")
axs[0].set_xticks(x); axs[0].set_xticklabels(labs); axs[0].set_ylabel("million trips / day"); axs[0].legend(frameon=False, fontsize=8)
axs[0].set_title("Totals reproduce the control totals", loc="left")
rel = val["split_half_reliability"]
keys = ["ALL_DAY", "AM_PEAK_08_11", "MIDDAY_11_16"]; kl = ["all day", "AM peak", "midday"]
axs[1].bar(np.arange(3) - 0.2, [rel[f"res7_{k}"]["share_flow_in_cells_seen_in_both_halves"] * 100 for k in keys], 0.4, color=C["metro"], label="res-7 zones (used)")
axs[1].bar(np.arange(3) + 0.2, [rel[f"res8_{k}"]["share_flow_in_cells_seen_in_both_halves"] * 100 for k in keys], 0.4, color=C["grey"], label="res-8 zones (finer)")
axs[1].set_ylim(70, 101); axs[1].set_xticks(range(3)); axs[1].set_xticklabels(kl); axs[1].set_ylabel("% of flow in OD cells seen in both half-samples")
axs[1].legend(frameon=False, fontsize=8); axs[1].set_title("Why res-7: finer zones are much sparser", loc="left")
axs[2].bar(np.arange(3) - 0.2, [rel[f"res7_{k}"]["corr_top_flows"] for k in keys], 0.4, color=C["metro"])
axs[2].bar(np.arange(3) + 0.2, [rel[f"res8_{k}"]["corr_top_flows"] for k in keys], 0.4, color=C["grey"])
axs[2].set_ylim(0.9, 1.0); axs[2].set_xticks(range(3)); axs[2].set_xticklabels(kl); axs[2].set_ylabel("corr. of top-500 flows, even vs odd weekdays")
axs[2].set_title("Split-half reproducibility of main flows", loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/F7_validation.png", dpi=200); plt.close(fig)

# ---------- F8: macro-zone matrix ----------
tot = wk[(wk.band == "ALL_DAY") & (wk["mode"] == "all")]
prod = tot.groupby("origin_zone").trips_per_day.sum().reindex(zones.zone).fillna(0).values
km = KMeans(10, n_init=10, random_state=3).fit(np.c_[lon, lat], sample_weight=prod + 1)
cl = km.labels_
cname = []
for k in range(10):
    idx = np.where(cl == k)[0]; j = idx[np.argmax(prod[idx])]
    cname.append(zones.name[j].split(" / ")[0].replace(" (Metro)", ""))
# order by longitude then latitude: west->east
order = np.argsort(km.cluster_centers_[:, 0] * 1.0 + km.cluster_centers_[:, 1] * 0.3)
mat = np.zeros((10, 10))
oi = tot.origin_zone.map(z2i).map(lambda i: cl[i]).values; di = tot.destination_zone.map(z2i).map(lambda i: cl[i]).values
np.add.at(mat, (oi, di), tot.trips_per_day.values)
mat = mat[np.ix_(order, order)] / 1e3; names = [cname[i] for i in order]
fig, ax = plt.subplots(figsize=(8.5, 7))
im = ax.imshow(mat, cmap="YlGnBu"); ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8); ax.set_yticklabels(names, fontsize=8)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if mat[i, j] > mat.max() * 0.55 else "black")
ax.set_xlabel("destination macro-zone"); ax.set_ylabel("origin macro-zone")
ax.set_title("Weekday OD between 10 macro-zones ('000 journeys/day, all modes)\n(clusters of res-7 zones; named after busiest zone)", loc="left", fontsize=10)
plt.colorbar(im, shrink=0.8); fig.tight_layout(); fig.savefig(f"{FIG}/F8_macro_zone_matrix.png", dpi=200); plt.close(fig)
json.dump({"macro_labels": {int(i): n for i, n in enumerate(cname)}, "zone_cluster": {z: int(c) for z, c in zip(zones.zone, cl)}}, open(f"{CACHE}/macro_zones.json", "w"))
print("figures done")
