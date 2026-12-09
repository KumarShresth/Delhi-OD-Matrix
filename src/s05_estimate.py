"""Step 5: scale the bus sample, fit metro OD, combine into a bus / metro / bus+metro public-transit OD (res-7 zones),
and propagate uncertainty by Monte Carlo.

Uncertainty sources drawn jointly in every Monte-Carlo replicate
  * control total of daily bus ridership           lognormal, sd 8 %
  * route-level coverage of the e-ticket sample    lognormal random effect per route, sd 0.25
  * supply-informed route correction strength      lam_r ~ U(0.25, 0.75)
  * supply-informed time-of-day correction         lam_t ~ U(0.0, 0.5)
  * sampling noise in each OD cell                 negative-binomial-like gamma noise on the raw ticket count
  * metro OD seed (Apr-2023 structure)             lognormal sd 0.25 per cell, then IPF to the 2024-26 hourly gate counts
  * share of metro entries/exits using a bus leg   U(0.08, 0.25)
Point estimate = the central run (lam_r 0.5, lam_t 0.25, no random effects, share 0.15).
"""
import pickle, json, time, sys
import numpy as np, pandas as pd
from common import *

t0 = time.time()
rng = np.random.default_rng(2026)
M = pickle.load(open(f"{CACHE}/bus_model.pkl", "rb"))
stn = pd.read_csv(f"{CACHE}/metro_stations_z.csv")
N, Z, R, B = len(stn), len(M["z7"]), len(M["routes"]), len(BAND_ORDER)
stz = stn.z7.values.astype(int)
P = np.zeros((N, Z)); P[np.arange(N), stz] = 1.0
seed = np.load(f"{CACHE}/metro_seed.npy")
lat, lon = stn.lat.values, stn.lon.values
dist = 111.0 * np.sqrt((lat[:, None] - lat[None, :]) ** 2 + (np.cos(np.radians(28.6)) * (lon[:, None] - lon[None, :])) ** 2)
GRAV = np.exp(-dist / 12.0)
import h3 as _h3
_zc = np.array([_h3.cell_to_latlng(z) for z in M["z7"]])
def _km(a_lat, a_lon, b_lat, b_lon):
    return 111.0 * np.sqrt((a_lat[:, None] - b_lat[None, :]) ** 2 + (np.cos(np.radians(28.6)) * (a_lon[:, None] - b_lon[None, :])) ** 2)
DZZ = _km(_zc[:, 0], _zc[:, 1], _zc[:, 0], _zc[:, 1]); DZN = _km(_zc[:, 0], _zc[:, 1], lat, lon); DNZ = DZN.T.copy()
EDGES = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 60, 1000.0])
SMOOTH_K = 3.0                   # pseudo-tickets: a cell with n sampled tickets keeps weight n/(n+k) on its own estimate
def gravity(obs, D, iters=8):
    """origin x destination x distance-decay (binned) multiplicative fit by alternating scaling"""
    bins = np.digitize(D, EDGES) - 1; nb = len(EDGES) - 1
    a = np.ones(obs.shape[0]); b = np.ones(obs.shape[1]); f = np.ones(nb)
    rs, cs = obs.sum(1), obs.sum(0)
    for _ in range(iters):
        F = f[bins]
        a = np.divide(rs, (F * b[None, :]).sum(1), out=np.zeros_like(rs), where=rs > 0)
        b = np.divide(cs, (F * a[:, None]).sum(0), out=np.zeros_like(cs), where=cs > 0)
        pred = a[:, None] * b[None, :]
        num = np.bincount(bins.ravel(), weights=obs.ravel(), minlength=nb); den = np.bincount(bins.ravel(), weights=pred.ravel(), minlength=nb)
        f = np.divide(num, den, out=np.ones(nb), where=den > 0)
    return a[:, None] * b[None, :] * f[bins]
def smooth(est, n, D, gnoise=False):
    """empirical-Bayes blend of the direct (scaled-sample) estimate with a gravity-model fit; preserves the total."""
    tot = est.sum()
    if tot <= 0: return est
    g = gravity(est, D)
    if gnoise: g = g * np.exp(rng.normal(0, 1.0, g.shape) / np.sqrt(1.0 + n))      # imputed cells are far more uncertain than observed ones
    lam = n / (n + SMOOTH_K)
    out = lam * est + (1 - lam) * g
    return out * (tot / out.sum())
KAPPA = 0.6                      # at most 60 % of a station's entries (exits) can arrive (leave) by bus
BASE = dict(lam_r=0.5, lam_t=0.25, rho_a=0.15, rho_e=0.15)
BANDS_ALL = BAND_ORDER + ["ALL_DAY", "PEAK", "OFFPEAK"]
MODES = ["bus", "metro", "bus_metro", "all"]
TOPK = 25000

def fit(seedm, e, x, iters=40):
    x = x * (e.sum() / max(x.sum(), 1)); Mx = seedm.copy()
    rz = (Mx.sum(1) == 0) & (e > 0); cz = (Mx.sum(0) == 0) & (x > 0)
    for i in np.where(rz)[0]: Mx[i] = GRAV[i] * (x + 1e-9)
    for j in np.where(cz)[0]: Mx[:, j] = GRAV[:, j] * (e + 1e-9)
    np.fill_diagonal(Mx, 0)
    for _ in range(iters):
        r = Mx.sum(1); Mx = Mx * np.divide(e, r, out=np.zeros_like(r), where=r > 0)[:, None]
        c = Mx.sum(0); Mx = Mx * np.divide(x, c, out=np.zeros_like(c), where=c > 0)[None, :]
    return Mx

from expansion import expansion as _exp
def expansion(dt, lam_r, lam_t, eps, cmult):
    return _exp(M, dt, lam_r, lam_t, eps, cmult)

# ---- decode sparse keys once
DEC = {}
for dt in M["dt"]:
    e = M["dt"][dt]; DEC[dt] = {}
    for b in BAND_ORDER:
        k7 = e["keys7"][b]; kA = e["keysA"][b]; kE = e["keysE"][b]
        DEC[dt][b] = dict(
            o7=k7 // Z, d7=k7 % Z,
            sA=kA % N, odA=kA // N, sE=kE % N, odE=kE // N)
        DEC[dt][b].update(oA=DEC[dt][b]["odA"] // Z, dA=DEC[dt][b]["odA"] % Z, oE=DEC[dt][b]["odE"] // Z, dE=DEC[dt][b]["odE"] % Z)

RAWN = {}
for dt in M["dt"]:
    e = M["dt"][dt]; RAWN[dt] = {}
    for b in BAND_ORDER:
        d = DEC[dt][b]; nB = np.zeros((Z, Z)); nB[d["o7"], d["d7"]] = np.asarray(e["X7"][b].sum(1)).ravel() * e["ndays"]
        nA = np.zeros((Z, N)); np.add.at(nA, (d["oA"], d["sA"]), np.asarray(e["XA"][b].sum(1)).ravel() * e["ndays"])
        nE = np.zeros((N, Z)); np.add.at(nE, (d["sE"], d["dE"]), np.asarray(e["XE"][b].sum(1)).ravel() * e["ndays"])
        RAWN[dt][b] = (nB, nA, nE)

def metro_inputs(dt):
    ent = pd.read_csv(f"{CACHE}/metro_entries_{dt}.csv", index_col=0).reindex(range(N)).fillna(0)[BAND_ORDER]
    ext = pd.read_csv(f"{CACHE}/metro_exits_{dt}.csv", index_col=0).reindex(range(N)).fillna(0)[BAND_ORDER]
    return ent.values, ext.values

def run(dt, par, eps, cmult, seed_noise, noise, ENT, EXT):
    """returns dict[(band, mode)] -> (Z,Z) matrix plus diagnostics"""
    e = M["dt"][dt]
    W = expansion(dt, par["lam_r"], par["lam_t"], eps, cmult)
    sm = seed * np.exp(seed_noise) if seed_noise is not None else seed
    Mb, Bm, Acc, Egr, remA, remE = [], [], [], [], [], []
    for bi, b in enumerate(BAND_ORDER):
        d = DEC[dt][b]
        est7 = e["X7"][b] @ W[:, bi]
        estA = e["XA"][b] @ W[:, bi]; estE = e["XE"][b] @ W[:, bi]
        if noise:
            raw = np.asarray(e["X7"][b].sum(1)).ravel() * e["ndays"]
            est7 = est7 * (rng.gamma((raw + 0.5) / 1.5, 1.5 / (raw + 0.5)) if len(raw) else 1)
        nB, nA, nE = RAWN[dt][b]
        bm = np.zeros((Z, Z)); bm[d["o7"], d["d7"]] = est7
        Bm.append(smooth(bm, nB, DZZ, noise))
        a = np.zeros((Z, N)); np.add.at(a, (d["oA"], d["sA"]), estA); Acc.append((smooth(a, nA, DZN, noise), estA))
        g = np.zeros((N, Z)); np.add.at(g, (d["sE"], d["dE"]), estE); Egr.append((smooth(g, nE, DNZ, noise), estE))
        Mb.append(fit(sm, ENT[:, bi] , EXT[:, bi]))
    Aa = np.array([a.sum(0) for a, _ in Acc]); Bd = np.array([g.sum(1) for g, _ in Egr])     # (B, N)
    Ee = np.array([m.sum(1) for m in Mb]); Xx = np.array([m.sum(0) for m in Mb])
    def solve(feed, cap_tot, rho):
        target = rho * cap_tot.sum()
        f = lambda psi: np.minimum(psi * feed, KAPPA * cap_tot).sum() - target
        if f(1.0) < 0: return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return hi
    psi_a = solve(Aa, Ee, par["rho_a"]); psi_e = solve(Bd, Xx, par["rho_e"])
    out = {}; diag = {"psi_a": psi_a, "psi_e": psi_e}
    for bi, b in enumerate(BAND_ORDER):
        d = DEC[dt][b]
        q = np.where(Aa[bi] > 0, np.minimum(psi_a, KAPPA * Ee[bi] / np.maximum(Aa[bi], 1e-9)), 0.0)
        r = np.where(Bd[bi] > 0, np.minimum(psi_e, KAPPA * Xx[bi] / np.maximum(Bd[bi], 1e-9)), 0.0)
        p = np.where(Ee[bi] > 0, q * Aa[bi] / np.maximum(Ee[bi], 1e-9), 0.0)
        ee = np.where(Xx[bi] > 0, r * Bd[bi] / np.maximum(Xx[bi], 1e-9), 0.0)
        a, estA = Acc[bi]; g, estE = Egr[bi]
        AccQ = a * (q / np.maximum(Ee[bi], 1e-9))[None, :]
        EgrR = g * (r / np.maximum(Xx[bi], 1e-9))[:, None]
        Mm = Mb[bi]
        metro_only = P.T @ (Mm * (1 - p)[:, None] * (1 - ee)[None, :]) @ P
        acc_only = (AccQ @ (Mm * (1 - ee)[None, :])) @ P
        egr_only = P.T @ ((Mm * (1 - p)[:, None]) @ EgrR)
        both = AccQ @ Mm @ EgrR
        rem = np.zeros((Z, Z))
        np.add.at(rem, (d["oA"], d["dA"]), estA * q[d["sA"]])
        np.add.at(rem, (d["oE"], d["dE"]), estE * r[d["sE"]])
        bus_only = np.maximum(Bm[bi] - rem, 0)
        bm_any = acc_only + egr_only + both
        out[(b, "bus")] = bus_only; out[(b, "metro")] = metro_only; out[(b, "bus_metro")] = bm_any
        out[(b, "bus_to_metro")] = acc_only; out[(b, "metro_to_bus")] = egr_only; out[(b, "bus_metro_bus")] = both
        out[(b, "bus_legs_raw")] = Bm[bi]
        diag[b] = dict(feeder_alight=float(Aa[bi].sum()), access_to_metro=float((p * Ee[bi]).sum()), metro_entries=float(Ee[bi].sum()),
                       feeder_board=float(Bd[bi].sum()), egress_from_metro=float((ee * Xx[bi]).sum()), metro_exits=float(Xx[bi].sum()))
    # aggregates
    modes_all = ["bus", "metro", "bus_metro", "bus_to_metro", "metro_to_bus", "bus_metro_bus", "bus_legs_raw"]
    for m in modes_all:
        out[("ALL_DAY", m)] = sum(out[(b, m)] for b in BAND_ORDER)
        out[("PEAK", m)] = sum(out[(b, m)] for b in PEAK)
        out[("OFFPEAK", m)] = out[("ALL_DAY", m)] - out[("PEAK", m)]
    for bnd in BANDS_ALL:
        out[(bnd, "all")] = out[(bnd, "bus")] + out[(bnd, "metro")] + out[(bnd, "bus_metro")]
    return out, diag

results = {}
diags = {}
import os
_f = float(os.environ.get("OD_DRAW_SCALE", "1"))
NDRAWS = {k: max(2, int(v * _f)) for k, v in {"WEEKDAY": 100, "SAT": 40, "SUN": 40}.items()}
for dt in ["WEEKDAY", "SAT", "SUN"]:
    ENT, EXT = metro_inputs(dt)
    eps0 = np.zeros(R)
    base, dg = run(dt, BASE, eps0, 1.0, None, False, ENT, EXT)
    diags[dt] = dg
    # which pairs get intervals: top-K by base estimate per combo
    sel = {}
    for bnd in BANDS_ALL:
        for m in MODES + ["bus_to_metro", "metro_to_bus", "bus_metro_bus"]:
            flat = base[(bnd, m)].ravel()
            k = min(TOPK if m in MODES else 6000, int((flat > 0).sum()))
            sel[(bnd, m)] = np.argpartition(-flat, k - 1)[:k] if k > 0 else np.array([], int)
    draws = {c: np.zeros((len(ix), NDRAWS[dt]), np.float32) for c, ix in sel.items()}
    tot = []
    for it in range(NDRAWS[dt]):
        par = dict(lam_r=rng.uniform(0.25, 0.75), lam_t=rng.uniform(0, 0.5), rho_a=rng.uniform(0.08, 0.25), rho_e=rng.uniform(0.08, 0.25))
        eps = rng.normal(0, 0.25, R)
        cm = float(np.exp(rng.normal(0, BUS_CONTROL_REL_SD)))
        sn = rng.normal(0, 0.25, seed.shape)
        o, _ = run(dt, par, eps, cm, sn, True, ENT, EXT)
        for c, ix in sel.items():
            draws[c][:, it] = o[c].ravel()[ix]
        tot.append({f"{m}": float(o[("ALL_DAY", m)].sum()) for m in ["bus", "metro", "bus_metro", "all"]})
    q = {c: np.percentile(draws[c], [10, 50, 90], axis=1) for c in draws}
    results[dt] = dict(base=base, sel=sel, q=q, tot=pd.DataFrame(tot))
    print(dt, "done %.0fs" % (time.time() - t0), "draw totals (mean):", results[dt]["tot"].mean().round(0).to_dict(),
          "| base:", {m: round(float(base[("ALL_DAY", m)].sum())) for m in ["bus", "metro", "bus_metro", "all"]})
pickle.dump(results, open(f"{CACHE}/estimates.pkl", "wb"))
json.dump({dt: {k: v for k, v in dg.items()} for dt, dg in diags.items()}, open(f"{CACHE}/feeder_diag.json", "w"), indent=1, default=float)
print("saved", round(time.time() - t0), "s")
