---
title: "Origin–destination matrix for Delhi public transit — technical note"
subtitle: "Transport Stack Hackathon 2026 · Problem 3 · Phase 2"
---

## 1. What was built

A public-transit OD matrix for Delhi for a typical weekday (Tue–Thu), Saturday and Sunday. It uses **315 H3 resolution-7 hexagons** (about 5 km² each) and **five time bands** (05–08, 08–11, 11–16, 16–20, 20–05), plus all-day, peak and off-peak. It is split into **three modes**: bus only, metro only, and bus + metro (inferred). Major cells carry a 10–90 % range. A finer res-8 bus-leg matrix is also supplied, as point estimates only.

| Typical weekday (Tue–Thu, Oct 2026) | Central estimate | 10–90 % range |
|---|---|---|
| All trips | **6.95 M** | 6.38 – 7.54 M |
| Bus only (bus legs) | 3.64 M | 3.07 – 4.23 M |
| Metro only (journeys) | 2.40 M | 2.06 – 2.58 M |
| Bus + metro (journeys using both) | 0.92 M | 0.73 – 1.26 M |

A bus→metro journey counts once. Bus-only figures are **legs**: someone who changes buses buys two tickets and appears twice, because nothing in the data links the two tickets. Central totals are 5.6 M on Saturday and 3.8 M on Sunday.

## 2. Data used

| Source | Use | Note |
|---|---|---|
| Bus e-tickets, 1–31 Oct 2026 (2.56 M tickets) | Bus OD sample | Almost no zero-fare tickets, so free pink-ticket travel is absent |
| Static GTFS, DTC/cluster buses | Stops, route→stop lists, scheduled supply | Stop names matched within the ticket's route |
| Static GTFS, DMRC | Station coordinates, line shapes | 2023 feed; one newer station placed by hand (approximate) |
| Metro OD, Apr 2023 (257×257 station codes) | Seed for destination pattern | Monthly total, no time split; 99.8 % mapped to stations |
| Metro hourly entry/exit workbook | Time of day and level | File is named "february_2024" but holds Sep 2024–Feb 2025; Oct 2024 used, ×1.027 to 2026 |
| Bus ridership control (added) | Scaling | DTC 24.29 lakh/day (Economic Survey of Delhi 2025-26) + cluster 15.3 lakh/day (same survey, FY2024-25) = 39.6 lakh/day |
| DMRC ridership statistics (added) | Growth factor, cross-check | 62.39 lakh/day (2024) → 64.06 lakh/day (2026) "passenger journeys" |

Added-data sources: Daily Pioneer, "Delhi's vehicle count hits 87.6 lakh" (DTC figure); NewsBytes, "Bus ridership in Delhi down 20 % in 6 years" (cluster figure); Daily Pioneer, "Delhi Metro handles 235.8 crore passenger journeys in 2025" and DMRC punctuality release, Aug 2026 (metro); Business Standard (PTI), "DMRC uses new count metric on traffic flow", May 2018 (metric definition). Goel (2016), "Access–egress and other travel characteristics of metro users in Delhi and its satellite cities" (55 % of riders reach the metro on foot or by other non-motorised modes).

**Metro level, reconciled.** The gate workbook gives 3.3 M entries on a typical weekday, about half of DMRC's published 6.4–6.9 M. This is a definition difference, not a gap in the data. DMRC used to report ridership from AFC gate entries and exits, but switched to "passenger journeys", which counts each line change as another journey. The Apr-2023 OD seed (76.1 M/month ≈ 2.5 M/day) is on the same gate basis. The matrix therefore counts metro *journeys* (one per gate entry), which is what an OD matrix needs.

## 3. Method

**Stop matching.** Ticket stop names are normalised (abbreviations, "Xing", "Metro Station" and so on). They are matched to GTFS stops served by the ticket's own route (exact, then fuzzy), and only then to stops anywhere. **88.1 %** of tickets get both ends placed. The rest are treated as missing at random within their route and time band, so they still count towards the totals.

**Scaling the bus sample.** Each day type gets a control total *C*. The weekday *C* is 4.63 M boardings: the annual average ×1.17, which is the weekday-to-average ratio in the ticket data. The sample is then expanded with a weight for every route *r* and band *b*:

- demand<sub>rb</sub> ∝ ŝ<sub>rb</sub><sup>1−λr</sup> · (ρ<sub>b</sub> V<sub>rb</sub>)<sup>λr</sup>. Here ŝ is the gamma–Poisson-shrunk ticket count, V is scheduled stop-visits from GTFS, and ρ<sub>b</sub> is the band's average tickets per stop-visit.
- The time-of-day profile is tilted towards supply with strength λt, in the same form.
- Weights are capped at 8× the mean and renormalised so the expanded total equals *C*.

With λ = 0 this reduces to one global factor (about 45 per sampled passenger). The central run uses λr = 0.5 and λt = 0.25. The Monte Carlo draws λr ∈ [0.25, 0.75] and λt ∈ [0, 0.5].

*Why:* the sample is only about 2.2 % of all bus riders. AM-peak tickets per scheduled bus trip are 4.4× the midday figure, and free-ticket riders are absent. Coverage very likely varies by route and hour, but the data cannot say by how much, so it is carried as a bounded, explicit uncertainty rather than ignored. *Assumption:* riders missing from the sample (free tickets, paper tickets) travel like sampled riders on the same route and in the same hour.

**Sparse cells.** About 13,000 of the 99,000 possible res-7 zone pairs contain a sampled ticket. Each cell is blended with a gravity fit (origin factor × destination factor × binned distance decay): estimate = n/(n+3) × direct + 3/(n+3) × gravity, renormalised to the band total. **12 % of weekday bus-only trips (15 % in the AM peak, 18 % at midday) sit in cells with no sampled ticket.** Those cells are flagged (`raw_bus_ticket_pax = 0`) and get much wider simulated ranges. Cells below 1 trip/day are not written to the tables.

**Metro.** For each day type and band, the Apr-2023 OD is fitted by IPF to that band's station entries and exits (exits rescaled ×0.94 to equal entries). Stations opened after 2023 get a gravity seed.

**Combining bus and metro.** Bus legs ending (or starting) within 500 m of a station are candidate access (or egress) legs. Their continuation share *ψ* is solved so that bus access makes up a set share of metro entries: 15 % central, 8–25 % range, capped at 60 % per station. The central value is consistent with surveys in which most metro riders walk or cycle to the station. Each metro journey is then split into metro-only, bus→metro, metro→bus and bus→metro→bus, and the matching bus legs are removed from the bus-only matrix, so nothing is counted twice. **This split is inferred, not observed:** nothing links a bus ticket to a metro tap.

**Uncertainty.** There are 100 weekday and 40 Saturday and Sunday replicates. Each draws jointly: the control total (σ 8 %), route coverage (lognormal σ 0.25), λr, λt, per-cell sampling noise (over-dispersed), gravity noise in unsampled cells, metro-seed noise (σ 0.25, then refitted) and the bus-access share. Ranges are the 10th–90th percentiles. They are stored for the top 25,000 pairs per band and mode, which carry 98 % of AM-peak trips.

**Why res-7 zones.** H3 hexagons are uniform and need no boundary file. In a split-half test (even vs odd weekdays), 99.5 % of all-day bus flow sits in res-7 cells seen in both halves, against 96.4 % at res-8. At midday the figures are 96.7 % and 84.2 %. Going finer adds noise faster than detail.

## 4. Checks

| Check | Result |
|---|---|
| Bus OD total = ridership control, per day type | Equal by construction (4.63 M weekday, 3.62 M Sat, 2.22 M Sun) |
| Metro OD = gate counts | Station row sums equal entries (residual ≈ 0); total 3.31 M weekday |
| Metro structure vs the 2023 matrix | Station-pair log correlation 0.96; attraction correlation 0.98 |
| Reproducibility of main bus flows | Top-500 flows correlate 0.99 between even and odd weekdays (res-7) |
| Bus alightings near stations vs metro entries (not forced by the model) | Log correlation 0.32 over 184 stations: weak but positive |
| Sensitivity to scaling assumptions | AM-peak share of bus legs ranges 35 % → 20 % across λ settings; 83–100 % overlap in the 200 largest pairs |
| Automated tests (`tests/`) | 12 checks: totals, mode split, band totals, interval ordering, zone file |

Totals match the controls by design. The independent evidence is the reproducibility, structure and sensitivity results.

## 5. Where we are least sure

1. **Sample coverage by route, area and hour**, and the missing free tickets. The AM-peak share moves by about ±8 points across plausible assumptions.
2. **Bus share of metro access** (8–25 %) is assumed; nothing in the data pins it down.
3. **Bus-to-bus transfers** cannot be linked, so bus-only counts are legs and overstate journeys by the (unknown) transfer rate.
4. **Unsampled cells** (12 % of bus-only trips) are imputed from a gravity model. The 08–10 Rajouri Garden → Nehru Place bus cell is one of them.
5. **The metro OD seed is from 2023** and the gate counts from Oct 2024; both are scaled to 2026 with a single network growth factor.
6. **Sub-band windows** such as 08–10 come from the 08–11 band scaled by the hourly profile, not a separate estimate.

## 6. Worked example (weekday 08:00–10:00)

From the zone containing Rajouri Garden to the zone containing Nehru Place, the central estimates (10–90 % range) are:

- metro only: about 155 (120–178)
- bus + metro: about 36 (25–48)
- bus only: about 4 (1–13; imputed, no sampled ticket)
- all modes: about 199 (167–219)

The reverse direction carries about 45 (37–52).

## 7. Reproducing

```
pip install -r requirements.txt
python scripts/prepare_data.py --download-bus   # extracts the raw zips placed in data/raw
python run_pipeline.py                         # about 4 minutes
python -m pytest -q tests
```
