# Delhi public-transit origin–destination matrix

**Transport Stack Hackathon 2026 · Problem 3 (Phase 2).** A city-wide OD matrix for Delhi's buses and metro, built from a ~2 % bus e-ticket sample and metro gate counts, with documented scaling and uncertainty ranges.

**Interactive map:** open [`app/index.html`](app/index.html) in a browser (works offline), or see the GitHub Pages link in the repo description. **Method:** [`docs/TECHNICAL_NOTE.md`](docs/TECHNICAL_NOTE.md) (PDF in `docs/`).

![Weekday flows by mode](figures/F1_flow_maps_by_mode.png)

## Headline results (typical weekday, Oct 2026)

| | Central | 10–90 % range |
|---|---|---|
| All public-transit trips | 6.95 M | 6.38 – 7.54 M |
| Bus only (legs) | 3.64 M | 3.07 – 4.23 M |
| Metro only | 2.40 M | 2.06 – 2.58 M |
| Bus + metro (inferred) | 0.92 M | 0.73 – 1.26 M |

## What it does
- **Zones:** 315 H3 res-7 hexagons (`outputs/zones_res7.geojson`), with readable names from the busiest stop or station in each.
- **Time:** five bands (05–08, 08–11, 11–16, 16–20, 20–05) plus all-day / peak / off-peak; weekday (Tue–Thu), Saturday, Sunday.
- **Bus scaling:** route × time-band expansion to official daily ridership. It blends the observed sample with GTFS scheduled supply to correct for uneven e-ticket coverage, and shrinks sparse cells towards a gravity model.
- **Metro:** the 2023 station OD is fitted (IPF) to hourly gate entries and exits.
- **Bus + metro:** bus legs ending or starting within 500 m of a station are linked to metro journeys, under a bounded assumption on how many metro riders arrive by bus.
- **Uncertainty:** Monte Carlo over the control total, coverage, scaling strength, sampling noise, metro seed and feeder share. Ranges are 10th–90th percentiles.

## Repository layout
```
app/          index.html (built, self-contained map) · template.html (source)
docs/         TECHNICAL_NOTE.md / .pdf
figures/      F1–F8 static figures for slides
outputs/      zones_res7.geojson/.csv, zones_res8.geojson
              od_res7_{weekday,sat,sun}.parquet   full OD tables
              od_matrix_weekday_allday_*.csv      315×315 square matrices
              od_res8_bus_legs.parquet            finer bus-leg matrix (point estimates)
              validation_summary.json, sensitivity_scaling.csv, example_*.csv
src/          s01 … s08 pipeline steps, common.py (paths, bands, constants), expansion.py
scripts/      prepare_data.py (extract / download raw data)
tests/        output consistency checks
data/raw/     raw inputs go here (not committed; see data/README.md)
```

## OD table columns
`day_type` · `band` · `mode` (`bus`, `metro`, `bus_metro`, `all`; detail: `bus_to_metro`, `metro_to_bus`, `bus_metro_bus`) · `origin_zone`, `destination_zone` (H3 ids) + names · `trips_per_day` (central) · `p10`, `p50`, `p90` · `raw_bus_ticket_pax` (sampled tickets behind the cell; 0 = imputed) · `interval_available`. Cells below 1 trip/day are omitted.

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# place the raw files in data/raw/ (see data/README.md), then:
python scripts/prepare_data.py --download-bus
python run_pipeline.py          # ~4 min; rebuilds outputs/, figures/, app/index.html
python -m pytest -q tests
```

## Limitations
Bus counts are legs (transfers cannot be linked). Bus + metro trips are inferred, not observed. 12 % of bus-only trips fall in imputed cells. Metro volumes are gate entries (one per journey); DMRC's published "passenger journeys" also count line changes, so they are about twice as large. Full discussion: section 5 of the technical note.

## License
Code: MIT. Derived data: subject to the Delhi Transport Stack terms.
