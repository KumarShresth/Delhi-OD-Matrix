# Raw data (not included in this repository)

The raw datasets are shared through the Delhi Transport Stack platform (https://delhi.transportstack.in) and are not redistributed here. Put these files in `data/raw/` using exactly these names, then run `python scripts/prepare_data.py`:

| File | Where to get it | Access |
|---|---|---|
| `October-Delhi.csv.zip` | Bus e-tickets, 1–31 Oct 2026. Public link in the problem brief; `prepare_data.py --download-bus` fetches it | Open |
| `delhi_buses_static_gtfs_v1.zip` | Transport Stack → "Delhi Buses: GTFS Static Data – DTC / DoT" | Open (registration) |
| `dmrc_static_gtfs_v1.zip` | Transport Stack → "Delhi Metro: Static Data – DMRC" | Open (registration) |
| `OD_Flow_Apr23.csv` | Transport Stack → "Delhi Metro: Monthly passenger count from Origin to Destination" | Approval-based |
| `stationwise_hourly_entry_exit_february_2024.xlsx` | Transport Stack → "Delhi Metro: Hourly Footfall data at metro stations" | Approval-based |

To keep the data elsewhere, set `OD_DATA=/path/to/folder`.
