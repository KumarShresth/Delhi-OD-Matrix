"""Consistency checks on the built outputs (run after run_pipeline.py)."""
import json, os
import numpy as np, pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
V = json.load(open(os.path.join(OUT, "validation_summary.json")))


@pytest.mark.parametrize("dt", ["WEEKDAY", "SAT", "SUN"])
def test_bus_total_matches_control(dt):
    assert V[f"{dt}_bus_legs_expanded"] == pytest.approx(V[f"{dt}_control_total"], rel=1e-6)


@pytest.mark.parametrize("dt", ["WEEKDAY", "SAT", "SUN"])
def test_metro_total_matches_gate_entries(dt):
    assert V[f"{dt}_metro_od_total"] == pytest.approx(V[f"{dt}_metro_gate_entries"], rel=1e-6)


def test_metro_rows_fit_station_entries():
    assert V["metro_station_row_fit_error_vs_entries"] < 1e-4


@pytest.mark.parametrize("dt", ["WEEKDAY", "SAT", "SUN"])
def test_mode_split_adds_up(dt):
    assert V[f"{dt}_bus_only"] + V[f"{dt}_metro_only"] + V[f"{dt}_bus_metro"] == pytest.approx(V[f"{dt}_total_journeys"], rel=1e-6)


def test_od_table_is_sane():
    t = pd.read_parquet(os.path.join(OUT, "od_res7_weekday.parquet"))
    assert (t.trips_per_day >= 0).all()
    q = t.dropna(subset=["p10", "p90"])
    assert (q.p10 <= q.p90 + 1e-6).all()
    big = q[q.trips_per_day > 500]
    inside = ((big.trips_per_day >= big.p10 * 0.8) & (big.trips_per_day <= big.p90 * 1.2)).mean()
    assert inside > 0.9, inside
    # band totals add up to the all-day total for every mode (cells < 1 trip/day are not written,
    # which drops a few % of the thinly spread bus+metro flow from the band tables)
    for m in ["bus", "metro", "bus_metro", "all"]:
        bands = t[(t["mode"] == m) & t.band.str.contains("_[0-9][0-9]_", regex=True)].trips_per_day.sum()
        allday = t[(t["mode"] == m) & (t.band == "ALL_DAY")].trips_per_day.sum()
        assert bands == pytest.approx(allday, rel=0.05)


def test_zones_geojson():
    g = json.load(open(os.path.join(OUT, "zones_res7.geojson")))
    z = pd.read_csv(os.path.join(OUT, "zones_res7.csv"))
    assert len(g["features"]) == len(z)
    assert z.name.is_unique
