"""Basic sanity tests for the dve package (pytest-compatible)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dve import (
    road_scale_vei,
    trip_scale_vei,
    exposure_inequality_index,
)


def _fake_panel(seed: int = 0):
    rng = np.random.default_rng(seed)
    segments = [f"s{i}" for i in range(10)]
    times = pd.date_range("2023-06-01 07:00", "2023-06-01 08:00", freq="1min")
    routes = pd.DataFrame({
        "vehicle_type": rng.choice(["car", "truck", "bus"], size=1000),
        "segment_id": rng.choice(segments, size=1000),
        "t_entry": rng.choice(times, size=1000),
        "duration_s": rng.integers(20, 120, size=1000),
    })
    lengths = pd.DataFrame(
        {"segment_id": segments, "length_m": rng.uniform(80, 400, size=10)})
    return routes, lengths, segments, times, rng


def test_road_scale_vei_range_and_columns():
    routes, lengths, *_ = _fake_panel()
    vei = road_scale_vei(routes, lengths)

    expected = {"vehicle_type", "segment_id", "t_bin",
                "N_vt", "length_m", "density", "vei_road"}
    assert expected.issubset(vei.columns)

    # Min-max per vehicle type → values in [0, 1].
    assert vei["vei_road"].between(0.0, 1.0).all()

    # Each vehicle type should hit both endpoints (somewhere).
    for vt, grp in vei.groupby("vehicle_type"):
        assert grp["vei_road"].min() == 0.0
        assert grp["vei_road"].max() == 1.0


def test_trip_scale_vei_weighted_mean():
    routes, lengths, segments, times, rng = _fake_panel()
    vei_road = road_scale_vei(routes, lengths)

    walk = pd.DataFrame([
        {"trip_id": "t0", "user_id": "u0",
         "segment_id": rng.choice(segments),
         "t_entry": rng.choice(times),
         "duration_s": int(rng.integers(30, 200))}
        for _ in range(5)
    ])
    trip_vei = trip_scale_vei(walk, vei_road)

    assert {"trip_id", "vehicle_type", "vei_trip"}.issubset(trip_vei.columns)
    assert trip_vei["vei_trip"].between(0.0, 1.0).all()


def test_exposure_inequality_index_bounds():
    # Construct a pathological trip_vei where ALL exposure sits in one group
    # → EII must equal 1.
    trip_vei = pd.DataFrame({
        "trip_id": ["t0", "t1", "t2", "t3"],
        "vehicle_type": ["car"] * 4,
        "vei_trip": [1.0, 0.0, 0.0, 0.0],
    })
    trips = pd.DataFrame({
        "trip_id": ["t0", "t1", "t2", "t3"],
        "income_group": ["low", "lower_mid", "upper_mid", "high"],
        "dest_category": ["park"] * 4,
    })
    eii = exposure_inequality_index(trip_vei, trips, "park")
    assert abs(eii["car"] - 1.0) < 1e-9

    # Perfectly equal → EII ≈ 0.
    trip_vei_eq = trip_vei.assign(vei_trip=[0.5, 0.5, 0.5, 0.5])
    eii_eq = exposure_inequality_index(trip_vei_eq, trips, "park")
    assert abs(eii_eq["car"]) < 1e-9
