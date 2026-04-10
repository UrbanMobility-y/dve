"""
Section 3.3.1 — Road-scale vehicular exposure index (Eq. 1).

    VEI_Road^v(r, t) = Normalize( N_{v,t} / L_r )

One panel per vehicle type v ∈ {car, truck, bus}, so the three environmental
dimensions are kept separate (no single aggregated index).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def road_scale_vei(vehicle_routes: pd.DataFrame,
                   road_lengths: pd.DataFrame,
                   time_resolution_min: int = 1) -> pd.DataFrame:
    """Compute VEI_Road^v at `time_resolution_min` intervals for car/truck/bus.

    Parameters
    ----------
    vehicle_routes : DataFrame with columns
        [vehicle_type, segment_id, t_entry, duration_s]
        where vehicle_type ∈ {'car', 'truck', 'bus'}.
    road_lengths : DataFrame [segment_id, length_m].
    time_resolution_min : temporal bin width (default 1 min per paper).

    Returns
    -------
    DataFrame [vehicle_type, segment_id, t_bin, N_vt, length_m, density, vei_road]
    where vei_road ∈ [0, 1] is min-max normalised **per vehicle type** across
    the full space–time panel, as specified by Eq. (1).
    """
    df = vehicle_routes.copy()
    df["t_bin"] = pd.to_datetime(df["t_entry"]).dt.floor(f"{time_resolution_min}min")

    # N_{v,t} = count of vehicles of type v on segment r during bin t
    counts = (df.groupby(["vehicle_type", "segment_id", "t_bin"])
                .size().rename("N_vt").reset_index())

    counts = counts.merge(road_lengths, on="segment_id", how="left")
    counts["density"] = counts["N_vt"] / (counts["length_m"] / 1000.0)  # veh/km

    # Min-max normalisation per vehicle type (one scale per environmental dim.)
    lo = counts.groupby("vehicle_type")["density"].transform("min")
    hi = counts.groupby("vehicle_type")["density"].transform("max")
    denom = (hi - lo).replace(0, np.nan)
    counts["vei_road"] = ((counts["density"] - lo) / denom).fillna(0.0)

    return counts.reset_index(drop=True)
