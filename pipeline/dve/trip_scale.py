"""
Section 3.3.3 — Individual trip-scale VEI (Eq. 3) and the exposure
inequality index EII (Eq. 4).

Eq. 3:
    VEI_Trip^v(j) =  Σ_{r ∈ Θ(j)} VEI_Road^v(r, t_{j,r}) · D_r
                     ───────────────────────────────────────────
                                 Σ_{r ∈ Θ(j)} D_r

Eq. 4:
    EII = 1 − (−1/log(4)) Σ_{i=1}^4 p_i log(p_i)
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Eq. (3)
# ---------------------------------------------------------------------------
def trip_scale_vei(walking_routes: pd.DataFrame,
                   vei_road: pd.DataFrame) -> pd.DataFrame:
    """VEI_Trip^v as the duration-weighted mean of VEI_Road^v along a path.

    Parameters
    ----------
    walking_routes : DataFrame [trip_id, user_id, segment_id, t_entry, duration_s]
                     (output of `data_processing` filtered to walking trips).
    vei_road : output of `road_scale_vei`.

    Returns
    -------
    DataFrame [trip_id, vehicle_type, vei_trip]
    """
    r = walking_routes.copy()
    r["t_bin"] = pd.to_datetime(r["t_entry"]).dt.floor("1min")

    vei_cols = ["segment_id", "vehicle_type", "t_bin", "vei_road"]
    joined = r.merge(vei_road[vei_cols], on=["segment_id", "t_bin"], how="left")
    joined["vei_road"] = joined["vei_road"].fillna(0.0)
    joined["num"] = joined["vei_road"] * joined["duration_s"]

    out = (joined.groupby(["trip_id", "vehicle_type"])
                 .agg(num=("num", "sum"),
                      den=("duration_s", "sum"))
                 .reset_index())
    out["vei_trip"] = out["num"] / out["den"]
    return out.drop(columns=["num", "den"])


# ---------------------------------------------------------------------------
# Eq. (4)
# ---------------------------------------------------------------------------
def exposure_inequality_index(trip_vei: pd.DataFrame,
                              trips: pd.DataFrame,
                              destination_category: str) -> Dict[str, float]:
    """Equation (4): 1 − normalised entropy across 4 income groups.

    Parameters
    ----------
    trip_vei : output of `trip_scale_vei` ([trip_id, vehicle_type, vei_trip]).
    trips : DataFrame with [trip_id, income_group, dest_category].
    destination_category : e.g. "park", "museum", "clinic".

    Returns
    -------
    {vehicle_type: EII}  with EII ∈ [0, 1]
    (0 = equitable across income groups; 1 = exposure concentrated in one).
    """
    df = trip_vei.merge(trips[["trip_id", "income_group", "dest_category"]],
                        on="trip_id", how="inner")
    df = df[df["dest_category"] == destination_category]

    results: Dict[str, float] = {}
    for vt, grp in df.groupby("vehicle_type"):
        group_mean = grp.groupby("income_group")["vei_trip"].mean()
        group_mean = group_mean.reindex(
            ["low", "lower_mid", "upper_mid", "high"], fill_value=0.0)

        total = group_mean.sum()
        if total == 0:
            results[vt] = 0.0
            continue
        p = (group_mean / total).to_numpy()
        nz = p[p > 0]                          # 0·log0 := 0
        entropy = -np.sum(nz * np.log(nz))
        results[vt] = float(1.0 - entropy / math.log(4))
    return results
