"""
Section 3.3.2 — Location-scale vehicular exposure index (Eq. 2).

    VEI_Location^v(p, t) =  Σ_{r ∈ Θ(p)} VEI_Road^v(r, t) · L_r
                            ─────────────────────────────────────
                                      Σ_{r ∈ Θ(p)} L_r

where Θ(p) is the set of road segments within a 200 m buffer of amenity p
(Lee et al., 2013).
"""

from __future__ import annotations

import pandas as pd

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None


def location_scale_vei(vei_road: pd.DataFrame,
                       pois: "gpd.GeoDataFrame",
                       road_network: "gpd.GeoDataFrame",
                       buffer_m: float = 200.0) -> pd.DataFrame:
    """Length-weighted average of VEI_Road within `buffer_m` of each POI.

    Parameters
    ----------
    vei_road : output of `road_scale_vei`
               ([vehicle_type, segment_id, t_bin, vei_road, ...]).
    pois : GeoDataFrame [poi_id, category, geometry] in a projected CRS (metres).
    road_network : GeoDataFrame [segment_id, length_m, geometry] in the same CRS.
    buffer_m : buffer radius in metres (default 200 m).

    Returns
    -------
    DataFrame [poi_id, vehicle_type, t_bin, vei_location]
    """
    if gpd is None:
        raise ImportError("geopandas is required for location_scale_vei")

    # 1. Spatial join: POI buffers × road segments (static, done once).
    buffered = pois.copy()
    buffered["geometry"] = buffered.geometry.buffer(buffer_m)
    joined = gpd.sjoin(road_network, buffered[["poi_id", "geometry"]],
                       predicate="intersects", how="inner")
    joined = joined[["poi_id", "segment_id", "length_m"]]

    # 2. Merge VEI panel and aggregate per (poi, vehicle_type, t_bin).
    #    Keep only the columns we need from vei_road to avoid `length_m`
    #    collisions (both frames carry segment length).
    vei_cols = ["segment_id", "vehicle_type", "t_bin", "vei_road"]
    merged = joined.merge(vei_road[vei_cols], on="segment_id", how="inner")
    merged["numerator"] = merged["vei_road"] * merged["length_m"]

    agg = (merged.groupby(["poi_id", "vehicle_type", "t_bin"])
                 .agg(num=("numerator", "sum"),
                      den=("length_m", "sum"))
                 .reset_index())
    agg["vei_location"] = agg["num"] / agg["den"]
    return agg.drop(columns=["num", "den"])
