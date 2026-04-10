"""
Section 3.4 — Access gap in the 15-minute city (Eq. 5).

    AccessGap_σ(user) = (N_complete − N_constrained,σ) / N_complete

The perceived network is produced by removing every road segment whose
peak-hour VEI_Road^v exceeds the tolerance threshold σ ∈ [0, 1].
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None

from .config import AccessGapConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _prune_graph_by_sigma(G: "nx.Graph",
                          vei_road_peak: pd.DataFrame,
                          vehicle_type: str,
                          sigma: float) -> "nx.Graph":
    """Return a copy of G with all edges whose VEI_Road^v > sigma removed."""
    bad = set(vei_road_peak.loc[
        (vei_road_peak["vehicle_type"] == vehicle_type) &
        (vei_road_peak["vei_road"] > sigma), "segment_id"])

    H = G.copy()
    to_drop = [(u, v, k) for u, v, k, d in H.edges(keys=True, data=True)
               if d.get("segment_id") in bad]
    H.remove_edges_from(to_drop)
    return H


def _reachable_pois(G: "nx.Graph",
                    origin_node,
                    poi_node_map: Dict[str, object],
                    cutoff_s: float) -> int:
    """# of POIs whose snapped node is within `cutoff_s` travel seconds."""
    if origin_node not in G:
        return 0
    lengths = nx.single_source_dijkstra_path_length(
        G, origin_node, cutoff=cutoff_s, weight="travel_s")
    return sum(1 for n in poi_node_map.values() if n in lengths)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def access_gap_15min(G_full: "nx.Graph",
                     homes: pd.DataFrame,
                     pois: pd.DataFrame,
                     vei_road: pd.DataFrame,
                     cfg: Optional[AccessGapConfig] = None
                     ) -> pd.DataFrame:
    """Scenario-based simulation of the access gap (Eq. 5).

    Parameters
    ----------
    G_full : networkx MultiDiGraph of the walking network. Each edge must
             carry `segment_id`, `length_m`, and `travel_s = length_m / speed`.
    homes : DataFrame [user_id, origin_node, income_group].
    pois : DataFrame [poi_id, category, poi_node].
    vei_road : output of `road_scale_vei` (full panel).
    cfg : AccessGapConfig.

    Returns
    -------
    DataFrame [user_id, income_group, vehicle_type, sigma,
               n_complete, n_constrained, access_gap]
    """
    if nx is None:
        raise ImportError("networkx is required for access_gap_15min")
    cfg = cfg or AccessGapConfig()
    cutoff_s = cfg.time_budget_min * 60.0

    # Collapse VEI_Road to its peak-hour MAX per (segment, vehicle_type).
    # If a segment is blocked at any peak minute we treat it as blocked.
    df = vei_road.copy()
    df["hhmm"] = pd.to_datetime(df["t_bin"]).dt.strftime("%H:%M")
    peak_mask = np.zeros(len(df), dtype=bool)
    for start, end in cfg.peak_windows:
        peak_mask |= (df["hhmm"] >= start) & (df["hhmm"] < end)
    peak = (df[peak_mask]
            .groupby(["segment_id", "vehicle_type"])["vei_road"]
            .max().reset_index())

    poi_node_map = dict(zip(pois["poi_id"], pois["poi_node"]))

    rows: List[dict] = []
    for vt in ["car", "truck", "bus"]:
        # Baseline on the complete network (same for all σ).
        base_cache: Dict[object, int] = {}
        for _, home in homes.iterrows():
            if home["origin_node"] not in base_cache:
                base_cache[home["origin_node"]] = _reachable_pois(
                    G_full, home["origin_node"], poi_node_map, cutoff_s)

        for sigma in cfg.sigma_grid:
            H = _prune_graph_by_sigma(G_full, peak, vt, sigma)
            for _, home in homes.iterrows():
                n_full = base_cache[home["origin_node"]]
                n_cons = _reachable_pois(
                    H, home["origin_node"], poi_node_map, cutoff_s)
                gap = 0.0 if n_full == 0 else (n_full - n_cons) / n_full
                rows.append({
                    "user_id": home["user_id"],
                    "income_group": home["income_group"],
                    "vehicle_type": vt,
                    "sigma": sigma,
                    "n_complete": n_full,
                    "n_constrained": n_cons,
                    "access_gap": gap,
                })
    return pd.DataFrame(rows)
