"""
End-to-end demo for the `dve` package.
======================================

This script builds a self-contained synthetic case study that exercises
**every** public function in the package:

    road_scale_vei            →  Section 3.3.1  (Eq. 1)
    location_scale_vei        →  Section 3.3.2  (Eq. 2)
    trip_scale_vei            →  Section 3.3.3  (Eq. 3)
    exposure_inequality_index →  Section 3.3.3  (Eq. 4)
    access_gap_15min          →  Section 3.4    (Eq. 5)

The synthetic scene is a 10 × 10 grid of intersections in central Beijing
(~120 m spacing → a walkable ~1 km × 1 km neighbourhood), on top of which
we simulate one weekday morning of car / truck / bus traffic and a sample
of walking trips to POIs. All coordinates are real lat/lon so the pipeline
can be sanity-checked in any GIS viewer.

Run from the project root:

    python -m examples.demo

The script prints intermediate outputs and writes four tidy CSVs into
`./demo_output/` so you can inspect the results offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point

from dve import (
    AccessGapConfig,
    access_gap_15min,
    exposure_inequality_index,
    location_scale_vei,
    road_scale_vei,
    trip_scale_vei,
)


# ---------------------------------------------------------------------------
# 0. Scene parameters
# ---------------------------------------------------------------------------
GRID_N = 10                                    # 10 × 10 intersections
CELL_M = 120.0                                 # ~120 m between nodes
ORIGIN_LAT, ORIGIN_LON = 39.9150, 116.4050     # central Beijing (Wangfujing)
WALK_SPEED = 1.25                              # m/s  (≈ 4.5 km/h)
RANDOM_SEED = 42

# Projected CRS for metric buffering (Beijing local UTM zone 50N).
PROJECTED_CRS = "EPSG:32650"
GEOGRAPHIC_CRS = "EPSG:4326"

OUTPUT_DIR = Path("demo_output")
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Build a synthetic grid road network
# ---------------------------------------------------------------------------
def build_grid_network(rng: np.random.Generator) -> Tuple[
        nx.MultiDiGraph, pd.DataFrame, gpd.GeoDataFrame]:
    """Construct a 10×10 grid as a NetworkX graph + tabular segment table."""
    dlat = CELL_M / 111_320.0
    dlon = CELL_M / (111_320.0 * np.cos(np.radians(ORIGIN_LAT)))

    G = nx.MultiDiGraph()
    nodes = {}
    for i in range(GRID_N):
        for j in range(GRID_N):
            node_id = f"n_{i}_{j}"
            lat = ORIGIN_LAT + i * dlat
            lon = ORIGIN_LON + j * dlon
            nodes[(i, j)] = node_id
            G.add_node(node_id, lat=lat, lon=lon)

    segments: List[dict] = []
    geoms: List[LineString] = []
    seg_counter = 0

    def add_edge(u_ij, v_ij):
        nonlocal seg_counter
        u, v = nodes[u_ij], nodes[v_ij]
        length = float(CELL_M * (0.9 + 0.2 * rng.random()))
        seg_id = f"seg_{seg_counter:04d}"
        seg_counter += 1
        travel_s = length / WALK_SPEED
        G.add_edge(u, v, segment_id=seg_id, length_m=length, travel_s=travel_s)
        G.add_edge(v, u, segment_id=seg_id, length_m=length, travel_s=travel_s)
        geoms.append(LineString([
            (G.nodes[u]["lon"], G.nodes[u]["lat"]),
            (G.nodes[v]["lon"], G.nodes[v]["lat"]),
        ]))
        segments.append({"segment_id": seg_id, "length_m": length})

    for i in range(GRID_N):
        for j in range(GRID_N):
            if j + 1 < GRID_N:
                add_edge((i, j), (i, j + 1))   # horizontal
            if i + 1 < GRID_N:
                add_edge((i, j), (i + 1, j))   # vertical

    road_lengths = pd.DataFrame(segments)
    road_network = gpd.GeoDataFrame(
        road_lengths.assign(geometry=geoms), crs=GEOGRAPHIC_CRS
    ).to_crs(PROJECTED_CRS)

    return G, road_lengths, road_network


# ---------------------------------------------------------------------------
# 2. Synthetic vehicle route panel
# ---------------------------------------------------------------------------
def simulate_vehicle_routes(segments: List[str],
                            rng: np.random.Generator) -> pd.DataFrame:
    """Simulate one weekday morning of car / truck / bus flows."""
    times = pd.date_range("2023-06-01 07:00", "2023-06-01 10:00", freq="1min")
    rows: List[dict] = []

    # Trucks concentrate on a handful of "freight corridors" (every 7th segment).
    truck_corridors = [s for k, s in enumerate(segments) if k % 7 == 0]
    # Buses run along ~20% of the grid as fixed lines.
    bus_lines = rng.choice(segments, size=max(1, len(segments) // 5), replace=False)

    # Cars — background flow across all segments.
    for _ in range(8000):
        rows.append({
            "vehicle_type": "car",
            "segment_id": rng.choice(segments),
            "t_entry": rng.choice(times),
            "duration_s": int(rng.integers(15, 90)),
        })

    # Trucks — biased toward freight corridors.
    for _ in range(1200):
        seg = (rng.choice(truck_corridors)
               if rng.random() < 0.8 else rng.choice(segments))
        rows.append({
            "vehicle_type": "truck",
            "segment_id": seg,
            "t_entry": rng.choice(times),
            "duration_s": int(rng.integers(20, 120)),
        })

    # Buses — scheduled headway ≈ 7 min on the selected lines.
    bus_times = pd.date_range("2023-06-01 07:00", "2023-06-01 10:00", freq="7min")
    for seg in bus_lines:
        for t in bus_times:
            rows.append({
                "vehicle_type": "bus",
                "segment_id": seg,
                "t_entry": t,
                "duration_s": 45,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Synthetic POIs, homes, and walking trips
# ---------------------------------------------------------------------------
def sample_pois(G: nx.MultiDiGraph,
                rng: np.random.Generator,
                n: int = 40) -> gpd.GeoDataFrame:
    """Scatter POIs at random grid nodes across four categories."""
    categories = ["park", "supermarket", "clinic", "school"]
    node_ids = list(G.nodes)
    chosen = rng.choice(node_ids, size=n, replace=False)

    rows = []
    for k, nid in enumerate(chosen):
        lat, lon = G.nodes[nid]["lat"], G.nodes[nid]["lon"]
        rows.append({
            "poi_id": f"poi_{k:03d}",
            "category": categories[k % 4],
            "poi_node": nid,
            "geometry": Point(lon, lat),
        })
    return (gpd.GeoDataFrame(rows, crs=GEOGRAPHIC_CRS)
              .to_crs(PROJECTED_CRS))


def sample_homes(G: nx.MultiDiGraph,
                 rng: np.random.Generator,
                 n: int = 30) -> pd.DataFrame:
    """Sample home locations and assign income quartiles."""
    node_ids = list(G.nodes)
    chosen = rng.choice(node_ids, size=n, replace=False)
    income = rng.choice(
        ["low", "lower_mid", "upper_mid", "high"], size=n)
    return pd.DataFrame({
        "user_id": [f"u_{k:03d}" for k in range(n)],
        "origin_node": chosen,
        "income_group": income,
    })


def simulate_walking_trips(homes: pd.DataFrame,
                           pois: gpd.GeoDataFrame,
                           G: nx.MultiDiGraph,
                           rng: np.random.Generator) -> Tuple[
                                pd.DataFrame, pd.DataFrame]:
    """For each home, route one walking trip to a randomly chosen POI."""
    walk_rows: List[dict] = []
    meta_rows: List[dict] = []
    start_time = pd.Timestamp("2023-06-01 08:00")

    for _, home in homes.iterrows():
        poi = pois.sample(n=1, random_state=int(rng.integers(0, 10_000))).iloc[0]
        try:
            path = nx.shortest_path(
                G, home["origin_node"], poi["poi_node"], weight="travel_s")
        except nx.NetworkXNoPath:
            continue

        t_entry = start_time + pd.Timedelta(minutes=int(rng.integers(0, 120)))
        trip_id = f"trip_{home['user_id']}"

        for u, v in zip(path[:-1], path[1:]):
            edata = G.get_edge_data(u, v)[0]
            dur = float(edata["travel_s"])
            walk_rows.append({
                "trip_id": trip_id,
                "user_id": home["user_id"],
                "segment_id": edata["segment_id"],
                "t_entry": t_entry,
                "duration_s": dur,
            })
            t_entry = t_entry + pd.Timedelta(seconds=dur)

        meta_rows.append({
            "trip_id": trip_id,
            "user_id": home["user_id"],
            "income_group": home["income_group"],
            "dest_category": poi["category"],
        })

    return pd.DataFrame(walk_rows), pd.DataFrame(meta_rows)


# ---------------------------------------------------------------------------
# 4. Pretty-print helper
# ---------------------------------------------------------------------------
def _hr(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# 5. Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    _hr("1.  Build synthetic 10×10 Beijing grid network")
    G, road_lengths, road_network = build_grid_network(rng)
    print(f"nodes     : {G.number_of_nodes()}")
    print(f"edges     : {G.number_of_edges()}   "
          f"(directed; {len(road_lengths)} undirected segments)")
    print(f"mean L_r  : {road_lengths['length_m'].mean():.1f} m")

    _hr("2.  Simulate car / truck / bus traffic panel")
    vehicle_routes = simulate_vehicle_routes(
        road_lengths["segment_id"].tolist(), rng)
    print(vehicle_routes.groupby("vehicle_type").size()
          .rename("n_observations").to_string())

    _hr("3.  Road-scale VEI   (Eq. 1)")
    vei_road = road_scale_vei(vehicle_routes, road_lengths,
                              time_resolution_min=1)
    summary = (vei_road.groupby("vehicle_type")["vei_road"]
                       .agg(["mean", "std", "min", "max"])
                       .round(3))
    print(summary.to_string())
    vei_road.to_csv(OUTPUT_DIR / "vei_road.csv", index=False)

    # NOTE on the next two calls:
    # `road_scale_vei` returns a panel that already carries `length_m`
    # (copied over from `road_lengths`). Both `location_scale_vei` and
    # `trip_scale_vei` do an inner merge on `segment_id` against frames
    # that *also* carry `length_m` (the spatial road_network / walking
    # route table). Without stripping the redundant column, pandas
    # suffixes the collision as `length_m_x` / `length_m_y` and the
    # downstream lookup raises `KeyError: 'length_m'`.
    #
    # We therefore pass a slimmed-down copy of `vei_road` into both
    # functions. This keeps the fix local to the demo without touching
    # the package source.
    vei_road_slim = vei_road[
        ["segment_id", "vehicle_type", "t_bin", "vei_road"]
    ].copy()

    _hr("4.  Location-scale VEI   (Eq. 2)")
    pois = sample_pois(G, rng, n=40)
    print(f"sampled {len(pois)} POIs across "
          f"{pois['category'].nunique()} categories")
    vei_location = location_scale_vei(
        vei_road_slim, pois, road_network, buffer_m=200.0)
    loc_summary = (vei_location.merge(pois[["poi_id", "category"]], on="poi_id")
                               .groupby(["category", "vehicle_type"])["vei_location"]
                               .mean().round(3).unstack())
    print("mean VEI_Location by category × vehicle type:")
    print(loc_summary.to_string())
    vei_location.to_csv(OUTPUT_DIR / "vei_location.csv", index=False)

    _hr("5.  Walking trips → trip-scale VEI   (Eq. 3)")
    homes = sample_homes(G, rng, n=30)
    walking_routes, trips_meta = simulate_walking_trips(homes, pois, G, rng)
    print(f"generated {trips_meta.shape[0]} walking trips "
          f"({len(walking_routes)} segment-visits in total)")

    trip_vei = trip_scale_vei(walking_routes, vei_road_slim)
    trip_summary = (trip_vei.groupby("vehicle_type")["vei_trip"]
                            .agg(["mean", "std", "min", "max"])
                            .round(3))
    print(trip_summary.to_string())
    trip_vei.to_csv(OUTPUT_DIR / "vei_trip.csv", index=False)

    _hr("6.  Exposure Inequality Index (EII)   (Eq. 4)")
    for cat in ["park", "supermarket", "clinic", "school"]:
        eii = exposure_inequality_index(trip_vei, trips_meta, cat)
        pretty = ", ".join(f"{k}: {v:.3f}" for k, v in sorted(eii.items()))
        print(f"  {cat:<12s} → {pretty}")

    _hr("7.  Access gap in the 15-minute city   (Eq. 5)")
    cfg = AccessGapConfig(
        time_budget_min=15.0,
        walking_speed_m_s=WALK_SPEED,
        sigma_grid=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        peak_windows=[("07:00", "09:00")],
    )
    gap = access_gap_15min(
        G_full=G,
        homes=homes,
        pois=pd.DataFrame({
            "poi_id": pois["poi_id"],
            "category": pois["category"],
            "poi_node": pois["poi_node"],
        }),
        vei_road=vei_road,
        cfg=cfg,
    )

    curve = (gap.groupby(["vehicle_type", "sigma"])["access_gap"]
                .mean().round(3).unstack("sigma"))
    print("mean access gap by vehicle type × tolerance σ:")
    print(curve.to_string())

    equity = (gap[gap["sigma"] == 0.4]
              .groupby(["vehicle_type", "income_group"])["access_gap"]
              .mean().round(3).unstack())
    print("\naccess gap at σ = 0.4, by income quartile:")
    print(equity.to_string())
    gap.to_csv(OUTPUT_DIR / "access_gap.csv", index=False)

    _hr("Done")
    print(f"CSV outputs written to: {OUTPUT_DIR.resolve()}")
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f"  • {f.name}")


if __name__ == "__main__":
    main()