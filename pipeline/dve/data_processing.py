"""
Section 3.1 + 3.2 — Data processing and individual SES inference.

Implements:
    * quality filtering of raw mobile-phone pings
    * DBSCAN stay-point detection (Ester et al., 1996)
    * OD-pair (trip) construction
    * Random-forest travel-mode classifier trained on Geolife
    * route reconstruction via an injectable routing API (e.g. Amap)
    * home location inference (nighttime dominance rule)
    * income-quartile assignment from xiaoqu housing prices
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .config import DataProcessingConfig
from .utils import haversine_m


# ---------------------------------------------------------------------------
# 3.1.1  Quality filters
# ---------------------------------------------------------------------------
def _filter_users(pings: pd.DataFrame, cfg: DataProcessingConfig) -> pd.DataFrame:
    """Apply the two quality filters described in Section 3.1.1."""
    counts = pings.groupby("user_id").size()
    keep_by_count = counts[counts >= cfg.min_pings_per_user].index

    pings = pings[pings["user_id"].isin(keep_by_count)].copy()
    pings["date"] = pd.to_datetime(pings["timestamp"]).dt.date

    # Longest streak of *consecutive* active days per user.
    def longest_streak(dates: Iterable) -> int:
        d = sorted(set(dates))
        if not d:
            return 0
        best = cur = 1
        for i in range(1, len(d)):
            cur = cur + 1 if (d[i] - d[i - 1]).days == 1 else 1
            best = max(best, cur)
        return best

    streak = pings.groupby("user_id")["date"].apply(longest_streak)
    keep_by_streak = streak[streak >= cfg.min_active_days].index
    return pings[pings["user_id"].isin(keep_by_streak)].drop(columns="date")


# ---------------------------------------------------------------------------
# 3.1.1  Stay-point detection (DBSCAN)
# ---------------------------------------------------------------------------
def _detect_stays_dbscan(user_pings: pd.DataFrame,
                         cfg: DataProcessingConfig) -> pd.DataFrame:
    """Cluster one user's pings into stay points via DBSCAN.

    Notes
    -----
    DBSCAN is run in radian space on (lat, lon) with the haversine metric,
    so `eps` is expressed as eps_m / Earth_radius.
    """
    if user_pings.empty:
        return pd.DataFrame(columns=["stay_id", "user_id",
                                     "lat", "lon", "t_start", "t_end"])

    coords = np.radians(user_pings[["lat", "lon"]].to_numpy())
    eps_rad = cfg.dbscan_eps_m / 6_371_000.0
    labels = DBSCAN(eps=eps_rad, min_samples=2,
                    metric="haversine").fit_predict(coords)

    user_pings = user_pings.assign(cluster=labels).sort_values("timestamp")
    stays: List[dict] = []
    for cid, grp in user_pings.groupby("cluster"):
        if cid == -1:                       # noise — not a stay
            continue
        t0, t1 = grp["timestamp"].min(), grp["timestamp"].max()
        dwell_min = (t1 - t0).total_seconds() / 60.0
        if dwell_min < cfg.dbscan_min_dwell_min:
            continue
        stays.append({
            "stay_id": f"{grp['user_id'].iloc[0]}_{cid}",
            "user_id": grp["user_id"].iloc[0],
            "lat": grp["lat"].mean(),
            "lon": grp["lon"].mean(),
            "t_start": t0,
            "t_end": t1,
        })
    return pd.DataFrame(stays).sort_values("t_start")


# ---------------------------------------------------------------------------
# 3.1.1  Trip construction
# ---------------------------------------------------------------------------
def _trips_from_stays(stays: pd.DataFrame) -> pd.DataFrame:
    """Consecutive stays → OD pairs (one trip per row)."""
    trips: List[dict] = []
    for uid, grp in stays.groupby("user_id"):
        grp = grp.sort_values("t_start").reset_index(drop=True)
        for i in range(len(grp) - 1):
            o, d = grp.iloc[i], grp.iloc[i + 1]
            trips.append({
                "trip_id": f"{uid}_{i}",
                "user_id": uid,
                "o_lat": o["lat"], "o_lon": o["lon"],
                "d_lat": d["lat"], "d_lon": d["lon"],
                "t_depart": o["t_end"],
                "t_arrive": d["t_start"],
            })
    return pd.DataFrame(trips)


# ---------------------------------------------------------------------------
# 3.1.1  Travel-mode classifier (Random Forest on Geolife)
# ---------------------------------------------------------------------------
def _train_mode_classifier(geolife_df: pd.DataFrame
                           ) -> Tuple[RandomForestClassifier, List[str]]:
    """Random forest on Geolife (Zheng et al., 2009).

    Expected columns in `geolife_df`:
        duration_s, mean_speed, max_speed, stop_density,
        origin_to_transit_m, dest_to_transit_m, mode
    """
    features = ["duration_s", "mean_speed", "max_speed",
                "stop_density", "origin_to_transit_m", "dest_to_transit_m"]
    X, y = geolife_df[features], geolife_df["mode"]

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.1765, random_state=42, stratify=y_tmp)  # 15/85

    clf = RandomForestClassifier(
        n_estimators=300, max_depth=None,
        class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    print(f"[mode-classifier] val acc = {clf.score(X_val, y_val):.3f}   "
          f"test acc = {clf.score(X_test, y_test):.3f}")
    return clf, features


# ---------------------------------------------------------------------------
# 3.2  Home location + income quartile
# ---------------------------------------------------------------------------
def _infer_home_and_income(pings: pd.DataFrame,
                           housing_price: pd.DataFrame,
                           cfg: DataProcessingConfig) -> pd.DataFrame:
    """Home = most-visited xiaoqu during 22:00–06:00 (>70% dominance rule).

    Parameters
    ----------
    housing_price : DataFrame [xiaoqu_id, lat, lon, price_per_m2]
    """
    pings = pings.copy()
    pings["hour"] = pd.to_datetime(pings["timestamp"]).dt.hour
    night = pings[(pings["hour"] >= cfg.night_start_hour) |
                  (pings["hour"] < cfg.night_end_hour)]

    def _nearest_xiaoqu(row):
        d = haversine_m(row["lat"], row["lon"],
                        housing_price["lat"].values,
                        housing_price["lon"].values)
        return housing_price["xiaoqu_id"].iloc[int(np.argmin(d))]

    night = night.assign(xiaoqu_id=night.apply(_nearest_xiaoqu, axis=1))

    home_rows: List[dict] = []
    for uid, grp in night.groupby("user_id"):
        counts = grp["xiaoqu_id"].value_counts(normalize=True)
        top_x, share = counts.index[0], counts.iloc[0]
        if share < cfg.home_dominance_threshold:
            continue                           # irregular pattern → drop
        home_rows.append({"user_id": uid, "home_xiaoqu": top_x, "home_share": share})

    homes = pd.DataFrame(home_rows).merge(
        housing_price[["xiaoqu_id", "price_per_m2"]],
        left_on="home_xiaoqu", right_on="xiaoqu_id", how="left")

    homes["income_group"] = pd.qcut(
        homes["price_per_m2"], q=4,
        labels=["low", "lower_mid", "upper_mid", "high"])
    return homes.drop(columns="xiaoqu_id")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def data_processing(raw_pings: pd.DataFrame,
                    geolife_df: pd.DataFrame,
                    housing_price: pd.DataFrame,
                    route_api_fn: Callable,
                    cfg: Optional[DataProcessingConfig] = None
                    ) -> Dict[str, pd.DataFrame]:
    """End-to-end Section 3.1 + 3.2 pipeline.

    Parameters
    ----------
    raw_pings : DataFrame with columns [user_id, lat, lon, timestamp]
    geolife_df : labelled Geolife features + `mode` column for classifier
    housing_price : DataFrame [xiaoqu_id, lat, lon, price_per_m2]
    route_api_fn : callable(o_lat, o_lon, d_lat, d_lon, waypoints) → list of
        (segment_id, geometry, entry_time, duration_s).  Wraps the Amap API.
    cfg : optional DataProcessingConfig

    Returns
    -------
    dict with keys: 'pings', 'stays', 'trips', 'routes', 'homes'
    """
    cfg = cfg or DataProcessingConfig()

    # 1. Quality filters
    pings = _filter_users(raw_pings, cfg)

    # 2. Stay-point detection per user
    stays = pd.concat(
        [_detect_stays_dbscan(g, cfg) for _, g in pings.groupby("user_id")],
        ignore_index=True)

    # 3. Trip construction
    trips = _trips_from_stays(stays)

    # 4. Travel-mode classification
    clf, feat_cols = _train_mode_classifier(geolife_df)
    if set(feat_cols).issubset(trips.columns):
        trips["mode"] = clf.predict(trips[feat_cols])
    else:
        trips["mode"] = np.nan
        print("[data_processing] feature columns missing on trips; "
              "skipping mode prediction")

    # 5. Route reconstruction (walking + private car) via Amap.
    walk_or_car = trips[trips["mode"].isin(["active", "private"])]
    routes: List[dict] = []
    for _, t in walk_or_car.iterrows():
        segs = route_api_fn(t["o_lat"], t["o_lon"],
                            t["d_lat"], t["d_lon"], waypoints=None)
        for seg_id, geom, t_entry, dur_s in segs:
            routes.append({"trip_id": t["trip_id"], "user_id": t["user_id"],
                           "mode": t["mode"], "segment_id": seg_id,
                           "geometry": geom,
                           "t_entry": t_entry, "duration_s": dur_s})
    routes_df = pd.DataFrame(routes)

    # 6. Home & income inference (Section 3.2)
    homes = _infer_home_and_income(pings, housing_price, cfg)
    trips = trips.merge(homes[["user_id", "income_group"]],
                        on="user_id", how="left")

    return {"pings": pings, "stays": stays, "trips": trips,
            "routes": routes_df, "homes": homes}
