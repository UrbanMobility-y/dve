"""Configuration dataclasses for the dve pipeline."""

from dataclasses import dataclass, field
from typing import Sequence, Tuple


@dataclass
class DataProcessingConfig:
    """Parameters governing Section 3.1 (data cleaning & trip construction)."""
    min_pings_per_user: int = 300              # (1) quality filter
    min_active_days: int = 7                   # (2) consecutive-day filter
    dbscan_eps_m: float = 50.0                 # spatial radius for stay points
    dbscan_min_dwell_min: float = 5.0          # minimum dwell time
    night_start_hour: int = 22                 # 22:00 for home detection
    night_end_hour: int = 6                    # 06:00
    home_dominance_threshold: float = 0.70     # >70% of night pings at home


@dataclass
class AccessGapConfig:
    """Parameters governing Section 3.4 (access-gap simulation)."""
    time_budget_min: float = 15.0
    walking_speed_m_s: float = 1.25            # ≈ 4.5 km/h
    sigma_grid: Sequence[float] = field(
        default_factory=lambda: [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    peak_windows: Sequence[Tuple[str, str]] = field(
        default_factory=lambda: [("07:00", "09:00"), ("17:00", "19:00")])
