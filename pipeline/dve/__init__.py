"""
dve — Dynamic Vehicular Exposure and the 15-Minute City
=======================================================

Reference implementation of the methodology described in Section 3 of the
paper. Each sub-module corresponds to a sub-section of the methods:

    dve.data_processing   →  Section 3.1 + 3.2
    dve.road_scale        →  Section 3.3.1   (Eq. 1)
    dve.location_scale    →  Section 3.3.2   (Eq. 2)
    dve.trip_scale        →  Section 3.3.3   (Eq. 3 + Eq. 4)
    dve.access_gap        →  Section 3.4     (Eq. 5)
"""

from .config import DataProcessingConfig, AccessGapConfig
from .data_processing import data_processing
from .road_scale import road_scale_vei
from .location_scale import location_scale_vei
from .trip_scale import trip_scale_vei, exposure_inequality_index
from .access_gap import access_gap_15min

__version__ = "0.1.0"

__all__ = [
    "DataProcessingConfig",
    "AccessGapConfig",
    "data_processing",
    "road_scale_vei",
    "location_scale_vei",
    "trip_scale_vei",
    "exposure_inequality_index",
    "access_gap_15min",
]
