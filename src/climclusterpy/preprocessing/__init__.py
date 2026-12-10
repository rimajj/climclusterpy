"""
Preprocessing utilities: coordinate alignment, feature building, and region masking.

Public APIs:
- align_coords(ds, grid)
- build_features(ds, spec)
- mask_regions_by_koppen(data, registry, mask_kg_labels, ...)
- mask_regions_by_ecoregion(data, registry, mask_ecoregion_ids, shapefile_path, ...)
- compute_koppen_classification_from_data(data, registry, ...)
- save_masked_datasets(data, output_dir, ...)
"""

from .core import align_coords, build_features
from .region_masking import (
    compute_koppen_classification_from_data,
    mask_regions_by_assignment,
    mask_regions_by_ecoregion,
    mask_regions_by_koppen,
    save_masked_datasets,
)

__all__ = [
    "align_coords",
    "build_features",
    "compute_koppen_classification_from_data",
    "mask_regions_by_assignment",
    "mask_regions_by_ecoregion",
    "mask_regions_by_koppen",
    "save_masked_datasets",
]
