"""Geospatial validation, pair alignment, normalization, tiling, and manifests."""

from ml.preprocessing.alignment import AlignmentConfig, AlignmentReport, align_image_pair
from ml.preprocessing.exceptions import (
    GeospatialValidationError,
    NormalizationError,
    PairAlignmentError,
    PreprocessingError,
    TilingError,
)
from ml.preprocessing.manifests import (
    ManifestEntry,
    read_manifest,
    verify_no_split_leakage,
    write_manifest,
)
from ml.preprocessing.normalization import (
    LEVIR_RGB_NORMALIZATION,
    OSCD_S2_NORMALIZATION,
    NormalizationConfig,
    normalize_array,
    normalize_pair,
)
from ml.preprocessing.tiling import (
    DEFAULT_OVERLAP,
    DEFAULT_TILE_SIZE,
    TileSpec,
    compute_tile_grid,
    tile_aligned_pair,
)
from ml.preprocessing.validators import (
    RasterMetadata,
    ValidationLimits,
    ensure_safe_path,
    validate_client_filename,
    validate_geotiff,
)

__all__ = [
    "AlignmentConfig",
    "AlignmentReport",
    "DEFAULT_OVERLAP",
    "DEFAULT_TILE_SIZE",
    "GeospatialValidationError",
    "LEVIR_RGB_NORMALIZATION",
    "ManifestEntry",
    "NormalizationConfig",
    "NormalizationError",
    "OSCD_S2_NORMALIZATION",
    "PairAlignmentError",
    "PreprocessingError",
    "RasterMetadata",
    "TileSpec",
    "TilingError",
    "ValidationLimits",
    "align_image_pair",
    "compute_tile_grid",
    "ensure_safe_path",
    "normalize_array",
    "normalize_pair",
    "read_manifest",
    "tile_aligned_pair",
    "validate_client_filename",
    "validate_geotiff",
    "verify_no_split_leakage",
    "write_manifest",
]
