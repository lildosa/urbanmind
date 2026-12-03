"""Typed exceptions for geospatial preprocessing."""


class PreprocessingError(Exception):
    """Base error with user-safe message and remediation hint."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class GeospatialValidationError(PreprocessingError):
    """Raised when an uploaded or input GeoTIFF fails security or spatial checks."""


class PairAlignmentError(PreprocessingError):
    """Raised when two images cannot be safely aligned or have insufficient overlap."""


class NormalizationError(PreprocessingError):
    """Raised when normalization configuration or array dimensions are invalid."""


class TilingError(PreprocessingError):
    """Raised when tiling parameters or raster windows are invalid."""
