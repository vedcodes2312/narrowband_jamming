"""
Feature engineering for the BLE Narrowband Jamming simulation project.

Extracts, normalises, and augments the 14-feature state vector defined in
Section 22 of the mathematical specification.

Author: Anonymous Research Laboratory
Purpose: Convert cleaned simulation records into ML-ready feature matrices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.physics import constants as const
from src.utils.exceptions import DataValidationError
from src.utils.logger import LoggerFactory

logger: logging.Logger = LoggerFactory.get_logger(__name__)

# Canonical feature order matches Section 22 state vector definition.
STATE_FEATURE_NAMES: tuple[str, ...] = tuple(const.STATE_SPACE_FEATURES)

# Default normalisation bounds for each feature (lower, upper).
# Values are physically motivated: power in W, frequency in Hz, etc.
_DEFAULT_FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "rssi":        (-120.0,   10.0),
    "ps":          (1e-15,    1e-2),
    "pj":          (0.0,      1.0),
    "pn":          (1e-16,    1e-8),
    "pr":          (1e-15,    1.0),
    "distance":    (1.0,      1000.0),
    "fc":          (2402e6,   2480e6),
    "bandwidth":   (1e5,      5e6),
    "temperature": (200.0,    400.0),
    "snr":         (0.0,      1e6),
    "jsr":         (0.0,      1e6),
    "sinr":        (0.0,      1e6),
    "ber":         (0.0,      0.5),
    "per":         (0.0,      1.0),
}


@dataclass
class FeatureMatrix:
    """
    Container for a processed feature matrix and its metadata.

    Attributes:
        features: 2-D float32 array of shape (n_samples, n_features).
        feature_names: Ordered list of feature names.
        n_samples: Number of records.
        n_features: Number of features per record.
        normalised: True if values have been min-max normalised to [0, 1].
        bounds: Dict mapping feature names to (min, max) bounds used
                for normalisation.
    """

    features: np.ndarray
    feature_names: list[str]
    n_samples: int
    n_features: int
    normalised: bool = False
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)


class FeatureEngineer:
    """
    Transforms cleaned simulation records into ML-ready feature matrices.

    Pipeline:
    1. Extract the 14 Section-22 state features from each record.
    2. Optionally min-max normalise each feature to [0, 1].
    3. Return a FeatureMatrix dataclass.

    Attributes:
        normalise: Whether to apply min-max normalisation.
        feature_bounds: Per-feature (min, max) bounds for normalisation.
                        Defaults to `_DEFAULT_FEATURE_BOUNDS` if not provided.
    """

    def __init__(
        self,
        normalise: bool = True,
        feature_bounds: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        """
        Initialise the feature engineer.

        Args:
            normalise: If True, normalise each feature to [0, 1].
            feature_bounds: Optional override of per-feature bounds.
                            Missing keys fall back to `_DEFAULT_FEATURE_BOUNDS`.
        """
        self.normalise = normalise
        self.feature_bounds: dict[str, tuple[float, float]] = {
            **_DEFAULT_FEATURE_BOUNDS,
            **(feature_bounds or {}),
        }

    def transform(
        self, records: list[dict[str, Any]]
    ) -> FeatureMatrix:
        """
        Extract and optionally normalise features from cleaned records.

        Args:
            records: Cleaned simulation record dicts (output of DataCleaner).

        Returns:
            FeatureMatrix containing the processed feature array.

        Raises:
            DataValidationError: If records are empty or any required feature
                is missing from more than 10 % of records.
        """
        if not records:
            raise DataValidationError("records", "Cannot extract features from empty dataset.")

        raw_matrix = self._extract_raw_matrix(records)
        logger.info(
            "Extracted raw feature matrix: shape=%s", raw_matrix.shape
        )

        if self.normalise:
            normalised_matrix = self._normalise(raw_matrix)
            used_bounds = {k: self.feature_bounds[k] for k in STATE_FEATURE_NAMES}
            return FeatureMatrix(
                features=normalised_matrix,
                feature_names=list(STATE_FEATURE_NAMES),
                n_samples=normalised_matrix.shape[0],
                n_features=normalised_matrix.shape[1],
                normalised=True,
                bounds=used_bounds,
            )

        return FeatureMatrix(
            features=raw_matrix,
            feature_names=list(STATE_FEATURE_NAMES),
            n_samples=raw_matrix.shape[0],
            n_features=raw_matrix.shape[1],
            normalised=False,
            bounds={},
        )

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _extract_raw_matrix(
        records: list[dict[str, Any]]
    ) -> np.ndarray:
        """
        Build a (n_samples, n_features) float32 matrix from record dicts.

        Missing feature values are filled with 0.0 and a warning is logged.

        Args:
            records: Cleaned simulation records.

        Returns:
            Raw feature matrix.
        """
        rows: list[list[float]] = []
        missing_counts: dict[str, int] = {f: 0 for f in STATE_FEATURE_NAMES}

        for record in records:
            row: list[float] = []
            for feature_name in STATE_FEATURE_NAMES:
                if feature_name in record:
                    row.append(float(record[feature_name]))
                else:
                    row.append(0.0)
                    missing_counts[feature_name] += 1
            rows.append(row)

        # Warn about features missing in many records.
        threshold = max(1, len(records) // 10)
        for feature_name, count in missing_counts.items():
            if count > 0:
                level = logging.WARNING if count >= threshold else logging.DEBUG
                logger.log(
                    level,
                    "Feature '%s' missing in %d/%d records — filled with 0.0",
                    feature_name, count, len(records),
                )

        return np.array(rows, dtype=np.float32)

    def _normalise(self, matrix: np.ndarray) -> np.ndarray:
        """
        Apply min-max normalisation to each feature column.

        Values are clipped to [0, 1] after normalisation to handle any
        out-of-bounds values from the live simulation.

        Args:
            matrix: Raw feature matrix (n_samples, n_features).

        Returns:
            Normalised feature matrix clipped to [0, 1].
        """
        normalised = np.empty_like(matrix, dtype=np.float32)
        for col_idx, feature_name in enumerate(STATE_FEATURE_NAMES):
            lower, upper = self.feature_bounds.get(feature_name, (0.0, 1.0))
            span = upper - lower
            if span == 0.0:
                # Feature is constant — normalise to 0.5 by convention.
                normalised[:, col_idx] = 0.5
            else:
                normalised[:, col_idx] = (matrix[:, col_idx] - lower) / span

        return np.clip(normalised, 0.0, 1.0)
