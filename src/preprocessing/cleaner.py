"""
Data cleaner for the BLE Narrowband Jamming simulation project.

Removes or repairs corrupted records after validation: NaN/Inf replacement,
outlier clipping, and deduplication.

Author: Anonymous Research Laboratory
Purpose: Ensure downstream feature engineering and model training receive
         clean, finite, deduplicated numeric data.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from src.utils.logger import LoggerFactory

logger: logging.Logger = LoggerFactory.get_logger(__name__)

# Fields whose outliers should be clipped (field: (p_low, p_high) percentiles).
_CLIP_FIELDS: dict[str, tuple[float, float]] = {
    "rssi":  (0.5, 99.5),
    "snr":   (0.5, 99.5),
    "sinr":  (0.5, 99.5),
    "jsr":   (0.5, 99.5),
    "ps":    (0.5, 99.5),
    "pj":    (0.5, 99.5),
    "pn":    (0.5, 99.5),
    "pr":    (0.5, 99.5),
}


class DataCleaner:
    """
    Cleans a list of validated simulation records.

    Operations performed in order:
    1. Remove records containing NaN or Inf in any numeric field.
    2. Clip outliers in power/ratio fields to configurable percentile bounds.
    3. Deduplicate identical records (optional).

    Attributes:
        remove_nan_inf: Drop records that contain NaN or Inf values.
        clip_outliers: Apply percentile-based clipping to ratio/power fields.
        deduplicate: Remove exact duplicate records.
    """

    def __init__(
        self,
        remove_nan_inf: bool = True,
        clip_outliers: bool = True,
        deduplicate: bool = True,
    ) -> None:
        """
        Initialise the cleaner.

        Args:
            remove_nan_inf: If True, drop records with NaN/Inf values.
            clip_outliers: If True, clip outliers to percentile bounds.
            deduplicate: If True, remove exact duplicate records.
        """
        self.remove_nan_inf = remove_nan_inf
        self.clip_outliers = clip_outliers
        self.deduplicate = deduplicate

    def clean(
        self, records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Apply all cleaning steps to the dataset.

        Args:
            records: Validated simulation records.

        Returns:
            Cleaned list of records. The input list is not modified.
        """
        cleaned = list(records)  # shallow copy — records are dicts
        n_initial = len(cleaned)

        if self.remove_nan_inf:
            cleaned = self._drop_non_finite(cleaned)

        if self.clip_outliers:
            cleaned = self._clip_outliers(cleaned)

        if self.deduplicate:
            cleaned = self._deduplicate(cleaned)

        n_removed = n_initial - len(cleaned)
        logger.info(
            "Cleaning complete: %d records in, %d out (%d removed)",
            n_initial, len(cleaned), n_removed,
        )
        return cleaned

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _drop_non_finite(
        records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Remove records that contain any NaN or Inf numeric value.

        Args:
            records: Input records.

        Returns:
            Filtered records with only finite numeric values.
        """
        clean: list[dict[str, Any]] = []
        dropped = 0
        for record in records:
            has_non_finite = any(
                isinstance(v, float) and not math.isfinite(v)
                for v in record.values()
            )
            if has_non_finite:
                dropped += 1
            else:
                clean.append(record)
        if dropped:
            logger.debug("Dropped %d records with NaN/Inf values", dropped)
        return clean

    @staticmethod
    def _clip_outliers(
        records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Clip power and ratio fields to their percentile bounds.

        Bounds are computed across the entire dataset before clipping so
        that the operation is deterministic and not record-order dependent.

        Args:
            records: Input records.

        Returns:
            Records with outlier fields clipped in-place (new dicts created).
        """
        if not records:
            return records

        # Compute per-field percentile bounds.
        bounds: dict[str, tuple[float, float]] = {}
        for field_name, (p_low, p_high) in _CLIP_FIELDS.items():
            values = [
                float(r[field_name])
                for r in records
                if field_name in r and isinstance(r[field_name], (int, float))
            ]
            if not values:
                continue
            arr = np.array(values)
            lower = float(np.percentile(arr, p_low))
            upper = float(np.percentile(arr, p_high))
            bounds[field_name] = (lower, upper)
            logger.debug("Clip bounds for '%s': [%.4g, %.4g]", field_name, lower, upper)

        # Apply clipping.
        clipped_records: list[dict[str, Any]] = []
        for record in records:
            clipped = dict(record)
            for field_name, (lower, upper) in bounds.items():
                if field_name in clipped:
                    clipped[field_name] = float(
                        np.clip(float(clipped[field_name]), lower, upper)
                    )
            clipped_records.append(clipped)

        return clipped_records

    @staticmethod
    def _deduplicate(
        records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Remove exact duplicate records, preserving insertion order.

        Two records are considered duplicates when all their key-value pairs
        are identical (values compared as strings for generality).

        Args:
            records: Input records.

        Returns:
            Deduplicated records.
        """
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for record in records:
            # Represent the record as a sorted string for hashing.
            fingerprint = str(sorted((k, str(v)) for k, v in record.items()))
            if fingerprint not in seen:
                seen.add(fingerprint)
                unique.append(record)

        removed = len(records) - len(unique)
        if removed:
            logger.debug("Removed %d duplicate records", removed)
        return unique
