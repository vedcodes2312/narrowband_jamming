"""
Simulation data validator for the BLE Narrowband Jamming simulation project.

Checks that raw simulation records satisfy physical constraints before they
enter the feature-engineering stage.

Author: Anonymous Research Laboratory
Purpose: Catch data quality issues early and prevent corrupted records from
         contaminating the training dataset.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from src.physics import constants as const
from src.utils.exceptions import DataValidationError
from src.utils.logger import LoggerFactory

logger: logging.Logger = LoggerFactory.get_logger(__name__)


# ============================================================================
# VALIDATION RESULT
# ============================================================================


@dataclass
class ValidationResult:
    """
    Container for the outcome of a single record validation.

    Attributes:
        is_valid: True if the record passed all checks.
        errors: List of human-readable validation error strings.
        warnings: List of non-fatal warning strings.
    """

    is_valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, message: str) -> None:
        """
        Record a fatal validation error and mark the result as invalid.

        Args:
            message: Human-readable error description.
        """
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        """
        Record a non-fatal warning.

        Args:
            message: Human-readable warning description.
        """
        self.warnings.append(message)


# ============================================================================
# VALIDATOR
# ============================================================================


class SimulationDataValidator:
    """
    Validates simulation records against BLE physics constraints.

    Enforces:
    - Required fields are present and numeric.
    - Power values (ps, pj, pn, pr) are non-negative.
    - Probabilities (ber, per) are in [0, 1].
    - Carrier frequency is within the ISM 2.4 GHz band (2402–2480 MHz).
    - RSSI is within a physically plausible range (−120 to +10 dBm).
    - Distance is positive.
    - Temperature is above absolute zero.

    Attributes:
        strict: If True, records with warnings are also marked invalid.
    """

    # Required numeric fields in every simulation record.
    REQUIRED_FIELDS: tuple[str, ...] = (
        "rssi", "ps", "pj", "pn", "pr",
        "distance", "fc", "bandwidth", "temperature",
        "snr", "jsr", "sinr", "ber", "per",
    )

    # Physical bounds for each field: (min_inclusive, max_inclusive, allow_inf).
    _BOUNDS: dict[str, tuple[float, float, bool]] = {
        "ps":          (0.0,                    float("inf"), False),
        "pj":          (0.0,                    float("inf"), False),
        "pn":          (0.0,                    float("inf"), False),
        "pr":          (0.0,                    float("inf"), False),
        "ber":         (0.0,                    1.0,          False),
        "per":         (0.0,                    1.0,          False),
        "distance":    (1e-6,                   float("inf"), False),
        "temperature": (0.0,                    float("inf"), False),
        "fc":          (const.ISM_BAND_START,   2_480e6,      False),
        "rssi":        (-120.0,                 10.0,         False),
    }

    def __init__(self, strict: bool = False) -> None:
        """
        Initialise the validator.

        Args:
            strict: If True, warnings are treated as validation errors.
        """
        self.strict = strict

    def validate_record(self, record: dict[str, Any]) -> ValidationResult:
        """
        Validate a single simulation record.

        Args:
            record: Flat dict of field names to numeric values.

        Returns:
            ValidationResult describing any errors or warnings found.
        """
        result = ValidationResult()
        self._check_required_fields(record, result)
        if not result.is_valid:
            # Skip further checks if required fields are missing.
            return result
        self._check_bounds(record, result)
        if self.strict and result.warnings:
            for warning in result.warnings:
                result.add_error(f"[strict] {warning}")
        return result

    def validate_dataset(
        self, records: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Validate a list of records and split into valid / invalid subsets.

        Args:
            records: List of simulation record dicts.

        Returns:
            Tuple of (valid_records, invalid_records).

        Raises:
            DataValidationError: If all records are invalid.
        """
        valid: list[dict[str, Any]] = []
        invalid: list[dict[str, Any]] = []

        for idx, record in enumerate(records):
            result = self.validate_record(record)
            if result.is_valid:
                valid.append(record)
            else:
                logger.debug(
                    "Record %d invalid: %s", idx, "; ".join(result.errors)
                )
                invalid.append(record)

        n_total = len(records)
        n_invalid = len(invalid)
        logger.info(
            "Validation complete: %d/%d valid, %d invalid",
            len(valid), n_total, n_invalid,
        )

        if len(valid) == 0:
            raise DataValidationError(
                "dataset",
                f"All {n_total} records failed validation. "
                "Check data source and field mappings.",
            )

        return valid, invalid

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _check_required_fields(
        record: dict[str, Any], result: ValidationResult
    ) -> None:
        """
        Verify all required fields exist and are numeric.

        Args:
            record: Record to check.
            result: ValidationResult to append errors to.
        """
        for field_name in SimulationDataValidator.REQUIRED_FIELDS:
            if field_name not in record:
                result.add_error(f"Missing required field '{field_name}'.")
                continue
            value = record[field_name]
            try:
                float(value)
            except (TypeError, ValueError):
                result.add_error(
                    f"Field '{field_name}' is not numeric: '{value}'."
                )

    def _check_bounds(
        self, record: dict[str, Any], result: ValidationResult
    ) -> None:
        """
        Check that numeric fields satisfy their physical bounds.

        Args:
            record: Record to check.
            result: ValidationResult to append errors or warnings to.
        """
        for field_name, (lower, upper, allow_inf) in self._BOUNDS.items():
            if field_name not in record:
                continue

            value = float(record[field_name])

            if not allow_inf and (value == float("inf") or value == float("-inf")):
                result.add_error(
                    f"Field '{field_name}' is infinite, expected finite value."
                )
                continue

            if value < lower:
                result.add_error(
                    f"Field '{field_name}={value:.4g}' is below minimum {lower:.4g}."
                )
            elif value > upper:
                result.add_error(
                    f"Field '{field_name}={value:.4g}' exceeds maximum {upper:.4g}."
                )
