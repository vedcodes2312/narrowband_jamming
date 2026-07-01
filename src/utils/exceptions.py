"""
Custom exception hierarchy for the BLE Narrowband Jamming simulation project.

All project-specific exceptions derive from BLESimulationError, allowing
callers to catch either the base class or specific subclasses.

Author: Anonymous Research Laboratory
Purpose: Centralised exception definitions for structured error handling.
"""

from __future__ import annotations


# ============================================================================
# BASE EXCEPTION
# ============================================================================


class BLESimulationError(Exception):
    """
    Base exception for all BLE simulation errors.

    All project-specific exceptions inherit from this class so callers can
    choose to catch the entire hierarchy or individual subtypes.
    """


# ============================================================================
# CONFIGURATION ERRORS
# ============================================================================


class ConfigurationError(BLESimulationError):
    """
    Raised when simulation configuration is invalid or inconsistent.

    Attributes:
        parameter: The name of the offending configuration parameter.
        value: The value that caused the error.
        message: Human-readable description of what is wrong.
    """

    def __init__(self, parameter: str, value: object, message: str) -> None:
        """
        Initialise ConfigurationError.

        Args:
            parameter: Name of the invalid configuration parameter.
            value: The invalid value that was provided.
            message: Description of the constraint that was violated.
        """
        self.parameter = parameter
        self.value = value
        self.message = message
        super().__init__(f"[Config] '{parameter}={value}': {message}")


# ============================================================================
# PHYSICS CONSTRAINT ERRORS
# ============================================================================


class PhysicsConstraintError(BLESimulationError):
    """
    Raised when a physics equation receives an input that violates a
    physical constraint (e.g. negative power, out-of-band frequency).

    Attributes:
        equation: Name or label of the violated equation.
        parameter: Name of the physical parameter.
        value: The value that violated the constraint.
        constraint: Description of the required constraint.
    """

    def __init__(
        self,
        equation: str,
        parameter: str,
        value: object,
        constraint: str,
    ) -> None:
        """
        Initialise PhysicsConstraintError.

        Args:
            equation: Name/label of the equation (e.g. 'Eq.15 Friis').
            parameter: Name of the physical parameter that is invalid.
            value: The violating value.
            constraint: Human-readable description of the required constraint.
        """
        self.equation = equation
        self.parameter = parameter
        self.value = value
        self.constraint = constraint
        super().__init__(
            f"[Physics: {equation}] '{parameter}={value}' violates constraint: {constraint}"
        )


# ============================================================================
# DATA PIPELINE ERRORS
# ============================================================================


class DataValidationError(BLESimulationError):
    """
    Raised when loaded or preprocessed data fails validation checks.

    Attributes:
        field: The data field or column that failed validation.
        reason: Human-readable description of the validation failure.
    """

    def __init__(self, field: str, reason: str) -> None:
        """
        Initialise DataValidationError.

        Args:
            field: The data field that failed validation.
            reason: Description of why validation failed.
        """
        self.field = field
        self.reason = reason
        super().__init__(f"[Validation] Field '{field}': {reason}")


class DataExportError(BLESimulationError):
    """
    Raised when a data export operation fails (file I/O, serialisation, etc.).

    Attributes:
        path: Target file path that could not be written.
        reason: Underlying reason for the failure.
    """

    def __init__(self, path: str, reason: str) -> None:
        """
        Initialise DataExportError.

        Args:
            path: The target path that the export was writing to.
            reason: Description of the underlying failure.
        """
        self.path = path
        self.reason = reason
        super().__init__(f"[Export] Cannot write '{path}': {reason}")


class DataLoadError(BLESimulationError):
    """
    Raised when a data load operation fails (missing file, corrupt data, etc.).

    Attributes:
        path: Source file path that could not be read.
        reason: Underlying reason for the failure.
    """

    def __init__(self, path: str, reason: str) -> None:
        """
        Initialise DataLoadError.

        Args:
            path: The source path that was being loaded.
            reason: Description of the underlying failure.
        """
        self.path = path
        self.reason = reason
        super().__init__(f"[Load] Cannot read '{path}': {reason}")


# ============================================================================
# VISUALISATION ERRORS
# ============================================================================


class VisualisationError(BLESimulationError):
    """
    Raised when a plotting or report-generation operation fails.

    Attributes:
        plot_type: Description of the plot type being generated.
        reason: Underlying reason for the failure.
    """

    def __init__(self, plot_type: str, reason: str) -> None:
        """
        Initialise VisualisationError.

        Args:
            plot_type: Type of plot/report that failed (e.g. 'BER vs SNR').
            reason: Description of the underlying failure.
        """
        self.plot_type = plot_type
        self.reason = reason
        super().__init__(f"[Visualisation: {plot_type}] {reason}")
