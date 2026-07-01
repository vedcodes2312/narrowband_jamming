"""
Utility package for the BLE Narrowband Jamming simulation project.

Exports unit converters, logging factory, custom exceptions,
and general-purpose helpers.

Author: Anonymous Research Laboratory
Purpose: Provide a single import surface for all utility functionality.
"""

from src.utils.exceptions import (
    BLESimulationError,
    ConfigurationError,
    DataExportError,
    DataLoadError,
    DataValidationError,
    PhysicsConstraintError,
    VisualisationError,
)
from src.utils.helpers import (
    chunked,
    clamp,
    db_ratio,
    ensure_output_directory,
    generate_packet_seeds,
    load_yaml_config,
    safe_log10,
    save_yaml_config,
    set_global_seed,
)
from src.utils.logger import LoggerFactory
from src.utils.units import (
    DataHelpers,
    FileHelpers,
    Logger,
    UnitConverter,
    Validators,
)

__all__ = [
    # exceptions
    "BLESimulationError",
    "ConfigurationError",
    "DataExportError",
    "DataLoadError",
    "DataValidationError",
    "PhysicsConstraintError",
    "VisualisationError",
    # helpers
    "chunked",
    "clamp",
    "db_ratio",
    "ensure_output_directory",
    "generate_packet_seeds",
    "load_yaml_config",
    "safe_log10",
    "save_yaml_config",
    "set_global_seed",
    # logger
    "LoggerFactory",
    # units
    "DataHelpers",
    "FileHelpers",
    "Logger",
    "UnitConverter",
    "Validators",
]
