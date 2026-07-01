"""
Miscellaneous helper utilities for the BLE Narrowband Jamming simulation project.

Provides seed management, chunked iteration, YAML config I/O, and
generic data-manipulation helpers that are shared across modules.

Author: Anonymous Research Laboratory
Purpose: Reduce boilerplate across modules by centralising common patterns.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Generator, Iterable, TypeVar

import numpy as np
import yaml

from src.utils.exceptions import ConfigurationError
from src.utils.logger import LoggerFactory

logger = LoggerFactory.get_logger(__name__)

_T = TypeVar("_T")


# ============================================================================
# SEED MANAGEMENT
# ============================================================================


def set_global_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility across NumPy and Python random.

    Args:
        seed: Integer seed value. Must be non-negative.

    Raises:
        ConfigurationError: If seed is negative.
    """
    if seed < 0:
        raise ConfigurationError("seed", seed, "Seed must be a non-negative integer.")
    random.seed(seed)
    np.random.seed(seed)
    logger.debug("Global random seed set to %d", seed)


def generate_packet_seeds(base_seed: int, n_packets: int) -> list[int]:
    """
    Generate a deterministic list of per-packet seeds from a base seed.

    Using separate seeds per packet avoids seed-state leakage between
    packets while still being fully reproducible from the base seed.

    Args:
        base_seed: Master seed value.
        n_packets: Number of per-packet seeds to generate.

    Returns:
        List of integer seeds of length `n_packets`.

    Raises:
        ConfigurationError: If n_packets is not positive.
    """
    if n_packets <= 0:
        raise ConfigurationError("n_packets", n_packets, "Must be a positive integer.")
    rng = np.random.default_rng(base_seed)
    return rng.integers(0, 2**31, size=n_packets).tolist()


# ============================================================================
# ITERATION HELPERS
# ============================================================================


def chunked(iterable: Iterable[_T], chunk_size: int) -> Generator[list[_T], None, None]:
    """
    Yield successive non-overlapping chunks from an iterable.

    Args:
        iterable: Any iterable to split.
        chunk_size: Maximum number of elements per chunk.

    Yields:
        Lists of at most `chunk_size` elements.

    Raises:
        ConfigurationError: If chunk_size is not positive.
    """
    if chunk_size <= 0:
        raise ConfigurationError("chunk_size", chunk_size, "Must be a positive integer.")

    chunk: list[_T] = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


# ============================================================================
# YAML CONFIGURATION I/O
# ============================================================================


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """
    Load a YAML configuration file and return its contents as a dict.

    Args:
        config_path: Absolute or relative path to the YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ConfigurationError: If the YAML file cannot be parsed.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file_handle:
            config = yaml.safe_load(file_handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            "yaml_file", str(path), f"YAML parse error: {exc}"
        ) from exc

    if not isinstance(config, dict):
        raise ConfigurationError(
            "yaml_file", str(path), "Top-level YAML must be a mapping (dict)."
        )

    logger.debug("Loaded config from '%s' (%d keys)", path, len(config))
    return config


def save_yaml_config(config: dict[str, Any], output_path: str | Path) -> None:
    """
    Save a configuration dictionary to a YAML file.

    Parent directories are created if they do not exist.

    Args:
        config: Dictionary to serialise.
        output_path: Destination file path.

    Raises:
        ConfigurationError: If `config` is not a dict.
    """
    if not isinstance(config, dict):
        raise ConfigurationError("config", type(config).__name__, "Must be a dict.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file_handle:
        yaml.safe_dump(config, file_handle, default_flow_style=False, sort_keys=False)

    logger.debug("Config saved to '%s'", path)


# ============================================================================
# NUMERIC HELPERS
# ============================================================================


def clamp(value: float, lower: float, upper: float) -> float:
    """
    Clamp a scalar value to the closed interval [lower, upper].

    Args:
        value: The value to clamp.
        lower: Minimum allowed value.
        upper: Maximum allowed value.

    Returns:
        Clamped value.

    Raises:
        ConfigurationError: If lower > upper.
    """
    if lower > upper:
        raise ConfigurationError(
            "bounds", f"[{lower}, {upper}]", "lower must be <= upper."
        )
    return max(lower, min(value, upper))


def safe_log10(value: float, floor: float = 1e-12) -> float:
    """
    Compute log10 of a value, guarding against non-positive inputs.

    Args:
        value: The value to take the logarithm of.
        floor: Minimum value applied before computing log (default 1e-12).

    Returns:
        log10(max(value, floor))
    """
    return math.log10(max(value, floor))


def db_ratio(numerator: float, denominator: float) -> float:
    """
    Compute 10*log10(numerator / denominator) safely.

    Returns -120 dB if the denominator is zero or non-positive.

    Args:
        numerator: Numerator of the ratio.
        denominator: Denominator of the ratio.

    Returns:
        Ratio in dB.
    """
    if denominator <= 0 or numerator <= 0:
        return -120.0
    return 10.0 * math.log10(numerator / denominator)


def ensure_output_directory(base_dir: str | Path, *subdirs: str) -> Path:
    """
    Ensure a nested output directory exists and return its absolute path.

    Args:
        base_dir: Root output directory.
        *subdirs: Subdirectory components to append.

    Returns:
        Absolute path to the created directory.
    """
    path = Path(base_dir).joinpath(*subdirs)
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()
