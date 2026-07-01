"""
Simulation data loader for the BLE Narrowband Jamming simulation project.

Handles loading raw simulation outputs from CSV and JSON formats.
Produces a list of record dicts compatible with downstream pipeline stages.

Author: Anonymous Research Laboratory
Purpose: Abstract file-format details from the rest of the data pipeline.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from src.utils.exceptions import DataLoadError
from src.utils.logger import LoggerFactory

logger: logging.Logger = LoggerFactory.get_logger(__name__)

# Supported file extensions and their loaders.
_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".csv", ".json"})


class SimulationDataLoader:
    """
    Loads raw BLE simulation records from disk.

    Supports CSV (one record per row) and JSON (list of objects or single
    object) formats. All records are returned as a list of flat dicts with
    string keys and numeric values.

    Attributes:
        source_dir: Root directory to search for data files.
    """

    def __init__(self, source_dir: str | Path = "data/raw") -> None:
        """
        Initialise the loader.

        Args:
            source_dir: Directory containing raw simulation output files.
        """
        self.source_dir = Path(source_dir)
        logger.debug("SimulationDataLoader initialised (source_dir='%s')", self.source_dir)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def load_file(self, file_path: str | Path) -> list[dict[str, Any]]:
        """
        Load simulation records from a single file.

        Args:
            file_path: Path to a .csv or .json file.

        Returns:
            List of record dicts. Each dict maps field names to values.

        Raises:
            DataLoadError: If the file is missing, unreadable, or has an
                unsupported extension.
        """
        path = Path(file_path)
        if not path.is_file():
            raise DataLoadError(str(path), "File does not exist.")
        if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            raise DataLoadError(
                str(path),
                f"Unsupported extension '{path.suffix}'. "
                f"Supported: {sorted(_SUPPORTED_EXTENSIONS)}",
            )

        logger.info("Loading '%s'", path)
        if path.suffix.lower() == ".csv":
            return self._load_csv(path)
        return self._load_json(path)

    def load_directory(
        self, subdir: str | Path | None = None, recursive: bool = False
    ) -> list[dict[str, Any]]:
        """
        Load all supported files from a directory.

        Args:
            subdir: Optional subdirectory relative to `source_dir`.
                    Defaults to `source_dir` itself.
            recursive: If True, search subdirectories recursively.

        Returns:
            Concatenated list of records from all found files.

        Raises:
            DataLoadError: If the directory does not exist.
        """
        target = self.source_dir / subdir if subdir else self.source_dir
        if not target.is_dir():
            raise DataLoadError(str(target), "Directory does not exist.")

        glob_pattern = "**/*" if recursive else "*"
        files = [
            f for f in target.glob(glob_pattern)
            if f.is_file() and f.suffix.lower() in _SUPPORTED_EXTENSIONS
        ]

        if not files:
            logger.warning("No supported files found in '%s'", target)
            return []

        records: list[dict[str, Any]] = []
        for file_path in sorted(files):
            records.extend(self.load_file(file_path))

        logger.info("Loaded %d records from %d file(s) in '%s'", len(records), len(files), target)
        return records

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _load_csv(path: Path) -> list[dict[str, Any]]:
        """
        Parse a CSV file into a list of records.

        Numeric strings are automatically converted to float. Non-numeric
        fields are kept as strings.

        Args:
            path: Validated path to the CSV file.

        Returns:
            List of record dicts.

        Raises:
            DataLoadError: If the file cannot be parsed.
        """
        try:
            with path.open(newline="", encoding="utf-8") as csv_file:
                reader = csv.DictReader(csv_file)
                records: list[dict[str, Any]] = []
                for row in reader:
                    parsed_row: dict[str, Any] = {}
                    for key, value in row.items():
                        try:
                            parsed_row[key] = float(value)
                        except (ValueError, TypeError):
                            parsed_row[key] = value
                    records.append(parsed_row)
            return records
        except OSError as exc:
            raise DataLoadError(str(path), str(exc)) from exc

    @staticmethod
    def _load_json(path: Path) -> list[dict[str, Any]]:
        """
        Parse a JSON file into a list of records.

        Accepts either a JSON array of objects or a single JSON object
        (wrapped automatically into a one-element list).

        Args:
            path: Validated path to the JSON file.

        Returns:
            List of record dicts.

        Raises:
            DataLoadError: If the file cannot be parsed or has an unexpected
                top-level structure.
        """
        try:
            with path.open(encoding="utf-8") as json_file:
                payload = json.load(json_file)
        except (OSError, json.JSONDecodeError) as exc:
            raise DataLoadError(str(path), str(exc)) from exc

        if isinstance(payload, dict):
            return [payload]
        if isinstance(payload, list):
            return payload
        raise DataLoadError(
            str(path),
            f"Unexpected JSON structure: expected list or dict, got {type(payload).__name__}",
        )
