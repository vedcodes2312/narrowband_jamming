"""
Dataset exporter for the BLE Narrowband Jamming simulation project.

Writes processed feature matrices and simulation records to CSV and JSON
formats for downstream RL training and analysis.

Author: Anonymous Research Laboratory
Purpose: Provide a stable, format-agnostic interface for persisting
         simulation datasets.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.preprocessing.feature_engineering import FeatureMatrix
from src.utils.exceptions import DataExportError
from src.utils.logger import LoggerFactory

logger: logging.Logger = LoggerFactory.get_logger(__name__)


class DataExporter:
    """
    Exports processed simulation data to disk in CSV or JSON format.

    All parent directories are created automatically.

    Attributes:
        output_dir: Base output directory.
    """

    def __init__(self, output_dir: str | Path = "data/processed") -> None:
        """
        Initialise the exporter.

        Args:
            output_dir: Base directory for exported files.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.debug("DataExporter initialised (output_dir='%s')", self.output_dir)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def export_feature_matrix_csv(
        self,
        feature_matrix: FeatureMatrix,
        filename: str = "features.csv",
        include_header: bool = True,
    ) -> Path:
        """
        Write a FeatureMatrix to a CSV file.

        Each row is one sample; columns correspond to feature names.

        Args:
            feature_matrix: Processed FeatureMatrix from FeatureEngineer.
            filename: Output filename (placed under output_dir).
            include_header: If True, write a header row of feature names.

        Returns:
            Absolute path of the written file.

        Raises:
            DataExportError: If the file cannot be written.
        """
        output_path = self.output_dir / filename
        try:
            with output_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                if include_header:
                    writer.writerow(feature_matrix.feature_names)
                for row in feature_matrix.features:
                    writer.writerow(row.tolist())
        except OSError as exc:
            raise DataExportError(str(output_path), str(exc)) from exc

        logger.info(
            "Exported feature matrix (%d samples × %d features) → '%s'",
            feature_matrix.n_samples, feature_matrix.n_features, output_path,
        )
        return output_path.resolve()

    def export_records_csv(
        self,
        records: list[dict[str, Any]],
        filename: str = "records.csv",
    ) -> Path:
        """
        Write a list of simulation record dicts to a CSV file.

        Column order is determined by the union of all keys across records,
        with missing values written as empty strings.

        Args:
            records: List of flat simulation record dicts.
            filename: Output filename.

        Returns:
            Absolute path of the written file.

        Raises:
            DataExportError: If records is empty or the file cannot be written.
        """
        if not records:
            raise DataExportError(
                str(self.output_dir / filename),
                "Cannot export empty records list.",
            )

        # Collect the full ordered field set.
        all_keys: list[str] = []
        seen_keys: set[str] = set()
        for record in records:
            for key in record:
                if key not in seen_keys:
                    all_keys.append(key)
                    seen_keys.add(key)

        output_path = self.output_dir / filename
        try:
            with output_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=all_keys, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(records)
        except OSError as exc:
            raise DataExportError(str(output_path), str(exc)) from exc

        logger.info(
            "Exported %d records → '%s'", len(records), output_path
        )
        return output_path.resolve()

    def export_records_json(
        self,
        records: list[dict[str, Any]],
        filename: str = "records.json",
        indent: int = 2,
    ) -> Path:
        """
        Write simulation records to a JSON array file.

        NumPy scalar types are automatically converted to native Python types.

        Args:
            records: List of flat simulation record dicts.
            filename: Output filename.
            indent: JSON indentation level for readability.

        Returns:
            Absolute path of the written file.

        Raises:
            DataExportError: If the file cannot be written.
        """
        output_path = self.output_dir / filename
        try:
            with output_path.open("w", encoding="utf-8") as json_file:
                json.dump(records, json_file, indent=indent, default=_json_default)
        except OSError as exc:
            raise DataExportError(str(output_path), str(exc)) from exc

        logger.info(
            "Exported %d records (JSON) → '%s'", len(records), output_path
        )
        return output_path.resolve()

    def export_numpy_array(
        self,
        array: np.ndarray,
        filename: str = "features.npy",
    ) -> Path:
        """
        Save a NumPy array to a .npy binary file.

        Args:
            array: Array to save.
            filename: Output filename.

        Returns:
            Absolute path of the written file.

        Raises:
            DataExportError: If the file cannot be written.
        """
        output_path = self.output_dir / filename
        try:
            np.save(output_path, array)
        except OSError as exc:
            raise DataExportError(str(output_path), str(exc)) from exc

        logger.info("Exported NumPy array %s → '%s'", array.shape, output_path)
        return output_path.resolve()


# ============================================================================
# JSON serialisation helper
# ============================================================================


def _json_default(obj: Any) -> Any:
    """
    Convert NumPy scalar and array types to JSON-serialisable Python types.

    Args:
        obj: Object that the default JSON encoder cannot handle.

    Returns:
        JSON-serialisable equivalent.

    Raises:
        TypeError: If the object type is not handled.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")
