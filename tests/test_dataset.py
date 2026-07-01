"""
Unit tests for the data pipeline:
SimulationDataLoader, SimulationDataValidator, DataCleaner,
FeatureEngineer, and DataExporter.
"""

from __future__ import annotations

import json
import csv
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.preprocessing.loader import SimulationDataLoader
from src.preprocessing.validator import SimulationDataValidator, ValidationResult
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.feature_engineering import FeatureEngineer, STATE_FEATURE_NAMES
from src.preprocessing.exporter import DataExporter
from src.utils.exceptions import DataLoadError, DataValidationError, DataExportError


# ============================================================================
# LOADER TESTS
# ============================================================================


class TestSimulationDataLoader:
    """Tests for SimulationDataLoader."""

    def test_load_csv_returns_records(self, valid_records: list[dict], tmp_path: Path):
        csv_path = tmp_path / "test.csv"
        fieldnames = list(valid_records[0].keys())
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(valid_records)

        loader = SimulationDataLoader(source_dir=tmp_path)
        records = loader.load_file(csv_path)
        assert len(records) == len(valid_records)

    def test_load_json_list(self, valid_records: list[dict], tmp_path: Path):
        json_path = tmp_path / "test.json"
        json_path.write_text(json.dumps(valid_records))

        loader = SimulationDataLoader(source_dir=tmp_path)
        records = loader.load_file(json_path)
        assert len(records) == len(valid_records)

    def test_load_json_single_object(self, valid_record: dict, tmp_path: Path):
        json_path = tmp_path / "single.json"
        json_path.write_text(json.dumps(valid_record))

        loader = SimulationDataLoader(source_dir=tmp_path)
        records = loader.load_file(json_path)
        assert len(records) == 1

    def test_load_missing_file_raises(self, tmp_path: Path):
        loader = SimulationDataLoader(source_dir=tmp_path)
        with pytest.raises(DataLoadError):
            loader.load_file(tmp_path / "nonexistent.csv")

    def test_unsupported_extension_raises(self, tmp_path: Path):
        bad_file = tmp_path / "data.xlsx"
        bad_file.write_text("dummy")
        loader = SimulationDataLoader(source_dir=tmp_path)
        with pytest.raises(DataLoadError, match="Unsupported extension"):
            loader.load_file(bad_file)

    def test_csv_numeric_fields_coerced_to_float(self, valid_records: list[dict], tmp_path: Path):
        csv_path = tmp_path / "numeric.csv"
        fieldnames = list(valid_records[0].keys())
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(valid_records)

        loader = SimulationDataLoader(source_dir=tmp_path)
        records = loader.load_file(csv_path)
        for record in records:
            assert isinstance(record["ps"], float)

    def test_load_directory_scans_all_files(
        self, valid_records: list[dict], tmp_path: Path
    ):
        for i in range(3):
            f = tmp_path / f"batch_{i}.json"
            f.write_text(json.dumps(valid_records[:5]))

        loader = SimulationDataLoader(source_dir=tmp_path)
        records = loader.load_directory()
        assert len(records) == 15


# ============================================================================
# VALIDATOR TESTS
# ============================================================================


class TestSimulationDataValidator:
    """Tests for SimulationDataValidator."""

    def test_valid_record_passes(self, valid_record: dict):
        validator = SimulationDataValidator()
        result = validator.validate_record(valid_record)
        assert result.is_valid
        assert len(result.errors) == 0

    def test_invalid_record_fails(self, invalid_record: dict):
        validator = SimulationDataValidator()
        result = validator.validate_record(invalid_record)
        assert not result.is_valid
        assert len(result.errors) > 0

    def test_missing_required_field(self, valid_record: dict):
        record = dict(valid_record)
        del record["rssi"]
        validator = SimulationDataValidator()
        result = validator.validate_record(record)
        assert not result.is_valid
        assert any("rssi" in e for e in result.errors)

    def test_non_numeric_field(self, valid_record: dict):
        record = dict(valid_record)
        record["ps"] = "NaN_string"
        validator = SimulationDataValidator()
        result = validator.validate_record(record)
        assert not result.is_valid

    def test_ber_greater_than_one_fails(self, valid_record: dict):
        record = dict(valid_record)
        record["ber"] = 1.5
        validator = SimulationDataValidator()
        result = validator.validate_record(record)
        assert not result.is_valid

    def test_negative_ps_fails(self, valid_record: dict):
        record = dict(valid_record)
        record["ps"] = -1e-6
        validator = SimulationDataValidator()
        result = validator.validate_record(record)
        assert not result.is_valid

    def test_validate_dataset_splits_correctly(
        self, valid_records: list[dict], invalid_record: dict
    ):
        mixed = valid_records + [invalid_record]
        validator = SimulationDataValidator()
        valid, invalid = validator.validate_dataset(mixed)
        assert len(valid) == len(valid_records)
        assert len(invalid) == 1

    def test_all_invalid_raises(self, invalid_record: dict):
        validator = SimulationDataValidator()
        with pytest.raises(DataValidationError):
            validator.validate_dataset([invalid_record])


# ============================================================================
# CLEANER TESTS
# ============================================================================


class TestDataCleaner:
    """Tests for DataCleaner."""

    def test_clean_removes_inf(self):
        records = [
            {"rssi": -60.0, "snr": float("inf"), "ber": 1e-5},
            {"rssi": -60.0, "snr": 100.0, "ber": 1e-5},
        ]
        cleaner = DataCleaner(remove_nan_inf=True, clip_outliers=False, deduplicate=False)
        cleaned = cleaner.clean(records)
        assert len(cleaned) == 1

    def test_clean_removes_nan(self):
        records = [
            {"rssi": float("nan"), "snr": 100.0, "ber": 1e-5},
            {"rssi": -60.0, "snr": 100.0, "ber": 1e-5},
        ]
        cleaner = DataCleaner(remove_nan_inf=True, clip_outliers=False, deduplicate=False)
        cleaned = cleaner.clean(records)
        assert len(cleaned) == 1

    def test_deduplicate_removes_copies(self, valid_records: list[dict]):
        duplicated = valid_records[:5] + valid_records[:5]
        cleaner = DataCleaner(remove_nan_inf=False, clip_outliers=False, deduplicate=True)
        cleaned = cleaner.clean(duplicated)
        assert len(cleaned) == 5

    def test_clean_preserves_clean_records(self, valid_records: list[dict]):
        cleaner = DataCleaner()
        cleaned = cleaner.clean(valid_records)
        assert len(cleaned) > 0

    def test_clip_keeps_records_count_same(self, valid_records: list[dict]):
        cleaner = DataCleaner(remove_nan_inf=False, clip_outliers=True, deduplicate=False)
        cleaned = cleaner.clean(valid_records)
        assert len(cleaned) == len(valid_records)


# ============================================================================
# FEATURE ENGINEERING TESTS
# ============================================================================


class TestFeatureEngineer:
    """Tests for FeatureEngineer."""

    def test_output_shape(self, valid_records: list[dict]):
        engineer = FeatureEngineer(normalise=False)
        matrix = engineer.transform(valid_records)
        assert matrix.n_samples == len(valid_records)
        assert matrix.n_features == len(STATE_FEATURE_NAMES)

    def test_feature_names_correct(self, valid_records: list[dict]):
        engineer = FeatureEngineer(normalise=False)
        matrix = engineer.transform(valid_records)
        assert matrix.feature_names == list(STATE_FEATURE_NAMES)

    def test_normalised_values_in_unit_interval(self, valid_records: list[dict]):
        engineer = FeatureEngineer(normalise=True)
        matrix = engineer.transform(valid_records)
        assert matrix.normalised
        assert np.all(matrix.features >= 0.0)
        assert np.all(matrix.features <= 1.0)

    def test_empty_records_raises(self):
        engineer = FeatureEngineer()
        with pytest.raises(DataValidationError):
            engineer.transform([])

    def test_numpy_dtype_float32(self, valid_records: list[dict]):
        engineer = FeatureEngineer(normalise=True)
        matrix = engineer.transform(valid_records)
        assert matrix.features.dtype == np.float32


# ============================================================================
# EXPORTER TESTS
# ============================================================================


class TestDataExporter:
    """Tests for DataExporter."""

    def test_export_csv_creates_file(self, valid_records: list[dict], tmp_path: Path):
        engineer = FeatureEngineer(normalise=True)
        matrix = engineer.transform(valid_records)
        exporter = DataExporter(output_dir=tmp_path)
        path = exporter.export_feature_matrix_csv(matrix, filename="test.csv")
        assert path.is_file()

    def test_exported_csv_row_count(self, valid_records: list[dict], tmp_path: Path):
        engineer = FeatureEngineer(normalise=True)
        matrix = engineer.transform(valid_records)
        exporter = DataExporter(output_dir=tmp_path)
        path = exporter.export_feature_matrix_csv(matrix, filename="out.csv")
        with path.open() as f:
            n_rows = sum(1 for _ in f)
        # Header + n_samples rows.
        assert n_rows == matrix.n_samples + 1

    def test_export_records_csv(self, valid_records: list[dict], tmp_path: Path):
        exporter = DataExporter(output_dir=tmp_path)
        path = exporter.export_records_csv(valid_records, filename="records.csv")
        assert path.is_file()

    def test_export_records_json(self, valid_records: list[dict], tmp_path: Path):
        exporter = DataExporter(output_dir=tmp_path)
        path = exporter.export_records_json(valid_records, filename="records.json")
        assert path.is_file()
        loaded = json.loads(path.read_text())
        assert len(loaded) == len(valid_records)

    def test_export_numpy_array(self, valid_records: list[dict], tmp_path: Path):
        arr = np.zeros((10, 14), dtype=np.float32)
        exporter = DataExporter(output_dir=tmp_path)
        path = exporter.export_numpy_array(arr, filename="features.npy")
        assert path.is_file()
        loaded = np.load(path)
        np.testing.assert_array_equal(loaded, arr)

    def test_export_empty_records_raises(self, tmp_path: Path):
        exporter = DataExporter(output_dir=tmp_path)
        with pytest.raises(DataExportError):
            exporter.export_records_csv([], filename="empty.csv")
