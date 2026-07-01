"""
Shared pytest fixtures for the BLE Narrowband Jamming test suite.

Provides reusable engine instances, simulation configs, and sample data
so individual test modules stay concise and focused.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig
from src.physics import constants as const


# ============================================================================
# ENGINE AND CONFIG FIXTURES
# ============================================================================


@pytest.fixture(scope="session")
def default_config() -> SimulationConfig:
    """Return the default SimulationConfig with jammer disabled."""
    return SimulationConfig(
        tx_power=10e-3,
        distance=10.0,
        enable_jammer=False,
        payload_size=216,
    )


@pytest.fixture(scope="session")
def jammer_config() -> SimulationConfig:
    """Return a SimulationConfig with a 50 mW CW jammer enabled."""
    return SimulationConfig(
        tx_power=10e-3,
        distance=10.0,
        enable_jammer=True,
        jammer_power=50e-3,
        payload_size=216,
    )


@pytest.fixture(scope="session")
def default_engine(default_config: SimulationConfig) -> BLEPhysicsEngine:
    """Return a BLEPhysicsEngine with the default (no-jammer) config."""
    return BLEPhysicsEngine(default_config)


@pytest.fixture(scope="session")
def jammer_engine(jammer_config: SimulationConfig) -> BLEPhysicsEngine:
    """Return a BLEPhysicsEngine with a jammer enabled."""
    return BLEPhysicsEngine(jammer_config)


# ============================================================================
# PRE-COMPUTED SIMULATION RESULTS
# ============================================================================


@pytest.fixture(scope="session")
def basic_packet_result(default_engine: BLEPhysicsEngine) -> dict:
    """Return a single-packet simulation result (seed=42)."""
    return default_engine.simulate_packet(seed=42)


@pytest.fixture(scope="session")
def jammed_packet_result(jammer_engine: BLEPhysicsEngine) -> dict:
    """Return a single jammed-packet simulation result (seed=42)."""
    return jammer_engine.simulate_packet(seed=42)


@pytest.fixture(scope="session")
def multi_packet_result(default_engine: BLEPhysicsEngine) -> dict:
    """Return a 50-packet aggregated simulation result."""
    return default_engine.simulate_multiple_packets(n_packets=50, seed=0)


# ============================================================================
# SAMPLE DATA FOR PREPROCESSING TESTS
# ============================================================================


@pytest.fixture
def valid_record() -> dict:
    """Return a single physically valid simulation record."""
    return {
        "rssi":        -60.0,
        "ps":          1e-6,
        "pj":          0.0,
        "pn":          4e-15,
        "pr":          1e-6,
        "distance":    10.0,
        "fc":          2402e6,
        "bandwidth":   1e6,
        "temperature": 290.0,
        "snr":         250.0,
        "jsr":         0.0,
        "sinr":        250.0,
        "ber":         1e-5,
        "per":         0.002,
    }


@pytest.fixture
def valid_records(valid_record: dict) -> list[dict]:
    """Return 20 copies of the valid record with minor RSSI variation."""
    rng = np.random.default_rng(0)
    records = []
    for _ in range(20):
        r = dict(valid_record)
        r["rssi"] += float(rng.normal(0, 2))
        r["ber"] = float(np.clip(rng.normal(1e-5, 1e-6), 0, 1))
        r["per"] = float(np.clip(1 - (1 - r["ber"]) ** 216, 0, 1))
        records.append(r)
    return records


@pytest.fixture
def invalid_record() -> dict:
    """Return a record that violates multiple physical constraints."""
    return {
        "rssi":        -999.0,    # below −120 dBm
        "ps":          -1.0,      # negative power
        "pj":          0.0,
        "pn":          4e-15,
        "pr":          -1.0,      # negative received power
        "distance":    -5.0,      # negative distance
        "fc":          2402e6,
        "bandwidth":   1e6,
        "temperature": 290.0,
        "snr":         250.0,
        "jsr":         0.0,
        "sinr":        250.0,
        "ber":         2.0,       # > 1
        "per":         -0.1,      # < 0
    }
