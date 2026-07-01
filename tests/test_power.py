"""
Unit tests for power calculations:
- Friis path loss (Equation 15)
- Thermal noise (Equation 9)
- Unit conversion (dBm ↔ W)
- Path loss distance scaling
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.physics.equations import RFChannelEquations
from src.physics import constants as const
from src.utils.units import UnitConverter


class TestFriisPathLoss:
    """Tests for Equation 15: Friis transmission formula."""

    def test_power_positive(self):
        p_rx = RFChannelEquations.friis_path_loss(tx_power=10e-3, distance=10.0)
        assert p_rx > 0

    def test_power_decreases_quadratically_with_distance(self):
        """Doubling distance should reduce power by ~6 dB (factor of 4)."""
        p_10m = RFChannelEquations.friis_path_loss(tx_power=10e-3, distance=10.0)
        p_20m = RFChannelEquations.friis_path_loss(tx_power=10e-3, distance=20.0)
        ratio = p_10m / p_20m
        assert abs(ratio - 4.0) < 0.05

    def test_power_scales_linearly_with_tx_power(self):
        p_10mw = RFChannelEquations.friis_path_loss(tx_power=10e-3, distance=10.0)
        p_20mw = RFChannelEquations.friis_path_loss(tx_power=20e-3, distance=10.0)
        assert abs(p_20mw / p_10mw - 2.0) < 1e-9

    def test_isotropic_antennas_at_1m_2402mhz(self):
        """At 1 m, free space with isotropic antennas, verify against formula."""
        frequency = 2402e6
        tx_power = 1.0  # 1 W
        wavelength = const.SPEED_OF_LIGHT / frequency
        expected = tx_power * (wavelength / (4 * math.pi * 1.0)) ** 2
        result = RFChannelEquations.friis_path_loss(
            tx_power=tx_power, distance=1.0, frequency=frequency,
            tx_gain=1.0, rx_gain=1.0,
        )
        assert abs(result - expected) / expected < 1e-9


class TestThermalNoisePower:
    """Tests for Equation 9: Johnson-Nyquist thermal noise."""

    def test_noise_power_positive(self):
        p_n = RFChannelEquations.thermal_noise_power()
        assert p_n > 0

    def test_noise_power_formula(self):
        """P_n = k * T * B."""
        p_n = RFChannelEquations.thermal_noise_power(temperature=290, bandwidth=1e6)
        expected = const.BOLTZMANN_CONSTANT * 290 * 1e6
        assert abs(p_n - expected) / expected < 1e-9

    def test_noise_increases_with_temperature(self):
        p_cold = RFChannelEquations.thermal_noise_power(temperature=200, bandwidth=1e6)
        p_warm = RFChannelEquations.thermal_noise_power(temperature=400, bandwidth=1e6)
        assert p_warm > p_cold

    def test_noise_increases_with_bandwidth(self):
        p_narrow = RFChannelEquations.thermal_noise_power(temperature=290, bandwidth=1e5)
        p_wide = RFChannelEquations.thermal_noise_power(temperature=290, bandwidth=1e6)
        assert p_wide > p_narrow


class TestUnitConversions:
    """Tests for UnitConverter: dBm ↔ W round-trip."""

    @pytest.mark.parametrize("power_dbm", [-30, 0, 10, 20, 30])
    def test_dbm_to_watts_round_trip(self, power_dbm: float):
        watts = UnitConverter.dbm_to_watts(power_dbm)
        recovered = UnitConverter.watts_to_dbm(watts)
        assert abs(recovered - power_dbm) < 1e-9

    def test_0dbm_equals_1mw(self):
        assert abs(UnitConverter.dbm_to_watts(0) - 1e-3) < 1e-12

    def test_10dbm_equals_10mw(self):
        assert abs(UnitConverter.dbm_to_watts(10) - 10e-3) < 1e-12

    def test_negative_power_returns_minimum_dbm(self):
        assert UnitConverter.watts_to_dbm(-1.0) == -120

    def test_zero_power_returns_minimum_dbm(self):
        assert UnitConverter.watts_to_dbm(0.0) == -120

    def test_linear_to_db_and_back(self):
        for ratio in [0.5, 1.0, 10.0, 100.0]:
            db = UnitConverter.linear_to_db(ratio)
            recovered = UnitConverter.db_to_linear(db)
            assert abs(recovered - ratio) / ratio < 1e-9
