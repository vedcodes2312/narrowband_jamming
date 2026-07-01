"""
Unit tests for the RF channel model:
- AWGN generation (Equation 8)
- CW jammer (Equation 7)
- Composite received signal (Equation 10)
- BLEPhysicsEngine channel integration
"""

from __future__ import annotations

import numpy as np
import pytest

from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig
from src.physics.equations import RFChannelEquations


class TestAWGN:
    """Tests for Equation 8: AWGN noise generation."""

    def test_output_length(self):
        noise = RFChannelEquations.awgn(1000, variance=1e-10)
        assert len(noise) == 1000

    def test_zero_variance_produces_zeros(self):
        noise = RFChannelEquations.awgn(100, variance=0.0)
        np.testing.assert_allclose(noise, 0.0)

    def test_variance_matches_target(self):
        target_variance = 0.1
        noise = RFChannelEquations.awgn(500_000, variance=target_variance)
        measured = float(np.var(noise))
        assert abs(measured - target_variance) / target_variance < 0.02

    def test_mean_near_zero(self):
        noise = RFChannelEquations.awgn(500_000, variance=1.0)
        assert abs(np.mean(noise)) < 0.01


class TestCWJammerChannel:
    """Tests for Equation 7: CW jammer generation."""

    def test_output_length_matches_input(self):
        t = np.linspace(0, 1e-3, 5000)
        j = RFChannelEquations.cw_jammer(t)
        assert len(j) == len(t)

    def test_peak_amplitude_within_bound(self):
        amplitude = 0.75
        t = np.linspace(0, 1e-6, 10_000)
        j = RFChannelEquations.cw_jammer(t, amplitude=amplitude)
        # Max should be within 0.1 % of the specified amplitude.
        assert np.max(np.abs(j)) <= amplitude * 1.001

    def test_power_approximately_half_amplitude_squared(self):
        """For a CW sinusoid: E[j²] = A²/2."""
        amplitude = 0.5
        t = np.linspace(0, 1_000e-9, 1_000_000)
        j = RFChannelEquations.cw_jammer(t, amplitude=amplitude, phase=0.0)
        measured_power = float(np.mean(j**2))
        expected_power = (amplitude**2) / 2
        assert abs(measured_power - expected_power) / expected_power < 0.005

    def test_zero_amplitude_output(self):
        t = np.linspace(0, 1e-6, 100)
        j = RFChannelEquations.cw_jammer(t, amplitude=0.0)
        np.testing.assert_allclose(j, 0.0)


class TestCompositeReceivedSignal:
    """Tests for Equation 10: composite received signal r(t)."""

    def test_pure_signal_no_interference(self):
        s = np.array([1.0, 2.0, 3.0])
        j = np.zeros(3)
        n = np.zeros(3)
        r = RFChannelEquations.composite_received_signal(s, j, n)
        np.testing.assert_allclose(r, s)

    def test_different_lengths_uses_minimum(self):
        s = np.ones(100)
        j = np.zeros(80)
        n = np.zeros(90)
        r = RFChannelEquations.composite_received_signal(s, j, n)
        assert len(r) == 80

    def test_additive_relationship(self):
        np.random.seed(7)
        s = np.random.randn(200)
        j = np.random.randn(200)
        n = np.random.randn(200)
        r = RFChannelEquations.composite_received_signal(s, j, n)
        np.testing.assert_allclose(r, s + j + n)


class TestChannelIntegration:
    """Tests for BLEPhysicsEngine channel simulation (end-to-end)."""

    def test_transmit_produces_required_keys(self, default_engine: BLEPhysicsEngine):
        tx = default_engine.transmit_packet(seed=0)
        for key in ("binary_data", "whitened_bits", "nrz_symbols", "tx_signal"):
            assert key in tx, f"Missing key: '{key}'"

    def test_add_noise_length(self, default_engine: BLEPhysicsEngine):
        noise = default_engine.add_noise(500)
        assert len(noise) == 500

    def test_add_jammer_zero_without_jammer(self, default_engine: BLEPhysicsEngine):
        """Engine with jammer disabled should return all-zero jammer signal."""
        j = default_engine.add_jammer(200)
        np.testing.assert_allclose(j, 0.0)

    def test_add_jammer_nonzero_with_jammer(self, jammer_engine: BLEPhysicsEngine):
        j = jammer_engine.add_jammer(1000)
        assert np.any(j != 0.0)

    def test_apply_channel_fading_reduces_power(
        self, default_engine: BLEPhysicsEngine
    ):
        """Path loss must attenuate the transmitted signal."""
        tx = default_engine.transmit_packet(seed=1)
        tx_power = float(np.mean(tx["tx_signal"] ** 2))
        rx_signal = default_engine.apply_channel_fading(tx["tx_signal"])
        rx_power = float(np.mean(rx_signal ** 2))
        assert rx_power < tx_power

    def test_distance_sweep_produces_monotonic_rssi(self):
        """RSSI should decrease monotonically as distance increases."""
        config = SimulationConfig(tx_power=10e-3, enable_jammer=False)
        engine = BLEPhysicsEngine(config)
        distances = [1, 5, 10, 50, 100]
        rssi_values = []
        for dist in distances:
            config.distance = dist
            result = engine.simulate_packet(seed=0)
            rssi_values.append(result["rssi"])

        for i in range(1, len(rssi_values)):
            assert rssi_values[i] <= rssi_values[i - 1], (
                f"RSSI increased from distance {distances[i-1]} m "
                f"to {distances[i]} m"
            )
