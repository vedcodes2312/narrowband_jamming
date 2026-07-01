"""
Unit tests for link performance metrics: BER, PER, SNR, SINR, RSSI.
Validates the integrated metrics pipeline through BLEPhysicsEngine.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig


class TestSinglePacketMetrics:
    """Validates metric values from a single simulated packet."""

    def test_ps_non_negative(self, basic_packet_result: dict):
        assert basic_packet_result["ps"] >= 0

    def test_pn_positive(self, basic_packet_result: dict):
        assert basic_packet_result["pn"] > 0

    def test_snr_positive(self, basic_packet_result: dict):
        assert basic_packet_result["snr_linear"] > 0

    def test_ber_in_probability_range(self, basic_packet_result: dict):
        assert 0.0 <= basic_packet_result["ber"] <= 1.0

    def test_per_in_probability_range(self, basic_packet_result: dict):
        assert 0.0 <= basic_packet_result["per"] <= 1.0

    def test_psr_complements_per(self, basic_packet_result: dict):
        assert abs(
            basic_packet_result["psr"] + basic_packet_result["per"] - 1.0
        ) < 1e-9

    def test_rssi_physically_plausible(self, basic_packet_result: dict):
        """RSSI must be within the range of real BLE hardware."""
        rssi = basic_packet_result["rssi"]
        assert -120 <= rssi <= 10


class TestJammerDegradation:
    """Validates that a jammer degrades SINR and increases PER."""

    def test_sinr_lower_with_jammer(
        self,
        basic_packet_result: dict,
        jammed_packet_result: dict,
    ):
        assert jammed_packet_result["sinr_db"] < basic_packet_result["sinr_db"]

    def test_per_higher_with_jammer(
        self,
        basic_packet_result: dict,
        jammed_packet_result: dict,
    ):
        assert jammed_packet_result["per"] >= basic_packet_result["per"]

    def test_pj_positive_with_jammer(self, jammed_packet_result: dict):
        assert jammed_packet_result["pj"] > 0

    def test_pj_zero_without_jammer(self, basic_packet_result: dict):
        # No jammer — pj should be essentially zero.
        assert basic_packet_result["pj"] < 1e-15


class TestMultiPacketAggregation:
    """Validates aggregated statistics over a multi-packet run."""

    def test_n_packets_matches_request(self, multi_packet_result: dict):
        assert multi_packet_result["n_packets"] == 50

    def test_snr_mean_finite(self, multi_packet_result: dict):
        assert np.isfinite(multi_packet_result["snr_mean"])

    def test_ber_mean_in_range(self, multi_packet_result: dict):
        assert 0 <= multi_packet_result["ber_mean"] <= 1

    def test_per_mean_in_range(self, multi_packet_result: dict):
        assert 0 <= multi_packet_result["per_mean"] <= 1

    def test_psr_mean_in_range(self, multi_packet_result: dict):
        assert 0 <= multi_packet_result["psr_mean"] <= 1

    def test_successful_packets_count_consistent(self, multi_packet_result: dict):
        assert 0 <= multi_packet_result["successful_packets"] <= 50


class TestRLMetrics:
    """Validates RL state vector and reward extraction."""

    def test_state_vector_length(
        self, default_engine: BLEPhysicsEngine, basic_packet_result: dict
    ):
        state = default_engine.get_state_vector(basic_packet_result)
        assert len(state) == 14

    def test_reward_is_scalar(
        self, default_engine: BLEPhysicsEngine, basic_packet_result: dict
    ):
        reward = default_engine.get_reward(basic_packet_result)
        assert isinstance(reward, float)

    def test_reward_finite(
        self, default_engine: BLEPhysicsEngine, basic_packet_result: dict
    ):
        reward = default_engine.get_reward(basic_packet_result)
        assert np.isfinite(reward)
