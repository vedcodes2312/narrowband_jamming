"""
Unit tests for all 23 mathematical equations in
src/physics/equations.py (Equations 1-23).

Tests cover normal operation, edge cases, and failure modes for each
equation class: BluetoothEquations, RFChannelEquations,
LinkPerformanceEquations, and ReinforcementLearningEquations.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.physics.equations import (
    BluetoothEquations,
    LinkPerformanceEquations,
    RFChannelEquations,
    ReinforcementLearningEquations,
)
from src.physics import constants as const


# ============================================================================
# EQUATION 1: Binary Source Vector
# ============================================================================


class TestBinarySourceVector:
    """Tests for Equation 1: binary_source_vector."""

    def test_length(self):
        bits = BluetoothEquations.binary_source_vector(216)
        assert len(bits) == 216

    def test_binary_values(self):
        bits = BluetoothEquations.binary_source_vector(1000, seed=0)
        assert set(bits).issubset({0, 1})

    def test_reproducibility_with_seed(self):
        bits_a = BluetoothEquations.binary_source_vector(100, seed=42)
        bits_b = BluetoothEquations.binary_source_vector(100, seed=42)
        np.testing.assert_array_equal(bits_a, bits_b)

    def test_different_seeds_differ(self):
        bits_a = BluetoothEquations.binary_source_vector(100, seed=0)
        bits_b = BluetoothEquations.binary_source_vector(100, seed=1)
        assert not np.array_equal(bits_a, bits_b)

    def test_zero_length_returns_empty(self):
        bits = BluetoothEquations.binary_source_vector(0, seed=0)
        assert len(bits) == 0


# ============================================================================
# EQUATION 2: Data Whitening (LFSR XOR)
# ============================================================================


class TestDataWhitening:
    """Tests for Equation 2: data_whitening and lfsr_sequence."""

    def test_output_is_binary(self):
        b = np.array([0, 1, 0, 1, 1])
        p = np.array([1, 0, 1, 0, 1])
        w = BluetoothEquations.data_whitening(b, p)
        assert set(w).issubset({0, 1})

    def test_xor_correctness(self):
        b = np.array([1, 0, 1, 0])
        p = np.array([1, 1, 0, 0])
        w = BluetoothEquations.data_whitening(b, p)
        expected = np.array([0, 1, 1, 0])
        np.testing.assert_array_equal(w, expected)

    def test_double_whitening_recovers_original(self):
        """Applying whitening twice with the same LFSR sequence recovers the input."""
        b = np.array([1, 0, 0, 1, 1, 0, 1])
        p = np.array([0, 1, 1, 0, 0, 1, 0])
        w = BluetoothEquations.data_whitening(b, p)
        recovered = BluetoothEquations.data_whitening(w, p)
        np.testing.assert_array_equal(recovered, b)

    def test_length_mismatch_raises(self):
        b = np.array([0, 1, 0])
        p = np.array([1, 0])
        with pytest.raises(ValueError, match="same length"):
            BluetoothEquations.data_whitening(b, p)

    def test_lfsr_sequence_length(self):
        seq = BluetoothEquations.lfsr_sequence(100, polynomial=[7, 6])
        assert len(seq) == 100

    def test_lfsr_sequence_is_binary(self):
        seq = BluetoothEquations.lfsr_sequence(50, polynomial=[7, 6])
        assert set(seq).issubset({0, 1})


# ============================================================================
# EQUATION 3: NRZ Mapping
# ============================================================================


class TestNRZMapping:
    """Tests for Equation 3: nrz_mapping."""

    def test_zero_maps_to_minus_one(self):
        result = BluetoothEquations.nrz_mapping(np.array([0]))
        assert result[0] == -1.0

    def test_one_maps_to_plus_one(self):
        result = BluetoothEquations.nrz_mapping(np.array([1]))
        assert result[0] == 1.0

    def test_output_only_contains_pm_one(self):
        bits = np.array([0, 1, 0, 1, 1, 0])
        symbols = BluetoothEquations.nrz_mapping(bits)
        assert set(symbols).issubset({-1.0, 1.0})

    def test_output_dtype_is_float(self):
        result = BluetoothEquations.nrz_mapping(np.array([0, 1]))
        assert result.dtype == float


# ============================================================================
# EQUATION 4-5: Gaussian Filter and GFSK Modulation
# ============================================================================


class TestGaussianFilter:
    """Tests for Equations 4-5: Gaussian pulse shaping and GFSK."""

    def test_filter_response_shape(self):
        t = np.linspace(-1e-6, 1e-6, 100)
        h = BluetoothEquations.gaussian_filter_response(t)
        assert h.shape == t.shape

    def test_filter_is_non_negative(self):
        t = np.linspace(-1e-6, 1e-6, 100)
        h = BluetoothEquations.gaussian_filter_response(t)
        assert np.all(h >= 0)

    def test_apply_pulse_shaping_output_length(self):
        m = np.ones(10)
        shaped = BluetoothEquations.apply_pulse_shaping(m, samples_per_symbol=4)
        assert len(shaped) == len(m) * 4

    def test_gfsk_modulation_output_shape(self):
        m = np.ones(16)
        s = BluetoothEquations.gfsk_modulation(m, sample_duration=1e-8)
        assert s.shape == m.shape

    def test_gfsk_invalid_modulation_index_raises(self):
        m = np.ones(10)
        with pytest.raises(ValueError):
            BluetoothEquations.gfsk_modulation(m, modulation_index=0.1)


# ============================================================================
# EQUATION 6: AFH Frequency Map
# ============================================================================


class TestAFHFrequencyMap:
    """Tests for Equation 6: afh_frequency_map."""

    def test_channel_zero_returns_base_frequency(self):
        freq = BluetoothEquations.afh_frequency_map(0)
        assert freq == const.ISM_BAND_START

    def test_channel_39_upper_bound(self):
        freq = BluetoothEquations.afh_frequency_map(39)
        expected = const.ISM_BAND_START + 39 * const.CHANNEL_SEPARATION
        assert freq == expected

    def test_negative_channel_raises(self):
        with pytest.raises(ValueError):
            BluetoothEquations.afh_frequency_map(-1)

    def test_channel_40_raises(self):
        with pytest.raises(ValueError):
            BluetoothEquations.afh_frequency_map(40)

    def test_array_input(self):
        channels = np.array([0, 10, 20, 39])
        freqs = BluetoothEquations.afh_frequency_map(channels)
        assert freqs.shape == channels.shape


# ============================================================================
# EQUATION 7: CW Jammer
# ============================================================================


class TestCWJammer:
    """Tests for Equation 7: cw_jammer."""

    def test_output_shape(self):
        t = np.linspace(0, 1e-6, 100)
        j = RFChannelEquations.cw_jammer(t)
        assert j.shape == t.shape

    def test_amplitude_bound(self):
        t = np.linspace(0, 1e-6, 1000)
        amplitude = 0.5
        j = RFChannelEquations.cw_jammer(t, amplitude=amplitude)
        assert np.all(np.abs(j) <= amplitude + 1e-9)

    def test_zero_amplitude_produces_zeros(self):
        t = np.linspace(0, 1e-6, 100)
        j = RFChannelEquations.cw_jammer(t, amplitude=0.0)
        np.testing.assert_allclose(j, 0.0)


# ============================================================================
# EQUATIONS 8-9: AWGN and Thermal Noise
# ============================================================================


class TestNoiseEquations:
    """Tests for Equations 8-9: awgn and thermal_noise_power."""

    def test_awgn_output_shape(self):
        noise = RFChannelEquations.awgn(1000, variance=1e-10)
        assert len(noise) == 1000

    def test_awgn_mean_near_zero(self):
        noise = RFChannelEquations.awgn(50_000, variance=1.0)
        assert abs(np.mean(noise)) < 0.05

    def test_awgn_variance(self):
        variance = 0.25
        noise = RFChannelEquations.awgn(100_000, variance=variance)
        assert abs(np.var(noise) - variance) < 0.01

    def test_thermal_noise_power_positive(self):
        p_n = RFChannelEquations.thermal_noise_power()
        assert p_n > 0

    def test_thermal_noise_power_formula(self):
        """P_n = k * T * B must match direct computation."""
        p_n = RFChannelEquations.thermal_noise_power(
            temperature=290, bandwidth=1e6
        )
        expected = const.BOLTZMANN_CONSTANT * 290 * 1e6
        assert abs(p_n - expected) / expected < 1e-9


# ============================================================================
# EQUATIONS 10-13: Composite Signal and Power
# ============================================================================


class TestPowerEquations:
    """Tests for Equations 10-13: composite signal and power metrics."""

    def test_composite_signal_shape(self):
        s = np.ones(100)
        j = np.zeros(100)
        n = np.zeros(100)
        r = RFChannelEquations.composite_received_signal(s, j, n)
        assert len(r) == 100

    def test_composite_signal_with_zero_components(self):
        s = np.array([1.0, 2.0, 3.0])
        j = np.zeros(3)
        n = np.zeros(3)
        r = RFChannelEquations.composite_received_signal(s, j, n)
        np.testing.assert_allclose(r, s)

    def test_signal_power_positive(self):
        s = np.random.normal(0, 1, 1000)
        p = RFChannelEquations.signal_power(s)
        assert p > 0

    def test_received_power_equals_sum(self):
        """P_r ≈ P_s + P_j + P_n for uncorrelated signals."""
        s = np.random.normal(0, 1, 10_000)
        j = np.random.normal(0, 0.5, 10_000)
        n = np.random.normal(0, 0.1, 10_000)
        p_r = RFChannelEquations.received_power(s, j, n)
        p_sum = (
            RFChannelEquations.signal_power(s)
            + RFChannelEquations.jammer_power(j)
            + RFChannelEquations.noise_power(n)
        )
        # Correlated variance may cause small deviation; allow 5 %.
        assert abs(p_r - p_sum) / p_sum < 0.05


# ============================================================================
# EQUATIONS 14-16: Path Loss, Wavelength, RSSI
# ============================================================================


class TestPathLossEquations:
    """Tests for Equations 14-16."""

    def test_wavelength_2402mhz(self):
        """Wavelength at 2402 MHz ≈ 0.1248 m."""
        wavelength = RFChannelEquations.wavelength(2402e6)
        assert abs(wavelength - const.SPEED_OF_LIGHT / 2402e6) < 1e-12

    def test_friis_power_decreases_with_distance(self):
        p_close = RFChannelEquations.friis_path_loss(tx_power=10e-3, distance=10)
        p_far = RFChannelEquations.friis_path_loss(tx_power=10e-3, distance=100)
        assert p_close > p_far

    def test_friis_power_positive(self):
        p_rx = RFChannelEquations.friis_path_loss(tx_power=10e-3, distance=10)
        assert p_rx > 0

    def test_rssi_mapping_positive_power(self):
        rssi = RFChannelEquations.rssi_mapping(1e-6)
        # 10*log10(1e-6) + 30 = -60 + 30 = -30 dBm
        assert abs(rssi - (-30.0)) < 0.01

    def test_rssi_mapping_zero_power_returns_minimum(self):
        rssi = RFChannelEquations.rssi_mapping(0.0)
        assert rssi == -120


# ============================================================================
# EQUATIONS 17-19: SNR, JSR, SINR
# ============================================================================


class TestLinkRatioEquations:
    """Tests for Equations 17-19: snr, jsr, sinr."""

    def test_snr_formula(self):
        snr = RFChannelEquations.snr(1e-4, 1e-6)
        assert abs(snr - 100.0) < 1e-9

    def test_snr_zero_noise_returns_inf(self):
        assert RFChannelEquations.snr(1e-4, 0.0) == float("inf")

    def test_jsr_formula(self):
        jsr = RFChannelEquations.jsr(5e-3, 1e-3)
        assert abs(jsr - 5.0) < 1e-9

    def test_jsr_zero_signal_returns_inf(self):
        assert RFChannelEquations.jsr(1e-3, 0.0) == float("inf")

    def test_sinr_less_than_snr_when_jammer_present(self):
        ps, pj, pn = 1e-4, 1e-3, 1e-6
        snr = RFChannelEquations.snr(ps, pn)
        sinr = RFChannelEquations.sinr(ps, pj, pn)
        assert sinr < snr

    def test_sinr_equals_snr_with_zero_jammer(self):
        ps, pn = 1e-4, 1e-6
        sinr = RFChannelEquations.sinr(ps, 0.0, pn)
        snr = RFChannelEquations.snr(ps, pn)
        assert abs(sinr - snr) < 1e-12


# ============================================================================
# EQUATIONS 20-21: BER, PER
# ============================================================================


class TestLinkPerformance:
    """Tests for Equations 20-21 and helper estimators."""

    def test_ber_formula(self):
        ber = LinkPerformanceEquations.bit_error_rate(n_errors=10, n_bits=1000)
        assert abs(ber - 0.01) < 1e-9

    def test_ber_zero_bits_returns_zero(self):
        ber = LinkPerformanceEquations.bit_error_rate(n_errors=0, n_bits=0)
        assert ber == 0.0

    def test_per_formula(self):
        """PER = 1 - (1 - BER)^L."""
        ber = 0.01
        length = 216
        per = LinkPerformanceEquations.packet_error_rate(ber, length)
        expected = 1 - (1 - ber) ** length
        assert abs(per - expected) < 1e-9

    def test_per_zero_ber_gives_zero_per(self):
        per = LinkPerformanceEquations.packet_error_rate(ber=0.0, payload_length=216)
        assert per == 0.0

    def test_per_ber_one_gives_per_one(self):
        per = LinkPerformanceEquations.packet_error_rate(ber=1.0, payload_length=216)
        assert per == 1.0

    def test_ber_estimate_decreases_with_snr(self):
        ber_low = LinkPerformanceEquations.snr_to_ber_estimate(1.0)
        ber_high = LinkPerformanceEquations.snr_to_ber_estimate(100.0)
        assert ber_high < ber_low

    def test_ber_estimate_at_zero_snr(self):
        ber = LinkPerformanceEquations.snr_to_ber_estimate(0.0)
        assert ber == 0.5


# ============================================================================
# EQUATIONS 22-23: State Vector and Reward
# ============================================================================


class TestRLEquations:
    """Tests for Section 22-23: state_vector and reward_function."""

    def test_state_vector_length(self):
        state = ReinforcementLearningEquations.state_vector(
            rssi=-60, ps=1e-6, pj=0, pn=4e-15, pr=1e-6,
            distance=10, fc=2402e6, bandwidth=1e6, temperature=290,
            snr=250, jsr=0, sinr=250, ber=1e-5, per=0.002,
        )
        assert len(state) == 14

    def test_state_vector_dtype(self):
        state = ReinforcementLearningEquations.state_vector(
            rssi=-60, ps=1e-6, pj=0, pn=4e-15, pr=1e-6,
            distance=10, fc=2402e6, bandwidth=1e6, temperature=290,
            snr=250, jsr=0, sinr=250, ber=1e-5, per=0.002,
        )
        assert state.dtype == np.float32

    def test_normalize_state_clips_to_unit_interval(self):
        state = np.array([200.0, -10.0, 0.5])
        mins = np.array([0.0, 0.0, 0.0])
        maxs = np.array([100.0, 100.0, 1.0])
        normalised = ReinforcementLearningEquations.normalize_state(state, mins, maxs)
        assert np.all(normalised >= 0.0)
        assert np.all(normalised <= 1.0)

    def test_reward_positive_with_good_link(self):
        reward = ReinforcementLearningEquations.reward_function(
            packet_success_rate=0.99,
            sinr_db=20.0,
            tx_power=1e-3,
        )
        assert reward > 0

    def test_reward_decreases_with_high_tx_power(self):
        reward_low_pwr = ReinforcementLearningEquations.reward_function(
            packet_success_rate=0.9, sinr_db=10.0, tx_power=1e-3
        )
        reward_high_pwr = ReinforcementLearningEquations.reward_function(
            packet_success_rate=0.9, sinr_db=10.0, tx_power=100e-3
        )
        assert reward_high_pwr < reward_low_pwr

    def test_multi_objective_reward_components(self):
        result = ReinforcementLearningEquations.multi_objective_reward(
            psr=0.9, sinr_db=10.0, tx_power=10e-3
        )
        assert "throughput_reward" in result
        assert "quality_reward" in result
        assert "power_penalty" in result
        assert "total_reward" in result
        assert abs(
            result["total_reward"]
            - (result["throughput_reward"] + result["quality_reward"] - result["power_penalty"])
        ) < 1e-9
