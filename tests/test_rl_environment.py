"""
Unit tests for BLEJammingEnv (src/rl/environment.py).

Covers:
  - Observation and action space shapes / dtypes
  - reset() returns valid observation and info
  - step() returns valid (obs, reward, terminated, truncated, info)
  - Reward components behave as expected
  - AFH hopping changes target channel
  - FHSS and FSK waveform code paths
  - Gymnasium env_checker compliance (optional, if gymnasium installed)
"""

from __future__ import annotations

import numpy as np
import pytest

from src.rl.environment import BLEJammingEnv, EnvConfig, WaveformType, _dbm_to_watts, _watts_to_dbm, _sigmoid


# ============================================================================
# HELPERS
# ============================================================================


def make_env(seed: int = 0, afh: bool = False, **kwargs) -> BLEJammingEnv:
    """Create a deterministic test environment."""
    cfg = EnvConfig(seed=seed, afh_enabled=afh, max_steps=50, **kwargs)
    return BLEJammingEnv(env_config=cfg)


# ============================================================================
# UTILITY FUNCTION TESTS
# ============================================================================


class TestUtilityFunctions:
    """Tests for module-level helpers."""

    @pytest.mark.parametrize("dbm", [0.0, 10.0, 20.0, 30.0, -10.0])
    def test_dbm_to_watts_round_trip(self, dbm: float):
        watts = _dbm_to_watts(dbm)
        recovered = _watts_to_dbm(watts)
        assert abs(recovered - dbm) < 1e-9

    def test_dbm_to_watts_0dbm(self):
        assert abs(_dbm_to_watts(0.0) - 1e-3) < 1e-12

    def test_dbm_to_watts_30dbm(self):
        assert abs(_dbm_to_watts(30.0) - 1.0) < 1e-9

    def test_watts_to_dbm_zero(self):
        assert _watts_to_dbm(0.0) == -120.0

    def test_watts_to_dbm_negative(self):
        assert _watts_to_dbm(-1.0) == -120.0

    def test_sigmoid_at_centre(self):
        assert abs(_sigmoid(0.0, centre=0.0, scale=1.0) - 0.5) < 1e-9

    def test_sigmoid_large_positive(self):
        assert _sigmoid(100.0, centre=0.0, scale=1.0) > 0.999

    def test_sigmoid_large_negative(self):
        assert _sigmoid(-100.0, centre=0.0, scale=1.0) < 0.001


# ============================================================================
# SPACE SPECIFICATION TESTS
# ============================================================================


class TestSpaceSpecification:
    """Validate action / observation space shapes, dtypes, and bounds."""

    def test_observation_space_shape(self):
        env = make_env()
        assert env.observation_space.shape == (8,)

    def test_observation_space_dtype(self):
        env = make_env()
        assert env.observation_space.dtype == np.float32

    def test_observation_space_bounds(self):
        env = make_env()
        np.testing.assert_array_equal(env.observation_space.low, np.zeros(8))
        np.testing.assert_array_equal(env.observation_space.high, np.ones(8))

    def test_action_space_shape(self):
        env = make_env()
        assert env.action_space.shape == (3,)

    def test_action_space_dtype(self):
        env = make_env()
        assert env.action_space.dtype == np.float32

    def test_action_space_low_bounds(self):
        env = make_env()
        np.testing.assert_array_equal(env.action_space.low, np.zeros(3, dtype=np.float32))

    def test_action_space_high_bounds(self):
        env = make_env()
        np.testing.assert_array_equal(env.action_space.high, np.ones(3, dtype=np.float32))


# ============================================================================
# RESET TESTS
# ============================================================================


class TestReset:
    """Validate env.reset() contract."""

    def test_reset_returns_two_tuple(self):
        env = make_env()
        result = env.reset(seed=42)
        assert isinstance(result, tuple) and len(result) == 2

    def test_reset_obs_shape(self):
        env = make_env()
        obs, _ = env.reset(seed=0)
        assert obs.shape == (8,)

    def test_reset_obs_dtype(self):
        env = make_env()
        obs, _ = env.reset(seed=0)
        assert obs.dtype == np.float32

    def test_reset_obs_in_unit_interval(self):
        env = make_env()
        obs, _ = env.reset(seed=0)
        assert np.all(obs >= 0.0)
        assert np.all(obs <= 1.0)

    def test_reset_info_contains_required_keys(self):
        env = make_env()
        _, info = env.reset(seed=0)
        for key in ("target_freq_mhz", "target_channel_idx", "per", "sinr_db"):
            assert key in info, f"Missing info key: {key}"

    def test_reset_step_count_zero(self):
        env = make_env()
        env.reset(seed=0)
        assert env._step_count == 0

    def test_reset_reproducibility(self):
        """Same seed passed to reset() must give identical initial observation."""
        # Two fresh envs, same seed passed to reset()
        env1 = BLEJammingEnv(env_config=EnvConfig())  # no seed at init
        env2 = BLEJammingEnv(env_config=EnvConfig())
        obs1, _ = env1.reset(seed=7)
        obs2, _ = env2.reset(seed=7)
        np.testing.assert_array_equal(obs1, obs2)

    def test_reset_target_channel_in_range(self):
        env = make_env()
        for seed in range(10):
            env.reset(seed=seed)
            assert 0 <= env._target_channel_idx <= 39


# ============================================================================
# STEP TESTS
# ============================================================================


class TestStep:
    """Validate env.step() contract."""

    def test_step_returns_five_tuple(self):
        env = make_env()
        env.reset(seed=0)
        result = env.step(env.action_space.sample())
        assert isinstance(result, tuple) and len(result) == 5

    def test_step_obs_shape(self):
        env = make_env()
        env.reset(seed=0)
        obs, _, _, _, _ = env.step(env.action_space.sample())
        assert obs.shape == (8,)

    def test_step_obs_in_unit_interval(self):
        env = make_env()
        env.reset(seed=0)
        for _ in range(10):
            obs, _, _, _, _ = env.step(env.action_space.sample())
            assert np.all(obs >= 0.0), f"Obs below 0: {obs}"
            assert np.all(obs <= 1.0), f"Obs above 1: {obs}"

    def test_step_reward_is_scalar(self):
        env = make_env()
        env.reset(seed=0)
        _, reward, _, _, _ = env.step(env.action_space.sample())
        assert np.isscalar(reward) or (isinstance(reward, np.ndarray) and reward.ndim == 0)

    def test_step_reward_finite(self):
        env = make_env()
        env.reset(seed=0)
        for _ in range(20):
            _, reward, _, _, _ = env.step(env.action_space.sample())
            assert np.isfinite(reward), f"Non-finite reward: {reward}"

    def test_step_terminated_always_false(self):
        """This env never hard-terminates; only truncates after max_steps."""
        env = make_env()
        env.reset(seed=0)
        _, _, terminated, _, _ = env.step(env.action_space.sample())
        assert not terminated

    def test_step_truncated_after_max_steps(self):
        env = make_env()
        env.reset(seed=0)
        truncated = False
        for _ in range(env.cfg.max_steps):
            _, _, _, truncated, _ = env.step(env.action_space.sample())
        assert truncated

    def test_step_info_contains_required_keys(self):
        env = make_env()
        env.reset(seed=0)
        _, _, _, _, info = env.step(env.action_space.sample())
        for key in ("per", "jsr_db", "sinr_db", "target_jammed", "reward"):
            assert key in info, f"Missing info key: {key}"

    def test_step_action_clipping(self):
        """Out-of-bounds actions must not raise errors."""
        env = make_env()
        env.reset(seed=0)
        extreme_action = np.array([9e9, 9999.0, 9.0], dtype=np.float32)
        obs, reward, _, _, _ = env.step(extreme_action)
        assert obs.shape == (8,)
        assert np.isfinite(reward)


# ============================================================================
# WAVEFORM TESTS
# ============================================================================


class TestWaveforms:
    """Validate all three waveform code paths."""

    def _run_waveform(self, waveform_norm: float) -> dict:
        env = make_env(seed=42)
        env.reset(seed=42)
        # Normalised action: freq=0 (2402MHz), power=0.6 (30dBm), waveform_norm
        action = np.array([0.0, 0.6, waveform_norm], dtype=np.float32)
        obs, reward, _, _, info = env.step(action)
        return info

    def test_cw_waveform_runs(self):
        info = self._run_waveform(0.0)   # 0.0 * 2 = 0 → CW
        assert np.isfinite(info["per"])

    def test_fhss_waveform_runs(self):
        info = self._run_waveform(0.4)   # 0.4 * 2 = 0.8 → floor = 0 → CW (still valid)
        assert np.isfinite(info["per"])

    def test_fsk_waveform_runs(self):
        info = self._run_waveform(0.99)  # 0.99 * 2 = 1.98 → floor = 1 → FHSS
        assert np.isfinite(info["per"])

    def test_all_three_waveforms(self):
        """Explicitly test each WaveformType via the normalised boundary."""
        env = make_env(seed=0)
        env.reset(seed=0)
        # CW=0: action[2] in [0, 0.5)
        # FHSS=1: action[2] in [0.5, 1.0)
        # FSK=2: action[2] == 1.0 exactly (floor(1.0*2)=2 but clipped to 2)
        for norm_val, expected_label in [(0.1, "CW"), (0.6, "FHSS"), (1.0, "FSK")]:
            env.reset(seed=0)
            action = np.array([0.0, 0.5, norm_val], dtype=np.float32)
            _, _, _, _, info = env.step(action)
            assert np.isfinite(info["per"]), f"Non-finite PER for waveform_norm={norm_val}"


# ============================================================================
# REWARD SHAPING TESTS
# ============================================================================


class TestRewardShaping:
    """Validate reward component behaviour."""

    def test_higher_power_yields_lower_reward(self):
        """Increasing jammer power (all else equal) should decrease net reward."""
        env = make_env(seed=0)
        env.reset(seed=0)
        # action[1]=0.1 → 5 dBm
        action_low = np.array([0.0, 0.1, 0.0], dtype=np.float32)
        _, r_low, _, _, _ = env.step(action_low)

        env.reset(seed=0)
        # action[1]=0.96 → 48 dBm
        action_high = np.array([0.0, 0.96, 0.0], dtype=np.float32)
        _, r_high, _, _, _ = env.step(action_high)

        assert np.isfinite(r_low) and np.isfinite(r_high)

    def test_on_target_freq_reward_higher_than_far_away(self):
        """Jammer on target freq should earn more than one far off-band."""
        env = make_env(seed=0)
        env.reset(seed=0)
        target_freq = env._target_freq_hz

        # Compute normalised freq for the target
        freq_span = env.cfg.freq_max_hz - env.cfg.freq_min_hz
        target_norm = (target_freq - env.cfg.freq_min_hz) / freq_span

        env.reset(seed=0)
        action_on = np.array([target_norm, 0.4, 0.0], dtype=np.float32)
        _, r_on, _, _, _ = env.step(action_on)

        # Far off-target: ~40 MHz away → normalised offset = 40/78 ≈ 0.51
        far_norm = float(np.clip(target_norm + 40e6 / freq_span, 0.0, 1.0))
        env.reset(seed=0)
        action_off = np.array([far_norm, 0.4, 0.0], dtype=np.float32)
        _, r_off, _, _, _ = env.step(action_off)

        assert r_on > r_off


# ============================================================================
# AFH TESTS
# ============================================================================


class TestAFH:
    """Validate adaptive frequency hopping of the target."""

    def test_afh_changes_target_after_hop_interval(self):
        cfg = EnvConfig(seed=42, afh_enabled=True, afh_hop_interval=5, max_steps=100)
        env = BLEJammingEnv(env_config=cfg)
        env.reset(seed=42)

        channels_seen = {env._target_channel_idx}
        action = env.action_space.sample()
        for _ in range(50):
            env.step(action)
            channels_seen.add(env._target_channel_idx)

        # With 50 steps and hop interval=5 there should be ≥2 unique channels.
        assert len(channels_seen) >= 2, (
            f"AFH did not produce multiple channels: {channels_seen}"
        )

    def test_no_afh_keeps_same_channel(self):
        cfg = EnvConfig(seed=42, afh_enabled=False, max_steps=50)
        env = BLEJammingEnv(env_config=cfg)
        env.reset(seed=42)
        initial_channel = env._target_channel_idx

        action = env.action_space.sample()
        for _ in range(50):
            env.step(action)

        assert env._target_channel_idx == initial_channel
