"""
Quick-start demo: BLE Narrowband Tone Jamming Environment.

Runs a single episode with a random policy and prints each step,
then runs a second episode with a "smart" heuristic that always
points the jammer at the known target frequency.

Usage:
    python scripts/demo_rl_env.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on the path when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from src.rl.environment import BLEJammingEnv, EnvConfig, WaveformType


def run_random_policy(n_steps: int = 20) -> None:
    """Run the environment for N steps with a uniform random policy."""
    print("\n" + "=" * 70)
    print("  RANDOM POLICY — BLE Jamming Environment Demo")
    print("=" * 70)

    cfg = EnvConfig(
        seed=42,
        max_steps=n_steps,
        afh_enabled=True,
        afh_hop_interval=7,
    )
    env = BLEJammingEnv(env_config=cfg, render_mode="ansi")
    obs, info = env.reset(seed=42)

    print(f"\n  Initial target: {info['target_freq_mhz']:.0f} MHz "
          f"(channel {info['target_channel_idx']})")
    print(f"  Observation shape : {obs.shape}")
    print(f"  Action space      : {env.action_space}")
    print()

    total_reward = 0.0
    jammed_steps = 0

    for step in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if info["target_jammed"]:
            jammed_steps += 1
        if terminated or truncated:
            break

    print(f"\n  Total reward    : {total_reward:.4f}")
    print(f"  Steps jammed    : {jammed_steps}/{n_steps}")
    env.close()


def run_heuristic_policy(n_steps: int = 20) -> None:
    """
    Heuristic: always set jammer frequency = target frequency, max power.

    This is an oracle policy — in the real RL task the agent must infer
    the target frequency from the observation.
    """
    print("\n" + "=" * 70)
    print("  ORACLE HEURISTIC — Jammer on target frequency, max power")
    print("=" * 70)

    cfg = EnvConfig(
        seed=0,
        max_steps=n_steps,
        afh_enabled=True,
        afh_hop_interval=7,
    )
    env = BLEJammingEnv(env_config=cfg, render_mode="ansi")
    obs, info = env.reset(seed=0)

    print(f"\n  Initial target: {info['target_freq_mhz']:.0f} MHz\n")

    total_reward = 0.0
    jammed_steps = 0

    for step in range(n_steps):
        # Oracle: read target freq directly from environment state
        target_freq = env._target_freq_hz
        action = np.array(
            [target_freq, 30.0, float(WaveformType.CW)],
            dtype=np.float32,
        )
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if info["target_jammed"]:
            jammed_steps += 1
        if terminated or truncated:
            break

    print(f"\n  Total reward    : {total_reward:.4f}")
    print(f"  Steps jammed    : {jammed_steps}/{n_steps}")
    env.close()


def show_env_summary() -> None:
    """Print a summary of the environment specification."""
    env = BLEJammingEnv()
    print("\n" + "=" * 70)
    print("  ENVIRONMENT SPECIFICATION SUMMARY")
    print("=" * 70)
    print(f"  Observation space : {env.observation_space}")
    print(f"  Action space      : {env.action_space}")
    print(f"\n  Observation components (all normalised to [0, 1]):")
    labels = [
        "target_freq_norm  (2402–2480 MHz)",
        "target_rssi_norm  (-120–10 dBm)",
        "target_snr_db_norm(-30–60 dB)",
        "jammer_freq_norm  (2402–2480 MHz)",
        "jammer_pwr_norm   (0–50 dBm)",
        "waveform_norm     (CW=0, FHSS=1, FSK=2)",
        "jsr_db_norm       (-40–60 dB)",
        "per               (0–1)",
    ]
    for i, label in enumerate(labels):
        print(f"    [{i}] {label}")
    print(f"\n  Action components (raw physical values):")
    print(f"    [0] jamming_frequency_hz  ∈ [2402e6, 2480e6]")
    print(f"    [1] jamming_power_dbm     ∈ [0, 50]")
    print(f"    [2] waveform_continuous   ∈ [0, 2]  → floor → CW/FHSS/FSK")
    print()
    env.close()


if __name__ == "__main__":
    show_env_summary()
    run_random_policy(n_steps=15)
    run_heuristic_policy(n_steps=15)
