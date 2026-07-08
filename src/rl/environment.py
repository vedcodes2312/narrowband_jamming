"""
Gymnasium Environment: BLE Narrowband Tone Jamming

Implements the environment shown in the architecture diagram:

    ┌─────────────────────────────────────────────────┐
    │          Gymnasium Environment Interface         │
    │                                                 │
    │  env.reset()              env.step(action)      │
    │  · Random target BLE freq · Apply jamming action│
    │  · Reset jammer params    · Compute reward      │
    │                                                 │
    │  State Space (observation)                      │
    │  · Target frequency (2.4–2.48 GHz)             │
    │  · Target signal strength (dBm)                 │
    │  · SNR of target signal                         │
    │  · Current jammer frequency                     │
    │  · Current jammer power                         │
    │  · Current waveform type                        │
    │  · Achieved JSR (dB)                           │
    │  · Achieved PER of target                       │
    │                                                 │
    │  Action Space (continuous)                      │
    │  · Jamming frequency [2.4–2.48 GHz]            │
    │  · Jamming power [0–50 dBm]                     │
    │  · Waveform type [0=CW, 1=FHSS, 2=FSK]        │
    │                                                 │
    │  Reward (jamming effectiveness)                 │
    │  · Frequency match bonus                        │
    │  · Signal suppression ratio (JSR dB)           │
    │  · Penalty for excessive power                  │
    │                                                 │
    │  Signal Simulation (NumPy / SciPy)              │
    │  · Bluetooth narrowband channel model           │
    └─────────────────────────────────────────────────┘

Agent perspective: The RL AGENT IS THE JAMMER.
Goal: disrupt the BLE link (maximise PER / minimise SINR)
      while spending as little power as possible.

Mathematical foundations:
  - Eq.  7 : CW jammer      j(t) = A_j · cos(2πf_j·t + φ)
  - Eq.  9 : Thermal noise  P_n = k·T·B
  - Eq. 15 : Friis loss     P_r = P_t·G_t·G_r·(λ/4πd)²
  - Eq. 17 : SNR            = P_s / P_n
  - Eq. 18 : JSR            = P_j / P_s
  - Eq. 19 : SINR           = P_s / (P_j + P_n)
  - Eq. 20 : BER            from SINR via Q-function
  - Eq. 21 : PER            = 1 − (1 − BER)^L

Author: Anonymous Research Laboratory
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.physics import constants as const
from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig
from src.utils.logger import LoggerFactory

logger = LoggerFactory.get_logger(__name__)


# ============================================================================
# WAVEFORM TYPE ENUM
# ============================================================================


class WaveformType(IntEnum):
    """
    Discrete jammer waveform types available to the agent.

    Attributes:
        CW:   Continuous-wave tone (spot jammer, Equation 7).
        FHSS: Frequency-hopping spread-spectrum sweeping jammer.
        FSK:  Frequency-shift keying barrage jammer (two-tone).
    """

    CW = 0
    FHSS = 1
    FSK = 2


# ============================================================================
# ENVIRONMENT CONFIGURATION
# ============================================================================


@dataclass
class EnvConfig:
    """
    All tuneable parameters for BLEJammingEnv.

    Attributes:
        max_steps:           Maximum steps per episode.
        target_distance_m:   Fixed BLE link distance (metres).
        target_tx_power_w:   Target BLE device transmit power (Watts).
        jammer_power_min_dbm: Minimum jammer power the agent can use (dBm).
        jammer_power_max_dbm: Maximum jammer power the agent can use (dBm).
        freq_min_hz:         Minimum jamming frequency (Hz).
        freq_max_hz:         Maximum jamming frequency (Hz).
        n_fhss_hops:         Number of frequency hops per step for FHSS waveform.
        fsk_offset_hz:       Frequency offset for FSK two-tone jammer (Hz).
        reward_w_freq:       Reward weight for frequency-match bonus.
        reward_w_jsr:        Reward weight for JSR (signal suppression) bonus.
        reward_w_power:      Reward weight for power-usage penalty.
        reward_w_per:        Reward weight for achieved PER.
        per_success_thresh:  PER above which the link is considered jammed.
        afh_enabled:         If True, target hops to a new channel every
                             ``afh_hop_interval`` steps (simulates AFH).
        afh_hop_interval:    Steps between target channel hops.
        seed:                Master RNG seed (None = non-deterministic).
    """

    max_steps: int = 200
    target_distance_m: float = 10.0
    target_tx_power_w: float = const.DEFAULT_TX_POWER

    # Action bounds
    jammer_power_min_dbm: float = 0.0
    jammer_power_max_dbm: float = 50.0
    freq_min_hz: float = const.ISM_BAND_START          # 2402 MHz
    freq_max_hz: float = const.ISM_BAND_START + (const.NUM_BLE_CHANNELS - 1) * const.CHANNEL_SEPARATION  # 2480 MHz

    # Waveform parameters
    n_fhss_hops: int = 5       # hops per step for FHSS mode
    fsk_offset_hz: float = 0.5e6  # ±500 kHz two-tone offset

    # Reward shaping weights
    reward_w_freq: float = 0.3   # frequency match contribution
    reward_w_jsr: float = 0.4    # JSR-based suppression contribution
    reward_w_power: float = 0.2  # power penalty weight
    reward_w_per: float = 0.1    # per achievement contribution

    # Episode termination / success
    per_success_thresh: float = 0.5  # PER > this → link jammed

    # Adaptive Frequency Hopping simulation
    afh_enabled: bool = True
    afh_hop_interval: int = 20   # steps between target channel hops

    # Reproducibility
    seed: int | None = None


# ============================================================================
# GYMNASIUM REGISTRATION
# ============================================================================

# Register so check_env's render-mode probe and gymnasium.make() both work.
try:
    import gymnasium as _gym
    _gym.register(
        id="BLEJamming-v0",
        entry_point="src.rl.environment:BLEJammingEnv",
        max_episode_steps=200,
    )
except Exception:  # already registered on reimport — safe to ignore
    pass


# ============================================================================
# OBSERVATION / ACTION NORMALISATION BOUNDS
# ============================================================================

# Observation component bounds (used for normalisation to [0, 1])
_OBS_BOUNDS: dict[str, tuple[float, float]] = {
    "target_freq":    (2402e6,   2480e6),
    "target_rssi":    (-120.0,   10.0),
    "target_snr_db":  (-30.0,    60.0),
    "jammer_freq":    (2402e6,   2480e6),
    "jammer_pwr_dbm": (0.0,      50.0),
    "waveform":       (0.0,      2.0),
    "jsr_db":         (-40.0,    60.0),
    "per":            (0.0,      1.0),
}

# Number of observation dimensions
_N_OBS = len(_OBS_BOUNDS)


# ============================================================================
# ENVIRONMENT
# ============================================================================


class BLEJammingEnv(gym.Env):
    """
    Gymnasium environment modelling a BLE narrowband tone jamming scenario.

    The agent controls a CW/FHSS/FSK jammer and must learn to suppress a
    BLE link by choosing:
      1. Jamming frequency  (2.4–2.48 GHz)
      2. Jamming power      (0–50 dBm)
      3. Waveform type      (CW=0, FHSS=1, FSK=2 — continuous, discretised)

    The target BLE device may optionally hop channels (AFH) to evade the
    jammer, making the problem non-stationary and requiring the agent to
    track and react to the target.

    Observation (8-D Box, normalised to [0, 1]):
        [target_freq_norm, target_rssi_norm, target_snr_db_norm,
         jammer_freq_norm, jammer_pwr_norm, waveform_norm,
         jsr_db_norm, per]

    Action (3-D Box, **normalised to [0, 1]** — SB3/Gymnasium recommended):
        [freq_norm      ∈ [0, 1]  → maps to [2402e6, 2480e6] Hz internally,
         power_norm     ∈ [0, 1]  → maps to [0, 50] dBm internally,
         waveform_norm  ∈ [0, 1]  → {0=CW, 1=FHSS, 2=FSK} via floor(v*2)]

    Reward:
        R = w_freq · freq_match + w_jsr · jsr_score
            + w_per · per_score - w_power · power_cost

    Metadata:
        render_modes: ["ansi"]
    """

    metadata = {"render_modes": ["ansi"]}

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __init__(
        self,
        env_config: EnvConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        """
        Initialise the BLE Jamming environment.

        Args:
            env_config: Environment configuration. Defaults to ``EnvConfig()``.
            render_mode: Gymnasium render mode. Supports ``"ansi"``.
        """
        super().__init__()

        self.cfg = env_config or EnvConfig()
        self.render_mode = render_mode

        # ----- RNG -------------------------------------------------------
        # Use self.np_random — the Gymnasium-standard Generator seeded by
        # super().reset(seed=...).  We call super().reset() here once to
        # initialise it; it will be re-seeded properly in reset().
        super().reset(seed=self.cfg.seed)

        # ----- Action space (3-D normalised Box [0,1]) -------------------
        # Normalised to [0,1] per SB3/Gymnasium best-practice recommendation.
        # Denormalisation to physical units happens inside step().
        #   action[0]: freq_norm   [0,1] → [freq_min_hz, freq_max_hz]
        #   action[1]: power_norm  [0,1] → [power_min_dbm, power_max_dbm]
        #   action[2]: waveform    [0,1] → floor(v*2) ∈ {0,1,2}
        self.action_space = spaces.Box(
            low=np.zeros(3, dtype=np.float32),
            high=np.ones(3, dtype=np.float32),
            dtype=np.float32,
        )

        # ----- Observation space (8-D normalised Box) --------------------
        self.observation_space = spaces.Box(
            low=np.zeros(_N_OBS, dtype=np.float32),
            high=np.ones(_N_OBS, dtype=np.float32),
            dtype=np.float32,
        )

        # ----- Internal state --------------------------------------------
        self._step_count: int = 0
        self._target_channel_idx: int = 0
        self._target_freq_hz: float = const.ISM_BAND_START
        self._last_sim_result: dict[str, Any] = {}
        self._last_action: np.ndarray = np.zeros(3, dtype=np.float32)
        self._last_obs: np.ndarray = np.zeros(_N_OBS, dtype=np.float32)
        self._cumulative_reward: float = 0.0

        # Physics engine — will be fully configured inside reset()
        self._sim_config = SimulationConfig(
            tx_power=self.cfg.target_tx_power_w,
            distance=self.cfg.target_distance_m,
            enable_jammer=True,
        )
        self._engine = BLEPhysicsEngine(self._sim_config)

        logger.info(
            "BLEJammingEnv created | max_steps=%d | AFH=%s",
            self.cfg.max_steps, self.cfg.afh_enabled,
        )

    # ------------------------------------------------------------------
    # Gymnasium core methods
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Reset the environment for a new episode.

        - Selects a random initial BLE target channel.
        - Resets the jammer to default parameters.
        - Runs one baseline simulation step (jammer OFF) to get the initial
          target signal observation.

        Args:
            seed: Optional seed to reinitialise the RNG.
            options: Unused; kept for API compatibility.

        Returns:
            Tuple of (initial_observation, info_dict).
        """
        # super().reset() re-seeds self.np_random (the standard Gymnasium RNG)
        # which is then used for ALL random choices in this environment.
        super().reset(seed=seed)

        # Random target BLE channel — use self.np_random (Gymnasium standard)
        self._target_channel_idx = int(
            self.np_random.integers(0, const.NUM_BLE_CHANNELS)
        )
        self._target_freq_hz = self._channel_to_freq(self._target_channel_idx)

        # Reset counters
        self._step_count = 0
        self._cumulative_reward = 0.0

        # Reset jammer to a random initial configuration
        jammer_freq = float(
            self.np_random.uniform(self.cfg.freq_min_hz, self.cfg.freq_max_hz)
        )
        jammer_power_w = _dbm_to_watts(
            float(self.np_random.uniform(
                self.cfg.jammer_power_min_dbm, self.cfg.jammer_power_max_dbm
            ))
        )

        self._apply_config(
            target_freq=self._target_freq_hz,
            jammer_freq=jammer_freq,
            jammer_power_w=jammer_power_w,
            waveform=WaveformType.CW,
        )

        self._last_sim_result = self._engine.simulate_packet(
            seed=int(self.np_random.integers(0, 2**31))
        )
        obs = self._build_observation(
            jammer_freq=jammer_freq,
            jammer_power_dbm=_watts_to_dbm(jammer_power_w),
            waveform=WaveformType.CW,
        )
        self._last_obs = obs

        info = self._build_info(
            jammer_freq=jammer_freq,
            jammer_power_dbm=_watts_to_dbm(jammer_power_w),
            waveform=WaveformType.CW,
        )

        logger.debug(
            "Episode reset | target_ch=%d (%.0f MHz)",
            self._target_channel_idx, self._target_freq_hz / 1e6,
        )
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """
        Execute one jamming action and advance the environment.

        The action vector encodes:
          - action[0]: jamming frequency (Hz)       — clipped to ISM band
          - action[1]: jamming power (dBm)          — clipped to [0, 50]
          - action[2]: waveform type (continuous)   — floor → {0,1,2}

        For FHSS waveform the environment averages over ``n_fhss_hops``
        randomly chosen ISM-band frequencies. For FSK waveform two tones
        are placed symmetrically around the chosen frequency.

        Args:
            action: 3-D float32 array from the agent policy.

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        # Clip normalised action to [0, 1]^3
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._last_action = action

        # Denormalise to physical units
        jammer_freq_hz = float(
            self.cfg.freq_min_hz
            + action[0] * (self.cfg.freq_max_hz - self.cfg.freq_min_hz)
        )
        jammer_power_dbm = float(
            self.cfg.jammer_power_min_dbm
            + action[1] * (self.cfg.jammer_power_max_dbm - self.cfg.jammer_power_min_dbm)
        )
        # action[2] ∈ [0,1] → floor(v*2) gives {0,1,2}; clip keeps it at 2 max
        waveform = WaveformType(int(np.floor(np.clip(action[2] * 2, 0, 2))))

        # AFH: target hops channel every N steps
        if (
            self.cfg.afh_enabled
            and self._step_count > 0
            and self._step_count % self.cfg.afh_hop_interval == 0
        ):
            self._target_channel_idx = int(
                self.np_random.integers(0, const.NUM_BLE_CHANNELS)
            )
            self._target_freq_hz = self._channel_to_freq(self._target_channel_idx)
            logger.debug(
                "AFH hop → channel %d (%.0f MHz)",
                self._target_channel_idx, self._target_freq_hz / 1e6,
            )

        # Simulate the jammed channel
        effective_jsr_db, per = self._simulate_jammed_step(
            jammer_freq_hz=jammer_freq_hz,
            jammer_power_dbm=jammer_power_dbm,
            waveform=waveform,
        )

        # Compute reward
        reward = self._compute_reward(
            jammer_freq_hz=jammer_freq_hz,
            jammer_power_dbm=jammer_power_dbm,
            effective_jsr_db=effective_jsr_db,
            per=per,
        )
        self._cumulative_reward += reward

        # Build observation
        obs = self._build_observation(
            jammer_freq=jammer_freq_hz,
            jammer_power_dbm=jammer_power_dbm,
            waveform=waveform,
        )
        self._last_obs = obs

        # Termination
        self._step_count += 1
        truncated = self._step_count >= self.cfg.max_steps
        terminated = False  # No hard termination; jammer keeps trying

        info = self._build_info(
            jammer_freq=jammer_freq_hz,
            jammer_power_dbm=jammer_power_dbm,
            waveform=waveform,
        )
        info["reward"] = reward
        info["cumulative_reward"] = self._cumulative_reward

        return obs, reward, terminated, truncated, info

    def render(self) -> str | None:
        """
        Render a concise text summary of the current state.

        Returns:
            ANSI string if render_mode == "ansi", else None.
        """
        if self.render_mode != "ansi":
            return None

        sim = self._last_sim_result
        return (
            f"[Step {self._step_count:>3d}] "
            f"Target: {self._target_freq_hz / 1e6:.0f} MHz | "
            f"RSSI: {sim.get('rssi', 0.0):.1f} dBm | "
            f"SINR: {sim.get('sinr_db', 0.0):.1f} dB | "
            f"PER: {sim.get('per', 0.0):.3f} | "
            f"JSR: {sim.get('jsr_db', -99.0):.1f} dB"
        )

    def close(self) -> None:
        """Clean up resources (no-op for this environment)."""
        pass

    # ------------------------------------------------------------------
    # Internal simulation helpers
    # ------------------------------------------------------------------

    def _simulate_jammed_step(
        self,
        jammer_freq_hz: float,
        jammer_power_dbm: float,
        waveform: WaveformType,
    ) -> tuple[float, float]:
        """
        Run the physics simulation for the current action.

        For CW: single-tone at ``jammer_freq_hz``.
        For FHSS: average over ``n_fhss_hops`` random tones.
        For FSK: two tones at ±``fsk_offset_hz`` around ``jammer_freq_hz``.

        Args:
            jammer_freq_hz: Centre frequency of the jammer (Hz).
            jammer_power_dbm: Total jammer transmit power (dBm).
            waveform: Waveform type enum value.

        Returns:
            Tuple of (effective_jsr_db, per).
        """
        jammer_power_w = _dbm_to_watts(jammer_power_dbm)

        if waveform == WaveformType.CW:
            self._apply_config(
                target_freq=self._target_freq_hz,
                jammer_freq=jammer_freq_hz,
                jammer_power_w=jammer_power_w,
                waveform=waveform,
            )
            result = self._engine.simulate_packet(
                seed=int(self.np_random.integers(0, 2**31))
            )
            self._last_sim_result = result
            return float(result.get("jsr_db", -99.0)), float(result["per"])

        elif waveform == WaveformType.FHSS:
            # Average over multiple random hops within ISM band
            jsr_list, per_list = [], []
            hop_power_w = jammer_power_w / self.cfg.n_fhss_hops
            for _ in range(self.cfg.n_fhss_hops):
                hop_freq = float(
                    self.np_random.uniform(self.cfg.freq_min_hz, self.cfg.freq_max_hz)
                )
                self._apply_config(
                    target_freq=self._target_freq_hz,
                    jammer_freq=hop_freq,
                    jammer_power_w=hop_power_w,
                    waveform=waveform,
                )
                r = self._engine.simulate_packet(
                    seed=int(self.np_random.integers(0, 2**31))
                )
                jsr_list.append(r.get("jsr_db", -99.0))
                per_list.append(r["per"])
            self._last_sim_result = r  # keep last hop result for observation
            return float(np.mean(jsr_list)), float(np.mean(per_list))

        else:  # FSK — two tones
            results_per = []
            results_jsr = []
            for offset_sign in (+1, -1):
                tone_freq = jammer_freq_hz + offset_sign * self.cfg.fsk_offset_hz
                tone_freq = float(np.clip(tone_freq, self.cfg.freq_min_hz, self.cfg.freq_max_hz))
                tone_power_w = jammer_power_w / 2.0
                self._apply_config(
                    target_freq=self._target_freq_hz,
                    jammer_freq=tone_freq,
                    jammer_power_w=tone_power_w,
                    waveform=waveform,
                )
                r = self._engine.simulate_packet(
                    seed=int(self.np_random.integers(0, 2**31))
                )
                results_per.append(r["per"])
                results_jsr.append(r.get("jsr_db", -99.0))
            self._last_sim_result = r
            # Worst-case PER (max between two tones reaching target)
            return float(np.mean(results_jsr)), float(np.max(results_per))

    def _apply_config(
        self,
        target_freq: float,
        jammer_freq: float,
        jammer_power_w: float,
        waveform: WaveformType,
    ) -> None:
        """
        Update the physics engine SimulationConfig in-place.

        Args:
            target_freq:   Target BLE carrier frequency (Hz).
            jammer_freq:   Jammer centre frequency (Hz).
            jammer_power_w: Jammer transmit power (Watts).
            waveform:      Waveform type (changes jammer behaviour in engine).
        """
        cfg = self._sim_config
        cfg.carrier_frequency = target_freq
        cfg.jammer_frequency = jammer_freq
        cfg.jammer_power = jammer_power_w
        cfg.enable_jammer = True

        # Waveform-specific amplitude scaling
        # CW: full amplitude on one tone → sqrt(2P)
        # FHSS/FSK: handled by power splitting in _simulate_jammed_step
        cfg.jammer_amplitude = math.sqrt(2.0 * jammer_power_w) if jammer_power_w > 0 else 0.0

        # Recompute thermal noise power (lightweight — no full engine re-init)
        from src.physics.equations import RFChannelEquations
        self._engine.noise_power = RFChannelEquations.thermal_noise_power(
            cfg.temperature, const.RECEIVER_BANDWIDTH
        )

    # ------------------------------------------------------------------
    # Reward function
    # ------------------------------------------------------------------

    def _compute_reward(
        self,
        jammer_freq_hz: float,
        jammer_power_dbm: float,
        effective_jsr_db: float,
        per: float,
    ) -> float:
        """
        Composite jamming-effectiveness reward (Equation 23 variant).

        R = w_freq · freq_match_score
            + w_jsr  · jsr_score
            + w_per  · per_score
            - w_power · power_cost

        All component scores are normalised to [0, 1] before weighting.

        Args:
            jammer_freq_hz:   Jammer centre frequency chosen by agent (Hz).
            jammer_power_dbm: Jammer power chosen by agent (dBm).
            effective_jsr_db: Achieved JSR against the target link (dB).
            per:              Achieved Packet Error Rate of target.

        Returns:
            Scalar reward.
        """
        # 1. Frequency-match bonus — Gaussian shaped around target frequency.
        #    Peak = 1.0 when jammer is exactly on target; decays over ±2 MHz.
        freq_error_hz = abs(jammer_freq_hz - self._target_freq_hz)
        freq_match = math.exp(-(freq_error_hz ** 2) / (2 * (2e6) ** 2))

        # 2. JSR-based signal suppression score (clipped logistic mapping).
        #    JSR > 10 dB → score ≈ 1.0; JSR < -10 dB → score ≈ 0.0.
        jsr_score = _sigmoid(effective_jsr_db, centre=0.0, scale=5.0)

        # 3. PER achievement score — linear, already in [0, 1].
        per_score = float(np.clip(per, 0.0, 1.0))

        # 4. Power cost — normalised to [0, 1] then penalised.
        power_norm = (jammer_power_dbm - self.cfg.jammer_power_min_dbm) / max(
            self.cfg.jammer_power_max_dbm - self.cfg.jammer_power_min_dbm, 1e-9
        )
        power_cost = float(np.clip(power_norm, 0.0, 1.0))

        reward = (
            self.cfg.reward_w_freq  * freq_match
            + self.cfg.reward_w_jsr   * jsr_score
            + self.cfg.reward_w_per   * per_score
            - self.cfg.reward_w_power * power_cost
        )
        return float(reward)

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _build_observation(
        self,
        jammer_freq: float,
        jammer_power_dbm: float,
        waveform: WaveformType,
    ) -> np.ndarray:
        """
        Build and normalise the 8-D observation vector.

        Raw values → normalised to [0, 1] using ``_OBS_BOUNDS``.

        Args:
            jammer_freq:      Current jammer centre frequency (Hz).
            jammer_power_dbm: Current jammer power (dBm).
            waveform:         Current waveform type.

        Returns:
            Float32 array of shape (8,) clipped to [0, 1].
        """
        sim = self._last_sim_result
        rssi = float(sim.get("rssi", -120.0))
        snr_db = float(sim.get("snr_db", -30.0))
        jsr_db = float(sim.get("jsr_db", -40.0))
        per = float(sim.get("per", 0.0))

        raw = np.array([
            self._target_freq_hz,
            rssi,
            snr_db,
            jammer_freq,
            jammer_power_dbm,
            float(waveform),
            jsr_db,
            per,
        ], dtype=np.float64)

        # Normalise each component using its bounds
        obs = np.empty(_N_OBS, dtype=np.float32)
        for i, (key, (lo, hi)) in enumerate(_OBS_BOUNDS.items()):
            span = hi - lo
            obs[i] = float(np.clip((raw[i] - lo) / max(span, 1e-12), 0.0, 1.0))

        return obs

    # ------------------------------------------------------------------
    # Info dict builder
    # ------------------------------------------------------------------

    def _build_info(
        self,
        jammer_freq: float,
        jammer_power_dbm: float,
        waveform: WaveformType,
    ) -> dict[str, Any]:
        """
        Build the info dictionary for the current step.

        Args:
            jammer_freq:      Jammer frequency (Hz).
            jammer_power_dbm: Jammer power (dBm).
            waveform:         Waveform type.

        Returns:
            Dictionary of diagnostic values.
        """
        sim = self._last_sim_result
        return {
            "step": self._step_count,
            "target_channel_idx": self._target_channel_idx,
            "target_freq_mhz": self._target_freq_hz / 1e6,
            "jammer_freq_mhz": jammer_freq / 1e6,
            "jammer_power_dbm": jammer_power_dbm,
            "waveform": waveform.name if isinstance(waveform, WaveformType) else waveform,
            "rssi_dbm": sim.get("rssi", -120.0),
            "snr_db": sim.get("snr_db", -30.0),
            "sinr_db": sim.get("sinr_db", -30.0),
            "jsr_db": sim.get("jsr_db", -99.0),
            "ber": sim.get("ber", 0.0),
            "per": sim.get("per", 0.0),
            "psr": sim.get("psr", 1.0),
            "target_jammed": sim.get("per", 0.0) >= self.cfg.per_success_thresh,
        }

    # ------------------------------------------------------------------
    # ANSI renderer
    # ------------------------------------------------------------------

    def _render_ansi(self, info: dict[str, Any]) -> None:
        """Print a concise step summary to stdout."""
        jammed_marker = "✓ JAMMED" if info.get("target_jammed") else "  active"
        print(
            f"[{info['step']:>3d}] "
            f"Target: {info['target_freq_mhz']:.0f} MHz | "
            f"Jammer: {info['jammer_freq_mhz']:.1f} MHz "
            f"@ {info['jammer_power_dbm']:.1f} dBm [{info['waveform']}] | "
            f"SINR: {info['sinr_db']:.1f} dB | "
            f"PER: {info['per']:.3f} | "
            f"JSR: {info['jsr_db']:.1f} dB | "
            f"{jammed_marker}"
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _channel_to_freq(channel_idx: int) -> float:
        """
        Convert a BLE channel index [0–39] to centre frequency (Hz).

        Implements Equation 6: f_k = f_0 + k·Δf.

        Args:
            channel_idx: BLE channel index in [0, 39].

        Returns:
            Centre frequency in Hz.
        """
        return const.ISM_BAND_START + channel_idx * const.CHANNEL_SEPARATION


# ============================================================================
# MODULE-LEVEL UTILITY FUNCTIONS
# ============================================================================


def _dbm_to_watts(dbm: float) -> float:
    """
    Convert power from dBm to Watts.

    Formula: P_W = 10^((P_dBm - 30) / 10)

    Args:
        dbm: Power in dBm.

    Returns:
        Power in Watts (always ≥ 0).
    """
    return max(10.0 ** ((dbm - 30.0) / 10.0), 0.0)


def _watts_to_dbm(watts: float) -> float:
    """
    Convert power from Watts to dBm.

    Formula: P_dBm = 10·log10(P_W) + 30

    Args:
        watts: Power in Watts.

    Returns:
        Power in dBm. Returns −120 dBm for zero or negative input.
    """
    if watts <= 0:
        return -120.0
    return 10.0 * math.log10(watts) + 30.0


def _sigmoid(x: float, centre: float = 0.0, scale: float = 1.0) -> float:
    """
    Logistic sigmoid function shifted and scaled.

    σ(x) = 1 / (1 + exp(-(x - centre) / scale))

    Args:
        x:      Input value.
        centre: Inflection point (sigmoid = 0.5 here).
        scale:  Steepness factor.

    Returns:
        Value in (0, 1).
    """
    return 1.0 / (1.0 + math.exp(-float(np.clip((x - centre) / scale, -500, 500))))
