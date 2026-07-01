"""
Bluetooth BLE Jamming - Core Mathematical Equations
Implements Equations 1-23 from the technical specification
Reference: Anonymized_BLE_Jamming_Mathematical_Specification.pdf
"""

import numpy as np
from typing import Tuple, Union, Optional
import math
from . import constants as const


class BluetoothEquations:
    """
    Implements core Bluetooth transceiver chain equations for BLE v5.4
    Category 1: Transmitter Chain (Equations 1-6)
    """

    # ========================================================================
    # EQUATION 1: Binary Source Vector
    # ========================================================================
    @staticmethod
    def binary_source_vector(n_bits: int, seed: Optional[int] = None) -> np.ndarray:
        """
        Equation 1: Generate baseline information payload block sequence
        
        b = [b1, b2, ..., bN]
        
        Args:
            n_bits: Number of bits to generate (N)
            seed: Random seed for reproducibility
            
        Returns:
            Binary vector b where b_i ∈ {0, 1}
        """
        if seed is not None:
            np.random.seed(seed)
        return np.random.randint(0, 2, size=n_bits)

    # ========================================================================
    # EQUATION 2: Data Whitening (LFSR Scrambler)
    # ========================================================================
    @staticmethod
    def data_whitening(b: np.ndarray, p: np.ndarray) -> np.ndarray:
        """
        Equation 2: Data Whitening Protocol via Linear Feedback Shift Register
        
        w_i = b_i ⊕ p_i
        
        Args:
            b: Input binary vector (Link Layer boundary)
            p: Pseudo-random sequence from shift register polynomial
            
        Returns:
            Whitened bitstream w for transmission
        """
        if len(b) != len(p):
            raise ValueError(f"b and p must have same length: {len(b)} vs {len(p)}")
        
        # Bitwise XOR operation
        w = np.bitwise_xor(b.astype(int), p.astype(int))
        return w

    @staticmethod
    def lfsr_sequence(length: int, polynomial: list, seed: int = 1) -> np.ndarray:
        """
        Generate pseudo-random sequence from LFSR polynomial
        BLE uses a specific 39-bit polynomial defined in specification
        
        Args:
            length: Length of sequence to generate
            polynomial: Tap positions for LFSR (standard: [39, 38, 21, 20])
            seed: Initial state
            
        Returns:
            Pseudo-random binary sequence
        """
        state = seed
        sequence = []
        
        for _ in range(length):
            # XOR feedback from tap positions
            feedback = 0
            for tap in polynomial:
                feedback ^= (state >> (tap - 1)) & 1
            
            # Shift and insert feedback
            state = ((feedback << (polynomial[0] - 1)) | (state >> 1)) & ((1 << polynomial[0]) - 1)
            sequence.append(feedback)
        
        return np.array(sequence)

    # ========================================================================
    # EQUATION 3: Non-Return-to-Zero (NRZ) Mapping
    # ========================================================================
    @staticmethod
    def nrz_mapping(w: np.ndarray) -> np.ndarray:
        """
        Equation 3: Translate logical binary to bipolar NRZ symbols
        
        m_i = 2*w_i - 1
        
        Args:
            w: Whitened binary vector
            
        Returns:
            Bipolar NRZ symbols m_i ∈ {-1, +1}
        """
        m = 2 * w.astype(float) - 1
        return m

    # ========================================================================
    # EQUATION 4: Continuous-Time Gaussian Filter Impulse Response
    # ========================================================================
    @staticmethod
    def gaussian_filter_response(t: np.ndarray, alpha: Optional[float] = None,
                                 bandwidth: float = 1e6,
                                 symbol_duration: float = 1e-6) -> np.ndarray:
        """
        Equation 4: Gaussian pulse-shaping filter impulse response
        
        h(t) = (√π / α) * exp(-π² * t² / α²)
        
        α = √(ln(2)/2) * (1 / (B*T))
        
        Args:
            t: Time vector
            alpha: Filter parameter (computed from bandwidth if None)
            bandwidth: 3dB bandwidth constraint
            symbol_duration: Single symbol duration T
            
        Returns:
            Impulse response h(t)
        """
        if alpha is None:
            # BLE specification: B*T = 0.5
            b_t = const.BANDWIDTH_TIME_PRODUCT
            alpha = math.sqrt(math.log(2) / 2) * (1 / (b_t / symbol_duration))
        
        # Gaussian filter formula
        sqrt_pi = np.sqrt(np.pi)
        exponent = -np.pi**2 * t**2 / alpha**2
        h = (sqrt_pi / alpha) * np.exp(exponent)
        
        return h

    @staticmethod
    def apply_pulse_shaping(m: np.ndarray, symbol_duration: float = 1e-6,
                           samples_per_symbol: int = 16) -> np.ndarray:
        """
        Apply Gaussian pulse shaping filter to NRZ symbols
        
        m(t) = Σ_i m_i * h(t - i*T)
        
        Args:
            m: NRZ symbol vector
            symbol_duration: Symbol duration T
            samples_per_symbol: Oversampling factor
            
        Returns:
            Pulse-shaped baseband signal
        """
        # Create time vector for one symbol
        sample_duration = symbol_duration / samples_per_symbol
        t_symbol = np.arange(0, symbol_duration, sample_duration)
        
        # Generate Gaussian filter response for one symbol
        h = BluetoothEquations.gaussian_filter_response(
            t_symbol, bandwidth=1/symbol_duration, symbol_duration=symbol_duration
        )
        
        # Normalize filter
        h = h / np.sum(h)
        
        # Convolve each symbol with pulse-shaping filter
        total_samples = len(m) * samples_per_symbol
        shaped_signal = np.zeros(total_samples)
        
        for i, symbol in enumerate(m):
            start_idx = i * samples_per_symbol
            end_idx = start_idx + len(h)
            if end_idx <= total_samples:
                shaped_signal[start_idx:end_idx] += symbol * h
        
        return shaped_signal

    # ========================================================================
    # EQUATION 5: GFSK Continuous Phase Modulated Waveform
    # ========================================================================
    @staticmethod
    def gfsk_modulation(m: np.ndarray, carrier_freq: float = const.DEFAULT_CARRIER_FREQUENCY,
                       amplitude: float = const.DEFAULT_TX_AMPLITUDE,
                       modulation_index: float = const.MODULATION_INDEX_NOMINAL,
                       sample_duration: float = 1e-8) -> np.ndarray:
        """
        Equation 5: GFSK modulated waveform
        
        s(t) = A_s * cos(2π*f_c*t + 2π*h*∫m(τ)dτ)
        
        Args:
            m: Baseband modulating signal
            carrier_freq: RF carrier center frequency f_c
            amplitude: Constant envelope signal amplitude A_s
            modulation_index: Frequency deviation control h
            sample_duration: Sample time interval
            
        Returns:
            Transmitted GFSK voltage waveform s(t)
        """
        # Validation
        if not const.MODULATION_INDEX_MIN <= modulation_index <= const.MODULATION_INDEX_MAX:
            raise ValueError(f"Modulation index must be in [{const.MODULATION_INDEX_MIN}, "
                           f"{const.MODULATION_INDEX_MAX}]")
        
        # Create time vector
        t = np.arange(len(m)) * sample_duration
        
        # Compute phase modulation: 2π*h*∫m(τ)dτ
        m_integral = np.cumsum(m) * sample_duration
        phase_modulation = 2 * np.pi * modulation_index * m_integral
        
        # Compute carrier phase
        carrier_phase = 2 * np.pi * carrier_freq * t
        
        # Total phase
        total_phase = carrier_phase + phase_modulation
        
        # GFSK waveform
        s = amplitude * np.cos(total_phase)
        
        return s

    # ========================================================================
    # EQUATION 6: Adaptive Frequency Hopping (AFH) Grid
    # ========================================================================
    @staticmethod
    def afh_frequency_map(channel_index: Union[int, np.ndarray],
                         base_freq: float = const.ISM_BAND_START,
                         channel_spacing: float = const.CHANNEL_SEPARATION) -> Union[float, np.ndarray]:
        """
        Equation 6: Adaptive Frequency Hopping channel-to-frequency mapping
        
        f_c(k) = f_0 + k * Δf
        
        Args:
            channel_index: Channel index k ∈ [0, 39]
            base_freq: Baseline ISM band boundary frequency f_0
            channel_spacing: Channel separation spacing Δf
            
        Returns:
            RF carrier frequency f_c(k) for given channel index
        """
        # Validate channel index
        if isinstance(channel_index, (int, np.integer)):
            if not 0 <= channel_index < const.NUM_BLE_CHANNELS:
                raise ValueError(f"Channel index must be in [0, {const.NUM_BLE_CHANNELS-1}]")
        else:
            if np.any((channel_index < 0) | (channel_index >= const.NUM_BLE_CHANNELS)):
                raise ValueError(f"Channel indices must be in [0, {const.NUM_BLE_CHANNELS-1}]")
        
        frequency = base_freq + channel_index * channel_spacing
        return frequency


class RFChannelEquations:
    """
    Category 2: Communication and RF Channel Equations
    Implements jamming, noise, propagation, and received signal (Equations 7-19)
    """

    # ========================================================================
    # EQUATION 7: Narrowband CW Tone Jammer
    # ========================================================================
    @staticmethod
    def cw_jammer(t: np.ndarray, amplitude: float = const.DEFAULT_JAMMER_AMPLITUDE,
                  frequency: float = const.DEFAULT_JAMMER_FREQUENCY,
                  phase: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Equation 7: Continuous Wave (CW) tone jammer signal
        
        j(t) = A_j * cos(2π*f_j*t + φ_j)
        
        Args:
            t: Time vector
            amplitude: Peak voltage amplitude A_j
            frequency: Malicious carrier frequency f_j
            phase: Random phase φ_j ~ U[0, 2π) (generated if None)
            
        Returns:
            Jammer instantaneous voltage output j(t)
        """
        if phase is None:
            phase = np.random.uniform(0, 2 * np.pi)
        
        j = amplitude * np.cos(2 * np.pi * frequency * t + phase)
        return j

    # ========================================================================
    # EQUATION 8 & 9: AWGN and Thermal Noise
    # ========================================================================
    @staticmethod
    def awgn(length: int, variance: float) -> np.ndarray:
        """
        Equation 8: Additive White Gaussian Noise
        
        n(t) ~ N(0, σ²)
        
        Args:
            length: Number of samples
            variance: Noise variance σ²
            
        Returns:
            AWGN noise process
        """
        sigma = np.sqrt(variance)
        n = np.random.normal(0, sigma, length)
        return n

    @staticmethod
    def thermal_noise_power(temperature: float = const.REFERENCE_TEMPERATURE,
                           bandwidth: float = const.RECEIVER_BANDWIDTH) -> float:
        """
        Equation 9: Johnson-Nyquist Thermal Noise Power Floor
        
        P_n = k * T * B
        
        Args:
            temperature: Absolute system temperature T (K)
            bandwidth: Receiver frontend bandwidth B (Hz)
            
        Returns:
            Thermal noise power floor P_n (W)
        """
        p_n = const.BOLTZMANN_CONSTANT * temperature * bandwidth
        return p_n

    # ========================================================================
    # EQUATION 10: Composite Received Signal
    # ========================================================================
    @staticmethod
    def composite_received_signal(s: np.ndarray, j: np.ndarray, n: np.ndarray) -> np.ndarray:
        """
        Equation 10: Composite received waveform
        
        r(t) = s(t) + j(t) + n(t)
        
        Args:
            s: Transmitted signal (with fading/attenuation applied)
            j: Jammer signal
            n: Noise signal
            
        Returns:
            Received composite signal r(t)
        """
        # Ensure same length
        min_len = min(len(s), len(j), len(n))
        r = s[:min_len] + j[:min_len] + n[:min_len]
        return r

    # ========================================================================
    # EQUATIONS 11, 12, 13: Power Expectations
    # ========================================================================
    @staticmethod
    def signal_power(s: np.ndarray) -> float:
        """
        Equation 11: Expected signal power
        
        P_s = E[|s(t)|²]
        
        Args:
            s: Signal vector
            
        Returns:
            Signal power P_s (W)
        """
        return np.mean(np.abs(s)**2)

    @staticmethod
    def jammer_power(j: np.ndarray) -> float:
        """
        Equation 12: Expected jammer power
        
        P_j = E[|j(t)|²] = A_j² / 2
        
        Args:
            j: Jammer signal vector
            
        Returns:
            Jammer power P_j (W)
        """
        return np.mean(np.abs(j)**2)

    @staticmethod
    def noise_power(n: np.ndarray) -> float:
        """
        Noise power from sampled noise
        
        P_n = E[|n(t)|²]
        
        Args:
            n: Noise signal vector
            
        Returns:
            Noise power P_n (W)
        """
        return np.mean(np.abs(n)**2)

    @staticmethod
    def received_power(s: np.ndarray, j: np.ndarray, n: np.ndarray) -> float:
        """
        Equation 13: Total received power
        
        P_r = E[|r(t)|²] = P_s + P_j + P_n
        
        (assuming uncorrelated sources)
        
        Args:
            s: Signal, j: Jammer, n: Noise
            
        Returns:
            Total received power P_r (W)
        """
        p_s = RFChannelEquations.signal_power(s)
        p_j = RFChannelEquations.jammer_power(j)
        p_n = RFChannelEquations.noise_power(n)
        return p_s + p_j + p_n

    # ========================================================================
    # EQUATIONS 14 & 15: Path Loss and Wavelength
    # ========================================================================
    @staticmethod
    def wavelength(frequency: float) -> float:
        """
        Equation 14: Electromagnetic wavelength in free space
        
        λ = c / f
        
        Args:
            frequency: Carrier frequency f (Hz)
            
        Returns:
            Wavelength λ (m)
        """
        wavelength = const.SPEED_OF_LIGHT / frequency
        return wavelength

    @staticmethod
    def friis_path_loss(
        tx_power: float,
        tx_gain: float = 1.0,
        rx_gain: float = 1.0,
        frequency: float = const.DEFAULT_CARRIER_FREQUENCY,
        distance: float = const.DEFAULT_PROPAGATION_DISTANCE,
    ) -> float:
        """
        Equation 15: Friis Path Loss Formula

        P_r = P_t * G_t * G_r * (λ / (4π*d))²

        Args:
            tx_power: Transmission power P_t (W).
            tx_gain: Transmitter antenna gain G_t (linear scale, not dBi).
                     Default 1.0 corresponds to an isotropic (0 dBi) antenna.
            rx_gain: Receiver antenna gain G_r (linear scale, not dBi).
                     Default 1.0 corresponds to an isotropic (0 dBi) antenna.
            frequency: Carrier frequency f (Hz).
            distance: Line-of-sight separation distance d (m).

        Returns:
            Received power P_r (W).
        """
        wavelength = RFChannelEquations.wavelength(frequency)
        path_loss_factor = (wavelength / (4 * np.pi * distance)) ** 2
        p_r = tx_power * tx_gain * rx_gain * path_loss_factor
        return p_r


    # ========================================================================
    # EQUATION 16: RSSI Mapping
    # ========================================================================
    @staticmethod
    def rssi_mapping(received_power: float) -> float:
        """
        Equation 16: Received Signal Strength Indicator
        
        RSSI = 10 * log₁₀(P_r) + 30 [dBm]
        
        Args:
            received_power: Received power P_r (W)
            
        Returns:
            RSSI value (dBm)
        """
        if received_power <= 0:
            return -120  # Return minimum RSSI for zero/negative power
        
        rssi = 10 * np.log10(received_power) + const.RSSI_OFFSET
        return rssi

    # ========================================================================
    # EQUATIONS 17, 18, 19: Link Performance Ratios
    # ========================================================================
    @staticmethod
    def snr(signal_power: float, noise_power: float) -> float:
        """
        Equation 17: Signal-to-Noise Ratio
        
        SNR = P_s / P_n
        
        Args:
            signal_power: Signal power P_s (W)
            noise_power: Noise power P_n (W)
            
        Returns:
            SNR (linear ratio)
        """
        if noise_power == 0:
            return float('inf')
        return signal_power / noise_power

    @staticmethod
    def jsr(jammer_power: float, signal_power: float) -> float:
        """
        Equation 18: Jammer-to-Signal Ratio
        
        JSR = P_j / P_s
        
        Args:
            jammer_power: Jammer power P_j (W)
            signal_power: Signal power P_s (W)
            
        Returns:
            JSR (linear ratio)
        """
        if signal_power == 0:
            return float('inf')
        return jammer_power / signal_power

    @staticmethod
    def sinr(signal_power: float, jammer_power: float, noise_power: float) -> float:
        """
        Equation 19: Signal-to-Interference-Plus-Noise Ratio
        
        SINR = P_s / (P_j + P_n)
        
        Args:
            signal_power: Signal power P_s (W)
            jammer_power: Jammer power P_j (W)
            noise_power: Noise power P_n (W)
            
        Returns:
            SINR (linear ratio)
        """
        denominator = jammer_power + noise_power
        if denominator == 0:
            return float('inf')
        return signal_power / denominator


class LinkPerformanceEquations:
    """
    Category 2 (continued): Link Performance Metrics
    Implements error rate equations (Equations 20-21) and RSSI helper
    """

    # ========================================================================
    # EQUATIONS 20 & 21: Error Metrics
    # ========================================================================
    @staticmethod
    def bit_error_rate(n_errors: int, n_bits: int) -> float:
        """
        Equation 20: Empirical Bit Error Rate
        
        BER = N_error / N_bits
        
        Args:
            n_errors: Number of detected bit errors
            n_bits: Total number of bits transmitted
            
        Returns:
            BER (probability, [0, 1])
        """
        if n_bits == 0:
            return 0.0
        return n_errors / n_bits

    @staticmethod
    def packet_error_rate(ber: float, payload_length: int) -> float:
        """
        Equation 21: Frame-level Packet Error Rate
        
        PER = 1 - (1 - BER)^L
        
        (Assumes independent bit distribution)
        
        Args:
            ber: Bit error rate (probability)
            payload_length: Packet payload length L (bits)
            
        Returns:
            PER (probability, [0, 1])
        """
        if ber >= 1.0:
            return 1.0
        return 1 - (1 - ber)**payload_length

    @staticmethod
    def snr_to_ber_estimate(snr_linear: float, bits_per_symbol: int = 1) -> float:
        """
        Estimate BER from SNR using AWGN channel model
        For GFSK/BFSK: BER ≈ Q(√(2*SNR))
        
        Args:
            snr_linear: SNR in linear scale
            bits_per_symbol: Bits per symbol (typically 1 for BLE)
            
        Returns:
            Estimated BER
        """
        from scipy import special
        
        if snr_linear <= 0:
            return 0.5
        
        # For BFSK/GFSK, theoretical BER
        snr_db = 10 * np.log10(snr_linear)
        arg = np.sqrt(2 * snr_linear)
        ber = special.erfc(arg) / 2  # Q-function approximation
        
        return min(ber, 1.0)

    @staticmethod
    def sinr_to_per_estimate(sinr_linear: float, payload_bits: int) -> float:
        """
        Estimate PER from SINR
        
        Args:
            sinr_linear: SINR in linear scale
            payload_bits: Payload size in bits
            
        Returns:
            Estimated PER
        """
        ber = LinkPerformanceEquations.snr_to_ber_estimate(sinr_linear)
        per = LinkPerformanceEquations.packet_error_rate(ber, payload_bits)
        return per


class ReinforcementLearningEquations:
    """
    Category 3: AI Engine Specifications
    Implements state space and reward function (Equations 22-23)
    """

    # ========================================================================
    # SECTION 22: State Space Feature Mapping
    # ========================================================================
    @staticmethod
    def state_vector(rssi: float, ps: float, pj: float, pn: float, pr: float,
                    distance: float, fc: float, bandwidth: float, temperature: float,
                    snr: float, jsr: float, sinr: float, ber: float, per: float) -> np.ndarray:
        """
        Section 22: Construct state space feature vector for ML/RL
        
        s_t = [RSSI, P_s, P_j, P_n, P_r, distance, f_c, Bandwidth,
               Temperature, SNR, JSR, SINR, BER, PER]
        
        Args:
            All 14 features as individual values
            
        Returns:
            State vector s_t as numpy array
        """
        state = np.array([
            rssi, ps, pj, pn, pr, distance, fc, bandwidth,
            temperature, snr, jsr, sinr, ber, per
        ], dtype=np.float32)
        
        return state

    @staticmethod
    def normalize_state(state: np.ndarray, feature_mins: np.ndarray,
                       feature_maxs: np.ndarray) -> np.ndarray:
        """
        Normalize state vector to [0, 1] range for neural network input
        
        Args:
            state: State vector
            feature_mins: Minimum value for each feature
            feature_maxs: Maximum value for each feature
            
        Returns:
            Normalized state vector
        """
        normalized = (state - feature_mins) / (feature_maxs - feature_mins + 1e-8)
        return np.clip(normalized, 0, 1)

    # ========================================================================
    # EQUATION 23: Multi-Objective RL Reward Function
    # ========================================================================
    @staticmethod
    def reward_function(packet_success_rate: float, sinr_db: float, tx_power: float,
                       w1: float = const.REWARD_WEIGHT_PSR,
                       w2: float = const.REWARD_WEIGHT_SINR,
                       w3: float = const.REWARD_WEIGHT_POWER) -> float:
        """
        Equation 23: Multi-objective RL reward function
        
        R = w1*(1 - PER) + w2*SINR_dB - w3*P_t
        
        Args:
            packet_success_rate: 1 - PER (rate of successful packets)
            sinr_db: SINR in dB scale
            tx_power: Transmission power P_t (W)
            w1: Weight for throughput (default 1.0)
            w2: Weight for signal quality (default 1.0)
            w3: Weight for power consumption (default 0.1)
            
        Returns:
            Reward scalar R for RL agent
        """
        # Normalize components to reasonable ranges
        throughput_term = w1 * packet_success_rate  # [0, w1]
        quality_term = w2 * (sinr_db / 30)  # Normalize SINR to ~[-1, 1]
        power_term = w3 * (1000 * tx_power)  # Convert W to mW for scale
        
        reward = throughput_term + quality_term - power_term
        
        return reward

    @staticmethod
    def multi_objective_reward(psr: float, sinr_db: float, tx_power: float,
                              w1: float = 1.0, w2: float = 1.0, w3: float = 0.1) -> dict:
        """
        Compute individual and combined reward components
        
        Returns:
            Dictionary with component rewards
        """
        return {
            'throughput_reward': w1 * psr,
            'quality_reward': w2 * (sinr_db / 30),
            'power_penalty': w3 * (1000 * tx_power),
            'total_reward': ReinforcementLearningEquations.reward_function(
                psr, sinr_db, tx_power, w1, w2, w3
            )
        }
