"""
Integrated Bluetooth BLE Jamming Physics Simulation Engine
Combines transmitter, channel, and receiver models with jamming analysis
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import math

from . import constants as const
from .equations import (
    BluetoothEquations,
    RFChannelEquations,
    LinkPerformanceEquations,
    ReinforcementLearningEquations
)


@dataclass
class SimulationConfig:
    """Configuration for physics simulation"""
    carrier_frequency: float = const.DEFAULT_CARRIER_FREQUENCY
    tx_power: float = const.DEFAULT_TX_POWER
    tx_amplitude: float = const.DEFAULT_TX_AMPLITUDE
    modulation_index: float = const.MODULATION_INDEX_NOMINAL
    payload_size: int = const.DEFAULT_PAYLOAD_SIZE
    distance: float = const.DEFAULT_PROPAGATION_DISTANCE
    temperature: float = const.REFERENCE_TEMPERATURE
    symbol_duration: float = const.DEFAULT_SYMBOL_DURATION
    samples_per_symbol: int = const.SAMPLES_PER_SYMBOL
    
    # Jammer settings
    enable_jammer: bool = False
    jammer_frequency: float = const.DEFAULT_JAMMER_FREQUENCY
    jammer_amplitude: float = const.DEFAULT_JAMMER_AMPLITUDE
    jammer_power: float = const.DEFAULT_JAMMER_POWER
    
    # Channel settings
    path_loss_exponent: float = const.DEFAULT_PATH_LOSS_EXPONENT
    tx_antenna_gain: float = const.DEFAULT_TX_ANTENNA_GAIN
    rx_antenna_gain: float = const.DEFAULT_RX_ANTENNA_GAIN


class BLEPhysicsEngine:
    """
    Complete physics simulation engine for BLE jamming scenarios
    Integrates transmitter chain → channel → receiver chain
    """

    def __init__(self, config: Optional[SimulationConfig] = None):
        """
        Initialize BLE physics engine
        
        Args:
            config: Simulation configuration (uses defaults if None)
        """
        self.config = config or SimulationConfig()
        self.sample_rate = self.config.samples_per_symbol / self.config.symbol_duration
        self.sample_duration = 1 / self.sample_rate
        
        # Compute thermal noise
        self.noise_power = RFChannelEquations.thermal_noise_power(
            self.config.temperature, const.RECEIVER_BANDWIDTH
        )

    # ========================================================================
    # TRANSMITTER CHAIN
    # ========================================================================

    def transmit_packet(self, seed: Optional[int] = None) -> Dict:
        """
        Simulate complete transmitter chain (Equations 1-6)
        
        Returns:
            Dictionary containing all transmitter outputs
        """
        # Equation 1: Generate binary data
        binary_data = BluetoothEquations.binary_source_vector(
            self.config.payload_size, seed=seed
        )
        
        # Equation 2: Apply whitening (LFSR)
        pseudo_random = BluetoothEquations.lfsr_sequence(
            len(binary_data), polynomial=[39, 38, 21, 20], seed=0x01
        )
        whitened_bits = BluetoothEquations.data_whitening(binary_data, pseudo_random)
        
        # Equation 3: NRZ mapping
        nrz_symbols = BluetoothEquations.nrz_mapping(whitened_bits)
        
        # Equation 4 & 5: Pulse shaping and GFSK modulation
        shaped_signal = BluetoothEquations.apply_pulse_shaping(
            nrz_symbols,
            symbol_duration=self.config.symbol_duration,
            samples_per_symbol=self.config.samples_per_symbol
        )
        
        # Equation 5: GFSK modulation
        n_samples = len(shaped_signal)
        t = np.arange(n_samples) * self.sample_duration
        
        # Compute phase modulation
        m_integral = np.cumsum(shaped_signal) * self.sample_duration
        phase_mod = 2 * np.pi * self.config.modulation_index * m_integral
        carrier_phase = 2 * np.pi * self.config.carrier_frequency * t
        total_phase = carrier_phase + phase_mod
        
        # GFSK waveform
        tx_signal = self.config.tx_amplitude * np.cos(total_phase)
        
        return {
            'binary_data': binary_data,
            'whitened_bits': whitened_bits,
            'nrz_symbols': nrz_symbols,
            'shaped_signal': shaped_signal,
            'tx_signal': tx_signal,
            'carrier_frequency': self.config.carrier_frequency,
            'modulation_index': self.config.modulation_index,
            'payload_bits': self.config.payload_size,
        }

    # ========================================================================
    # CHANNEL & JAMMING
    # ========================================================================

    def apply_channel_fading(self, tx_signal: np.ndarray) -> np.ndarray:
        """
        Apply path loss attenuation using Friis equation (Equation 15)
        
        Args:
            tx_signal: Transmitted signal
            
        Returns:
            Signal after path loss attenuation
        """
        # Calculate received power using Friis
        tx_power_from_amplitude = (self.config.tx_amplitude**2) / 2  # Average power
        
        rx_power = RFChannelEquations.friis_path_loss(
            tx_power=tx_power_from_amplitude,
            # Convert dBi to linear: G_linear = 10^(G_dBi / 10)
            tx_gain=10 ** (self.config.tx_antenna_gain / 10),
            rx_gain=10 ** (self.config.rx_antenna_gain / 10),
            frequency=self.config.carrier_frequency,
            distance=self.config.distance,
        )
        
        # Attenuation factor
        attenuation_factor = np.sqrt(rx_power / tx_power_from_amplitude)
        attenuated_signal = tx_signal * attenuation_factor
        
        return attenuated_signal

    def add_jammer(self, length: int) -> np.ndarray:
        """
        Generate jammer signal if enabled (Equation 7)
        
        Args:
            length: Length of signal to jam
            
        Returns:
            Jammer signal
        """
        if not self.config.enable_jammer:
            return np.zeros(length)
        
        t = np.arange(length) * self.sample_duration
        
        # Compute jammer amplitude from power
        # P = A^2/2, so A = sqrt(2*P)
        jammer_amplitude = np.sqrt(2 * self.config.jammer_power)
        
        jammer_signal = RFChannelEquations.cw_jammer(
            t,
            amplitude=jammer_amplitude,
            frequency=self.config.jammer_frequency,
            phase=np.random.uniform(0, 2 * np.pi)
        )
        
        return jammer_signal

    def add_noise(self, length: int) -> np.ndarray:
        """
        Generate AWGN (Equations 8-9)
        
        Args:
            length: Length of noise to generate
            
        Returns:
            AWGN signal
        """
        noise = RFChannelEquations.awgn(length, self.noise_power)
        return noise

    # ========================================================================
    # RECEIVER & METRICS
    # ========================================================================

    def receive_and_analyze(self, tx_output: Dict) -> Dict:
        """
        Complete receiver chain with metrics computation
        
        Args:
            tx_output: Output from transmit_packet()
            
        Returns:
            Dictionary with receiver outputs and metrics
        """
        tx_signal = tx_output['tx_signal']
        
        # Apply channel (path loss)
        rx_signal_clean = self.apply_channel_fading(tx_signal)
        
        # Add jammer if enabled
        jammer_signal = self.add_jammer(len(tx_signal))
        
        # Add noise
        noise_signal = self.add_noise(len(tx_signal))
        
        # Composite received signal (Equation 10)
        rx_signal = RFChannelEquations.composite_received_signal(
            rx_signal_clean, jammer_signal, noise_signal
        )
        
        # Compute power metrics (Equations 11-13)
        ps = RFChannelEquations.signal_power(rx_signal_clean)
        pj = RFChannelEquations.jammer_power(jammer_signal)
        pn = RFChannelEquations.noise_power(noise_signal)
        pr = RFChannelEquations.received_power(rx_signal_clean, jammer_signal, noise_signal)
        
        # Compute link performance ratios (Equations 17-19)
        snr_linear = RFChannelEquations.snr(ps, pn)
        snr_db = 10 * np.log10(snr_linear) if snr_linear > 0 else -100
        
        jsr_linear = RFChannelEquations.jsr(pj, ps)
        jsr_db = 10 * np.log10(jsr_linear) if jsr_linear > 0 else -100
        
        sinr_linear = RFChannelEquations.sinr(ps, pj, pn)
        sinr_db = 10 * np.log10(sinr_linear) if sinr_linear > 0 else -100
        
        # RSSI (Equation 16)
        rssi = RFChannelEquations.rssi_mapping(pr)
        
        # Estimate error rates
        ber = LinkPerformanceEquations.snr_to_ber_estimate(sinr_linear)
        per = LinkPerformanceEquations.packet_error_rate(ber, self.config.payload_size)
        psr = 1 - per  # Packet Success Rate
        
        return {
            'rx_signal': rx_signal,
            'rx_signal_clean': rx_signal_clean,
            'jammer_signal': jammer_signal,
            'noise_signal': noise_signal,
            'ps': ps,
            'pj': pj,
            'pn': pn,
            'pr': pr,
            'snr_linear': snr_linear,
            'snr_db': snr_db,
            'jsr_linear': jsr_linear,
            'jsr_db': jsr_db,
            'sinr_linear': sinr_linear,
            'sinr_db': sinr_db,
            'rssi': rssi,
            'ber': ber,
            'per': per,
            'psr': psr,
        }

    # ========================================================================
    # COMPLETE SIMULATION
    # ========================================================================

    def simulate_packet(self, seed: Optional[int] = None) -> Dict:
        """
        Simulate complete packet transmission and reception
        
        Args:
            seed: Random seed for reproducibility
            
        Returns:
            Complete simulation results
        """
        # Transmit
        tx_output = self.transmit_packet(seed=seed)
        
        # Receive and analyze
        rx_output = self.receive_and_analyze(tx_output)
        
        # Combine outputs
        results = {
            **tx_output,
            **rx_output,
            'config': self.config,
        }
        
        return results

    def simulate_multiple_packets(self, n_packets: int,
                                 seed: Optional[int] = None) -> Dict:
        """
        Simulate multiple packets and aggregate statistics
        
        Args:
            n_packets: Number of packets to simulate
            seed: Random seed
            
        Returns:
            Aggregated statistics
        """
        results = []
        
        for i in range(n_packets):
            packet_seed = seed + i if seed is not None else None
            result = self.simulate_packet(seed=packet_seed)
            results.append(result)
        
        # Aggregate metrics
        snr_values = np.array([r['snr_db'] for r in results])
        sinr_values = np.array([r['sinr_db'] for r in results])
        ber_values = np.array([r['ber'] for r in results])
        per_values = np.array([r['per'] for r in results])
        psr_values = np.array([r['psr'] for r in results])
        rssi_values = np.array([r['rssi'] for r in results])
        
        # Count packets correctly received
        n_success = np.sum(per_values < 0.5)  # Threshold for success
        
        return {
            'n_packets': n_packets,
            'packets': results,
            'snr_mean': np.mean(snr_values),
            'snr_std': np.std(snr_values),
            'sinr_mean': np.mean(sinr_values),
            'sinr_std': np.std(sinr_values),
            'ber_mean': np.mean(ber_values),
            'ber_max': np.max(ber_values),
            'per_mean': np.mean(per_values),
            'psr_mean': np.mean(psr_values),
            'rssi_mean': np.mean(rssi_values),
            'successful_packets': n_success,
            'packet_success_rate': n_success / n_packets,
        }

    # ========================================================================
    # RL STATE & REWARD
    # ========================================================================

    def get_state_vector(self, simulation_result: Dict) -> np.ndarray:
        """
        Extract RL state vector from simulation (Section 22)
        
        Args:
            simulation_result: Output from simulate_packet()
            
        Returns:
            State vector s_t
        """
        state = ReinforcementLearningEquations.state_vector(
            rssi=simulation_result['rssi'],
            ps=simulation_result['ps'],
            pj=simulation_result['pj'],
            pn=simulation_result['pn'],
            pr=simulation_result['pr'],
            distance=self.config.distance,
            fc=self.config.carrier_frequency,
            bandwidth=const.RECEIVER_BANDWIDTH,
            temperature=self.config.temperature,
            snr=simulation_result['snr_linear'],
            jsr=simulation_result['jsr_linear'],
            sinr=simulation_result['sinr_linear'],
            ber=simulation_result['ber'],
            per=simulation_result['per'],
        )
        return state

    def get_reward(self, simulation_result: Dict) -> float:
        """
        Compute RL reward from simulation (Equation 23)
        
        Args:
            simulation_result: Output from simulate_packet()
            
        Returns:
            Reward scalar
        """
        reward = ReinforcementLearningEquations.reward_function(
            packet_success_rate=simulation_result['psr'],
            sinr_db=simulation_result['sinr_db'],
            tx_power=self.config.tx_power,
        )
        return reward

    # ========================================================================
    # PARAMETER SWEEPS & ANALYSIS
    # ========================================================================

    def sweep_jammer_power(self, jammer_powers: np.ndarray,
                          n_packets_per_power: int = 10) -> Dict:
        """
        Sweep jammer power and measure link degradation
        
        Args:
            jammer_powers: Array of jammer powers to test
            n_packets_per_power: Packets to simulate per power level
            
        Returns:
            Results keyed by jammer power
        """
        results = {}
        
        for jpower in jammer_powers:
            self.config.enable_jammer = True
            self.config.jammer_power = jpower
            
            sim_results = self.simulate_multiple_packets(n_packets_per_power)
            results[jpower] = sim_results
        
        return results

    def sweep_distance(self, distances: np.ndarray,
                      n_packets_per_distance: int = 10) -> Dict:
        """
        Sweep propagation distance and measure path loss effects
        
        Args:
            distances: Array of distances (m)
            n_packets_per_distance: Packets per distance
            
        Returns:
            Results keyed by distance
        """
        results = {}
        
        for dist in distances:
            self.config.distance = dist
            sim_results = self.simulate_multiple_packets(n_packets_per_distance)
            results[dist] = sim_results
        
        return results

    def sweep_frequency(self, frequencies: np.ndarray,
                       n_packets_per_freq: int = 10) -> Dict:
        """
        Sweep carrier frequency (AFH analysis)
        
        Args:
            frequencies: Array of frequencies (Hz)
            n_packets_per_freq: Packets per frequency
            
        Returns:
            Results keyed by frequency
        """
        results = {}
        
        for freq in frequencies:
            self.config.carrier_frequency = freq
            sim_results = self.simulate_multiple_packets(n_packets_per_freq)
            results[freq] = sim_results
        
        return results
