"""
Bluetooth Low Energy (BLE) v5.4 Physical Constants and Specifications
Derived from: Anonymized_BLE_Jamming_Mathematical_Specification.pdf
"""

# ============================================================================
# PHYSICAL CONSTANTS (SI Units)
# ============================================================================

# Fundamental constants
SPEED_OF_LIGHT = 2.99792458e8  # m/s - Absolute speed of light in vacuum
BOLTZMANN_CONSTANT = 1.380649e-23  # J/K - Boltzmann's constant
REFERENCE_TEMPERATURE = 290  # K - Standard system temperature

# ============================================================================
# BLE CORE SPECIFICATIONS (Bluetooth v5.4)
# ============================================================================

# Frequency Band & Hopping
ISM_BAND_START = 2402e6  # Hz - Baseline ISM band boundary frequency (f0)
CHANNEL_SEPARATION = 2e6  # Hz - Channel spacing interval (Δf)
NUM_BLE_CHANNELS = 40  # Channels indexed 0-39
BLE_CHANNEL_FREQUENCIES = [ISM_BAND_START + k * CHANNEL_SEPARATION for k in range(NUM_BLE_CHANNELS)]

# Default operating channel (can vary based on AFH)
DEFAULT_CARRIER_FREQUENCY = ISM_BAND_START  # 2402 MHz

# ============================================================================
# MODULATION PARAMETERS (GFSK)
# ============================================================================

# Bit rate and timing
BLE_1MBPS_BITRATE = 1e6  # bits/s - Standard 1 Mbps PHY
BLE_2MBPS_BITRATE = 2e6  # bits/s - High speed 2 Mbps PHY
SYMBOL_DURATION_1M = 1e-6  # s - Single symbol duration for 1 Mbps (1 μs)
SYMBOL_DURATION_2M = 0.5e-6  # s - Single symbol duration for 2 Mbps (0.5 μs)

# Default PHY specification
DEFAULT_BITRATE = BLE_1MBPS_BITRATE
DEFAULT_SYMBOL_DURATION = SYMBOL_DURATION_1M

# Gaussian Filter Specifications
BANDWIDTH_TIME_PRODUCT = 0.5  # B·T product (fixed for BLE)
# α = √(ln(2)/2) * (1 / (B*T))
import math
GAUSSIAN_ALPHA_FACTOR = math.sqrt(math.log(2) / 2) / BANDWIDTH_TIME_PRODUCT

# Modulation Index (Frequency Deviation Control)
MODULATION_INDEX_MIN = 0.45  # h_min
MODULATION_INDEX_MAX = 0.55  # h_max
MODULATION_INDEX_NOMINAL = 0.50  # h_nominal

# ============================================================================
# TRANSMITTER SPECIFICATIONS
# ============================================================================

# Signal amplitude
DEFAULT_TX_AMPLITUDE = 1.0  # V - Transmitter output amplitude (constant envelope)
DEFAULT_TX_POWER = 10e-3  # W - Default transmit power (10 dBm)
MAX_TX_POWER = 100e-3  # W - Maximum transmit power (20 dBm)
MIN_TX_POWER = 1e-6  # W - Minimum transmit power

# Antenna characteristics
DEFAULT_TX_ANTENNA_GAIN = 0  # dBi - Isotropic antenna (0 dBi reference)
DEFAULT_RX_ANTENNA_GAIN = 0  # dBi - Isotropic antenna (0 dBi reference)

# ============================================================================
# RECEIVER SPECIFICATIONS
# ============================================================================

# Receiver sensitivity and noise figure
DEFAULT_NOISE_FIGURE = 10  # dB - Typical receiver noise figure
RECEIVER_BANDWIDTH = 1e6  # Hz - Equivalent receiver frontend bandwidth

# RSSI constants
RSSI_OFFSET = 30  # dBm offset for RSSI calculation

# ============================================================================
# JAMMER SPECIFICATIONS
# ============================================================================

# CW Tone Jammer parameters (Equation 7)
DEFAULT_JAMMER_AMPLITUDE = 0.5  # V - Peak voltage amplitude of jammer
DEFAULT_JAMMER_FREQUENCY = ISM_BAND_START  # Hz - Jammer carrier frequency
DEFAULT_JAMMER_POWER = 100e-3  # W - Default jammer power (typical)

# Jammer types
JAMMER_TYPES = {
    'CW_SPOT': 'Continuous Wave spot jamming (single frequency)',
    'CW_SWEEP': 'Continuous Wave frequency sweep',
    'BARRAGE': 'Broadband barrage jamming',
    'MULTITONE': 'Multiple tone jamming',
}

# ============================================================================
# NOISE AND INTERFERENCE
# ============================================================================

# Thermal noise
THERMAL_NOISE_FACTOR = 1.0  # Noise factor (F = 1 for ideal, > 1 for real systems)
# P_n = k * T * B

# Cross-correlation assumptions
SIGNAL_INDEPENDENCE = True  # Signals are uncorrelated (cross-correlation ≈ 0)

# ============================================================================
# PERFORMANCE METRICS & THRESHOLDS
# ============================================================================

# BER/PER thresholds
MIN_ACCEPTABLE_BER = 1e-5  # 10 ppm bit error rate
MAX_ACCEPTABLE_PER = 0.1  # 10% packet error rate
TARGET_SNR = 10  # dB - Target SNR for good reception
TARGET_SINR = 6  # dB - Minimum SINR for acceptable performance

# Link budget parameters
PATH_LOSS_EXPONENT = 2.0  # Free space (2.0), typical indoor (2.5-4.0)
FADING_MARGIN = 10  # dB - Typical Rayleigh fading margin

# ============================================================================
# PAYLOAD SPECIFICATIONS
# ============================================================================

# BLE packet structure
MIN_PAYLOAD_SIZE = 0  # bits - Minimum payload
MAX_PAYLOAD_SIZE = 251 * 8  # bits - 251 bytes maximum
TYPICAL_PAYLOAD_SIZE = 27 * 8  # bits - 27 bytes typical

# Default payload for simulations
DEFAULT_PAYLOAD_SIZE = TYPICAL_PAYLOAD_SIZE  # 216 bits

# ============================================================================
# AFH (ADAPTIVE FREQUENCY HOPPING) SPECIFICATIONS
# ============================================================================

AFH_ENABLED = True
AFH_UPDATE_PERIOD = 1280  # ms - Channel classification update period
AFH_MIN_CHANNELS = 20  # Minimum channels in hopping sequence

# ============================================================================
# STATE SPACE FEATURES (Section 22)
# ============================================================================

STATE_SPACE_FEATURES = [
    'rssi',
    'ps',           # Signal power
    'pj',           # Jammer power
    'pn',           # Noise power
    'pr',           # Received power
    'distance',     # Propagation distance
    'fc',           # Carrier frequency
    'bandwidth',    # Channel bandwidth
    'temperature',  # System temperature
    'snr',          # Signal-to-noise ratio
    'jsr',          # Jammer-to-signal ratio
    'sinr',         # Signal-to-interference-plus-noise ratio
    'ber',          # Bit error rate
    'per',          # Packet error rate
]

NUM_STATE_FEATURES = len(STATE_SPACE_FEATURES)

# ============================================================================
# SIMULATION & TRAINING PARAMETERS
# ============================================================================

# Simulation time constants
SYMBOL_DURATION = DEFAULT_SYMBOL_DURATION  # s
PACKET_DURATION = DEFAULT_PAYLOAD_SIZE * SYMBOL_DURATION  # s

# Sampling
SAMPLES_PER_SYMBOL = 16  # Oversampling factor for accurate simulation
SAMPLE_RATE = SAMPLES_PER_SYMBOL / SYMBOL_DURATION  # Hz

# RL Reward weights (Equation 23)
REWARD_WEIGHT_PSR = 1.0  # Packet Success Rate weight (w1)
REWARD_WEIGHT_SINR = 1.0  # SINR weight (w2)
REWARD_WEIGHT_POWER = 0.1  # Power consumption weight (w3)

# ============================================================================
# UNIT CONVERSION CONSTANTS
# ============================================================================

DBM_REFERENCE = 1e-3  # 1 mW reference for dBm
DBM_OFFSET = 30  # 10*log10(1000) for W to dBm conversion
DBW_OFFSET = 0  # dBW reference (1 W)

# ============================================================================
# SIMULATION DEFAULTS
# ============================================================================

DEFAULT_SIMULATION_DURATION = 100  # ms
DEFAULT_NUM_PACKETS = 100
DEFAULT_PROPAGATION_DISTANCE = 10  # m
DEFAULT_PATH_LOSS_EXPONENT = 2.0  # Free space

# Numerical precision
FLOAT_PRECISION = 1e-10
SNR_MIN_THRESHOLD = -20  # dB - Minimum SNR for analysis
SNR_MAX_THRESHOLD = 50  # dB - Maximum SNR for analysis
