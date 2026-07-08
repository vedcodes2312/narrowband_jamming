# Bluetooth AI Agent: BLE Jamming Physics Engine

A comprehensive physics simulation engine and reinforcement learning platform for analyzing Bluetooth Low Energy (BLE) communication under active jamming threats.

## Overview

This project implements the complete mathematical framework from *Anonymized BLE Jamming Mathematical Specification* (v5.4), providing:

- **Physics Engine**: All 23 equations (transmitter chain, RF channel, receiver metrics)
- **Jamming Simulation**: CW tone, barrage, and interference modeling
- **Link Analysis**: SNR, SINR, BER, PER estimation
- **RL Framework**: Multi-objective reward function for anti-jamming agents
- **Data Pipeline**: Preprocessing, feature engineering, and dataset generation

## Project Structure

```
bluetooth_ai_agent/
├── configs/                      # YAML configuration files
│   ├── simulation.yaml          # Physics engine parameters
│   ├── bluetooth.yaml           # BLE specification constants
│   └── logging.yaml             # Logging configuration
│
├── src/
│   ├── physics/
│   │   ├── constants.py         # 50+ BLE/RF constants
│   │   ├── equations.py         # All 23 mathematical equations
│   │   ├── bluetooth.py         # Integrated physics engine
│   │   ├── propagation.py       # Path loss models
│   │   ├── jammer.py            # Jamming strategies
│   │   ├── channel.py           # Channel models
│   │   ├── power.py             # Power calculations
│   │   ├── metrics.py           # Performance metrics
│   │   └── __init__.py
│   │
│   ├── preprocessing/           # Data pipeline
│   │   ├── loader.py
│   │   ├── validator.py
│   │   ├── cleaner.py
│   │   ├── feature_engineering.py
│   │   ├── exporter.py
│   │   └── __init__.py
│   │
│   ├── visualization/           # Analysis & plotting
│   │   ├── plots.py
│   │   ├── statistics.py
│   │   ├── reports.py
│   │   └── __init__.py
│   │
│   ├── utils/
│   │   ├── logger.py
│   │   ├── exceptions.py
│   │   ├── units.py
│   │   ├── helpers.py
│   │   └── __init__.py
│   │
│   └── main.py
│
├── notebooks/                   # Jupyter analysis notebooks
│   ├── 01_mathematical_model.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
│
├── tests/                       # Unit tests
│   ├── test_equations.py
│   ├── test_metrics.py
│   ├── test_power.py
│   ├── test_channel.py
│   └── test_dataset.py
│
├── data/
│   ├── raw/                     # Raw simulation outputs
│   ├── processed/               # Cleaned datasets
│   ├── external/                # Reference data
│   └── sample/                  # Sample datasets
│
├── outputs/
│   ├── figures/                 # Generated plots
│   ├── reports/                 # Analysis reports
│   ├── logs/                    # Simulation logs
│   └── datasets/                # RL training datasets
│
├── pyproject.toml              # Project metadata & dependencies
├── requirements.txt            # Python requirements
├── .gitignore                  # Git ignore rules
├── LICENSE                     # MIT License
└── README.md                   # This file
```

## Equations Implementation Map

### Category 1: Transmitter Chain (Equations 1-6)
Maps to: `src/physics/equations.py::BluetoothEquations`

| Equation | Description | Function |
|----------|-------------|----------|
| **Eq. 1** | Binary Source Vector | `binary_source_vector()` |
| **Eq. 2** | Data Whitening (LFSR) | `data_whitening()` + `lfsr_sequence()` |
| **Eq. 3** | NRZ Mapping | `nrz_mapping()` |
| **Eq. 4** | Gaussian Filter Impulse | `gaussian_filter_response()` |
| **Eq. 5** | GFSK Modulated Waveform | `gfsk_modulation()` |
| **Eq. 6** | AFH Frequency Mapping | `afh_frequency_map()` |

### Category 2: RF Channel & Jamming (Equations 7-19)
Maps to: `src/physics/equations.py::RFChannelEquations`

| Equation | Description | Function |
|----------|-------------|----------|
| **Eq. 7** | CW Tone Jammer | `cw_jammer()` |
| **Eq. 8** | AWGN | `awgn()` |
| **Eq. 9** | Thermal Noise Power | `thermal_noise_power()` |
| **Eq. 10** | Composite Received Signal | `composite_received_signal()` |
| **Eq. 11-13** | Power Expectations | `signal_power()`, `jammer_power()`, `received_power()` |
| **Eq. 14-15** | Path Loss & Wavelength | `wavelength()`, `friis_path_loss()` |
| **Eq. 16** | RSSI Mapping | `rssi_mapping()` |
| **Eq. 17-19** | Link Ratios (SNR/JSR/SINR) | `snr()`, `jsr()`, `sinr()` |

### Category 3: Link Performance (Equations 20-21)
Maps to: `src/physics/equations.py::LinkPerformanceEquations`

| Equation | Description | Function |
|----------|-------------|----------|
| **Eq. 20** | Bit Error Rate | `bit_error_rate()` |
| **Eq. 21** | Packet Error Rate | `packet_error_rate()` |

### Category 3: AI Engine (Section 22-23)
Maps to: `src/physics/equations.py::ReinforcementLearningEquations`

| Section | Description | Function |
|---------|-------------|----------|
| **Sec. 22** | State Space Feature Mapping | `state_vector()`, `normalize_state()` |
| **Eq. 23** | Multi-Objective RL Reward | `reward_function()`, `multi_objective_reward()` |

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/example/bluetooth-ai-agent.git
cd bluetooth_ai_agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
# Or with ML/Jupyter extras:
pip install -e ".[ml,jupyter,dev]"
```

### Basic Usage

```python
from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig

# Create configuration
config = SimulationConfig(
    tx_power=10e-3,              # 10 dBm
    distance=10,                 # 10 meters
    enable_jammer=True,
    jammer_power=100e-3,         # 100 mW
)

# Initialize physics engine
engine = BLEPhysicsEngine(config)

# Simulate single packet
result = engine.simulate_packet(seed=42)
print(f"SINR: {result['sinr_db']:.2f} dB")
print(f"PER: {result['per']:.4f}")
print(f"Reward: {engine.get_reward(result):.4f}")

# Simulate multiple packets
multi_result = engine.simulate_multiple_packets(n_packets=100)
print(f"Avg PSR: {multi_result['psr_mean']:.2f}")
```

### Parameter Sweeps

```python
import numpy as np

# Sweep jammer power
jammer_powers = np.logspace(-3, 0, 10)  # 1 mW to 1 W
sweep_results = engine.sweep_jammer_power(jammer_powers, n_packets_per_power=20)

# Sweep distance
distances = np.linspace(1, 100, 20)  # 1 to 100 meters
distance_results = engine.sweep_distance(distances, n_packets_per_distance=10)

# Sweep frequency (AFH analysis)
frequencies = np.array([const.ISM_BAND_START + k*const.CHANNEL_SEPARATION 
                       for k in [0, 10, 20, 30, 39]])
freq_results = engine.sweep_frequency(frequencies, n_packets_per_freq=15)
```

## Constants Reference

### Physical Constants
- Speed of light: `SPEED_OF_LIGHT` = 2.998e8 m/s
- Boltzmann constant: `BOLTZMANN_CONSTANT` = 1.381e-23 J/K
- Reference temperature: `REFERENCE_TEMPERATURE` = 290 K

### BLE Specifications
- ISM band start: `ISM_BAND_START` = 2402 MHz
- Channel spacing: `CHANNEL_SEPARATION` = 2 MHz
- Num channels: `NUM_BLE_CHANNELS` = 40
- Symbol duration (1M): `SYMBOL_DURATION_1M` = 1 μs
- Modulation index: `MODULATION_INDEX_NOMINAL` = 0.50
- B·T product: `BANDWIDTH_TIME_PRODUCT` = 0.5

### Simulation Defaults
- Default TX power: 10 dBm (10 mW)
- Default jammer power: 100 mW
- Default distance: 10 m
- Default payload: 216 bits (27 bytes)
- Sample rate: 16 MHz (16 samples/symbol)

## Configuration Files

### simulation.yaml
Controls simulation parameters:
```yaml
simulation:
  duration_ms: 100
  num_packets: 100
  sample_rate_hz: 16e6
  
transmitter:
  power_dbm: 10
  frequency_mhz: 2402
  amplitude: 1.0
  modulation_index: 0.50

jammer:
  enabled: true
  power_dbm: 20
  frequency_mhz: 2402
  type: "cw_spot"
```

### bluetooth.yaml
BLE specification constants:
```yaml
ble:
  version: "5.4"
  ism_band_mhz: 2402
  channel_spacing_mhz: 2
  num_channels: 40
  symbol_duration_us: 1
  payload_bits: 216
```

## Data Pipeline

```
Raw Simulation Output → Validation → Cleaning → Feature Engineering → ML Dataset
     (numpy/dict)          ↓          ↓            ↓               (CSV/HDF5)
                      detect NaN   remove outliers  state vectors
```

## Performance Metrics

### Link-Level Metrics
- **SNR** (Signal-to-Noise): P_s / P_n
- **SINR** (Signal-to-Interference+Noise): P_s / (P_j + P_n)
- **JSR** (Jammer-to-Signal): P_j / P_s
- **RSSI** (Received Signal Strength): 10·log₁₀(P_r) + 30 dBm
- **BER/PER**: Bit/Packet error rates

### RL Metrics (Multi-Objective)
```
R = w₁·(1 - PER) + w₂·SINR_dB - w₃·P_t

Default weights:
  w₁ = 1.0 (throughput)
  w₂ = 1.0 (signal quality)
  w₃ = 0.1 (power penalty)
```

## State Space (14 Features)

For reinforcement learning agents:
1. RSSI - Received signal strength (dBm)
2. P_s - Signal power (W)
3. P_j - Jammer power (W)
4. P_n - Noise power (W)
5. P_r - Total received power (W)
6. distance - Propagation distance (m)
7. f_c - Carrier frequency (Hz)
8. bandwidth - Channel bandwidth (Hz)
9. temperature - System temperature (K)
10. SNR - Signal-to-noise ratio (linear)
11. JSR - Jammer-to-signal ratio (linear)
12. SINR - Signal-to-interference-plus-noise (linear)
13. BER - Bit error rate (probability)
14. PER - Packet error rate (probability)

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test
pytest tests/test_equations.py -v
```

## Notebooks

Included Jupyter notebooks for analysis:

1. **01_mathematical_model.ipynb** - Verify all 23 equations
2. **02_feature_engineering.ipynb** - State space construction and normalization
3. **03_model_training.ipynb** - Train RL agent on generated datasets

Run with:
```bash
jupyter lab notebooks/
```

## API Documentation

### BLEPhysicsEngine

**Core Methods:**
- `simulate_packet(seed)` - Single packet TX/RX cycle
- `simulate_multiple_packets(n_packets)` - Aggregate statistics
- `receive_and_analyze(tx_output)` - Receiver chain only
- `get_state_vector(result)` - Extract RL state
- `get_reward(result)` - Compute multi-objective reward

**Parameter Sweeps:**
- `sweep_jammer_power(powers, n_packets)` - Jamming analysis
- `sweep_distance(distances, n_packets)` - Path loss analysis
- `sweep_frequency(frequencies, n_packets)` - AFH analysis

## References

- **Primary**: Anonymized_BLE_Jamming_Mathematical_Specification.pdf
- **BLE Spec**: Bluetooth Core Specification v5.4
- **Channel Models**: Friis Path Loss, AWGN, Rayleigh Fading
- **Error Analysis**: Proakis Digital Communications
- **Wireless**: Goldsmith Wireless Communications

## Citation
o
If you use this framework in research, please cite:

```bibtex
@software{ble_ai_agent_2024,
  title={Bluetooth AI Agent: Physics Engine and RL Platform for BLE Jamming Analysis},
  author={Anonymous Research Laboratory},
  year={2024},
  url={https://github.com/example/bluetooth-ai-agent}
}
```

## License

MIT License - See LICENSE file

## Contributing

Contributions welcome! Please:
1. Create feature branch
2. Add tests for new functionality
3. Ensure all tests pass
4. Submit pull request

## Maintainers

Anonymous Research Laboratory

## Support

For issues or questions:
- GitHub Issues: Issue tracking
- Documentation: See docs/ folder
- Email: research@example.com

---

**Last Updated**: June 2026
**Status**: Alpha (0.1.0)
**Python**: 3.9+
