# Bluetooth AI Agent - Project Structure & Integration Guide

## Overview

This document describes the complete folder structure and integration of the BLE Jamming Physics Engine with the AI Agent framework.

```
bluetooth_ai_agent/
│
├── README.md                          # Main project documentation
├── LICENSE                            # MIT License
├── pyproject.toml                     # Project metadata and dependencies
├── requirements.txt                   # Python package requirements
├── .gitignore                         # Git ignore rules
│
├── configs/                           # Configuration files (YAML)
│   ├── simulation.yaml               # Physics simulation parameters
│   ├── bluetooth.yaml                # BLE specification constants
│   └── logging.yaml                  # Logging configuration
│
├── data/                              # Data directory
│   ├── raw/                          # Raw simulation outputs
│   ├── processed/                    # Cleaned/processed datasets
│   ├── external/                     # Reference data
│   └── sample/                       # Sample datasets for testing
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_mathematical_model.ipynb   # Verify all 23 equations
│   ├── 02_feature_engineering.ipynb  # State space & features
│   └── 03_model_training.ipynb       # RL training pipeline
│
├── src/                               # Source code
│   │
│   ├── physics/                      # Core physics simulation
│   │   ├── __init__.py              # Package init (exports)
│   │   ├── constants.py             # 50+ physical/BLE constants
│   │   ├── equations.py             # All 23 mathematical equations
│   │   ├── bluetooth.py             # Integrated physics engine
│   │   ├── propagation.py           # [Stub] Path loss models
│   │   ├── jammer.py                # [Stub] Jamming strategies
│   │   ├── channel.py               # [Stub] Channel models
│   │   ├── power.py                 # [Stub] Power calculations
│   │   └── metrics.py               # [Stub] Performance metrics
│   │
│   ├── preprocessing/                # Data pipeline
│   │   ├── __init__.py
│   │   ├── loader.py                # [Stub] Data loading
│   │   ├── validator.py             # [Stub] Data validation
│   │   ├── cleaner.py               # [Stub] Data cleaning
│   │   ├── feature_engineering.py   # [Stub] Feature extraction
│   │   └── exporter.py              # [Stub] Data export
│   │
│   ├── visualization/                # Analysis & visualization
│   │   ├── __init__.py
│   │   ├── plots.py                 # [Stub] Plot generation
│   │   ├── statistics.py            # [Stub] Statistical plots
│   │   └── reports.py               # [Stub] Report generation
│   │
│   ├── utils/                        # Utility functions
│   │   ├── __init__.py              # Package init
│   │   ├── logger.py                # [Stub] Logging setup
│   │   ├── exceptions.py            # [Stub] Custom exceptions
│   │   ├── units.py                 # Unit converters & helpers
│   │   └── helpers.py               # [Stub] Misc helpers
│   │
│   ├── __init__.py                  # [Stub] Package initialization
│   └── main.py                      # Entry point with scenarios
│
├── outputs/                           # Output directory
│   ├── figures/                      # Generated plots
│   ├── reports/                      # Analysis reports
│   ├── logs/                         # Simulation logs
│   └── datasets/                     # RL training datasets
│
├── tests/                             # Unit tests
│   ├── test_equations.py             # [Stub] Test equations
│   ├── test_metrics.py               # [Stub] Test metrics
│   ├── test_power.py                 # [Stub] Test power calcs
│   ├── test_channel.py               # [Stub] Test channel model
│   └── test_dataset.py               # [Stub] Test data pipeline
│
└── docs/                              # Documentation
    ├── API.md                        # API reference
    ├── EQUATIONS.md                  # Equation derivations
    └── EXAMPLES.md                   # Usage examples
```

## File Status

### ✅ IMPLEMENTED (Ready to Use)
- `pyproject.toml` - Complete project metadata
- `requirements.txt` - Dependencies
- `.gitignore` - Git configuration
- `README.md` - Full documentation
- `configs/simulation.yaml` - Comprehensive config
- `src/physics/constants.py` - 50+ constants
- `src/physics/equations.py` - All 23 equations
- `src/physics/bluetooth.py` - Physics engine
- `src/physics/__init__.py` - Package export
- `src/utils/units.py` - Unit converters & helpers
- `src/utils/__init__.py` - Package export
- `src/main.py` - 4 example scenarios

### 📝 STUBS (Framework Ready, Needs Implementation)
These files have the correct structure and imports but need implementation:
- `src/physics/propagation.py` - Extend path loss models
- `src/physics/jammer.py` - Expand jamming strategies
- `src/physics/channel.py` - Add advanced channel models
- `src/physics/power.py` - Power management functions
- `src/physics/metrics.py` - Additional metrics
- `src/preprocessing/*.py` - Data pipeline modules
- `src/visualization/*.py` - Plotting functions
- `src/utils/logger.py` - Logging configuration
- `src/utils/exceptions.py` - Custom exceptions
- `src/utils/helpers.py` - Utility functions
- `tests/*.py` - Unit tests

## Integration Points

### 1. Transmitter Chain (Equations 1-6)
```python
from src.physics.equations import BluetoothEquations

# Equation 1: Binary data
bits = BluetoothEquations.binary_source_vector(216)

# Equation 2: Whitening
whitened = BluetoothEquations.data_whitening(bits, pseudo_random)

# Equation 3: NRZ mapping
symbols = BluetoothEquations.nrz_mapping(whitened)

# Equation 4-5: Modulation
shaped = BluetoothEquations.apply_pulse_shaping(symbols)
tx_signal = BluetoothEquations.gfsk_modulation(shaped)

# Equation 6: AFH
freq = BluetoothEquations.afh_frequency_map(channel_index=5)
```

### 2. RF Channel & Jamming (Equations 7-19)
```python
from src.physics.equations import RFChannelEquations

# Equation 7: Jammer
jammer = RFChannelEquations.cw_jammer(t, amplitude=0.5, frequency=2402e6)

# Equations 8-9: Noise
noise = RFChannelEquations.awgn(length=1000, variance=1e-10)
p_n = RFChannelEquations.thermal_noise_power()

# Equation 10: Received signal
rx = RFChannelEquations.composite_received_signal(signal, jammer, noise)

# Equations 11-13: Powers
p_s = RFChannelEquations.signal_power(signal)
p_j = RFChannelEquations.jammer_power(jammer)

# Equations 14-15: Path loss
wavelength = RFChannelEquations.wavelength(2402e6)
p_rx = RFChannelEquations.friis_path_loss(tx_power=0.01, distance=10)

# Equations 17-19: Link ratios
snr = RFChannelEquations.snr(p_s, p_n)
sinr = RFChannelEquations.sinr(p_s, p_j, p_n)
```

### 3. Link Performance (Equations 20-21)
```python
from src.physics.equations import LinkPerformanceEquations

# Equations 20-21: Error rates
ber = LinkPerformanceEquations.snr_to_ber_estimate(snr_linear=10)
per = LinkPerformanceEquations.packet_error_rate(ber=1e-5, payload_length=216)
```

### 4. RL Framework (Section 22-23)
```python
from src.physics.equations import ReinforcementLearningEquations

# Section 22: State vector
state = ReinforcementLearningEquations.state_vector(
    rssi=-50, ps=0.001, pj=0.05, pn=1e-10, pr=0.051,
    distance=10, fc=2402e6, bandwidth=1e6, temperature=290,
    snr=10.0, jsr=50.0, sinr=2.0, ber=1e-5, per=0.1
)

# Equation 23: Reward
reward = ReinforcementLearningEquations.reward_function(
    packet_success_rate=0.9,
    sinr_db=3.0,
    tx_power=0.01
)
```

### 5. Integrated Physics Engine
```python
from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig

# Configuration
config = SimulationConfig(
    tx_power=10e-3,
    distance=10,
    enable_jammer=True,
    jammer_power=50e-3
)

# Engine
engine = BLEPhysicsEngine(config)

# Single packet
result = engine.simulate_packet(seed=42)

# Multiple packets
multi = engine.simulate_multiple_packets(n_packets=100)

# Parameter sweeps
jammer_sweep = engine.sweep_jammer_power(np.logspace(-3, 0, 10))
distance_sweep = engine.sweep_distance(np.linspace(1, 100, 20))
```

## Usage Examples

### Quick Start
```bash
# Install
pip install -e .

# Run scenarios
python src/main.py 1          # Basic packet
python src/main.py 2          # Jammer sweep
python src/main.py 3          # Distance sweep
python src/main.py 4          # AFH analysis
python src/main.py all        # All scenarios
```

### In Python
```python
from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig

config = SimulationConfig(tx_power=10e-3, distance=10)
engine = BLEPhysicsEngine(config)
result = engine.simulate_packet()
print(f"SINR: {result['sinr_db']:.2f} dB")
print(f"PER: {result['per']:.4f}")
```

### In Jupyter
```python
%matplotlib inline
from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig

engine = BLEPhysicsEngine()
results = engine.simulate_multiple_packets(100)

import matplotlib.pyplot as plt
plt.hist(results['packets']['sinr_db'])
plt.xlabel('SINR (dB)')
plt.show()
```

## Equations Mapping Reference

| Category | Equations | Module | Class |
|----------|-----------|--------|-------|
| Transmitter | 1-6 | `equations.py` | `BluetoothEquations` |
| RF Channel | 7-19 | `equations.py` | `RFChannelEquations` |
| Link Perf | 20-21 | `equations.py` | `LinkPerformanceEquations` |
| AI Engine | 22-23 | `equations.py` | `ReinforcementLearningEquations` |
| Integration | - | `bluetooth.py` | `BLEPhysicsEngine` |

## Constants Organization

Located in `src/physics/constants.py`:

### Physical Constants
- `SPEED_OF_LIGHT` - 2.998e8 m/s
- `BOLTZMANN_CONSTANT` - 1.381e-23 J/K
- `REFERENCE_TEMPERATURE` - 290 K

### BLE Specifications
- `ISM_BAND_START` - 2402 MHz
- `CHANNEL_SEPARATION` - 2 MHz
- `NUM_BLE_CHANNELS` - 40
- `SYMBOL_DURATION_1M` - 1 μs
- `DEFAULT_BITRATE` - 1 Mbps
- `MODULATION_INDEX_NOMINAL` - 0.50
- `BANDWIDTH_TIME_PRODUCT` - 0.5

### Simulation Defaults
- `DEFAULT_TX_POWER` - 10 dBm
- `DEFAULT_JAMMER_POWER` - 100 mW
- `DEFAULT_PROPAGATION_DISTANCE` - 10 m
- `DEFAULT_PAYLOAD_SIZE` - 216 bits
- `SAMPLES_PER_SYMBOL` - 16

## Configuration (YAML)

Main config: `configs/simulation.yaml`
- Transmitter parameters
- Receiver parameters
- Channel model
- Jammer settings
- AFH configuration
- Noise parameters
- RL reward weights

## Next Steps for Development

### Phase 1: Core (DONE ✅)
- [x] Physics equations
- [x] Constants
- [x] Integration engine
- [x] Utilities

### Phase 2: Data Pipeline
- [ ] Data loader (CSV/HDF5)
- [ ] Validation & cleaning
- [ ] Feature engineering
- [ ] Dataset export

### Phase 3: Visualization
- [ ] Link performance plots
- [ ] Power sweep graphs
- [ ] State space visualization
- [ ] Report generation

### Phase 4: RL Agent
- [ ] State normalization
- [ ] Policy networks
- [ ] Training loop
- [ ] Evaluation metrics

### Phase 5: Testing
- [ ] Unit tests for equations
- [ ] Integration tests
- [ ] Regression tests
- [ ] Performance benchmarks

## File Dependencies

```
main.py
  ├── constants.py
  ├── equations.py
  ├── bluetooth.py
  └── units.py

bluetooth.py
  ├── constants.py
  ├── equations.py (all 4 classes)
  └── units.py

equations.py
  └── constants.py

preprocessing/
  └── [Needs implementation]

visualization/
  └── [Needs implementation]
```

## Tips for Extension

1. **Adding new equations**: Edit `src/physics/equations.py`
2. **Adding new metrics**: Edit `src/physics/metrics.py` (stub)
3. **Channel models**: Edit `src/physics/channel.py` (stub)
4. **Data pipeline**: Implement `src/preprocessing/*.py` (stubs)
5. **Visualization**: Implement `src/visualization/*.py` (stubs)
6. **Tests**: Add to `tests/` directory

## Version History

- **v0.1.0** (June 2026) - Initial implementation
  - All 23 equations
  - Physics engine
  - 4 example scenarios
  - Comprehensive documentation

## Contact & Support

For questions or issues:
- Check `README.md` for overview
- See `notebooks/` for examples
- Review `src/main.py` for scenario implementations
- Check inline code comments in `equations.py`
