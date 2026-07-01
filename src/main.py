"""
Main entry point for BLE Jamming Physics Simulation
Provides command-line interface and example scenarios
"""

import sys
import argparse
import numpy as np
from pathlib import Path
import yaml
import json

from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig
from src.physics import constants as const
from src.utils.units import Logger, UnitConverter, FileHelpers


def load_config(config_file: str = "configs/simulation.yaml") -> dict:
    """Load YAML configuration file"""
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)


def print_header():
    """Print application header"""
    print("\n" + "="*70)
    print("  BLUETOOTH BLE JAMMING PHYSICS SIMULATION ENGINE")
    print("  v0.1.0 - Anonymous Research Laboratory")
    print("="*70 + "\n")


def scenario_basic_packet(logger):
    """Scenario 1: Single packet with basic jamming"""
    print("\n[SCENARIO 1] Basic Packet Transmission with Jamming")
    print("-" * 70)

    # Configuration
    config = SimulationConfig(
        tx_power=10e-3,                # 10 dBm
        distance=10,                   # 10 meters
        enable_jammer=True,
        jammer_power=50e-3,            # 50 mW jammer
        payload_size=216,              # 27 bytes
    )

    # Initialize engine
    engine = BLEPhysicsEngine(config)
    logger.info(f"Simulating with config: Tx={UnitConverter.watts_to_dbm(config.tx_power):.1f} dBm, "
               f"Jammer={UnitConverter.watts_to_dbm(config.jammer_power):.1f} dBm")

    # Simulate
    result = engine.simulate_packet(seed=42)

    # Print results
    print(f"\nTransmission Results:")
    print(f"  Carrier Frequency:        {result['carrier_frequency']/1e6:.2f} MHz")
    print(f"  Modulation Index (h):     {result['modulation_index']:.3f}")
    print(f"  Payload Size:             {result['payload_bits']} bits")
    print(f"\nReceived Signal Analysis:")
    print(f"  Signal Power (Ps):        {result['ps']*1e3:.3f} mW")
    print(f"  Jammer Power (Pj):        {result['pj']*1e3:.3f} mW")
    print(f"  Noise Power (Pn):         {result['pn']*1e9:.3f} nW")
    print(f"  RSSI:                     {result['rssi']:.2f} dBm")
    print(f"\nLink Performance:")
    print(f"  SNR:                      {result['snr_db']:.2f} dB")
    print(f"  SINR:                     {result['sinr_db']:.2f} dB")
    print(f"  JSR (Jammer/Signal):      {result['jsr_db']:.2f} dB")
    print(f"  BER (estimated):          {result['ber']:.6e}")
    print(f"  PER (estimated):          {result['per']:.6f}")
    print(f"  Packet Success Rate:      {result['psr']*100:.2f}%")
    print(f"\nRL Metrics:")
    reward = engine.get_reward(result)
    state = engine.get_state_vector(result)
    print(f"  Reward (multi-objective): {reward:.4f}")
    print(f"  State Vector (14 features):")
    feature_names = const.STATE_SPACE_FEATURES
    for i, (name, value) in enumerate(zip(feature_names, state)):
        print(f"    {i+1:2d}. {name:20s}: {value:12.6e}")

    return result


def scenario_jammer_sweep(logger):
    """Scenario 2: Sweep jammer power and analyze degradation"""
    print("\n[SCENARIO 2] Jammer Power Sweep - Link Degradation Analysis")
    print("-" * 70)

    config = SimulationConfig(
        tx_power=10e-3,
        distance=10,
        enable_jammer=True,
        payload_size=216,
    )

    engine = BLEPhysicsEngine(config)

    # Sweep from -10 dBm to +30 dBm jammer power
    jammer_powers_dbm = np.linspace(-10, 30, 9)
    jammer_powers_w = np.array([UnitConverter.dbm_to_watts(p) for p in jammer_powers_dbm])

    logger.info(f"Starting jammer power sweep: {jammer_powers_dbm[0]:.1f} to {jammer_powers_dbm[-1]:.1f} dBm")

    results_by_power = {}
    print(f"\n{'Jammer (dBm)':>15} {'SINR (dB)':>15} {'BER':>15} {'PER':>15} {'PSR (%)':>15}")
    print("-" * 76)

    for jpower_w, jpower_dbm in zip(jammer_powers_w, jammer_powers_dbm):
        config.jammer_power = jpower_w
        
        # Simulate 20 packets per jammer power
        multi_result = engine.simulate_multiple_packets(n_packets=20)
        
        results_by_power[jpower_dbm] = multi_result
        
        print(f"{jpower_dbm:>15.1f} {multi_result['sinr_mean']:>15.2f} "
              f"{multi_result['ber_mean']:>15.6e} {multi_result['per_mean']:>15.4f} "
              f"{multi_result['psr_mean']*100:>15.2f}")

    logger.info(f"Jammer sweep complete: {len(results_by_power)} power levels")
    return results_by_power


def scenario_distance_sweep(logger):
    """Scenario 3: Sweep distance and analyze path loss"""
    print("\n[SCENARIO 3] Distance Sweep - Path Loss Analysis")
    print("-" * 70)

    config = SimulationConfig(
        tx_power=10e-3,
        enable_jammer=False,
        payload_size=216,
    )

    engine = BLEPhysicsEngine(config)

    # Sweep from 1 to 100 meters
    distances = np.logspace(0, 2, 10)  # 1m to 100m

    logger.info(f"Starting distance sweep: {distances[0]:.1f} to {distances[-1]:.1f} m")

    results_by_distance = {}
    print(f"\n{'Distance (m)':>15} {'RSSI (dBm)':>15} {'SNR (dB)':>15} {'BER':>15} {'PSR (%)':>15}")
    print("-" * 76)

    for dist in distances:
        config.distance = dist
        
        # Simulate 15 packets per distance
        multi_result = engine.simulate_multiple_packets(n_packets=15)
        
        results_by_distance[dist] = multi_result
        
        print(f"{dist:>15.1f} {multi_result['rssi_mean']:>15.2f} "
              f"{multi_result['snr_mean']:>15.2f} {multi_result['ber_mean']:>15.6e} "
              f"{multi_result['psr_mean']*100:>15.2f}")

    logger.info(f"Distance sweep complete: {len(results_by_distance)} distances")
    return results_by_distance


def scenario_afh_analysis(logger):
    """Scenario 4: Analyze AFH effectiveness across all 40 BLE channels"""
    print("\n[SCENARIO 4] Adaptive Frequency Hopping (AFH) Analysis")
    print("-" * 70)

    config = SimulationConfig(
        tx_power=10e-3,
        distance=20,
        enable_jammer=True,
        jammer_power=50e-3,
        jammer_frequency=const.DEFAULT_JAMMER_FREQUENCY,  # Jams channel 37
        payload_size=216,
    )

    engine = BLEPhysicsEngine(config)

    # Test select channels: 0, 10, 20, 30, 39
    selected_channels = [0, 10, 20, 30, 39]
    frequencies = [const.ISM_BAND_START + k * const.CHANNEL_SEPARATION 
                  for k in selected_channels]

    logger.info(f"Starting AFH analysis on {len(selected_channels)} channels")

    results_by_channel = {}
    print(f"\n{'Channel':>12} {'Freq (MHz)':>15} {'SINR (dB)':>15} {'PER':>15} {'PSR (%)':>15}")
    print("-" * 74)

    for ch, freq in zip(selected_channels, frequencies):
        config.carrier_frequency = freq
        
        multi_result = engine.simulate_multiple_packets(n_packets=15)
        results_by_channel[ch] = multi_result
        
        freq_mhz = freq / 1e6
        print(f"{ch:>12d} {freq_mhz:>15.2f} {multi_result['sinr_mean']:>15.2f} "
              f"{multi_result['per_mean']:>15.4f} {multi_result['psr_mean']*100:>15.2f}")

    logger.info(f"AFH analysis complete")
    return results_by_channel


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="BLE Jamming Physics Simulation Engine"
    )
    parser.add_argument("scenario", nargs="?", default="1",
                       choices=["1", "2", "3", "4", "all"],
                       help="Scenario to run (1-4 or all)")
    parser.add_argument("--log-level", default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    parser.add_argument("--output-dir", default="outputs",
                       help="Output directory for results")
    parser.add_argument("--no-header", action="store_true",
                       help="Suppress header output")

    args = parser.parse_args()

    # Setup
    if not args.no_header:
        print_header()

    # Setup logging
    output_path = FileHelpers.ensure_dir(args.output_dir)
    log_file = Path(output_path) / "simulation.log"
    logger = Logger.setup(level=args.log_level, log_file=str(log_file))

    logger.info("="*70)
    logger.info("BLE Jamming Physics Simulation Started")
    logger.info(f"Scenario: {args.scenario}")
    logger.info("="*70)

    try:
        if args.scenario in ["1", "all"]:
            scenario_basic_packet(logger)

        if args.scenario in ["2", "all"]:
            scenario_jammer_sweep(logger)

        if args.scenario in ["3", "all"]:
            scenario_distance_sweep(logger)

        if args.scenario in ["4", "all"]:
            scenario_afh_analysis(logger)

        print("\n" + "="*70)
        print("Simulation Complete!")
        print(f"Logs saved to: {log_file}")
        print("="*70 + "\n")

    except Exception as e:
        logger.error(f"Simulation failed: {str(e)}", exc_info=True)
        print(f"\nERROR: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
