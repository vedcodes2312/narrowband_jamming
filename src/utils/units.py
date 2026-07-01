"""
Utility functions for unit conversion, logging, and common helpers
"""

import logging
import numpy as np
from typing import Union, Dict
import os
from datetime import datetime


class UnitConverter:
    """Convert between different unit systems for RF/wireless parameters"""

    # ========================================================================
    # POWER CONVERSIONS
    # ========================================================================

    @staticmethod
    def dbm_to_watts(power_dbm: float) -> float:
        """
        Convert dBm to Watts
        P_watts = 10^(P_dBm / 10) / 1000
        
        Args:
            power_dbm: Power in dBm
            
        Returns:
            Power in Watts
        """
        return 10**(power_dbm / 10) / 1000

    @staticmethod
    def watts_to_dbm(power_watts: float) -> float:
        """
        Convert Watts to dBm
        P_dBm = 10 * log10(P_watts * 1000)
        
        Args:
            power_watts: Power in Watts
            
        Returns:
            Power in dBm
        """
        if power_watts <= 0:
            return -120  # Return minimum dBm
        return 10 * np.log10(power_watts * 1000)

    @staticmethod
    def dbw_to_watts(power_dbw: float) -> float:
        """Convert dBW to Watts"""
        return 10**(power_dbw / 10)

    @staticmethod
    def watts_to_dbw(power_watts: float) -> float:
        """Convert Watts to dBW"""
        if power_watts <= 0:
            return -150
        return 10 * np.log10(power_watts)

    @staticmethod
    def linear_to_db(ratio: float) -> float:
        """Convert linear ratio to dB"""
        if ratio <= 0:
            return -120
        return 10 * np.log10(ratio)

    @staticmethod
    def db_to_linear(ratio_db: float) -> float:
        """Convert dB to linear ratio"""
        return 10**(ratio_db / 10)

    # ========================================================================
    # FREQUENCY CONVERSIONS
    # ========================================================================

    @staticmethod
    def mhz_to_hz(freq_mhz: float) -> float:
        """Convert MHz to Hz"""
        return freq_mhz * 1e6

    @staticmethod
    def hz_to_mhz(freq_hz: float) -> float:
        """Convert Hz to MHz"""
        return freq_hz / 1e6

    @staticmethod
    def ghz_to_hz(freq_ghz: float) -> float:
        """Convert GHz to Hz"""
        return freq_ghz * 1e9

    # ========================================================================
    # WAVELENGTH CONVERSIONS
    # ========================================================================

    @staticmethod
    def frequency_to_wavelength(frequency_hz: float, speed: float = 3e8) -> float:
        """
        Convert frequency to wavelength
        λ = c / f
        
        Args:
            frequency_hz: Frequency in Hz
            speed: Speed of wave (default: speed of light)
            
        Returns:
            Wavelength in meters
        """
        if frequency_hz <= 0:
            return float('inf')
        return speed / frequency_hz

    @staticmethod
    def wavelength_to_frequency(wavelength_m: float, speed: float = 3e8) -> float:
        """Convert wavelength to frequency"""
        if wavelength_m <= 0:
            return float('inf')
        return speed / wavelength_m

    # ========================================================================
    # TEMPERATURE CONVERSIONS
    # ========================================================================

    @staticmethod
    def celsius_to_kelvin(temp_c: float) -> float:
        """Convert Celsius to Kelvin"""
        return temp_c + 273.15

    @staticmethod
    def kelvin_to_celsius(temp_k: float) -> float:
        """Convert Kelvin to Celsius"""
        return temp_k - 273.15

    # ========================================================================
    # TIME CONVERSIONS
    # ========================================================================

    @staticmethod
    def us_to_seconds(time_us: float) -> float:
        """Convert microseconds to seconds"""
        return time_us * 1e-6

    @staticmethod
    def seconds_to_us(time_s: float) -> float:
        """Convert seconds to microseconds"""
        return time_s * 1e6

    @staticmethod
    def ns_to_seconds(time_ns: float) -> float:
        """Convert nanoseconds to seconds"""
        return time_ns * 1e-9

    @staticmethod
    def ms_to_seconds(time_ms: float) -> float:
        """Convert milliseconds to seconds"""
        return time_ms * 1e-3

    # ========================================================================
    # ANTENNA GAIN CONVERSIONS
    # ========================================================================

    @staticmethod
    def dbi_to_linear(gain_dbi: float) -> float:
        """
        Convert dBi (relative to isotropic) to linear
        G_linear = 10^(G_dBi / 10)
        """
        return 10**(gain_dbi / 10)

    @staticmethod
    def linear_to_dbi(gain_linear: float) -> float:
        """Convert linear antenna gain to dBi"""
        if gain_linear <= 0:
            return 0
        return 10 * np.log10(gain_linear)


class Logger:
    """Configure and manage logging for simulations"""

    _logger = None

    @staticmethod
    def setup(name: str = "BLE_Physics_Engine",
             level: str = "INFO",
             log_file: str = None) -> logging.Logger:
        """
        Setup logging configuration
        
        Args:
            name: Logger name
            level: Logging level (DEBUG, INFO, WARNING, ERROR)
            log_file: Optional file to write logs to
            
        Returns:
            Configured logger instance
        """
        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level))

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, level))

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # File handler (optional)
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(getattr(logging, level))
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        Logger._logger = logger
        return logger

    @staticmethod
    def get() -> logging.Logger:
        """Get the configured logger"""
        if Logger._logger is None:
            Logger.setup()
        return Logger._logger


class Validators:
    """Input validation utilities"""

    @staticmethod
    def validate_power(power_w: float, power_name: str = "Power") -> bool:
        """Validate power is non-negative"""
        if power_w < 0:
            raise ValueError(f"{power_name} cannot be negative: {power_w} W")
        return True

    @staticmethod
    def validate_frequency(freq_hz: float) -> bool:
        """Validate frequency is positive"""
        if freq_hz <= 0:
            raise ValueError(f"Frequency must be positive: {freq_hz} Hz")
        return True

    @staticmethod
    def validate_distance(distance_m: float) -> bool:
        """Validate distance is positive"""
        if distance_m <= 0:
            raise ValueError(f"Distance must be positive: {distance_m} m")
        return True

    @staticmethod
    def validate_ble_channel(channel: int) -> bool:
        """Validate BLE channel index (0-39)"""
        if not 0 <= channel < 40:
            raise ValueError(f"BLE channel must be 0-39: {channel}")
        return True

    @staticmethod
    def validate_modulation_index(h: float) -> bool:
        """Validate modulation index is in spec range [0.45, 0.55]"""
        if not 0.45 <= h <= 0.55:
            raise ValueError(f"Modulation index must be in [0.45, 0.55]: {h}")
        return True

    @staticmethod
    def validate_snr(snr_linear: float, snr_name: str = "SNR") -> bool:
        """Validate SNR is non-negative"""
        if snr_linear < 0:
            raise ValueError(f"{snr_name} cannot be negative: {snr_linear}")
        return True


class DataHelpers:
    """Data manipulation and processing helpers"""

    @staticmethod
    def moving_average(data: np.ndarray, window_size: int) -> np.ndarray:
        """
        Compute moving average of data
        
        Args:
            data: Input array
            window_size: Window size for averaging
            
        Returns:
            Moving average array (same length as input)
        """
        if window_size > len(data):
            raise ValueError("Window size larger than data length")

        moving_avg = np.convolve(data, np.ones(window_size) / window_size, mode='same')
        return moving_avg

    @staticmethod
    def normalize_array(data: np.ndarray, min_val: float = 0, max_val: float = 1) -> np.ndarray:
        """
        Normalize array to [min_val, max_val] range
        
        Args:
            data: Input array
            min_val: Target minimum
            max_val: Target maximum
            
        Returns:
            Normalized array
        """
        data_min = np.min(data)
        data_max = np.max(data)

        if data_max == data_min:
            return np.ones_like(data) * (min_val + max_val) / 2

        normalized = (data - data_min) / (data_max - data_min)
        return normalized * (max_val - min_val) + min_val

    @staticmethod
    def db_to_linear_array(data_db: np.ndarray) -> np.ndarray:
        """Convert array of dB values to linear"""
        return 10**(data_db / 10)

    @staticmethod
    def linear_to_db_array(data_linear: np.ndarray) -> np.ndarray:
        """Convert array of linear values to dB"""
        return 10 * np.log10(np.maximum(data_linear, 1e-10))

    @staticmethod
    def compute_statistics(data: Union[np.ndarray, list]) -> Dict:
        """
        Compute comprehensive statistics for data array
        
        Args:
            data: Input array
            
        Returns:
            Dictionary of statistics
        """
        data = np.asarray(data)

        return {
            'mean': np.mean(data),
            'median': np.median(data),
            'std': np.std(data),
            'variance': np.var(data),
            'min': np.min(data),
            'max': np.max(data),
            'percentile_25': np.percentile(data, 25),
            'percentile_75': np.percentile(data, 75),
            'percentile_95': np.percentile(data, 95),
            'percentile_99': np.percentile(data, 99),
            'q1': np.percentile(data, 25),
            'q3': np.percentile(data, 75),
            'iqr': np.percentile(data, 75) - np.percentile(data, 25),
            'count': len(data),
        }


class FileHelpers:
    """File and directory helpers"""

    @staticmethod
    def ensure_dir(path: str) -> str:
        """
        Ensure directory exists, create if needed
        
        Args:
            path: Directory path
            
        Returns:
            Absolute path to directory
        """
        abs_path = os.path.abspath(path)
        os.makedirs(abs_path, exist_ok=True)
        return abs_path

    @staticmethod
    def get_timestamp_str(format_str: str = "%Y%m%d_%H%M%S") -> str:
        """Get current timestamp as string"""
        return datetime.now().strftime(format_str)

    @staticmethod
    def generate_output_filename(prefix: str, extension: str = "csv") -> str:
        """
        Generate unique output filename with timestamp
        
        Args:
            prefix: File prefix
            extension: File extension (without dot)
            
        Returns:
            Filename with timestamp
        """
        timestamp = FileHelpers.get_timestamp_str()
        return f"{prefix}_{timestamp}.{extension}"


# ============================================================================
# COMMON CONSTANTS FOR QUICK ACCESS
# ============================================================================

WATTS_TO_DBM = lambda w: 10 * np.log10(w * 1000)
DBM_TO_WATTS = lambda dbm: 10**(dbm / 10) / 1000
HZ_TO_MHZ = lambda hz: hz / 1e6
MHZ_TO_HZ = lambda mhz: mhz * 1e6
