"""
Link performance and power sweep plots for the BLE Narrowband Jamming project.

Provides publication-quality matplotlib figures for:
- BER vs SNR / SINR curves.
- PER vs SINR curves.
- RSSI vs propagation distance.
- SINR / PER degradation vs jammer power.

Author: Anonymous Research Laboratory
Purpose: Visualise simulation results to validate physics models and
         characterise jamming effectiveness.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.utils.exceptions import VisualisationError
from src.utils.logger import LoggerFactory

matplotlib.use("Agg")  # Non-interactive backend — safe for headless servers.

logger: logging.Logger = LoggerFactory.get_logger(__name__)

# Consistent colour palette for all plots.
_COLOURS: tuple[str, ...] = (
    "#2563EB",  # blue
    "#DC2626",  # red
    "#16A34A",  # green
    "#D97706",  # amber
    "#7C3AED",  # violet
    "#0891B2",  # cyan
)

# Plot style constants.
_DPI: int = 150
_FIGURE_SIZE: tuple[float, float] = (8.0, 5.0)


class LinkPerformancePlotter:
    """
    Generates link-performance analysis plots.

    Produces BER vs SNR, BER vs SINR, PER vs SINR, and RSSI vs distance
    curves from multi-packet simulation results.

    Attributes:
        output_dir: Directory where figures are saved.
    """

    def __init__(self, output_dir: str | Path = "outputs/figures") -> None:
        """
        Initialise the plotter.

        Args:
            output_dir: Directory for saving figures. Created if absent.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def plot_ber_vs_snr(
        self,
        snr_db_values: Sequence[float],
        ber_values: Sequence[float],
        filename: str = "ber_vs_snr.png",
        title: str = "BER vs SNR",
    ) -> Path:
        """
        Plot Bit Error Rate as a function of SNR.

        Args:
            snr_db_values: SNR values in dB.
            ber_values: Corresponding BER values.
            filename: Output filename.
            title: Plot title.

        Returns:
            Absolute path to the saved figure.

        Raises:
            VisualisationError: If the input arrays are empty or mismatched.
        """
        self._validate_equal_length(snr_db_values, ber_values, "snr_db_values", "ber_values")

        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        ax.semilogy(snr_db_values, ber_values, color=_COLOURS[0], linewidth=2.0,
                    marker="o", markersize=5, label="Simulated BER")
        ax.set_xlabel("SNR (dB)", fontsize=12)
        ax.set_ylabel("Bit Error Rate (BER)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(fontsize=11)
        fig.tight_layout()

        return self._save(fig, filename)

    def plot_ber_vs_sinr(
        self,
        sinr_db_values: Sequence[float],
        ber_values: Sequence[float],
        filename: str = "ber_vs_sinr.png",
        title: str = "BER vs SINR (with Jammer)",
    ) -> Path:
        """
        Plot Bit Error Rate as a function of SINR (jammer present).

        Args:
            sinr_db_values: SINR values in dB.
            ber_values: Corresponding BER values.
            filename: Output filename.
            title: Plot title.

        Returns:
            Absolute path to the saved figure.
        """
        self._validate_equal_length(sinr_db_values, ber_values, "sinr_db_values", "ber_values")

        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        ax.semilogy(sinr_db_values, ber_values, color=_COLOURS[1], linewidth=2.0,
                    marker="s", markersize=5, label="Simulated BER (jammed)")
        ax.set_xlabel("SINR (dB)", fontsize=12)
        ax.set_ylabel("Bit Error Rate (BER)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(fontsize=11)
        fig.tight_layout()

        return self._save(fig, filename)

    def plot_per_vs_sinr(
        self,
        sinr_db_values: Sequence[float],
        per_values: Sequence[float],
        filename: str = "per_vs_sinr.png",
        title: str = "PER vs SINR",
    ) -> Path:
        """
        Plot Packet Error Rate as a function of SINR.

        Args:
            sinr_db_values: SINR values in dB.
            per_values: Corresponding PER values.
            filename: Output filename.
            title: Plot title.

        Returns:
            Absolute path to the saved figure.
        """
        self._validate_equal_length(sinr_db_values, per_values, "sinr_db_values", "per_values")

        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        ax.plot(sinr_db_values, per_values, color=_COLOURS[2], linewidth=2.0,
                marker="^", markersize=5, label="PER")
        ax.axhline(y=0.1, color="gray", linestyle=":", linewidth=1.5,
                   label="10% PER threshold")
        ax.set_xlabel("SINR (dB)", fontsize=12)
        ax.set_ylabel("Packet Error Rate (PER)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=11)
        fig.tight_layout()

        return self._save(fig, filename)

    def plot_rssi_vs_distance(
        self,
        distances_m: Sequence[float],
        rssi_dbm_values: Sequence[float],
        filename: str = "rssi_vs_distance.png",
        title: str = "RSSI vs Propagation Distance",
    ) -> Path:
        """
        Plot RSSI as a function of propagation distance.

        Args:
            distances_m: Distance values in metres.
            rssi_dbm_values: Corresponding RSSI values in dBm.
            filename: Output filename.
            title: Plot title.

        Returns:
            Absolute path to the saved figure.
        """
        self._validate_equal_length(
            distances_m, rssi_dbm_values, "distances_m", "rssi_dbm_values"
        )

        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        ax.semilogx(distances_m, rssi_dbm_values, color=_COLOURS[3], linewidth=2.0,
                    marker="D", markersize=5, label="RSSI")
        ax.axhline(y=-82, color="gray", linestyle=":", linewidth=1.5,
                   label="BLE sensitivity (−82 dBm)")
        ax.set_xlabel("Distance (m)", fontsize=12)
        ax.set_ylabel("RSSI (dBm)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        ax.legend(fontsize=11)
        fig.tight_layout()

        return self._save(fig, filename)

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _save(self, fig: plt.Figure, filename: str) -> Path:
        """
        Save a figure to the output directory and close it.

        Args:
            fig: Matplotlib figure to save.
            filename: File name.

        Returns:
            Absolute resolved path to the saved file.

        Raises:
            VisualisationError: If the file cannot be written.
        """
        path = self.output_dir / filename
        try:
            fig.savefig(path)
        except OSError as exc:
            raise VisualisationError(filename, str(exc)) from exc
        finally:
            plt.close(fig)

        logger.info("Saved figure → '%s'", path.resolve())
        return path.resolve()

    @staticmethod
    def _validate_equal_length(
        seq_a: Sequence[Any],
        seq_b: Sequence[Any],
        name_a: str,
        name_b: str,
    ) -> None:
        """
        Assert that two sequences have equal length and are non-empty.

        Args:
            seq_a: First sequence.
            seq_b: Second sequence.
            name_a: Name of the first argument (for error messages).
            name_b: Name of the second argument (for error messages).

        Raises:
            VisualisationError: If sequences are empty or have different lengths.
        """
        if len(seq_a) == 0 or len(seq_b) == 0:
            raise VisualisationError(
                "input validation",
                f"'{name_a}' and '{name_b}' must not be empty.",
            )
        if len(seq_a) != len(seq_b):
            raise VisualisationError(
                "input validation",
                f"Length mismatch: '{name_a}'={len(seq_a)}, '{name_b}'={len(seq_b)}.",
            )


class PowerSweepPlotter:
    """
    Generates jammer-power sweep analysis plots.

    Visualises how SINR, BER, and PER degrade as jammer power increases,
    and how the RL reward responds to different transmit powers.

    Attributes:
        output_dir: Directory where figures are saved.
    """

    def __init__(self, output_dir: str | Path = "outputs/figures") -> None:
        """
        Initialise the plotter.

        Args:
            output_dir: Directory for saving figures. Created if absent.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_sinr_per_vs_jammer_power(
        self,
        jammer_powers_dbm: Sequence[float],
        sinr_db_values: Sequence[float],
        per_values: Sequence[float],
        filename: str = "sinr_per_vs_jammer.png",
        title: str = "Link Degradation vs Jammer Power",
    ) -> Path:
        """
        Dual-axis plot: SINR (left axis) and PER (right axis) vs jammer power.

        Args:
            jammer_powers_dbm: Jammer power sweep values in dBm.
            sinr_db_values: Mean SINR per sweep point (dB).
            per_values: Mean PER per sweep point.
            filename: Output filename.
            title: Plot title.

        Returns:
            Absolute path to the saved figure.

        Raises:
            VisualisationError: If input arrays are empty or mismatched.
        """
        if not (len(jammer_powers_dbm) == len(sinr_db_values) == len(per_values)):
            raise VisualisationError(
                "PowerSweepPlotter",
                "All input sequences must have the same length.",
            )

        fig, ax1 = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)

        ax1.plot(jammer_powers_dbm, sinr_db_values, color=_COLOURS[0],
                 linewidth=2.0, marker="o", markersize=5, label="SINR (dB)")
        ax1.set_xlabel("Jammer Power (dBm)", fontsize=12)
        ax1.set_ylabel("SINR (dB)", fontsize=12, color=_COLOURS[0])
        ax1.tick_params(axis="y", labelcolor=_COLOURS[0])
        ax1.grid(True, linestyle="--", alpha=0.4)

        ax2 = ax1.twinx()
        ax2.plot(jammer_powers_dbm, per_values, color=_COLOURS[1],
                 linewidth=2.0, marker="s", markersize=5, label="PER")
        ax2.set_ylabel("Packet Error Rate (PER)", fontsize=12, color=_COLOURS[1])
        ax2.tick_params(axis="y", labelcolor=_COLOURS[1])
        ax2.set_ylim(0, 1.05)

        # Combined legend.
        lines_1, labels_1 = ax1.get_legend_handles_labels()
        lines_2, labels_2 = ax2.get_legend_handles_labels()
        ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", fontsize=11)

        ax1.set_title(title, fontsize=14, fontweight="bold")
        fig.tight_layout()

        path = self.output_dir / filename
        try:
            fig.savefig(path)
        except OSError as exc:
            raise VisualisationError(filename, str(exc)) from exc
        finally:
            plt.close(fig)

        logger.info("Saved figure → '%s'", path.resolve())
        return path.resolve()

    def plot_reward_vs_tx_power(
        self,
        tx_powers_dbm: Sequence[float],
        reward_values: Sequence[float],
        filename: str = "reward_vs_tx_power.png",
        title: str = "RL Reward vs Transmit Power",
    ) -> Path:
        """
        Plot the multi-objective RL reward as a function of transmit power.

        Args:
            tx_powers_dbm: Transmit power values in dBm.
            reward_values: Corresponding RL reward values.
            filename: Output filename.
            title: Plot title.

        Returns:
            Absolute path to the saved figure.
        """
        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        ax.plot(tx_powers_dbm, reward_values, color=_COLOURS[4], linewidth=2.0,
                marker="^", markersize=5, label="RL Reward")
        ax.set_xlabel("Transmit Power (dBm)", fontsize=12)
        ax.set_ylabel("Reward (Eq. 23)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=11)
        fig.tight_layout()

        path = self.output_dir / filename
        try:
            fig.savefig(path)
        except OSError as exc:
            raise VisualisationError(filename, str(exc)) from exc
        finally:
            plt.close(fig)

        logger.info("Saved figure → '%s'", path.resolve())
        return path.resolve()
