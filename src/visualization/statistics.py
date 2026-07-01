"""
Statistical plots for the BLE Narrowband Jamming simulation project.

Provides histograms, CDFs, box plots, and correlation heatmaps over
multi-packet simulation result sets.

Author: Anonymous Research Laboratory
Purpose: Provide diagnostic visualisations for understanding the statistical
         distribution of simulation outputs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.utils.exceptions import VisualisationError
from src.utils.logger import LoggerFactory

matplotlib.use("Agg")  # Non-interactive — safe for headless servers.

logger: logging.Logger = LoggerFactory.get_logger(__name__)

_DPI: int = 150
_FIGURE_SIZE: tuple[float, float] = (8.0, 5.0)
_COLOUR_MAP: str = "Blues"


class StatisticsPlotter:
    """
    Generates statistical distribution plots over simulation results.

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

    def plot_histogram(
        self,
        data: Sequence[float],
        xlabel: str,
        filename: str,
        title: str = "",
        n_bins: int = 30,
        colour: str = "#2563EB",
    ) -> Path:
        """
        Plot a histogram of a scalar metric.

        Args:
            data: 1-D sequence of values.
            xlabel: X-axis label.
            filename: Output filename.
            title: Optional plot title.
            n_bins: Number of histogram bins.
            colour: Bar fill colour.

        Returns:
            Absolute path to the saved figure.

        Raises:
            VisualisationError: If `data` is empty.
        """
        if len(data) == 0:
            raise VisualisationError("histogram", f"'{filename}': data is empty.")

        arr = np.asarray(data, dtype=float)
        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        ax.hist(arr, bins=n_bins, color=colour, edgecolor="white", linewidth=0.5)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title(title or f"Distribution of {xlabel}", fontsize=14, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()

        return self._save(fig, filename)

    def plot_cdf(
        self,
        data: Sequence[float],
        xlabel: str,
        filename: str,
        title: str = "",
        colour: str = "#DC2626",
    ) -> Path:
        """
        Plot the empirical Cumulative Distribution Function (CDF).

        Args:
            data: 1-D sequence of values.
            xlabel: X-axis label.
            filename: Output filename.
            title: Optional plot title.
            colour: Line colour.

        Returns:
            Absolute path to the saved figure.

        Raises:
            VisualisationError: If `data` is empty.
        """
        if len(data) == 0:
            raise VisualisationError("CDF", f"'{filename}': data is empty.")

        arr = np.sort(np.asarray(data, dtype=float))
        cdf = np.linspace(0, 1, len(arr))

        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        ax.plot(arr, cdf, color=colour, linewidth=2.0)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("Cumulative Probability", fontsize=12)
        ax.set_title(title or f"CDF of {xlabel}", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)
        fig.tight_layout()

        return self._save(fig, filename)

    def plot_boxplot(
        self,
        datasets: dict[str, Sequence[float]],
        ylabel: str,
        filename: str,
        title: str = "",
    ) -> Path:
        """
        Plot side-by-side box plots for multiple datasets.

        Args:
            datasets: Mapping of label → sequence of values.
            ylabel: Y-axis label.
            filename: Output filename.
            title: Optional plot title.

        Returns:
            Absolute path to the saved figure.

        Raises:
            VisualisationError: If `datasets` is empty.
        """
        if not datasets:
            raise VisualisationError("boxplot", f"'{filename}': datasets dict is empty.")

        labels = list(datasets.keys())
        data_arrays = [np.asarray(v, dtype=float) for v in datasets.values()]

        fig, ax = plt.subplots(figsize=_FIGURE_SIZE, dpi=_DPI)
        bp = ax.boxplot(data_arrays, labels=labels, patch_artist=True)

        # Colour each box.
        colours = plt.cm.get_cmap("tab10", len(labels))
        for patch, colour_idx in zip(bp["boxes"], range(len(labels))):
            patch.set_facecolor(colours(colour_idx))

        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title or "Box Plot", fontsize=14, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()

        return self._save(fig, filename)

    def plot_correlation_heatmap(
        self,
        feature_matrix: np.ndarray,
        feature_names: Sequence[str],
        filename: str = "correlation_heatmap.png",
        title: str = "Feature Correlation Matrix",
    ) -> Path:
        """
        Plot a Pearson correlation heatmap for the feature matrix.

        Args:
            feature_matrix: 2-D float array (n_samples, n_features).
            feature_names: Names corresponding to feature columns.
            filename: Output filename.
            title: Plot title.

        Returns:
            Absolute path to the saved figure.

        Raises:
            VisualisationError: If the matrix has fewer than 2 features.
        """
        if feature_matrix.ndim != 2 or feature_matrix.shape[1] < 2:
            raise VisualisationError(
                "heatmap",
                "Feature matrix must be 2-D with at least 2 columns.",
            )

        corr = np.corrcoef(feature_matrix.T)
        n_features = len(feature_names)

        fig, ax = plt.subplots(
            figsize=(max(8.0, n_features * 0.6), max(6.0, n_features * 0.6)),
            dpi=_DPI,
        )
        im = ax.imshow(corr, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")

        ax.set_xticks(range(n_features))
        ax.set_yticks(range(n_features))
        ax.set_xticklabels(list(feature_names), rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(list(feature_names), fontsize=9)

        # Annotate each cell with its value.
        for row_idx in range(n_features):
            for col_idx in range(n_features):
                ax.text(
                    col_idx, row_idx,
                    f"{corr[row_idx, col_idx]:.2f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if abs(corr[row_idx, col_idx]) > 0.6 else "black",
                )

        ax.set_title(title, fontsize=14, fontweight="bold")
        fig.tight_layout()

        return self._save(fig, filename)

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _save(self, fig: plt.Figure, filename: str) -> Path:
        """
        Save a figure and close it.

        Args:
            fig: Matplotlib figure.
            filename: Output file name.

        Returns:
            Resolved absolute path.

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
