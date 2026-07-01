"""
Report generator for the BLE Narrowband Jamming simulation project.

Assembles figures, summary statistics, and configuration details into a
self-contained HTML report that can be viewed in any browser without
additional dependencies.

Author: Anonymous Research Laboratory
Purpose: Provide a human-readable summary of simulation results for
         researcher review and archiving.
"""

from __future__ import annotations

import base64
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.utils.exceptions import VisualisationError
from src.utils.logger import LoggerFactory

logger: logging.Logger = LoggerFactory.get_logger(__name__)

# HTML skeleton — keeps the report dependency-free (no external CSS/JS).
_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  body{{font-family:Arial,sans-serif;margin:40px;background:#f5f5f5;color:#333;}}
  h1{{color:#1a3a6b;border-bottom:3px solid #2563EB;padding-bottom:8px;}}
  h2{{color:#2563EB;margin-top:32px;}}
  table{{border-collapse:collapse;width:100%;margin:16px 0;}}
  th,td{{border:1px solid #ccc;padding:8px 12px;text-align:left;}}
  th{{background:#2563EB;color:#fff;}}
  tr:nth-child(even){{background:#eef3fb;}}
  .figure-grid{{display:flex;flex-wrap:wrap;gap:16px;margin:16px 0;}}
  .figure-card{{background:#fff;border-radius:8px;box-shadow:0 2px 6px rgba(0,0,0,.1);
                padding:12px;max-width:620px;}}
  .figure-card img{{width:100%;border-radius:4px;}}
  .caption{{font-size:0.85em;color:#555;text-align:center;margin-top:6px;}}
  .meta{{font-size:0.85em;color:#888;margin-top:4px;}}
  footer{{margin-top:48px;font-size:0.80em;color:#aaa;border-top:1px solid #ddd;
          padding-top:12px;text-align:center;}}
</style>
</head>
<body>
<h1>{title}</h1>
<p class="meta">Generated: {timestamp} | Version: v0.1.0</p>

{sections}

<footer>BLE Narrowband Jamming Simulation Engine — Anonymous Research Laboratory</footer>
</body>
</html>
"""


class ReportGenerator:
    """
    Assembles a self-contained HTML report from simulation artefacts.

    Embeds all figures as base64 data URIs so the report is a single portable
    HTML file with no external dependencies.

    Attributes:
        output_dir: Directory where the report is saved.
        title: Report title shown in the HTML <h1>.
    """

    def __init__(
        self,
        output_dir: str | Path = "outputs/reports",
        title: str = "BLE Jamming Simulation Report",
    ) -> None:
        """
        Initialise the report generator.

        Args:
            output_dir: Directory for saving reports. Created if absent.
            title: HTML report title.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.title = title
        self._sections: list[str] = []

    # -------------------------------------------------------------------------
    # Section builders
    # -------------------------------------------------------------------------

    def add_summary_table(
        self,
        metrics: dict[str, Any],
        section_title: str = "Simulation Summary",
    ) -> "ReportGenerator":
        """
        Add a key-value metrics table as a report section.

        Args:
            metrics: Dict of metric name → value.
            section_title: Section heading.

        Returns:
            Self, for method chaining.
        """
        rows_html = "".join(
            f"<tr><td><strong>{k}</strong></td><td>{v}</td></tr>"
            for k, v in metrics.items()
        )
        section = (
            f"<h2>{section_title}</h2>\n"
            f"<table><tr><th>Metric</th><th>Value</th></tr>{rows_html}</table>"
        )
        self._sections.append(section)
        return self

    def add_figures(
        self,
        figure_paths: Sequence[str | Path],
        captions: Sequence[str] | None = None,
        section_title: str = "Figures",
    ) -> "ReportGenerator":
        """
        Embed figures from disk as inline base64 images.

        Args:
            figure_paths: Paths to PNG/JPEG figure files.
            captions: Optional per-figure captions. Defaults to filenames.
            section_title: Section heading.

        Returns:
            Self, for method chaining.

        Raises:
            VisualisationError: If a figure file does not exist.
        """
        if captions is None:
            captions = [Path(p).name for p in figure_paths]

        cards_html = ""
        for path, caption in zip(figure_paths, captions):
            img_path = Path(path)
            if not img_path.is_file():
                raise VisualisationError(
                    "ReportGenerator",
                    f"Figure file not found: '{img_path}'",
                )
            mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            cards_html += (
                f'<div class="figure-card">'
                f'<img src="data:{mime};base64,{b64}" alt="{caption}">'
                f'<p class="caption">{caption}</p>'
                f"</div>\n"
            )

        section = (
            f"<h2>{section_title}</h2>\n"
            f'<div class="figure-grid">{cards_html}</div>'
        )
        self._sections.append(section)
        return self

    def add_text_section(
        self,
        content: str,
        section_title: str,
    ) -> "ReportGenerator":
        """
        Add a free-text section (rendered as a <p> block).

        Args:
            content: Plain-text content to include.
            section_title: Section heading.

        Returns:
            Self, for method chaining.
        """
        escaped = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        section = f"<h2>{section_title}</h2>\n<p>{escaped}</p>"
        self._sections.append(section)
        return self

    # -------------------------------------------------------------------------
    # Report rendering
    # -------------------------------------------------------------------------

    def save(self, filename: str = "simulation_report.html") -> Path:
        """
        Render and save the HTML report.

        Args:
            filename: Output filename (placed under output_dir).

        Returns:
            Absolute path to the saved report.

        Raises:
            VisualisationError: If the file cannot be written.
        """
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        html = _HTML_TEMPLATE.format(
            title=self.title,
            timestamp=timestamp,
            sections="\n\n".join(self._sections),
        )

        output_path = self.output_dir / filename
        try:
            output_path.write_text(html, encoding="utf-8")
        except OSError as exc:
            raise VisualisationError("ReportGenerator", str(exc)) from exc

        logger.info("Report saved → '%s'", output_path.resolve())
        return output_path.resolve()
