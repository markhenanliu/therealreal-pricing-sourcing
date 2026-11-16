"""Shared plotting helpers so deck charts look consistent."""

import matplotlib.pyplot as plt

from trr.config import FIGURES_DIR


def set_style() -> None:
    """Apply the project's default chart style."""
    plt.rcParams.update(
        {
            "figure.figsize": (10, 5),
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 11,
        }
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    """Save a figure to reports/figures/<name>.png at slide resolution."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
