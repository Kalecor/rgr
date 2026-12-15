"""Project-wide configuration, paths, success criteria, and plotting style."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Reproducibility and split parameters
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.25

# Project directory paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Pre-registered success criteria (fixed BEFORE training)
TARGET_PR_AUC: float = 0.25
TARGET_RECALL: float = 0.65
TARGET_PRECISION: float = 0.20
BASELINE_PR_AUC: float = 0.066

# Unified color palette for all RGR figures
PALETTE: dict[str, str] = {
    "primary": "#1B365D",
    "secondary": "#2A9D8F",
    "accent": "#E63946",
    "warning": "#F4A261",
    "neutral": "#6C757D",
    "light": "#E9ECEF",
}


def setup_plot_style() -> None:
    """Configure unified Matplotlib/Seaborn styling with 300 DPI and Cyrillic support."""
    plt.style.use("seaborn-v0_8-whitegrid")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "grid.color": "#E0E0E0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
        }
    )
