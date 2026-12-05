"""One look for every figure, and one meaning per colour across figures and the dashboard."""
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from . import config

# Okabe-Ito colours: distinguishable with red-green colour vision deficiency.
CHARGED_OFF = "#D55E00"
FULLY_PAID = "#0072B2"
NEUTRAL = "#6E6E6E"
HIGHLIGHT = "#E69F00"
OUTCOME_PALETTE = {"Fully Paid": FULLY_PAID, "Charged Off": CHARGED_OFF}
OUTCOME_ORDER = ["Fully Paid", "Charged Off"]

# Light = low, dark = high; stays ordered when printed in grayscale.
SEQUENTIAL = "mako_r"
# For signed quantities such as correlations; always centre it on zero.
DIVERGING = "RdBu_r"
# For single-series charts that are not about the outcome; kept apart from the two outcome colours.
ACCENT = "#1B7F79"

DPI = 500


def use_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E3E3E3",
        "legend.frameon": False,
        "text.parse_math": False,  # dollar signs in captions are text, not maths
    })


def caption(fig, text: str, y: float = -0.02) -> None:
    """Short caption under the figure: what is shown, the sample, the source."""
    fig.text(0.0, y, text, ha="left", va="top", fontsize=9, color=NEUTRAL, wrap=True)


def save(fig, group: str, name: str) -> Path:
    """Write figures/<group>/<name>.png and return the path."""
    out = config.FIGURES / group / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    return out
