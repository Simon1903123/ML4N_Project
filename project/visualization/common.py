"""
Helpers shared by the figures and tables of every section: the fixed colours,
how a figure is shown, the ECDF and the formatting of tables for display.
"""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL.Image
from IPython.display import Image, display

from src.preprocessing import LABELS

# each class has a fixed colour, the same in every figure (order: LABELS)
CLASS_COLORS = {
    "benign": "black",
    "ddos_dns": "#e87ba4", "ddos_ldap": "#2a78d6", "ddos_mssql": "#eb6834",
    "ddos_netbios": "#008300", "ddos_ntp": "#8c564b", "ddos_snmp": "#eda100",
    "ddos_ssdp": "#1baf7a", "ddos_syn": "#e34948", "ddos_tftp": "#6250d6",
    "ddos_udp": "#00a3c4", "ddos_udp_lag": "#7f7f7f",
}
assert list(CLASS_COLORS) == LABELS
LINESTYLE = {lab: "-" if i % 2 == 0 else "--" for i, lab in enumerate(LABELS)}   # second cue besides the colour
BENIGN_COLOR, ATTACK_COLOR = "black", "#eb6834"      # benign vs all the attacks together
TRAIN_COLOR, TEST_COLOR = "#2a78d6", "#eb6834"       # training always blue, test always orange
MODEL_COLORS = {"KNN": "#6250d6", "RF": "#1baf7a"}


def light_figures(title_size=None):
    """Figures at 80 dpi (Sections 2 and 3); optionally a fixed font size for the axes titles."""
    plt.rcParams.update({"figure.dpi": 80, "savefig.dpi": 80})
    if title_size is not None:
        plt.rcParams["axes.titlesize"] = title_size


def show_figure(fig, tight=True):
    """Show a figure and close it. tight=False keeps a layout already arranged by the caller."""
    if tight:
        fig.tight_layout()
    display(fig)
    plt.close(fig)


def show_compact(fig, tight=True):
    """Arrange, show and close a figure, stored as a 256-colour PNG to keep the notebook light."""
    if tight:
        fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    image = PIL.Image.open(buffer).convert("RGB").quantize(256, method=PIL.Image.Quantize.MEDIANCUT,
                                                          dither=PIL.Image.Dither.NONE)
    buffer = io.BytesIO()
    image.save(buffer, format="png", optimize=True)
    display(Image(buffer.getvalue()))


def ecdf(values):
    """Sorted values and, for each, the share of values <= it (empirical cumulative distribution)."""
    x = np.sort(np.asarray(values, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def show_left(table, precision=2):
    """Display a table with left-aligned cells: easier to read when they hold sentences."""
    display(table.style.format(precision=precision)
            .set_properties(**{"text-align": "left"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}]))


def tidy(table, digits=4):
    """Table for display: integers without decimals, other numbers rounded, empty cells for missing values."""
    def cell(v):
        if v is None:
            return "None"
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            if pd.isna(v):
                return ""
            v = 0.0 if abs(v) < 0.5 * 10 ** -digits else v                # no "-0.0000"
            return f"{v:,.0f}" if float(v).is_integer() else f"{v:.{digits}f}"
        return v
    return table.map(cell)
