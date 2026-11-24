"""Matplotlib style and colours shared by all plots."""

import matplotlib.pyplot as plt


SPECIES_COLORS = {
    "Sn": "#0073FF",
    "Sb": "#279B00",
    "S": "#FF7300",
    "I": "#320962",
}


def set_style():
    """Apply the default matplotlib settings for publication figures."""
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 600,
        "savefig.transparent": False,

        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",

        "font.size": 8,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,

        "axes.linewidth": 0.8,

        "xtick.top": False,
        "ytick.right": False,

        # Embed TrueType fonts so text stays editable in PDF/SVG
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",

        "axes.grid": False,
    })
