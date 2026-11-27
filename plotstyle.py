import matplotlib.pyplot as plt

# ruhige, farbfehlsichtigkeits-taugliche Palette
PALETTE = ["#2F6DB5", "#E08A2E", "#3A9D7A", "#B5487A", "#7A6BB0", "#8C8C8C"]


def apply_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e3e3e3",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "legend.fontsize": 9,
    })
