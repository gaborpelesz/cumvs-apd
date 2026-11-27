# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib==3.10.*"]
# ///
"""Draw the two runtime figures of the README.

    uv run docs/plot_runtime.py

runtime-cumvs.png  ACMM against CUMVS. Numbers from the original CUMVS README (Fixstars,
                   i7-13700K + RTX 3080, images capped at 3200 px).
runtime-apd.png    APD-MVS against CUMVS(APD), both at native resolution. Per-scene mean
                   wall time of five repeats from the thesis benchmark (RTX 5070, SM clock
                   locked at 2310 MHz, Ryzen 9 9950X3D), converter excluded.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office",
          "pipes", "playground", "relief", "relief_2", "terrace", "terrains"]

CUMVS = {
    "ACMM": [1051.8, 1014.0, 1173.1, 2471.1, 908.6, 337.2, 595.7, 233.5, 1093.3, 855.6, 813.4, 520.2, 1210.2],
    "CUMVS": [174.1, 189.2, 190.2, 382.4, 154.5, 49.8, 95.8, 42.4, 152.3, 208.5, 185.4, 103.1, 212.7],
}
APD = {
    "APD-MVS": [6700.8, 6234.3, 7886.1, 16305.2, 7082.7, 2761.3, 4229.9, 1621.7, 7137.6, 6032.8, 4989.7, 3424.5, 9354.0],
    "CUMVS(APD)": [3322.5, 3049.5, 3942.2, 8241.4, 3592.1, 1394.8, 2155.3, 800.1, 3545.2, 2962.1, 2403.1, 1686.1, 4822.5],
}

OUT = Path(__file__).resolve().parent / "images"


def plot(data, subtitle, xmax, name):
    colors = plt.get_cmap("Set3").colors
    fig, ax = plt.subplots(figsize=(16, 4), dpi=150)
    labels = list(data)
    for row, label in enumerate(labels):
        left = 0.0
        for i, (scene, t) in enumerate(zip(SCENES, data[label])):
            ax.barh(row, t, left=left, height=0.8, color=colors[i % len(colors)],
                    label=scene if row == 0 else None)
            left += t
        ax.text(left + xmax * 0.005, row, f"{left:,.0f} s", va="center", fontsize=10)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_title(f"Runtime (in seconds) on ETH3D High-res multi-view training dataset\n{subtitle}")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


plot(CUMVS, "@ Intel Core i7-13700K + GeForce RTX 3080, max. image size 3200 px", 14000, "runtime-cumvs.png")
plot(APD, "@ AMD Ryzen 9 9950X3D + GeForce RTX 5070, native resolution", 100000, "runtime-apd.png")
