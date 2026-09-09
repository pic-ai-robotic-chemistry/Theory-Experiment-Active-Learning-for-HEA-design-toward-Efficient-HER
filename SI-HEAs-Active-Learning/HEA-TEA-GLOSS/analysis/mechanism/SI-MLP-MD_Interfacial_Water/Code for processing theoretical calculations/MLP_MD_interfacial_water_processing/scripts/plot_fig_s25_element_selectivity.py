from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SOURCE = PACKAGE_DIR / "source_data" / "figure_s25" / "element_selectivity_four_panels_source.csv"
OUT_DIR = PACKAGE_DIR / "generated_figures"

ELEMENTS = ["Au", "Cu", "Ir", "Pd", "Pt"]
COLORS = {
    "O_nearest": "#4C78A8",
    "H_nearest": "#F58518",
}


def plot_panel(ax, data: pd.DataFrame, title: str, ylabel: str) -> None:
    x = np.arange(len(ELEMENTS))
    width = 0.36
    for offset, side in [(-width / 2, "O_nearest"), (width / 2, "H_nearest")]:
        sub = data[data["side"] == side].set_index("element").reindex(ELEMENTS)
        y = sub["mean"].to_numpy(dtype=float)
        sem = sub["sem"].to_numpy(dtype=float)
        sem = np.where(np.isfinite(sem), sem, 0.0)
        ax.bar(
            x + offset,
            y,
            width=width,
            color=COLORS[side],
            label=side.replace("_", " "),
            yerr=sem,
            capsize=2,
            linewidth=0.5,
            edgecolor="black",
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ELEMENTS)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SOURCE, encoding="utf-8-sig")

    panels = [
        ("a_R2_all_environment_shift", "R2 all OPT - EA", "Delta fraction"),
        ("b_EA_volmer_relevant_selectivity", "EA Volmer-like", "Selectivity"),
        ("c_OPT_volmer_relevant_selectivity", "OPT Volmer-like", "Selectivity"),
        ("d_selectivity_enhancement", "OPT - EA selectivity", "Delta selectivity"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.4), constrained_layout=True)
    for ax, (panel, title, ylabel) in zip(axes, panels):
        plot_panel(ax, df[df["panel"] == panel], title, ylabel)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")

    fig.savefig(OUT_DIR / "Figure_S25_element_selectivity_preview.png", dpi=600)
    fig.savefig(OUT_DIR / "Figure_S25_element_selectivity_preview.pdf")
    print(f"Wrote preview figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
