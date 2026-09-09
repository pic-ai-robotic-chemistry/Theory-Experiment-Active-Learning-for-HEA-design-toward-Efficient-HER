from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_mace_dft_benchmark_2x2 import (
    read_data,
    setup_style,
    plot_component_parity,
    plot_norm_parity,
    plot_element_errors,
    plot_error_distribution,
)


OUT_DIR = Path(r"D:\Backup\Documents\HEAs\benchmark_redrawn\separate_equal_axes")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FIGSIZE = (3.35, 3.35)
AX_RECT = [0.23, 0.19, 0.70, 0.70]  # identical axes frame for all four figures


def make_one(name: str, label: str, plotter, atom, global_summary, element=None) -> None:
    fig = plt.figure(figsize=FIGSIZE, dpi=300)
    ax = fig.add_axes(AX_RECT)
    if element is None:
        plotter(ax, atom, global_summary)
    else:
        plotter(ax, element)
    fig.text(0.055, 0.96, label, ha="left", va="top", fontsize=12, fontweight="bold")

    base = OUT_DIR / name
    fig.savefig(base.with_suffix(".png"))
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".tiff"))
    plt.close(fig)


def main() -> None:
    setup_style()
    atom, global_summary, element = read_data()
    make_one("FigS_benchmark_a_force_component_parity", "a", plot_component_parity, atom, global_summary)
    make_one("FigS_benchmark_b_force_norm_parity", "b", plot_norm_parity, atom, global_summary)
    make_one("FigS_benchmark_c_element_force_errors", "c", plot_element_errors, atom, global_summary, element=element)
    make_one("FigS_benchmark_d_force_vector_error_distribution", "d", plot_error_distribution, atom, global_summary)
    print(OUT_DIR)


if __name__ == "__main__":
    main()
