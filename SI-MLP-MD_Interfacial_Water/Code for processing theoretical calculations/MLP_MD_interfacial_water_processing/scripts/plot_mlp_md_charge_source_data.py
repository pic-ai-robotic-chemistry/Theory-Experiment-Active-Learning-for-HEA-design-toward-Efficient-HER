from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PACKAGE_DIR / "source_data"
OUT_DIR = PACKAGE_DIR / "generated_figures"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=600)
    fig.savefig(OUT_DIR / f"{name}.pdf")
    plt.close(fig)


def plot_figure_5ef_concentration() -> None:
    path = SOURCE_DIR / "figure_5ef_concentration" / "O_K_concentration_CIP_R1_R2_reference_style_for_Origin.csv"
    df = read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True, constrained_layout=True)
    for ax, system in zip(axes, ["EA", "OPT"]):
        sub = df[df["system"] == system]
        for species, color, label in [("O", "#2F6B9A", "water O"), ("K", "#D28E2A", "K+")]:
            cur = sub[sub["species"] == species]
            ycol = "concentration_mol_cm3_mean"
            ax.plot(cur["distance_A"], cur[ycol], color=color, lw=1.5, label=label)
        ax.axvspan(1.5, 2.4, color="#B7D7E8", alpha=0.25)
        ax.axvspan(2.4, 4.5, color="#C7E9C0", alpha=0.25)
        ax.set_title(system)
        ax.set_xlabel("Distance from surface (A)")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Concentration (mol cm-3)")
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "Figure_5ef_concentration_profiles_preview")


def plot_figure_5g_hbond() -> None:
    path = SOURCE_DIR / "figure_5g_hbond" / "hbond_count_reference_style_for_Origin.csv"
    df = read_csv(path)
    fig, ax = plt.subplots(figsize=(3.2, 2.4), constrained_layout=True)
    for system, color in [("EA", "#5B8FF9"), ("OPT", "#F4664A")]:
        y = df[f"{system}_hbond_count_per_frame_mean"]
        sem = df[f"{system}_hbond_count_per_frame_sem"]
        ax.errorbar(df["distance_A"], y, yerr=sem, marker="o", lw=1.2, ms=3, capsize=2, color=color, label=system)
    ax.set_xlabel("Distance from surface (A)")
    ax.set_ylabel("H-bond count per frame")
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(labelsize=8)
    save(fig, "Figure_5g_hbond_distribution_preview")


def plot_figure_5h_descriptors() -> None:
    path = SOURCE_DIR / "figure_5h_activation_descriptors" / "R2_water_activation_descriptors_noK_summary_for_Origin.csv"
    df = read_csv(path).set_index("system")
    descriptors = [
        ("free_like_nHB_le2", "low-H-bond"),
        ("MH_le3_fraction", "short M-H contact"),
        ("Volmer_fraction", "Volmer-like"),
    ]
    x = np.arange(len(descriptors))
    width = 0.36
    fig, ax = plt.subplots(figsize=(4.2, 2.5), constrained_layout=True)
    for offset, system, color in [(-width / 2, "EA", "#5B8FF9"), (width / 2, "OPT", "#F4664A")]:
        y = [df.loc[system, f"{key}_mean"] for key, _ in descriptors]
        sem = [df.loc[system, f"{key}_sem"] for key, _ in descriptors]
        ax.bar(x + offset, y, width, yerr=sem, color=color, edgecolor="black", linewidth=0.5, capsize=2, label=system)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in descriptors], rotation=20, ha="right")
    ax.set_ylabel("Fraction in R2")
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(labelsize=8)
    save(fig, "Figure_5h_activation_descriptors_preview")


def plot_figure_s25_element_selectivity() -> None:
    path = SOURCE_DIR / "figure_s25" / "element_selectivity_four_panels_source.csv"
    df = read_csv(path)
    elements = ["Au", "Cu", "Ir", "Pd", "Pt"]
    colors = {"O_nearest": "#4C78A8", "H_nearest": "#F58518"}
    panels = [
        ("a_R2_all_environment_shift", "R2 all OPT - EA", "Delta fraction"),
        ("b_EA_volmer_relevant_selectivity", "EA Volmer-like", "Selectivity"),
        ("c_OPT_volmer_relevant_selectivity", "OPT Volmer-like", "Selectivity"),
        ("d_selectivity_enhancement", "OPT - EA selectivity", "Delta selectivity"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.4), constrained_layout=True)
    x = np.arange(len(elements))
    width = 0.36
    for ax, (panel, title, ylabel) in zip(axes, panels):
        sub_panel = df[df["panel"] == panel]
        for offset, side in [(-width / 2, "O_nearest"), (width / 2, "H_nearest")]:
            sub = sub_panel[sub_panel["side"] == side].set_index("element").reindex(elements)
            y = sub["mean"].to_numpy(dtype=float)
            sem = sub["sem"].to_numpy(dtype=float)
            sem = np.where(np.isfinite(sem), sem, 0.0)
            ax.bar(x + offset, y, width, color=colors[side], edgecolor="black", linewidth=0.5, yerr=sem, capsize=2, label=side.replace("_", " "))
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(elements)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    save(fig, "Figure_S25_element_selectivity_preview")


def plot_figure_s27_selected_contacts() -> None:
    path = SOURCE_DIR / "figure_s27" / "selected_DCD_water_nearest_contacts.csv"
    df = read_csv(path)
    labels = df["system_label"] + " " + df["case"].str.extract(r"_(CuPt|IrPt)_", expand=False)
    x = np.arange(len(df))
    width = 0.36
    fig, ax = plt.subplots(figsize=(5.0, 2.6), constrained_layout=True)
    ax.bar(x - width / 2, df["O_nearest_M_dist_A"], width, color="#4C78A8", edgecolor="black", linewidth=0.5, label="O-metal")
    ax.bar(x + width / 2, df["H_nearest_M_dist_A"], width, color="#F58518", edgecolor="black", linewidth=0.5, label="H-metal")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Nearest-contact distance (A)")
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(labelsize=8)
    save(fig, "Figure_S27_selected_water_contacts_preview")


def plot_figure_s28_s29_cuir_environment() -> None:
    summary_path = SOURCE_DIR / "figure_s28_s29_cuir_environment" / "CuIr_keysite_9NN_summary_polished_for_Origin.csv"
    summary = read_csv(summary_path)
    elements = ["n_Cu", "n_Ir", "n_Pd", "n_Pt", "n_Au"]
    colors = ["#2BB3C0", "#C77CFF", "#59A14F", "#E15759", "#F2CF5B"]
    x = np.arange(len(summary))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    bottom = np.zeros(len(summary))
    for col, color in zip(elements, colors):
        axes[0].bar(x, summary[col], bottom=bottom, color=color, edgecolor="black", linewidth=0.4, label=col.replace("n_", ""))
        bottom += summary[col].to_numpy(dtype=float)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary["label"], rotation=25, ha="right")
    axes[0].set_ylabel("9NN count")
    axes[0].legend(frameon=False, fontsize=7, ncol=3)
    axes[0].tick_params(labelsize=8)

    axes[1].bar(x, summary["frac_nonCuIr_neighbors"], color="#7A99AC", edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(summary["label"], rotation=25, ha="right")
    axes[1].set_ylabel("Fraction of non-Cu/Ir neighbors")
    axes[1].tick_params(labelsize=8)
    save(fig, "Figure_S28_S29_CuIr_local_environment_preview")


def plot_figure_s30_benchmark() -> None:
    bench_dir = SOURCE_DIR / "figure_s30_mace_dft_benchmark"
    force = read_csv(bench_dir / "raw_exports" / "benchmark_force_errors_by_atom.csv")
    element = read_csv(bench_dir / "processed" / "table2_element_force_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.5), constrained_layout=True)
    sample = force.sample(n=min(6000, len(force)), random_state=1)
    axes[0].scatter(sample["F_DFT_x_eV_A"], sample["F_MACE_x_eV_A"], s=3, alpha=0.25, color="#4C78A8")
    lo = min(sample["F_DFT_x_eV_A"].min(), sample["F_MACE_x_eV_A"].min())
    hi = max(sample["F_DFT_x_eV_A"].max(), sample["F_MACE_x_eV_A"].max())
    axes[0].plot([lo, hi], [lo, hi], color="black", lw=0.8)
    axes[0].set_xlabel("DFT Fx (eV/A)")
    axes[0].set_ylabel("MACE Fx (eV/A)")

    axes[1].scatter(sample["F_DFT_norm_eV_A"], sample["F_MACE_norm_eV_A"], s=3, alpha=0.25, color="#59A14F")
    lo = min(sample["F_DFT_norm_eV_A"].min(), sample["F_MACE_norm_eV_A"].min())
    hi = max(sample["F_DFT_norm_eV_A"].max(), sample["F_MACE_norm_eV_A"].max())
    axes[1].plot([lo, hi], [lo, hi], color="black", lw=0.8)
    axes[1].set_xlabel("DFT |F| (eV/A)")
    axes[1].set_ylabel("MACE |F| (eV/A)")

    axes[2].bar(element["element"], element["force_component_MAE_eV_A"], color="#F58518", edgecolor="black", linewidth=0.5)
    axes[2].set_xlabel("Element")
    axes[2].set_ylabel("Force MAE (eV/A)")
    for ax in axes:
        ax.tick_params(labelsize=8)
    save(fig, "Figure_S30_MACE_DFT_benchmark_preview")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in OUT_DIR.glob("*_preview.png"):
        path.unlink()
    for path in OUT_DIR.glob("*_preview.pdf"):
        path.unlink()

    plot_figure_5ef_concentration()
    plot_figure_5g_hbond()
    plot_figure_5h_descriptors()
    plot_figure_s25_element_selectivity()
    plot_figure_s27_selected_contacts()
    plot_figure_s28_s29_cuir_environment()
    plot_figure_s30_benchmark()
    print(f"Wrote preview figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
