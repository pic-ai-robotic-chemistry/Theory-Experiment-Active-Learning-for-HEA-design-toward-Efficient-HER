from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SI_DIR = PACKAGE_DIR.parents[1]
INPUT_DIR = SI_DIR / "2_element_selectivity"
PANEL_DIR = INPUT_DIR / "figures_JACS_element_selectivity"
OUTPUT_DIR = PACKAGE_DIR / "source_data"

ELEMENTS = ["Au", "Cu", "Ir", "Pd", "Pt"]
SIDES = ["O_nearest", "H_nearest"]
TARGET_CLASSES = ["R2_free_like_nHB_le2", "R2_volmer_relevant"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def copy_csv(src: Path, dest: Path) -> None:
    save_csv(read_csv(src), dest)


def build_class_counts(records: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("R2_all", len(records)),
        ("R2_free_like_nHB_le2", int(records["is_free_like_by_nHB"].sum())),
        ("R2_network_nHB_ge4", int(records["is_network_by_nHB"].sum())),
        ("R2_volmer_relevant", int(records["is_volmer_relevant_by_geom"].sum())),
    ]
    return pd.DataFrame(rows, columns=["class", "n_rows"])


def build_selectivity_from_run_fractions(run_frac: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = run_frac[run_frac["side"].isin(SIDES) & run_frac["element"].isin(ELEMENTS)].copy()
    base = data[data["class"] == "R2_all"][
        ["system_label", "k_num", "seed", "side", "element", "mean_fraction_time"]
    ].rename(columns={"mean_fraction_time": "fraction_R2_all"})

    rows = []
    target = data[data["class"].isin(TARGET_CLASSES)].copy()
    merged = target.merge(base, on=["system_label", "k_num", "seed", "side", "element"], how="left")
    merged["fraction_class"] = merged["mean_fraction_time"]
    merged["selectivity_minus_R2_all"] = merged["fraction_class"] - merged["fraction_R2_all"]
    merged["enrichment_vs_R2_all"] = np.where(
        merged["fraction_R2_all"] > 0,
        merged["fraction_class"] / merged["fraction_R2_all"],
        np.nan,
    )
    per_run = merged[
        [
            "system_label",
            "k_num",
            "seed",
            "side",
            "element",
            "class",
            "fraction_class",
            "fraction_R2_all",
            "selectivity_minus_R2_all",
            "enrichment_vs_R2_all",
        ]
    ].sort_values(["system_label", "k_num", "seed", "side", "element", "class"])

    summary = (
        per_run.groupby(["system_label", "k_num", "side", "class", "element"], as_index=False)
        .agg(
            mean_selectivity=("selectivity_minus_R2_all", "mean"),
            std_selectivity=("selectivity_minus_R2_all", "std"),
            mean_enrichment=("enrichment_vs_R2_all", "mean"),
            std_enrichment=("enrichment_vs_R2_all", "std"),
            n_runs=("seed", "nunique"),
        )
        .sort_values(["system_label", "k_num", "side", "class", "element"])
    )

    ea = summary[summary["system_label"] == "EA"].rename(
        columns={"mean_selectivity": "EA_selectivity", "mean_enrichment": "EA_enrichment"}
    )
    opt = summary[summary["system_label"] == "OPT"].rename(
        columns={"mean_selectivity": "OPT_selectivity", "mean_enrichment": "OPT_enrichment"}
    )
    comparison = ea.merge(
        opt,
        on=["k_num", "side", "class", "element"],
        suffixes=("_EA_stats", "_OPT_stats"),
    )
    comparison["OPT_minus_EA_selectivity"] = (
        comparison["OPT_selectivity"] - comparison["EA_selectivity"]
    )
    comparison["OPT_minus_EA_enrichment"] = (
        comparison["OPT_enrichment"] - comparison["EA_enrichment"]
    )
    comparison = comparison[
        [
            "k_num",
            "side",
            "class",
            "element",
            "EA_selectivity",
            "OPT_selectivity",
            "OPT_minus_EA_selectivity",
            "EA_enrichment",
            "OPT_enrichment",
            "OPT_minus_EA_enrichment",
        ]
    ].sort_values(["k_num", "side", "class", "element"])
    return per_run, summary, comparison


def add_panel_rows(path: Path, panel: str, metric: str, rows: list[pd.DataFrame]) -> None:
    df = read_csv(path)
    if "mean_selectivity" in df.columns:
        df = df.rename(columns={"mean_selectivity": "mean", "sem_selectivity": "sem"})
    elif "mean_delta_selectivity" in df.columns:
        df = df.rename(columns={"mean_delta_selectivity": "mean", "sem_delta_selectivity": "sem"})
    elif "mean_delta" in df.columns:
        df = df.rename(columns={"mean_delta": "mean", "sem_delta": "sem"})
    df.insert(0, "panel", panel)
    df.insert(1, "metric", metric)
    rows.append(df)


def build_four_panel_source() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for side_name, short_side in [("O_nearest", "O"), ("H_nearest", "H")]:
        add_panel_rows(
            PANEL_DIR / f"panel_A_raw_R2_all_{short_side}_delta.csv",
            "a_R2_all_environment_shift",
            "OPT_minus_EA_R2_all_fraction",
            rows,
        )
    for side_name, short_side in [("O_nearest", "O"), ("H_nearest", "H")]:
        add_panel_rows(
            PANEL_DIR / f"panel_B_EA_{short_side}_selectivity.csv",
            "b_EA_volmer_relevant_selectivity",
            "S_EA",
            rows,
        )
    for side_name, short_side in [("O_nearest", "O"), ("H_nearest", "H")]:
        add_panel_rows(
            PANEL_DIR / f"panel_C_OPT_{short_side}_selectivity.csv",
            "c_OPT_volmer_relevant_selectivity",
            "S_OPT",
            rows,
        )
    for side_name, short_side in [("O_nearest", "O"), ("H_nearest", "H")]:
        add_panel_rows(
            PANEL_DIR / f"panel_D_{short_side}_delta_selectivity.csv",
            "d_selectivity_enhancement",
            "S_OPT_minus_S_EA",
            rows,
        )
    out = pd.concat(rows, ignore_index=True, sort=False)
    return out.sort_values(["panel", "side", "element"])


def main() -> None:
    records = read_csv(INPUT_DIR / "annotated_R2_water_frame_records.csv")
    run_frac = read_csv(INPUT_DIR / "run_timeavg_fraction.csv")

    md_dir = OUTPUT_DIR / "md_statistics"
    copy_csv(INPUT_DIR / "annotated_R2_water_frame_records.csv", md_dir / "annotated_R2_water_frame_records.csv")
    save_csv(build_class_counts(records), md_dir / "class_counts.csv")
    copy_csv(INPUT_DIR / "frame_level_fraction.csv", md_dir / "frame_level_fraction.csv")
    copy_csv(INPUT_DIR / "run_timeavg_fraction.csv", md_dir / "run_timeavg_fraction.csv")

    fig_dir = OUTPUT_DIR / "figure_s25"
    per_run, summary, comparison = build_selectivity_from_run_fractions(run_frac)
    save_csv(per_run, fig_dir / "element_selectivity_vs_R2_all_per_run.csv")
    save_csv(summary, fig_dir / "element_selectivity_vs_R2_all_summary.csv")
    save_csv(comparison, fig_dir / "element_selectivity_OPT_minus_EA.csv")
    save_csv(build_four_panel_source(), fig_dir / "element_selectivity_four_panels_source.csv")

    panel_source_dir = fig_dir / "panel_source_tables"
    panel_source_dir.mkdir(parents=True, exist_ok=True)
    for path in PANEL_DIR.glob("panel_*.csv"):
        copy_csv(path, panel_source_dir / path.name)


if __name__ == "__main__":
    main()
