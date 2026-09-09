from __future__ import annotations

"""
Generate the Table S12 source data for selected R2 water configurations.

The metric quantifies positive differential charge density in the metal-water
interfacial gap. It is a selected-configuration descriptor, not an ensemble
average and not a Bader charge.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SI_DIR = PACKAGE_DIR.parents[1]
DCD_DIR = SI_DIR / "dcd"
OUT_DIR = PACKAGE_DIR / "source_data" / "table_s12"

METALS = {"Au", "Cu", "Ir", "Pd", "Pt"}
POSITIVE_ISOVALUE = 0.0025
CYLINDER_RADIUS_A = 0.80
ENDPOINT_TRIM_A = 0.35


@dataclass(frozen=True)
class SelectedWater:
    system: str
    case_group: str
    case: str
    file_name: str
    vesta_atom_no: int
    vesta_o_label: str
    o_global_index_zero_based: int


SELECTED_WATERS = [
    SelectedWater("EA", "CuPt", "EA_CuPt_rank001_seed33_frame6020", "ea_cupt_CHGCAR_diff_pseudo.vasp", 215, "O17", 214),
    SelectedWater("OPT", "CuPt", "OPT_CuPt_rank001_seed11_frame2550", "opt_cupt_CHGCAR_diff_pseudo.vasp", 203, "O34", 202),
    SelectedWater("EA", "IrPt", "EA_IrPt_rank001_seed22_frame3370", "ea_irpt_CHGCAR_diff_pseudo.vasp", 260, "O62", 259),
    SelectedWater("OPT", "IrPt", "OPT_IrPt_rank001_seed11_frame6820", "opt_irpt_CHGCAR_diff_pseudo.vasp", 203, "O34", 202),
]


def mic_frac(delta: np.ndarray) -> np.ndarray:
    return delta - np.round(delta)


def read_chgcar_header(path: Path):
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        title = f.readline().strip()
        scale = float(f.readline().strip())
        lattice = np.array([[float(x) for x in f.readline().split()] for _ in range(3)], dtype=float)
        lattice *= scale

        elements = f.readline().split()
        counts = [int(x) for x in f.readline().split()]
        coord_mode = f.readline().strip()
        if coord_mode.lower().startswith("s"):
            coord_mode = f.readline().strip()

        species = []
        for elem, count in zip(elements, counts):
            species.extend([elem] * count)

        n_atoms = sum(counts)
        coords = np.array([[float(x) for x in f.readline().split()[:3]] for _ in range(n_atoms)], dtype=float)
        if coord_mode.lower().startswith(("c", "k")):
            frac = coords @ np.linalg.inv(lattice)
        else:
            frac = coords
        frac %= 1.0

        line = f.readline()
        while line and line.strip() == "":
            line = f.readline()
        grid = tuple(int(x) for x in line.split()[:3])
        data_start = f.tell()

    return title, lattice, np.array(species), frac, grid, data_start


def read_chgcar_grid(path: Path, grid: tuple[int, int, int], data_start: int) -> np.ndarray:
    nx, ny, nz = grid
    values = np.empty(nx * ny * nz, dtype=np.float64)
    pos = 0

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        f.seek(data_start)
        for line in f:
            parts = line.split()
            if not parts:
                continue
            n = min(len(parts), values.size - pos)
            values[pos : pos + n] = [float(x) for x in parts[:n]]
            pos += n
            if pos >= values.size:
                break

    if pos != values.size:
        raise RuntimeError(f"Read {pos} values, expected {values.size}, from {path}")
    return values.reshape(grid, order="F")


def pair_dist(frac_a: np.ndarray, frac_b: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    df = mic_frac(frac_a[:, None, :] - frac_b[None, :, :])
    return np.linalg.norm(df @ lattice, axis=-1)


def assign_water_hydrogens(frac: np.ndarray, species: np.ndarray, o_idx: np.ndarray, h_idx: np.ndarray, lattice: np.ndarray):
    dist = pair_dist(frac[o_idx], frac[h_idx], lattice)
    candidates = [(float(dist[oi, hj]), oi, hj) for oi in range(len(o_idx)) for hj in range(len(h_idx))]
    candidates.sort(key=lambda x: x[0])

    water_h = -np.ones((len(o_idx), 2), dtype=int)
    slots = np.zeros(len(o_idx), dtype=int)
    used_h = set()

    for cutoff in (1.7, np.inf):
        for d, oi, hj in candidates:
            if d > cutoff or hj in used_h or slots[oi] >= 2:
                continue
            water_h[oi, slots[oi]] = h_idx[hj]
            slots[oi] += 1
            used_h.add(hj)
            if np.all(slots == 2):
                return water_h

    raise RuntimeError("Could not assign two H atoms to every water O atom.")


def nearest_metal_for_atom(atom_frac: np.ndarray, frac: np.ndarray, species: np.ndarray, lattice: np.ndarray):
    metal_idx = np.array([i for i, elem in enumerate(species) if elem in METALS], dtype=int)
    distances = pair_dist(atom_frac[None, :], frac[metal_idx], lattice)[0]
    local = int(np.argmin(distances))
    global_idx = int(metal_idx[local])
    return global_idx, str(species[global_idx]), float(distances[local])


def cylinder_indices_and_values(
    density: np.ndarray,
    lattice: np.ndarray,
    water_atom_frac: np.ndarray,
    metal_frac: np.ndarray,
):
    nx, ny, nz = density.shape
    grid = np.array([nx, ny, nz], dtype=int)
    spacing = np.array([np.linalg.norm(lattice[i]) / grid[i] for i in range(3)])

    metal_rel_frac = mic_frac(metal_frac - water_atom_frac)
    segment_cart = metal_rel_frac @ lattice
    segment_len = float(np.linalg.norm(segment_cart))
    if segment_len <= 2.0 * ENDPOINT_TRIM_A:
        raise ValueError(f"Segment too short: {segment_len:.3f} A")

    mid_frac = (water_atom_frac + 0.5 * metal_rel_frac) % 1.0
    bounding_radius = 0.5 * segment_len + CYLINDER_RADIUS_A + max(spacing)
    steps = np.ceil(bounding_radius / spacing * 1.25).astype(int) + 1
    center_index = np.floor(mid_frac * grid).astype(int)

    idx_ranges = [
        np.arange(center_index[d] - steps[d], center_index[d] + steps[d] + 1) % grid[d]
        for d in range(3)
    ]
    ii, jj, kk = np.meshgrid(idx_ranges[0], idx_ranges[1], idx_ranges[2], indexing="ij")
    grid_frac = np.stack([(ii + 0.5) / nx, (jj + 0.5) / ny, (kk + 0.5) / nz], axis=-1)

    p_cart = mic_frac(grid_frac - water_atom_frac) @ lattice
    t = np.sum(p_cart * segment_cart, axis=-1) / (segment_len * segment_len)
    closest = t[..., None] * segment_cart
    radial = np.linalg.norm(p_cart - closest, axis=-1)

    mask = (
        (t >= ENDPOINT_TRIM_A / segment_len)
        & (t <= 1.0 - ENDPOINT_TRIM_A / segment_len)
        & (radial <= CYLINDER_RADIUS_A)
    )
    return ii[mask], jj[mask], kk[mask], density[ii[mask], jj[mask], kk[mask]]


def summarize_values(values: np.ndarray, voxel_vol: float) -> dict[str, float]:
    positive = values[values > 0.0]
    positive_iso = values[values >= POSITIVE_ISOVALUE]
    return {
        "Vgap (A3)": float(values.size * voxel_vol),
        "V(Delta rho+ >= +0.0025) (A3)": float(positive_iso.size * voxel_vol),
        "Integral_gap Delta rho+ dV (arb.)": float(positive.sum() * voxel_vol) if positive.size else 0.0,
        "Integral_gap Delta rho dV (arb.)": float(values.sum() * voxel_vol),
        "Integral_gap |Delta rho| dV (arb.)": float(np.abs(values).sum() * voxel_vol),
    }


def analyze_selected_water(sel: SelectedWater) -> tuple[dict[str, object], list[dict[str, object]]]:
    path = DCD_DIR / sel.file_name
    _, lattice, species, frac, grid, data_start = read_chgcar_header(path)
    density = read_chgcar_grid(path, grid, data_start)
    voxel_vol = abs(float(np.linalg.det(lattice))) / float(np.prod(grid))

    o_idx = np.where(species == "O")[0]
    h_idx = np.where(species == "H")[0]
    water_h = assign_water_hydrogens(frac, species, o_idx, h_idx, lattice)

    local_o = int(np.where(o_idx == sel.o_global_index_zero_based)[0][0])
    h_globals = [int(x) for x in water_h[local_o]]
    water_atoms = [("O", sel.o_global_index_zero_based), ("H1", h_globals[0]), ("H2", h_globals[1])]

    union_mask = np.zeros(density.shape, dtype=bool)
    contacts = []
    distances = []
    contact_rows = []
    o_contact = None
    h_contact = None

    for role, atom_idx in water_atoms:
        metal_idx, metal_elem, distance = nearest_metal_for_atom(frac[atom_idx], frac, species, lattice)
        ii, jj, kk, values = cylinder_indices_and_values(density, lattice, frac[atom_idx], frac[metal_idx])
        union_mask[ii, jj, kk] = True

        metal_label = f"{metal_elem}{metal_idx + 1}"
        contacts.append(f"{role}-{metal_label}")
        distances.append(f"{role}-{metal_label}: {distance:.2f}")
        if role == "O":
            o_contact = metal_elem
        elif h_contact is None or distance < h_contact[1]:
            h_contact = (metal_elem, distance)

        row = {
            "System": sel.system,
            "DCD case": sel.case,
            "Selected R2 water": f"Atom {sel.vesta_atom_no} {sel.vesta_o_label}",
            "Water atom": role,
            "Water atom no. (VESTA)": atom_idx + 1,
            "Nearest metal": metal_label,
            "d(M-water atom) (A)": round(distance, 2),
        }
        row.update({k: round(v, 2) for k, v in summarize_values(values, voxel_vol).items()})
        contact_rows.append(row)

    motif = f"O-{o_contact}/H-{h_contact[0]}" if o_contact and h_contact else ""
    union_values = density[union_mask]
    main_row = {
        "System": sel.system,
        "DCD case": sel.case,
        "Nearest-contact motif": motif,
        "Selected R2 water": f"Atom {sel.vesta_atom_no} {sel.vesta_o_label}",
        "Nearest metal contacts": "; ".join(contacts),
        "d(M-O/H) (A)": "; ".join(distances),
    }
    main_row.update({k: round(v, 2) for k, v in summarize_values(union_values, voxel_vol).items()})
    return main_row, contact_rows


def build_comparison_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in ["CuPt", "IrPt"]:
        sub = table[table["DCD case"].str.contains(group, regex=False)]
        ea = sub[sub["System"] == "EA"].iloc[0]
        opt = sub[sub["System"] == "OPT"].iloc[0]
        rows.append(
            {
                "DCD case group": group,
                "EA nearest-contact motif": ea["Nearest-contact motif"],
                "OPT nearest-contact motif": opt["Nearest-contact motif"],
                "EA Integral_gap Delta rho+ dV (arb.)": ea["Integral_gap Delta rho+ dV (arb.)"],
                "OPT Integral_gap Delta rho+ dV (arb.)": opt["Integral_gap Delta rho+ dV (arb.)"],
                "OPT - EA (arb.)": opt["Integral_gap Delta rho+ dV (arb.)"] - ea["Integral_gap Delta rho+ dV (arb.)"],
                "OPT/EA": opt["Integral_gap Delta rho+ dV (arb.)"] / ea["Integral_gap Delta rho+ dV (arb.)"],
                "EA V(Delta rho+ >= +0.0025) (A3)": ea["V(Delta rho+ >= +0.0025) (A3)"],
                "OPT V(Delta rho+ >= +0.0025) (A3)": opt["V(Delta rho+ >= +0.0025) (A3)"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_rows = []
    contact_rows = []
    for selected in SELECTED_WATERS:
        main_row, contact_detail = analyze_selected_water(selected)
        main_rows.append(main_row)
        contact_rows.extend(contact_detail)

    table = pd.DataFrame(main_rows)
    contact_table = pd.DataFrame(contact_rows)
    comparison = build_comparison_table(table)

    table.to_csv(OUT_DIR / "Table_S12_positive_charge_accumulation_metal_water_gap.csv", index=False, encoding="utf-8-sig")
    contact_table.to_csv(OUT_DIR / "Table_S12_contact_level_details.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUT_DIR / "Table_S12_OPT_EA_gap_charge_accumulation_comparison.csv", index=False, encoding="utf-8-sig")

    print(f"Wrote Table S12 source data to {OUT_DIR}")


if __name__ == "__main__":
    main()
