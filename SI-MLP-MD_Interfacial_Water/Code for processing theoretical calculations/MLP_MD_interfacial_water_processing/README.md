# MLP-MD Interfacial Water Analysis

This folder contains the processing scripts and source tables used for the MLP-MD interfacial-water analysis, element-specific Volmer-like precursor statistics, and Table S12 charge-density metrics.

## Folder contents

- `scripts/build_mlp_md_interfacial_water_tables.py`: rebuilds the MD statistics and Fig. S25 element-selectivity source tables from the packaged `2_element_selectivity` per-water and per-run records.
- `scripts/build_table_s12_charge_density_metrics.py`: calculates the metal-water interfacial-gap charge-density metrics for the selected DCD structures used in Table S12.
- `scripts/plot_fig_s25_element_selectivity.py`: generates the Fig. S25 element-selectivity preview from the packaged source table.
- `scripts/plot_mlp_md_charge_source_data.py`: generates preview plots only for the MLP-MD and charge-density figures that appear in the manuscript or Supporting Information.
- `source_data/md_statistics`: processed per-water and per-frame MLP-MD statistics.
- `source_data/figure_5ef_concentration`: source tables for water-O and K+ concentration profiles with R1/R2/CIP markers.
- `source_data/figure_5g_hbond`: source tables for distance-dependent hydrogen-bond distributions.
- `source_data/figure_5h_activation_descriptors`: source tables for low-H-bond, short M-H-contact, and Volmer-like precursor descriptors.
- `source_data/figure_s25`: source tables for the element-selectivity analysis.
- `source_data/figure_s27`: selected DCD water configurations and nearest-contact assignments.
- `source_data/figure_s28_s29_cuir_environment`: source tables for Cu/Ir local-neighbor maps and 9-nearest-neighbor composition statistics.
- `source_data/figure_s30_mace_dft_benchmark`: source tables for MACE-vs-DFT force benchmark plots.
- `source_data/dcd_charge_analysis`: source tables for DCD local charge-rearrangement metrics.
- `source_data/table_s12`: source tables for Table S12.

## Reproducibility notes

The scripts use relative paths. They assume this folder remains inside:

`SI-MLP-MD_Interfacial_Water/Code for processing theoretical calculations/MLP_MD_interfacial_water_processing`

The MLP-MD element-selectivity analysis uses the element labels in `../../2_element_selectivity/annotated_R2_water_frame_records.csv`. The selectivity is defined as `S(M) = P(M | R2_volmer_relevant) - P(M | R2_all)`, and the enhancement is defined as `S_OPT - S_EA`.

The Volmer-like precursor descriptor used in Fig. 5h is an operational geometric classification for statistical analysis. It is defined for R2 interfacial water by `nHB <= 2`, exactly one H-down orientation, and `nearest_MH_A <= 2.8 A`.
