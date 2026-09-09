MD statistics source data

Core definitions:
- R2_interface: region == R2_interface.
- free-like water: nHB <= 2.
- network water: nHB >= 4.
- Volmer-relevant water: R2_interface + nHB <= 2 + 1H-down + nearest_MH_A <= cutoff.
- Main cutoff used in final analysis: M-H <= 3.0 Å unless otherwise stated.
- Current project focuses on k_num = 2.

Main files:
- edl_water_frame_records.csv: per-water MD/H-bond/nearest-metal records.
- annotated_R2_water_frame_records.csv: R2 water records with nearest metal element attribution.
- frame_level_fraction.csv / run_timeavg_fraction.csv: element fractions used for selectivity plots.
