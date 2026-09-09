# HEA-water K=2 MACE-MH1 vs DFT static benchmark

## Key force metrics

- Number of benchmark atoms: 10370
- Number of force components: 31110
- Global force-component MAE: 0.127 eV/Å
- Global force-component RMSE: 0.160 eV/Å
- Mean per-atom force-vector error norm: 0.260 eV/Å
- Median per-atom force-vector error norm: 0.265 eV/Å
- P90 per-atom force-vector error norm: 0.365 eV/Å
- DFT mean force norm: 1.028 eV/Å
- MACE mean force norm: 1.022 eV/Å

## Element-level note

The largest element-resolved component MAE is for Ir (0.171 eV/Å), while the smallest is for K (0.048 eV/Å). The benchmark is intended to validate MACE-MH1 for configurational sampling and statistical interfacial-water descriptors, not to replace DFT transition-state calculations.

## Suggested SI sentence

MACE-MH1 was benchmarked against DFT static single-point calculations on 34 representative K=2 interfacial configurations. The MACE forces reproduce the DFT force distribution with a global force-component MAE of 0.13 eV Å⁻¹ and RMSE of 0.16 eV Å⁻¹. The average force norm is also well reproduced, with 1.02 eV Å⁻¹ from MACE compared with 1.03 eV Å⁻¹ from DFT. These results support the use of MACE-MH1 for statistical analysis of water orientation, hydrogen-bond environments, and K–water coordination in the sampled interfacial configurations.
