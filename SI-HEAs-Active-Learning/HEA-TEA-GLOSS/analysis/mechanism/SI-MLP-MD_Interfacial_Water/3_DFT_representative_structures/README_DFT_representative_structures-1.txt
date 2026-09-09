DFT representative structures

Main DCD structures:
- EA_CuPt_rank001_seed33_frame6020
- OPT_CuPt_rank001_seed11_frame2550
- EA_IrPt_rank001_seed22_frame3370
- OPT_IrPt_rank001_seed11_frame6820

Final DCD selection:
- CuPt: non-K-associated water with OH_pair = O-Cu/H-Pt, then min nearest_MH_A.
- IrPt: non-K-associated water with OH_pair = O-Ir/H-Pt, then min nearest_MH_A.

DCD definition:
Δρ = ρ(full interface) - ρ(interface without selected water) - ρ(selected water)

Important:
- Use POSCAR for DFT.
- Files named *highlight*.vasp are visualization only and must not be used as DFT input.
