# Data dictionary

The sample index records workflow, experimental round (1–3), within-round sample ID, nominal input ratios Au/Cu/Pd/Pt/Ir, ratio total, separately derived normalized ratios, reported eta in mV, Rs in ohms, Tafel slope in mV/decade, raw-file paths and recalculation status. Normalized ratios are computed from the displayed table values and must not replace higher-precision raw aliquots when available.

Source recommendation CSVs use Chinese headers: 序号 = within-file ID; 预测性能 = historical predicted target value (consult the matching normalization parameters before interpreting its units); label = recommendation category. global/local/strange are retained historical category labels, with strange denoting exploration. Values ending in ml represent recorded precursor aliquots, not measured atomic fractions.

Mapping: EOI first round = recommend_perf_highway_nn_random; EOI rounds 2/3 = pure_1/pure_2 raw folders. TEA-GA rounds 1–3 = theo-gen_1 through theo-gen_3. TEA-GLOSS rounds 1–3 = theo-gloss_1, theo-gloss_2, theo-gloss-3 raw folders. Recommendation tables use theo-tra for the same GLOSS branch.

Figure S3 stage 0/1/2/3 corresponds to recommendation files 1/2/3/4, historical training counts 0/40/80/120 and cumulative recommendation counts 40/80/120/160. The fourth recommendation batch is not a fourth experimentally tested round. Pairwise counts are geometric pairs, not independent algorithm runs.

For signed cathodic current I in A: E_corr = E_HgHgO + 0.0591*14 + 0.098 - 0.95*Rs*I. The audit converts positive-magnitude cathodic exports to this convention, then selects the nearest measured |I|=0.010 A point. No interpolation or new compensation percentage is introduced. Physical area remains an author check.
