from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'analysis/mechanism/SI-MLP-MD_Interfacial_Water'
records=pd.read_csv(BASE/'2_element_selectivity/annotated_R2_water_frame_records.csv')
saved=pd.read_csv(BASE/'Code for processing theoretical calculations/MLP_MD_interfacial_water_processing/source_data/figure_5h_activation_descriptors/R2_water_activation_descriptors_noK_per_run.csv')
records['recalculated']=(records.nHB<=2)&records.is_1H_down&(records.nearest_MH_A<=2.8)
rates=records.groupby('run_label').recalculated.mean()
saved['recalculated']=saved['run'].map(rates)
saved['difference']=saved.recalculated-saved.Volmer_fraction
out=ROOT/'data/figure_source_data/recomputed';out.mkdir(exist_ok=True,parents=True)
saved.to_csv(out/'md_definition_check.csv',index=False)
assert np.allclose(saved.recalculated,saved.Volmer_fraction,rtol=0,atol=1e-12)
assert (records.recalculated==records.is_volmer_relevant_by_geom).all()
print('All six run fractions and all stored precursor flags match nHB<=2, exactly one H-down, M-H<=2.8 Angstrom.')
