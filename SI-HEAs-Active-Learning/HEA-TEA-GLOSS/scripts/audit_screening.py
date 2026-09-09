from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data/experimental/screening_audit.csv')
folders=['recommend_perf_highway_nn_random','recommend_perf_highway_nn-pure_1.csv','recommend_perf_highway_nn-pure_2.csv','recommend_perf_highway_nn-theo-gen_1.csv','recommend_perf_highway_nn-theo-gen_2.csv','recommend_perf_highway_nn-theo-gen_3.csv','recommend_perf_highway_nn-theo-gloss_1.csv','recommend_perf_highway_nn-theo-gloss_2.csv','recommend_perf_highway_nn-theo-gloss-3.csv']
def array(p,header):
    lines=p.read_text(errors='replace').splitlines();start=next(i for i,l in enumerate(lines) if l.strip()==header)
    return np.array([[float(x) for x in l.split(',')] for l in lines[start+1:] if l.strip()])
rows=[]
for _,r in df.iterrows():
    folder=ROOT/'data/experimental/screening_raw'/folders[int(r.table)-1]/str(int(r.sample_id))
    row={k:r[k] for k in ['table','sample_id','workflow','round','Au','Cu','Pd','Pt','Ir','nominal_sum','eta_table','rs_table','tafel_table']}
    row['sample_key']=f'{r.workflow}_R{int(r["round"])}_{int(r.sample_id):02d}'
    for el in ['Au','Cu','Pd','Pt','Ir']:row[el+'_normalized']=r[el]/r.nominal_sum
    try:
        eis=folder/'eis.txt';lsv=folder/'lsv.txt'
        if not lsv.exists() and (folder/'lsv1.txt').exists():lsv=folder/'lsv1.txt'
        e=array(eis,"Freq/Hz, Z'/ohm, Z\"/ohm, Z/ohm, Phase/deg");a=array(lsv,'Potential/V, Current/A')
        rs=e[np.argmin(np.abs(e[:,2])),1];idx=np.argmin(abs(abs(a[:,1])*1000-10))
        E,I=a[idx,:2];eta=-1000*(E+.0591*14+.098+.95*rs*abs(I))
        row.update(raw_lsv=str(lsv.relative_to(ROOT)),raw_eis=str(eis.relative_to(ROOT)),raw_current_A=I,rs_recomputed=rs,eta_recomputed_mV=eta,difference_mV=eta-r.eta_table,status='matched_to_rounding' if abs(eta-r.eta_table)<=.051 else 'requires_review')
    except (OSError,ValueError,StopIteration) as e:row.update(status='raw_export_missing_or_unreadable',detail=type(e).__name__)
    rows.append(row)
out=pd.DataFrame(rows);out.to_csv(ROOT/'data/experimental/sample_index_and_recalculation.csv',index=False)
print(out.status.value_counts().to_string())
print('Area convention: 1 cm2; physical exposed area requires author confirmation.')
