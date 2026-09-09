from pathlib import Path
import numpy as np
import pandas as pd
import math
def cdist(a,b):
    return np.concatenate([np.sqrt(((v[:,None,:]-b[None,:,:])**2).sum(axis=2)) for v in np.array_split(a,max(1,int(np.ceil(len(a)/1000))))])
def pdist(x):
    a=cdist(x,x);return a[np.triu_indices(len(x),1)]
def mw_greater(x,y):
    # Asymptotic Mann–Whitney U with average tied ranks and continuity correction.
    z=np.r_[x,y];r=pd.Series(z).rank(method='average').to_numpy();n=len(x);m=len(y);N=n+m
    U=r[:n].sum()-n*(n+1)/2
    _,counts=np.unique(z,return_counts=True)
    sd=np.sqrt(n*m/12*((N+1)-np.sum(counts**3-counts)/(N*(N-1))))
    return U,.5*math.erfc((U-n*m/2-.5)/(sd*np.sqrt(2)))
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/figure_source_data/recomputed'
OUT.mkdir(parents=True,exist_ok=True)
rng=np.random.RandomState(42); blocks=[]; n=0
while n<20000:
    a=rng.dirichlet(np.ones(5),size=80000);a=a[((a>=.05)&(a<=.35)).all(axis=1)]
    blocks.append(a);n+=len(a)
ref=np.vstack(blocks)[:20000];np.save(OUT/'shared_reference.npy',ref)
rows=[];nov={}
for name,key in [('GA','theo-gen'),('GLOSS','theo-tra')]:
    hist=[];nov[name]=[]
    for stage in range(4):
        df=pd.read_csv(ROOT/'analysis/composition_space/figure_s3/data'/f'recommend_perf_highway_nn-{key}_{stage+1}.csv')
        x=df[['Au','Cu','Pd','Pt','Ir']].map(lambda x:float(str(x).removesuffix('ml'))).to_numpy()
        x=x/x.sum(axis=1,keepdims=True)
        nearest=cdist(x,np.vstack(hist)).min(axis=1) if hist else np.full(40,np.nan)
        nov[name].append(nearest);hist.append(x);near_ref=cdist(ref,np.vstack(hist)).min(axis=1)
        rows.append(dict(strategy=name,stage=stage,cumulative_recommendations=40*(stage+1),novelty_median=np.median(nearest),mean_pairwise=pdist(x).mean(),coverage_r015=(near_ref<=.15).mean()))
pd.DataFrame(rows).to_csv(OUT/'s3_summary.csv',index=False)
tests=[]
for stage in range(1,4):
    U,p=mw_greater(nov['GLOSS'][stage],nov['GA'][stage])
    tests.append(dict(stage=stage,U=U,p=p))
pd.DataFrame(tests).to_csv(OUT/'s3_tests.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
