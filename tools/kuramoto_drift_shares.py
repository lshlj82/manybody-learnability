"""Shares of the drift variance of the simplicial oscillator teacher carried by its triadic part, its pairwise part,
and their cross term, against the noise strength D (n = 32 and 64, two teacher realizations, 2000 snapshots each);
output docs/data/kuramoto_drift_shares.json, drawn in osc_ordered (tools/cost_figures.py)."""
import sys, numpy as np, torch, json
sys.path.insert(0,'.')
from kbody.kuramoto import KuramotoTeacher
out={}
for n in (32,64):
  for D in (None,2.0,1.0,0.7,0.5):
    vals=[]
    for ts in (0,1):
        T=KuramotoTeacher(n=n,m=n//2,kind='kuramoto_pairs',D=D,seed=ts)
        th,_=T.sample(2000,seed=5)
        th=torch.from_numpy(np.asarray(th,dtype=np.float64))
        F=T.drift(th).numpy()
        K1=T.K1; T.K1=0.0; Ft=T.drift(th).numpy(); T.K1=K1
        Fp=F-Ft
        v=F.var(); vals.append((Ft.var()/v, Fp.var()/v, 2*np.mean((Ft-Ft.mean())*(Fp-Fp.mean()))/v))
    out['%d_%s'%(n,D)]=np.mean(vals,0).round(3).tolist()
    print(n,D,out['%d_%s'%(n,D)],flush=True)
json.dump(out,open('docs/data/kuramoto_drift_shares.json','w'),indent=1)
