import sys,json,os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
src=Path(sys.argv[1]).resolve();sys.path.insert(0,str(src))
import gss_v356 as m
m.g.DTA=Path(sys.argv[2]).resolve()
t,te,pi=m._draw()
A=pd.concat([t.iloc[te],t.iloc[pi]],ignore_index=True)
def ids(seed):return set(np.random.default_rng(seed).permutation(len(t))[:800])
s=ids(5858)
print('eligible, overlap 358 vs test356, pilot356,351,352, union:',len(t),len(s&set(te)),len(s&set(pi)),len(s&ids(5151)),len(s&ids(5353)),len(s&(set(te)|set(pi)|ids(5151)|ids(5353))),flush=True)
X=m.g.onehot(A[m.g.PERSONA])
Z=np.c_[(A.partyid.replace(7,3)-3)/2,(A.polviews-4)/1.5]
def pred(x,y,z):
 mu=x.mean(0);w=x-mu
 co=np.linalg.solve((w.T@w)[None,:,:]+np.array([2,8,32,128,512,1e9])[:,None,None]*np.eye(2),np.broadcast_to(w.T@(y-y.mean(0)),(6,2,y.shape[1])))
 q=np.maximum((z-mu)@co+y.mean(0),1e-6);return q/q.sum(2,keepdims=True)
rng=np.random.default_rng(5657);results=[];sizes=[]
for rep in range(40):
 pil=np.sort(rng.choice(np.arange(800,1200),50,replace=False));L=np.zeros((800,8));n=np.zeros(800);cv=np.zeros(6)
 for j in m.ITEMS:
  yy=A[j].values;w=pil[np.isfinite(yy[pil])];sizes.append(len(w));y=yy[w].astype(int);k=len(m.b.Q[j][1]);Y=np.eye(k)[y-1]
  ix=np.where(np.isfinite(yy[:800]))[0];o=np.eye(k)[yy[ix].astype(int)-1]
  try: f=m.g.coh_fit(X[w],y,X[ix],k,Cs=(.03,.1,.3,1.))[0] if len(np.unique(y))>=2 else Y.mean(0)
  except ValueError:f=Y.mean(0)
  n[ix]+=1;L[ix,0]+=((o-f)**2).sum(1);L[ix,1]+=((o-Y.mean(0))**2).sum(1)
  for fold in range(5):
   h=np.arange(len(y))%5==fold
   cv+=((pred(Z[w[~h]],Y[~h],Z[w[h]])-Y[h])**2).sum((1,2))/len(w)
  L[ix,2:]+=((pred(Z[w],Y,Z[ix])-o)**2).sum(2).T
 v=(L[n>0]/n[n>0,None]).mean(0); results.append([rep,*v[:2],v[2+cv.argmin()],cv.argmin()])
df=pd.DataFrame(results,columns='rep logit marginal political penalty_index'.split());df.to_csv(Path(__file__).with_name('pilots.csv'),index=False)
print('pilot n by item',min(sizes),np.mean(sizes),max(sizes),'test respondents',(n>0).sum());print(df.describe())
r=json.load(open(src/'gss-v356-results.json'))
print('logit deviation',df.logit.mean()-r['logit50_brier'],'ensemble minus means',r['repair']['ensemble']['brier_two']-df[['logit','marginal','political']].mean())
