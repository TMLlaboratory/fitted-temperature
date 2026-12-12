"""Identified-set check: does (V, a) plus the true alpha reproduce tau2_oracle?

Non-circular version of the signed-bias analysis: compare the identified-set value at the true alpha
with the true tau2_oracle, and the estimator (alpha=1 point) with the same truth.
Reads results/b7_anatomy/b7_columns.parquet and results/b8_cnn/b8_columns.parquet.
"""
import pandas as pd, numpy as np
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # paths below are relative to calibration/
from scipy.optimize import brentq
from scipy.stats import spearmanr
def curve(V,a,u):
    b=a*np.sqrt(1+np.pi*u/8); return b*V/(u+b*b*V), V*(1-b)**2+u
def u_at(V,a,al):
    f=lambda u: curve(V,a,u)[0]-al
    hi=1.0
    while f(hi)>0: hi*=4
    return brentq(f,0,hi)
def est(V,a):
    T=1/a
    if not T>1: return np.nan
    g=lambda t: np.sqrt(1/((V-t)/V)**2+np.pi*t/(8*(V-t)/V))-T
    return brentq(g,1e-12,V*(1-1e-12))
for name,path,orc in [('frozen','results/b7_anatomy/b7_columns.parquet','tau_sq_oracle'),('cnn','results/b8_cnn/b8_columns.parquet','tau2_oracle')]:
    d=pd.read_parquet(path).dropna(subset=['alpha','platt_w','V',orc]).copy()
    d=d[(1/d.platt_w>1)]
    rows=[]
    for V,a,al,s2,o in zip(d.V,d.platt_w,d.alpha,d.s_sq,d[orc]):
        tt=est(V,a)
        if not np.isfinite(tt) or al>1/a or al<=0: rows.append((np.nan,np.nan,np.nan)); continue
        _,to_model=curve(V,a,u_at(V,a,al))
        _,to_one=curve(V,a,u_at(V,a,1.0))
        rows.append((np.log(tt/o), np.log(to_one/to_model), np.log(np.clip(1-(1-al)*s2/o,1e-3,None))))
    r=pd.DataFrame(rows,columns=['obs','exact','first']).dropna()
    print(name,'n',len(r),'spearman exact %.3f'%spearmanr(r.exact,r.obs)[0],' first-order %.3f'%spearmanr(r['first'],r.obs)[0],
          ' sign agree exact %.3f'%((np.sign(r.exact)==np.sign(r.obs)).mean()))
print('--- clean checks ---')
for name,path,orc in [('frozen','results/b7_anatomy/b7_columns.parquet','tau_sq_oracle'),('cnn','results/b8_cnn/b8_columns.parquet','tau2_oracle')]:
    d=pd.read_parquet(path).dropna(subset=['alpha','platt_w','V',orc]).copy()
    d=d[(1/d.platt_w>1)&(d.alpha>0)&(d.alpha<=1/d.platt_w)]
    tm=[]; tt=[]
    for V,a,al in zip(d.V,d.platt_w,d.alpha):
        tm.append(curve(V,a,u_at(V,a,al))[1]); tt.append(est(V,a))
    d['tm']=tm; d['tt']=tt; d=d.dropna(subset=['tt'])
    o=d[orc]
    print(name,'n',len(d),
      ' spearman(model tau2_oracle, true)=%.3f'%spearmanr(d.tm,o)[0],
      ' spearman(estimator, true)=%.3f'%spearmanr(d.tt,o)[0],
      ' median model/true=%.2f'%np.median(d.tm/o),
      ' sign rule sign(1-alpha) vs sign(true-est): %.3f'%((np.sign(1-d.alpha)==np.sign(o-d.tt)).mean()))
