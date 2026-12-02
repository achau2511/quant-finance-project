"""Research-only walk-forward calibration on common full-window dates.
Compare fixed long-only alpha tilt and unconstrained 5% TE diagnostic, plus
long-only feasible scaled version. No transaction costs or validation used.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import fp_engine, alpha, fundamental_risk as fr
from risk_research import tilt

def optimized(m, a):
    # Woodbury inverse avoids a dense 500 x 500 solve.
    B,F,D = m.B.values,m.F,m.D.values
    Z = np.column_stack([a.reindex(m.names).fillna(0),np.ones(len(D))])
    U = B/D[:,None]
    X = Z/D[:,None] - U@np.linalg.solve(np.linalg.inv(F)+B.T@U, U.T@Z)
    x = X[:,0]-X[:,1]*X[:,0].sum()/X[:,1].sum()
    x = pd.Series(x,index=m.names)
    return x*.05/m.tracking_error(x)

def run(data):
    data=fp_engine.cut_data(data,pd.Timestamp('2014-12-31'))
    R,B,sector,panels=fr.prepare(data)
    histories={k:fr.history(R,B,k) for k in (11,15,17)}
    bw={t:g.set_index('company_id').weight for t,g in data['benchmark'].groupby('date')}
    rows=[]
    for t,u in zip(R.index[:-1],R.index[1:]):
        if t not in B or u.year<2001 or any(len(f.loc[:t])<120 for f,e in histories.values()): continue
        w=bw[t].reindex(B[t].index); w=w/w.sum()
        y=R.loc[u].reindex(w.index)
        if y.isna().any(): raise ValueError(f'Missing next returns {u}')
        z=alpha.combine(alpha.signal_scores(panels,w.index,t))
        vol=R.loc[:t].tail(12).reindex(columns=w.index).std(ddof=0)
        vol=vol.where(R.loc[:t].tail(12).reindex(columns=w.index).count()==12).fillna(vol.median())
        a=alpha.IC_MODEL*vol*z
        for k,h in histories.items():
            for win in (36,60,120):
                m=fr.fit(t,B,sector,h,k,win)
                x=optimized(m,a)
                scale=min(1.,float((-w[x<0]/x[x<0]).min())) if (x<0).any() else 1.
                for name,p in [('fixed_tilt',tilt(w,z)),('unconstrained',x),('long_only_scaled',x*scale)]:
                    rows.append(dict(date=t,month=u,k=k,window=win,portfolio=name,pred_te=m.tracking_error(p),active_ret=float(p@y)))
    monthly=pd.DataFrame(rows)
    out=[]
    for (k,win,p),g in monthly.groupby(['k','window','portfolio']):
        pred=np.sqrt(np.mean(g.pred_te**2)); real=np.sqrt(12)*g.active_ret.std(ddof=1)
        out.append(dict(k=k,window=win,portfolio=p,months=len(g),pred_te=pred,real_te=real,bias=(g.active_ret/(g.pred_te/np.sqrt(12))).std(ddof=1),abs_error=abs(pred-real)))
    return monthly,pd.DataFrame(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--output',default='fundamental_results'); args=p.parse_args()
    monthly,summary=run(fp_engine.load_data(args.data)); out=Path(args.output); out.mkdir(exist_ok=True,parents=True)
    monthly.to_csv(out/'monthly.csv',index=False); summary.to_csv(out/'summary.csv',index=False)
    print(summary.to_string(index=False)); print('Common sample:',monthly.month.min(),monthly.month.max())
