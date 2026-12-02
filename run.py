import argparse,csv,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from util import inputs,finish
ROOT=Path(__file__).resolve().parent
LANDING='https://fred.stlouisfed.org/series/SP500'
SPEC={'sp500.csv':('https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2017-01-01&coed=2025-12-31','c953a834947844fadd96daaa6860e862fb16dc8b4952bf77c2456569e7c1bcd2')}
NTRAIN=504;DECAY=.94;FLOOR=1e-9
def series(path):
    with path.open(newline='') as f:
        raw=list(csv.DictReader(f))
    rows=[(r['observation_date'],float(r['SP500'])) for r in raw if r['SP500'] not in ('','.')]
    d,v=zip(*rows);assert list(d)==sorted(set(d)) and min(v)>0
    return d[1:],np.diff(np.log(v))**2
def har_input(rv,t):
    return np.log(np.maximum([rv[t-1],np.mean(rv[t-5:t]),np.mean(rv[t-22:t])],FLOOR))
def predictions(rv):
    # t is forecast target; only observations strictly earlier than t enter any forecast.
    feature=np.array([har_input(rv,t) for t in range(22,len(rv))])
    ewma=np.mean(rv[:22]);out=np.full((len(rv),3),np.nan)
    for t in range(22,len(rv)):
        ewma=DECAY*ewma+(1-DECAY)*rv[t-1] if t>22 else ewma
        if t<NTRAIN+22:continue
        fit=feature[t-NTRAIN-22:t-22];y=np.log(np.maximum(rv[t-NTRAIN:t],FLOOR))
        x=np.column_stack([np.ones(len(fit)),fit]);coef=np.linalg.lstsq(x,y,rcond=None)[0]
        # Duan's smearing correction estimated exclusively on the rolling training set.
        harp=np.exp(np.r_[1.,feature[t-22]]@coef)*np.mean(np.exp(y-x@coef))
        out[t]=[ewma,np.mean(rv[t-22:t]),harp]
    return np.maximum(out,FLOOR)
def qlike(rv,forecast):return np.log(forecast)+rv/forecast
def block_ci(x,block,seed=42,draws=1000):
    n=len(x);rng=np.random.default_rng(seed)
    starts=rng.integers(0,n,size=(draws,math.ceil(n/block)))
    ix=(starts[:,:,None]+np.arange(block))%n
    draws_=x[ix.reshape(draws,-1)[:,:n]].mean(axis=1)
    return [round(float(v),5) for v in np.quantile(draws_,[.025,.975])]
def evaluate(d,rv):
    p=predictions(rv);good=np.isfinite(p[:,0])&(np.array(d)>='2020-01-01')
    dates=np.array(d)[good];r=rv[good];p=p[good]
    loss=qlike(r[:,None],p);models=['EWMA 0.94','Mean squared returns 22 days','Rolling log-HAR']
    rows=[]
    for label,m in [('All test',np.ones(len(dates),dtype=bool)),*[(y,np.char.startswith(dates,y)) for y in sorted({x[:4] for x in dates})]]:
        for j,name in enumerate(models):
            dx=loss[m,j]-loss[m,0]
            rows.append(dict(window=label,model=name,observations=int(sum(m)),mean_qlike=round(float(loss[m,j].mean()),6),mae_variance=round(float(np.abs(r[m]-p[m,j]).mean()),9),qlike_minus_ewma=round(float(dx.mean()),6)))
    dloss=loss[:,2]-loss[:,0]
    ci={str(b):block_ci(dloss,b) for b in [5,20,60]}
    return rows,dict(test_start=str(dates[0]),test_end=str(dates[-1]),test_sessions=len(dates),best_overall_qlike=min((r for r in rows if r['window']=='All test'),key=lambda r:r['mean_qlike'])['model'],har_minus_ewma_block_intervals=ci)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--download',action='store_true');a=ap.parse_args()
    p=inputs(ROOT,SPEC,a.download);d,rv=series(p/'sp500.csv');r,s=evaluate(d,rv)
    finish(ROOT,'Volatility forecast robustness','S&P 500 closing prices · daily one-session-ahead variation forecasts · 2020–2025 scored','Squared daily log return is a noisy variance proxy. Lower QLIKE is better. All coefficients and smearing adjustments use previous observations only. Copyrighted closes, daily returns and forecast paths are not redistributed. This is not a trading backtest.',r,s,{'FRED / S&P Dow Jones Indices':LANDING})
if __name__=='__main__':main()
