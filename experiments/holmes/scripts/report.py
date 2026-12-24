import pandas as pd,numpy as np
from pathlib import Path
out=Path('res');out.mkdir(exist_ok=True)
for k,name,tar,dur,spans in [('w','WSJ',197.6955,5.533,[(30,123),(134,143),(155,176)]),('c','CNBC',467.698875,4.9,[(127,188),(218,248),(307,360),(383,439),(551,569)])]:
 if not Path(k+'audio.csv').exists():continue
 a=pd.read_csv(k+'audio.csv')
 b=pd.read_csv(('wface' if k=='w' else 'crop')+'.csv')
 if k=='w': b=b[b.width.between(.119,.175)&b.x.between(.37,.63)]
 else:b=b[b.width.between(.075,.176)&b.x.between(.25,.78)&b.y.between(.24,.74)]
 def get(t,r):
    x=a[(a.t>=t)&(a.t<t+dur)]
    y=b[(b.t>=t+(0 if k=='w' else .16))&(b.t<t+dur+(0 if k=='w' else .16))]
    d=dict(role=r,start=t,duration=dur,frames=len(y),F0=x.f0.median(),F0cc=x.cc.median(),spread=x.f0.quantile(.9)-x.f0.quantile(.1),dBFS=10*np.log10((x.rms**2).mean()),voiced=x.f0.notna().mean()*100,quiet=(x.rms<.01).mean()*100)
    if len(y)>dur*(7.5 if k=='c' else 10)*.8:
        d.update(y.iloc[:,5:].mean().to_dict())
        d['turnRange']=y.turn.quantile(.9)-y.turn.quantile(.1)
        d['facePx']=y.width.median()*(280 if k=='c' else 1280)
    return d
 for step in [1,dur]:
    m=pd.DataFrame([get(t,'control') for l,h in spans for t in np.arange(l,h-dur+.001,step)]+[get(tar,'target')])
    z=m.iloc[:-1,4:]
    obs=m.iloc[-1,4:].astype(float)
    print(name,step,'target frames',m.iloc[-1].frames)
    table=pd.DataFrame(dict(target=obs,median=z.median(),p10=z.quantile(.1),p90=z.quantile(.9),n=z.count(),percentile=(z<=obs).sum()/z.count()*100))
    print(table.round(3).to_string() if step==1 else table.percentile.round().to_dict())
    suffix='sliding' if step==1 else 'separate'
    m.to_csv(out/f'{name}-{suffix}.csv',index=False,float_format='%.5f')
    table.to_csv(out/f'{name}-{suffix}-summary.csv',float_format='%.5f')
 for df,kind in [(a,'audio'),(b,'face')]:
    offset=.16 if kind=='face' and k=='c' else 0
    df=df.copy()
    df['time']=df.t-offset
    df=df[np.logical_or.reduce([(df.time>=l)&(df.time<h) for l,h in spans+[(tar,tar+dur)]])]
    df.to_csv(out/f'{name}-{kind}.csv',index=False,float_format='%.6f')
