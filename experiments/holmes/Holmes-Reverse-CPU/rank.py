import pandas as pd,numpy as np
from pathlib import Path
out=Path(__file__).parent
A=['F0','spread','level','voiced','quiet']
F=['mouthSmile','mouthPress','eyeBlink','browDown','eyeLookDown','browOuterUp','jawOpen','turnRange']
def extract():
 rows=[]
 for k,name,spans in [('w','WSJ',[(29,124),(133,144),(154,177),(197.48,210),(211,229),(231,243),(246,259)]),('c','CNBC',[(126,189),(217,249),(306,361),(382,440),(455,524),(550,570)])]:
    a=pd.read_csv(k+'audio.csv')
    b=pd.read_csv(('wface' if k=='w' else 'crop')+'.csv')
    if k=='w': b=b[b.width.between(.119,.175)&b.x.between(.37,.63)]
    else:
        b=b[b.width.between(.075,.176)&b.x.between(.25,.78)&b.y.between(.24,.74)].copy()
        b.t-=.16
    for l,h in spans:
        for t in range(int(np.ceil(l)),h-4):
            x=a[(a.t>=t)&(a.t<t+5)]
            y=b[(b.t>=t)&(b.t<t+5)]
            d=dict(source=name,start=t,frames=len(y),F0=x.f0.median(),spread=x.f0.quantile(.9)-x.f0.quantile(.1),level=10*np.log10((x.rms**2).mean()),voiced=x.f0.notna().mean()*100,quiet=(x.rms<.01).mean()*100)
            if len(y)>=(40 if k=='w' else 30):
                d.update(y[F[:-1]].mean().to_dict())
                d['turnRange']=y.turn.quantile(.9)-y.turn.quantile(.1)
            rows.append(d)
 pd.DataFrame(rows).to_csv(out/'features.csv',index=False)
if not (out/'features.csv').exists(): extract()
allrows=[]
for name,d in pd.read_csv(out/'features.csv').groupby('source'):
 x=d[A+F]
 z=((x-x.median())/(1.4826*(x-x.median()).abs().median())).clip(-4,4)
 d=d.copy()
 d['audio']=(z[A]**2).mean(axis=1)
 d['face']=(z[F]**2).mean(axis=1)
 w=.5 if name=='WSJ' else .25
 d['score']=np.sqrt((1-w)*d.audio+w*d.face.fillna(d.audio))
 d['drivers']=z.apply(lambda row:','.join(f'{i}={row[i]:+.1f}' for i in row.abs().nlargest(3).index),axis=1)
 allrows.append(d)
m=pd.concat(allrows)
m.to_csv(out/'all.csv',index=False)
for key in ['score','audio']:
 chosen=[]
 for row in m.sort_values([key,'source','start'],ascending=[False,True,True]).itertuples():
    if all(r.source!=row.source or abs(r.start-row.start)>=5 for r in chosen):chosen.append(row)
 df=pd.DataFrame(chosen)
 df.index+=1
 df.to_csv(out/(key+'.csv'),index_label='rank')
 print(key,len(df),df[['source','start','score','drivers']].head(10).to_string())
