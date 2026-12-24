import pandas as pd,numpy as np
from pathlib import Path
p=Path(__file__).parent
d=pd.read_csv(p/'input.csv')
x=pd.read_csv(p/'cues.csv')
d=d.merge(x,on=['source','start'],validate='one_to_one')
d['C']=2*x['categorical']+x['emphasis']+x['time']+2*x['shift']+2*x['metric']+x['distance']
d['A']=d.audio
d['B']=d.face
for mode in ['common','full']:
 g=(d.dropna(subset=['B']) if mode=='common' else d).copy()
 g['D']=g[['A','B','C']].rank(pct=True).mean(axis=1)
 g.to_csv(p/(mode+'.csv'),index=False)
 for key in 'ABCD':
    rows=[]
    for r in g.dropna(subset=[key]).sort_values([key,'source','start'],ascending=[False,True,True]).itertuples(index=False):
        if all(r.source!=s.source or abs(r.start-s.start)>=5 for s in rows):rows.append(r)
    m=pd.DataFrame(rows)
    m['rank']=np.arange(1,len(m)+1)
    m.to_csv(p/(mode+key+'.csv'),index=False)
    print(mode,key,len(m),[('w' if a.source=='WSJ' else 'c')+str(a.start) for a in rows[:10]])
    for src,t,l in [('WSJ',197.6955,5.533),('CNBC',467.698875,4.9)]:
        print([i+1 for i,a in enumerate(rows) if a.source==src and min(t+l,a.start+5)-max(t,a.start)>=l*.5],end=' ')
    print()
