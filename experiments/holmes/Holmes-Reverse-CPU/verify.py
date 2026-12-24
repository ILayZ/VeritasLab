from pathlib import Path
import pandas as pd
p=Path(__file__).parent
for typ in ['score','audio','all']:
 d=pd.read_csv(p/(typ+'.csv'))
 if typ=='all':
    d=d.sort_values('score',ascending=False).reset_index(drop=True)
    d['rank']=d.index+1
 for name,t,l in [('WSJ',197.6955,5.533),('CNBC',467.698875,4.9)]:
    g=d[d.source==name].copy()
    g['coverage']=[max(0,min(s+5,t+l)-max(s,t))/l for s in g.start]
    print(typ,name,'first match',g[g.coverage>=.5]['rank'].min(),'best overlap',g.coverage.max())
