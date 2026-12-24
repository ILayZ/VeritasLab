import pandas as pd,numpy as np
for k,name in zip('wc',['WSJ','CNBC']):
 m=pd.read_csv('res/'+name+'-sliding.csv')
 a=pd.read_csv(k+'audio.csv')
 b=pd.read_csv('res/'+name+'-face.csv')
 start=m.start.iloc[-1];l=m.duration.iloc[0]
 y=a[a.t.between(start,start+l)]
 print(k,y.groupby(((y.t-start)*2).astype(int))[['f0','cc']].median().round(1))
 for f in ['f0','cc']:
    for q in [.1,.2,.25]:
        vals=[]
        for t in m.start:
            x=a.loc[(a.t>=t)&(a.t<t+l),f].dropna()
            vals.append(np.quantile(x,1-q)-np.quantile(x,q))
        print(f,q,round(vals[-1],1),round(np.median(vals[:-1]),1),round(np.mean(np.array(vals[:-1])<=vals[-1]),3))
 coords=np.array([b.loc[(b.time>=t)&(b.time<t+l),['width','turn','x','y']].median() for t in m.start])
 print('target',coords[-1])
 idx=np.argsort(np.linalg.norm((coords[:-1]-coords[-1])/np.nanstd(coords,axis=0),axis=1))[:24]
 for f in ['mouthSmile','browDown','jawOpen','eyeLookDown']:
    print(f,m.iloc[idx][f].median(),(m.iloc[idx][f]<=m[f].iloc[-1]).mean())
