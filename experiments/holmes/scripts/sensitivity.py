import pandas as pd,numpy as np
for k,name in zip('wc',['WSJ','CNBC']):
 m=pd.read_csv('res/'+name+'-sliding.csv')
 a=pd.read_csv(k+'audio.csv')
 b=pd.read_csv('res/'+name+'-face.csv')
 data=[]
 for skip in [0,.5,1.0]:
    for t,l in zip(m.start,m.duration):
        x=a[(a.t>=t+skip)&(a.t<t+l)]
        vv=dict(start=t,skip=skip)
        for f in ['f0','cc']:
            for q in [.1,.25]:
                vv[f+str(q)]=x[f].quantile(1-q)-x[f].quantile(q)
        data.append(vv)
    df=pd.DataFrame(data[-len(m):]).iloc[:,2:]
    print(k,skip,df.iloc[-1].round(1).tolist(),df.iloc[:-1].median().round(1).tolist(),(df.iloc[:-1]<=df.iloc[-1]).mean().round(2).tolist())
 pd.DataFrame(data).to_csv('res/'+name+'-sensitivity.csv',index=False,float_format='%.4f')
