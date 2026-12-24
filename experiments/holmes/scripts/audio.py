import parselmouth as pm,numpy as np,pandas as pd
for k in 'wc':
 s=pm.Sound(k+'.wav')
 p=s.to_pitch(time_step=.01,pitch_floor=85,pitch_ceiling=350)
 cc=s.to_pitch_cc(time_step=.01,pitch_floor=85,pitch_ceiling=350)
 f=p.selected_array['frequency'].astype(float);f[f==0]=np.nan
 h=cc.selected_array['frequency'];g=h[np.clip(np.round((p.xs()-cc.xs()[0])*100).astype(int),0,len(h)-1)]
 g[g==0]=np.nan
 x=s.values[0]
 rms=np.sqrt((x[:len(x)//160*160].reshape(-1,160)**2).mean(axis=1))
 df=pd.DataFrame(dict(t=p.xs(),f0=f,cc=g,rms=rms[(p.xs()*100).astype(int)]))
 df.to_csv(k+'audio.csv',index=False,float_format='%.6f')
