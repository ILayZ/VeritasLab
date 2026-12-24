import pandas as pd,json,wave
for a in ['score','audio']:
 m=pd.read_csv('rev/'+a+'.csv')
 for name,t,l in [('WSJ',197.6955,5.533),('CNBC',467.698875,4.9)]:
    d=m[m.source==name].copy()
    d['frac']=[max(0,min(s+5,t+l)-max(s,t))/l for s in d.start]
    print(a,name,d.nlargest(2,'frac')[['rank','start','frac','score']].values)
for row in pd.read_csv('rev/score.csv').head(10).itertuples():
 c=int(row.source=='CNBC')
 t=row.start-26*c
 print(row.rank,t,row.frames, ' '.join(x['text'] for x in json.load(open(f's{c}.json')) if t-3<x['start_ms']/1000<t+6))
 with wave.open('wc'[c]+'.wav') as f,wave.open(f'/tmp/a{row.rank}.wav','wb') as o:
    o.setparams(f.getparams());f.setpos(16000*row.start);o.writeframes(f.readframes(80000))
