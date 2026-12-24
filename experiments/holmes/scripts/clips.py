import pandas as pd,wave
d=pd.read_csv('tmp.csv')
l=set()
for k in 'ABCD':
 for a in pd.read_csv('four/common'+k+'.csv').head(10).itertuples():
    c=int(a.source=='CNBC')
    id='wc'[c]+str(a.start)
    if id in l: continue
    l.add(id)
    print(id,d[(d.source==a.source)&(d.start==a.start)].words.iloc[0])
    with wave.open('wc'[c]+'.wav') as f,wave.open('/tmp/'+id+'.wav','wb') as o:
        o.setparams(f.getparams());f.setpos(16000*a.start);o.writeframes(f.readframes(80000))
print(len(l))
