import numpy as np,re,json
for k,(target,spans) in enumerate([(82,[(9,50),(53,59),(63,73),(85,88),(89,99),(100,105),(106,113)]),(209,[(50,78),(92,108),(138,165),(174,198),(199,200),(204,209),(212,235),(246,257)])]):
 d=json.load(open(f's{k}.json'))
 t=np.array([i['start_ms']/1000 for i in d])
 def tokens(i,j):return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",' '.join(x['text'] for x in d[i:j]).lower())
 def features(i,j):
    w=tokens(i,j)
    return [60*len(w)/(t[j]-t[i]),sum(x in ('uh','um') for x in w),sum(x==y for x,y in zip(w,w[1:])),sum(x in ('never','always','every','all','none','nothing','ever','anything','everything','everyone','everybody','nobody','any','no') for x in w)]
 print(k,'total',sum(t[j]-t[i] for i,j in spans),'words',sum(len(tokens(i,j)) for i,j in spans))
 for a,b in spans: print(a,b,round(t[a],1),round(t[b],1),np.round(features(a,b),1))
 for h in range(3):
    vals=np.array([features(i,i+3) for a,b in spans for i in range(a+h,b-2,3 if h else 1)])
    obs=np.array(features(target,target+3))
    print(len(vals),obs, np.percentile(vals,[10,50,90],axis=0).round(1), (vals<=obs).mean(axis=0).round(3),(vals==0).mean(axis=0).round(3))
 print('boundary sensitivity')
 for left,right in [(0,0),(1,1),(2,2)]:
    i,j=target-left,target+3+right
    vals=[features(l,l+j-i)[0] for a,b in spans for l in range(a,b-(j-i)+1)]
    print(t[i],t[j],features(i,j)[0],np.median(vals),len(vals),np.mean(np.array(vals)<=features(i,j)[0]))
