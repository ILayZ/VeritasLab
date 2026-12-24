import urllib.request as u,json,sys,pathlib
k,port=sys.argv[1:]
for case in ['test','extended']:
 p=pathlib.Path('exp/'+case+'.txt')
 if not p.exists():continue
 body=dict(messages=[dict(role='user',content=p.read_text())],temperature=0,max_tokens=1300,seed=421)
 req=u.Request('http://127.0.0.1:'+port+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
 d=json.load(u.urlopen(req,timeout=600))
 pathlib.Path('exp/'+k+case+'.json').write_text(json.dumps(d,indent=2))
 print(d['usage'],flush=True)
