import urllib.request as u,json,sys,pathlib
k,port=sys.argv[1:]
out={}
for i,x in json.load(open('pairs.json')).items():
 prompt='Judge whether the answer addresses the specific question. No outside knowledge. Choose DIRECT, PARTIAL or EVASIVE. In one sentence name the specific missing information or explain why nothing is missing. Do not infer intent.\n'+x
 body=dict(messages=[dict(role='user',content=prompt)],temperature=0,max_tokens=118,seed=421)
 req=u.Request('http://127.0.0.1:'+port+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
 d=json.load(u.urlopen(req,timeout=600))
 out[i]=d['choices'][0]['message']['content']
 pathlib.Path('exp/'+k+'second.json').write_text(json.dumps(out,indent=2))
