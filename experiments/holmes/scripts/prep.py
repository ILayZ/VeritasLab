import pandas as pd,json,re
d=pd.read_csv('four/input.csv')
for src,k,off,turns in [('WSJ',0,0,[(29,3,9),(133,50,53),(154,59,63),(198,73,82)]),('CNBC',1,26,[(126,44,50),(217,82,92),(306,121,138),(382,165,174),(455,201,204),(550,235,246)])]:
 s=json.load(open(f's{k}.json'))
 words=[]
 for a,b in zip(s,s[1:]):
    w=a['text'].lower().split()
    words.extend([(off+(a['start_ms']+(i+.5)*(b['start_ms']-a['start_ms'])/len(w))/1000,x) for i,x in enumerate(w)])
 for j,r in d[d.source==src].iterrows():
    idx,l,h=max(x for x in turns if x[0]<=r.start)
    d.loc[j,'turn']=src+str(idx)
    d.loc[j,'q']=' '.join(x['text'] for x in s[l:h]).lower()
    d.loc[j,'words']=' '.join(x for t,x in words if r.start<=t<r.start+5)
d.to_csv('tmp.csv',index=False)
print(d.groupby('turn').q.first().str[-110:].to_string())
def cues(q,w):
    def has(pattern,s=w):return int(bool(re.search(r'\b('+pattern+r')\b',s)))
    cat=has('all|always|never|every|everyone|everything|anything|nothing|any|only|none|no|entire|absolutely')
    emph=has('actually|really|absolutely|certainly|of course|completely|single|ever|exact|definitely|false|not correct')
    time=has('now|currently|today|initially|recently|years|20[0-9][0-9]|ago|previously|earliest|first|ultimately')*has('now|today|currently|moment|are|is|do|can',q)
    shift=has('how many|what tests|testing for|true or false|except|how much',q)*has('decision|process|framework|quality|regulation|submit\w*|submission\w*|clearance|code name|referred|context|expand\w*|charge\w*|cost|website|pricing|advocat\w*')
    metric=has('how many|how much|majority|how often|how long',q)*has('can|could|capable|presubmissions?|submissions?|\$[0-9]+|frequency|available|instead')
    ignore=set('this that them they what which are have has would could your from those with when their there were about only just going some'.split())
    tok=lambda s:set(re.findall('[a-z]{4,}',s))-ignore
    dist=1-len(tok(w)&tok(q))/max(1,len(tok(w)|tok(q)))
    return [cat,emph,time,shift,metric,dist]
d[['categorical','emphasis','time','shift','metric','distance']]=[cues(q,w) for q,w in zip(d.q,d.words)]
d[['source','start','turn','categorical','emphasis','time','shift','metric','distance']].to_csv('four/cues.csv',index=False)
