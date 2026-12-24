import re
def cues(q,w):
    def has(pattern,s=w):return int(bool(re.search(r'\b('+pattern+r')\b',s)))
    cat=has('all|always|never|every|everyone|everything|anything|nothing|any|only|none|no|entire|absolutely')
    emph=has('actually|really|absolutely|certainly|of course|completely|single|ever|exact|definitely|false|not correct')
    time=has('now|currently|today|initially|recently|years|20[0-9][0-9]|ago|previously|earliest|first|ultimately')*has('now|today|currently|moment|are|is|do|can',q)
    shift=has(r'how many|what tests|testing for|true or false|except|how much',q)*has(r'decision|process|framework|quality|regulation|submit\w*|submission\w*|clearance|code name|referred|context|expand\w*|charge\w*|cost|website|pricing|advocat\w*')
    metric=has(r'how many|how much|majority|how often|how long',q)*has(r'can|could|capable|presubmissions?|submissions?|\$[0-9]+|frequency|available|instead')
    ignore=set('this that them they what which are have has would could your from those with when their there were about only just going some'.split())
    tok=lambda s:set(re.findall('[a-z]{4,}',s))-ignore
    dist=1-len(tok(w)&tok(q))/max(1,len(tok(w)|tok(q)))
    return [cat,emph,time,shift,metric,dist]
