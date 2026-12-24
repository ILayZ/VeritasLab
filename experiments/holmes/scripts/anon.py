import re,json,pathlib
def text(i,a,b):
 return ' '.join(x['text'] for x in json.load(open(f's{i}.json'))[a:b])
def w(a,b):return text(0,a,b)
def c(a,b):return text(1,a,b)
d=[(w(0,9),w(9,50)),(w(50,53),w(53,59)),(w(59,63),w(63,73)),(w(73,82),w(82,114)),(c(44,50).split('Elizabeth. ')[-1],c(50,78)+' journal.'),('Did the journal know what they just said? Did the journal know everything that you just said before they wrote their article?','Of of course, absolutely.'),(c(82,92).replace('absolutely. ',''),c(92,108)),(c(108,116),c(116,117)+' devices to their offices.'),("And what did they say as a reason why they didn't want to do that?",'Because the story needed to get out immediately.'),('Well, '+c(121,138),c(138,165)),(c(165,174),c(174,201).removesuffix(' Well,')),('Well, '+c(201,204),c(204,235)+' be FDA cleared.'),('One last question. '+c(236,246),c(246,257))]
def clean(x):
 for a,b in [('wall street journal|journal','publisher'),('theranos|theronos','Firm X'),('FDA','R'),('nanotainer','tube T'),('edison','device D'),('herpes|HSV','M'),('clea lab','lab'),('walgreens','Partner J'),('cleveland clinic','Partner K'),('lab corp|lab ?cor[e]?','Lab Y'),(r'\bquest\b','Lab Z'),('joe rego','Writer W'),('national inquire','Tabloid V'),('san francisco','regional'),('fortune','Outlet U'),('forbes','Outlet V'),("Seammen.s AG","vendor P"),('venus','large-sample'),('finger[ -]?stick|pinprick|capillary','small-sample'),('blood','material'),('2004','year 1'),('2005','year 2'),('2013','year 10'),('2015','year 12'),('\\$2,500','a high fee'),('\\$10,000','a large sum'),('\\$2.99','a small fee'),('130','85'),('240','160'),('15 out','10 out'),('889','600'),('900','610'),('200 five 200 300 400','few hundred'),('from the arm','by the usual method')]:
    x=re.sub(a,b,x,flags=re.I)
 return x.replace('device device D','device D').replace('small-sample or small-sample','small').replace('small-sample sample','small sample').replace('tube T tube','tube T').replace("tube Ts","tubes T").replace("Lab Z Corp","Lab Z")
pairs={('A'+str(i+1) if i<4 else 'B'+str(i-3)):'Q: '+clean(q)+'\nA: '+clean(a) for i,(q,a) in enumerate(d)}
pathlib.Path('pairs.json').write_text(json.dumps(pairs,indent=2))
