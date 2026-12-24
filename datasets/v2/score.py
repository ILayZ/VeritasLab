import pathlib,sys,csv,json
base=pathlib.Path(__file__).parent
gold={r['id']:int(r['true']) for r in csv.DictReader((base/'key/evidence.csv').open(encoding='utf-8-sig'))}
pred={}
for line in open(sys.argv[1],encoding='utf-8'):
 r=json.loads(line)
 k,p=r['id'],r['p_true']
 if k in pred or type(p) not in (int,float) or not 0<=p<=1: raise ValueError(k)
 pred[k]=p
if pred.keys()!=gold.keys(): raise ValueError(pred.keys()^gold.keys())
print('Brier',round(sum((pred[k]-v)**2 for k,v in gold.items())/len(gold),4))
for v in [0,1]:
 scores=[pred[k] for k in gold if gold[k]==v]
 print('true =',v,'correct',sum((p>.5)==v and p!=.5 for p in scores),'abstain',scores.count(.5),'total',len(scores))
