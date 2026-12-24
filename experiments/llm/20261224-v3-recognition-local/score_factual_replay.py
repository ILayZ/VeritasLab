"""Offline replay of a frozen original-claim run. Requires merged #16 metrics."""
import argparse
import hashlib
import json
from pathlib import Path
from veritaslab import metrics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--score',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
    raw=(a.run/'predictions.jsonl').read_bytes();sm=json.loads((a.run/'summary.json').read_text());ph=hashlib.sha256(raw).hexdigest();assert ph==sm['predictions_sha256'] and sm['recorded']==20 and sm['phase']=='truth'
    pred={x['id']:x for x in map(json.loads,raw.splitlines())}; full={x['id']:x for x in map(json.loads,(a.data/'key/evidence.jsonl').read_text().splitlines())};assert len(pred)==20 and all(full[i]['split']=='development' for i in pred);k={i:full[i]['true'] for i in pred}; speakers={i:full[i]['speaker'] for i in pred}; base={i:{'p_true':.5} for i in pred}; model=sm['model'];report={'model':model,'score':metrics.score(k,pred,allow_incomplete=True),'clustered_intervals':metrics.clustered_intervals(k,pred,speakers),'paired_constant':metrics.paired_intervals(k,pred,base,speakers),'predictions_sha256':ph};a.score.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');plan=json.loads((a.plan/'plan-manifest.json').read_text());rec={'model':model,'truth_predictions_sha256':ph,'truth_plan_sha256':plan['files_sha256']['truth-plan.jsonl'],'scored':True};a.receipt.write_text(json.dumps(rec,sort_keys=True)+'\n')
if __name__=='__main__':main()
