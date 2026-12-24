"""Offline replay of a frozen original-claim run. Requires merged #16 metrics."""
import argparse
import json
from pathlib import Path
from veritaslab import metrics
from veritaslab.recognition_pilot import require, strict_json, verify_run


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--score',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
    pred,sm=verify_run(a.plan,a.run,'truth')
    ph=sm['predictions_sha256']
    full={x['id']:x for x in map(json.loads,(a.data/'key/evidence.jsonl').read_text().splitlines())}
    require(len(pred)==20 and all(i in full and full[i]['split']=='development' for i in pred),'Expected twenty development cases')
    k={i:full[i]['true'] for i in pred}; speakers={i:full[i]['speaker'] for i in pred}; base={i:{'p_true':.5} for i in pred}; model=sm['model']
    report={'model':model,'score':metrics.score(k,pred,allow_incomplete=True),'clustered_intervals':metrics.clustered_intervals(k,pred,speakers),'paired_constant':metrics.paired_intervals(k,pred,base,speakers),'predictions_sha256':ph}
    a.score.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    plan=strict_json((a.plan/'plan-manifest.json').read_text())
    rec={'model':model,'truth_predictions_sha256':ph,'truth_plan_sha256':plan['files_sha256']['truth-plan.jsonl'],'scored':True}
    a.receipt.write_text(json.dumps(rec,sort_keys=True)+'\n')

if __name__=='__main__':main()
