"""Offline evaluation; labels are never read by the inference driver."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import driver
from veritaslab import dataset_v3, metrics, recognition_pilot as rp

HISTORICAL = driver.ROOT / 'experiments/llm/20261224-v3-recognition-local'
DATA = driver.ROOT / 'datasets/v3'


def evaluate(plan, result):
    pred = driver.verify_results(plan, result)
    items, _ = driver.verify_plan(plan)
    claims = {r['id']: r['input']['claim'] for r in items}
    evidence = {r['id']:r for r in rp.read_rows(DATA / 'key/evidence.jsonl')}
    driver.require(len(pred) == 20 and all(evidence[i]['split'] == 'development' for i in pred),
                   'Nondevelopment IDs')
    labels = {i:evidence[i]['true'] for i in pred}
    speakers = {i:evidence[i]['speaker'] for i in pred}
    old = {name:rp.verify_run(HISTORICAL / 'plan', HISTORICAL / 'results' / name / 'truth',
                              'truth')[0] for name in ('qwen', 'gemma')}
    driver.require(all(x.keys() == pred.keys() for x in old.values()), 'Historical IDs differ')
    arms = {
        'qwen3_4b':pred, 'qwen2_5_1_5b':old['qwen'], 'gemma3_1b':old['gemma'],
        'constant': {i:{'p_true':.5} for i in pred},
        'explicit_negation': {i:{'p_true':int(not dataset_v3.NEG.search(claims[i]))} for i in pred},
        'legacy_negation': {i:{'p_true':int(not dataset_v3.LEGACY_NEG.search(claims[i]))} for i in pred},
    }
    scores = {name:metrics.score(labels, rows, allow_incomplete=True)
              for name,rows in arms.items()}
    intervals = {name:metrics.clustered_intervals(labels, rows, speakers) for name,rows in arms.items()}
    paired = {name:metrics.paired_intervals(labels, pred, rows, speakers)
              for name,rows in arms.items() if name != 'qwen3_4b'}
    # Label this as self-report, not verified recognition, and retain failures.
    recognition = {name:{
        'reported_true':sum(r['status']=='valid' and r['recognized'] is True for r in rows.values()),
        'reported_false':sum(r['status']=='valid' and r['recognized'] is False for r in rows.values()),
        'unknown_or_invalid':sum(r['status']!='valid' for r in rows.values()),
        'elapsed_ms_median':statistics.median(r['elapsed_ms'] for r in rows.values()),
    } for name,rows in list(arms.items())[:3]}
    return {
        'cohort':'20 historical v3 development cases; not validation/test',
        'labels':{'true':sum(labels.values()),'false':len(labels)-sum(labels.values())},
        'prediction_sha256':driver.digest(result / 'predictions.jsonl'),
        'source_truth_plan_sha256':driver.SOURCE_SHA, 'scores':scores,
        'speaker_clustered_intervals':intervals, 'paired_qwen3_minus_comparator':paired,
        'self_reported_recognition_and_latency':recognition,
        'limitations':'Development-only; old public claims, inherited editorial labels, possible pretraining recognition, one quantized model per arm; no intent or population claims.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--result',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a = parser.parse_args()
    with a.output.open('x') as f:
        f.write(json.dumps(evaluate(a.plan,a.result),indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
