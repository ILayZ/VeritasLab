import copy
import json
import unittest
from veritaslab.question_panel import aggregate, blockers, SCHEMA

DIGEST = 'b' * 64

def fixture(*, mixed=False):
    s={'id':'source-private','speaker_id':'person-private','event_id':'event-private','source_sha256':'a'*64,'source_hash_scope':'full_recording','source_clock_start_ms':0,'source_clock_end_ms':20000,'authorized':True}
    def c(i, start):
        return {'id':f'context-private-{i}','source_id':s['id'],'clip_sha256':str(i)*64,'source_start_ms':start,'source_end_ms':start+5000,'clip_duration_ms':5000,'question_family':'private-question-family','interviewer_id':'private-interviewer','question_windows_ms':[[0,1000]],'answer_windows_ms':[[1000,5000]],'complete_exchange_reviewed':True,'mixed_context':mixed}
    contexts=[c(1,0)] if mixed else [c(1,0),c(2,5000)]
    def r(i,label,context,window):
        return {'id':f'private-claim-{i}','linked_proposition_group_id':f'private-proposition-{i}','context_id':context['id'],'label_scope':'atomic_linked_proposition','label':label,'target_windows_ms':[window], 'strata':{'question_form':'closed','question_purpose':'fact_challenge','topic':'other','polarity':'affirmative','stakes':'other','challenge':'routine','delivery':'spontaneous_looking'},'word_count':6,'word_count_reviewed':True,'precise_target_clock_reviewed':True,'visible_target_reviewed':True,'exact_claim_only_input_reviewed':True,'unseen_split_frozen':True,'split':'unseen_test','dedup':{k:'cleared' for k in ('speaker','event','source','claim')},'evidence_reviews':[{'reviewer_id':'r1','decision':label},{'reviewer_id':'r2','decision':label}],'alignment_reviews':[{'reviewer_id':'a1','decision':'approved'},{'reviewer_id':'a2','decision':'approved'}],'private_claim':'SECRET'}
    return {'schema':SCHEMA,'endpoint':'factual_support','minimum_unseen_speakers':50,'model_predictions_seen':False,'sources':[s],'contexts':contexts,'claims':[r(1,'supported',contexts[0],[1200,2200]),r(2,'contradicted',contexts[-1],[2600,3600])]}

class QuestionPanelTest(unittest.TestCase):
    def test_strict_valid_pair_still_short_of_50_speakers(self):
        s=aggregate(fixture(),DIGEST)
        self.assertEqual(s['strict_eligible_claim_groups'],2)
        self.assertEqual(s['strict_eligible_unseen_speakers'],1)
        self.assertEqual(s['remaining_unseen_speakers'],49)
        self.assertFalse(s['benchmark_ready']); self.assertFalse(s['scored'])
        self.assertEqual(s['same_source_opposite_label_groups'],1)
        self.assertEqual(s['distinct_context_matched_candidate_claim_groups'],2)
        text=json.dumps(s)
        self.assertNotIn('private',text);self.assertNotIn('SECRET',text);self.assertNotIn('a'*64,text)
    def test_mixed_same_context_not_independent_or_strict(self):
        s=aggregate(fixture(mixed=True),DIGEST)
        self.assertEqual(s['linked_mixed_contexts'],1)
        self.assertEqual(s['atomic_claim_groups'],2)
        self.assertEqual(s['distinct_context_matched_candidate_claim_groups'],0)
        self.assertEqual(s['strict_eligible_claim_groups'],0)
        self.assertEqual(s['attrition_reasons_claim_groups_nonexclusive']['no_strict_distinct_context_match'],2)
    def test_two_fact_reviews_not_alignment(self):
        d=fixture();d['claims'][0]['alignment_reviews']=[]
        s=aggregate(d,DIGEST);self.assertEqual(s['evidence_reviewed_claim_groups'],2)
        self.assertEqual(s['strict_eligible_claim_groups'],0)
        self.assertEqual(s['attrition_reasons_claim_groups_nonexclusive']['audiovisual_alignment_not_independently_reviewed'],1)
    def test_disagree_or_duplicate_reviews(self):
        d=fixture();d['claims'][0]['evidence_reviews'][1]['decision']='disagree'
        self.assertEqual(aggregate(d,DIGEST)['evidence_reviewed_claim_groups'],1)
        d=fixture();d['claims'][0]['alignment_reviews'][1]['reviewer_id']='a1'
        with self.assertRaises(ValueError): aggregate(d,DIGEST)
    def test_reviewed_undetermined_is_counted_but_not_eligible(self):
        d = fixture()
        claim = d['claims'][0]
        claim['label'] = 'undetermined'
        claim['evidence_reviews'] = [
            {'reviewer_id': 'r1', 'decision': 'undetermined'},
            {'reviewer_id': 'r2', 'decision': 'undetermined'},
        ]
        report = aggregate(d, DIGEST)
        self.assertEqual(report['evidence_reviewed_claim_groups'], 2)
        self.assertEqual(report['candidate_label_counts']['undetermined'], 1)
        self.assertEqual(report['strict_eligible_claim_groups'], 0)
        reasons = report['attrition_reasons_claim_groups_nonexclusive']
        self.assertEqual(reasons['statement_label_undetermined'], 1)
        self.assertNotIn('statement_evidence_not_agreed', reasons)
        claim['evidence_reviews'][1]['decision'] = 'uncertain'
        report = aggregate(d, DIGEST)
        self.assertEqual(report['evidence_reviewed_claim_groups'], 1)
        self.assertEqual(report['attrition_reasons_claim_groups_nonexclusive']['statement_evidence_not_agreed'], 1)
        self.assertEqual(report['attrition_reasons_claim_groups_nonexclusive']['statement_label_undetermined'], 1)

    def test_distinct_context_clips_cannot_share_source_clock_content(self):
        for start in (0, 1000, 4000):
            with self.subTest(start=start):
                d = fixture()
                d['contexts'][1]['source_start_ms'] = start
                d['contexts'][1]['source_end_ms'] = start + 5000
                self.assertNotEqual(d['contexts'][0]['clip_sha256'], d['contexts'][1]['clip_sha256'])
                with self.assertRaisesRegex(ValueError, 'overlapping contexts'):
                    aggregate(d, DIGEST)
                # The check is independent of manifest ordering.
                d['contexts'].reverse()
                with self.assertRaisesRegex(ValueError, 'overlapping contexts'):
                    aggregate(d, DIGEST)
        # Exact boundary contact remains valid.
        self.assertEqual(aggregate(fixture(), DIGEST)['strict_eligible_claim_groups'], 2)

    def test_duplicate_source_digest_cannot_evade_overlap_guard(self):
        d = fixture()
        duplicate = copy.deepcopy(d['sources'][0])
        duplicate['id'] = 'another-source'
        d['sources'].append(duplicate)
        d['contexts'][1]['source_id'] = duplicate['id']
        with self.assertRaisesRegex(ValueError, 'duplicate source bytes'):
            aggregate(d, DIGEST)

    def test_quarantine_participates_in_indivisible_split_groups(self):
        d = fixture()
        d['claims'][0]['split'] = 'quarantine'
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            aggregate(d, DIGEST)
        d['claims'][1]['split'] = 'quarantine'
        report = aggregate(d, DIGEST)
        self.assertEqual(report['strict_eligible_claim_groups'], 0)
        self.assertFalse(report['benchmark_ready'])

    def test_context_requires_own_clip_digest(self):
        d = fixture()
        d['contexts'][1]['clip_sha256'] = d['contexts'][0]['clip_sha256']
        with self.assertRaisesRegex(ValueError, 'duplicate media digest'):
            aggregate(d, DIGEST)

    def test_unseen_split_gate_positive_predicate(self):
        for split in ('fit', 'calibration', 'quarantine', 'unseen_test'):
            for frozen in (False, True):
                with self.subTest(split=split, frozen=frozen):
                    d = fixture()
                    r = d['claims'][0]
                    r['split'], r['unseen_split_frozen'] = split, frozen
                    reasons = blockers(d['sources'][0], d['contexts'][0], r)
                    self.assertEqual('unseen_split_not_frozen' in reasons,
                                     not (split == 'unseen_test' and frozen))

    def test_frozen_minimum_cannot_be_lowered(self):
        d = fixture()
        d['minimum_unseen_speakers'] = 49
        with self.assertRaisesRegex(ValueError, 'invalid minimum'):
            aggregate(d, DIGEST)
        d['minimum_unseen_speakers'] = 60
        report = aggregate(d, DIGEST)
        self.assertEqual(report['minimum_unseen_speakers'], 60)
        self.assertEqual(report['remaining_unseen_speakers'], 59)

    def test_mismatch_and_caliper_and_unknown(self):
        for field,val in [('topic','employment'),('polarity','negative'),('question_form','unknown'),('stakes','public_accountability')]:
            d=fixture();d['claims'][1]['strata'][field]=val
            self.assertEqual(aggregate(d,DIGEST)['strict_eligible_claim_groups'],0)
        d=fixture();d['claims'][1]['word_count']=20
        self.assertEqual(aggregate(d,DIGEST)['distinct_context_matched_candidate_claim_groups'],0)
        d=fixture();d['contexts'][1]['question_family']='different-family'
        self.assertEqual(aggregate(d,DIGEST)['strict_eligible_claim_groups'],0)
    def test_bad_windows_or_mixed_scope_rejected(self):
        for window in [[2000,5001],[2200,1200],[False,1000],[100,200],[1200.,2200]]:
            d=fixture();d['claims'][0]['target_windows_ms']=[window]
            with self.assertRaises(ValueError): aggregate(d,DIGEST)
        d=fixture(mixed=True);d['contexts'][0]['mixed_context']=False
        with self.assertRaises(ValueError): aggregate(d,DIGEST)
        d=fixture();d['claims'][0]['label_scope']='whole_answer'
        with self.assertRaises(ValueError): aggregate(d,DIGEST)
    def test_repeated_group_and_split_contamination(self):
        d=fixture();d['claims'][1]['linked_proposition_group_id']=d['claims'][0]['linked_proposition_group_id']
        with self.assertRaises(ValueError): aggregate(d,DIGEST)
        d=fixture();d['claims'][1]['split']='fit'
        with self.assertRaises(ValueError): aggregate(d,DIGEST)
    def test_no_outcome_conditioned_matching_or_other_endpoint(self):
        d=fixture();d['model_predictions_seen']=True
        with self.assertRaises(ValueError):aggregate(d,DIGEST)
        d=fixture();d['endpoint']='instructed_deception'
        with self.assertRaises(ValueError):aggregate(d,DIGEST)
    def test_private_statuses_fail_closed(self):
        for gate in ('word_count_reviewed','precise_target_clock_reviewed','visible_target_reviewed','unseen_split_frozen','exact_claim_only_input_reviewed'):
            d=fixture();d['claims'][0][gate]=False
            self.assertEqual(aggregate(d,DIGEST)['strict_eligible_claim_groups'],0)
        d=fixture();d['claims'][0]['dedup']['claim']='partial'
        self.assertEqual(aggregate(d,DIGEST)['strict_eligible_claim_groups'],0)
        d=fixture();d['sources'][0]['authorized']=False
        self.assertEqual(aggregate(d,DIGEST)['strict_eligible_claim_groups'],0)
