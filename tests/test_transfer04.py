import copy
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

from veritaslab import transfer04 as transfer
from veritaslab.modality_fusion import logistic_fit, ITERATIONS

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "datasets/transfer-v1/make_fixture.py"
REFERENCE = ROOT / "datasets/transfer-v1/dependency-reference.json"


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,labels = runpy.run_path(str(FIXTURE))["fixture"]()
        cls.rows = rows
        cls.labels = {r["id"]:r["label"] for r in labels}
        cls.catalog = {transfer.load_reference(REFERENCE)["technique_id"]}
        cls.report = transfer.evaluate(rows,cls.labels,cls.catalog)

    def reject(self, mutate, message):
        rows, labels = copy.deepcopy(self.rows), dict(self.labels)
        mutate(rows,labels)
        with self.assertRaisesRegex(ValueError,message):
            transfer.validate_cases(rows,labels,self.catalog)

    def test_strict_synthetic_observable_only(self):
        for field,value in (("domain","spontaneous"),("fixture","real"),("endpoint","factual_support"),
                            ("technique_id","EK-MICRO")):
            self.reject(lambda r,l:r[0].update({field:value}),"only synthetic compatible")
        self.reject(lambda r,l:r[0].update(truth=1),"only synthetic compatible")
        self.reject(lambda r,l:r[0]["features"].update(y=1),"label leakage")
        self.reject(lambda r,l:l.update({r[0]["id"]:True}),"label sidecar mismatch")
        self.reject(lambda r,l:l.pop(r[0]["id"]),"label sidecar mismatch")

    def test_group_disjointness_and_cross_role_aliases(self):
        last = len(self.rows)-1
        for field in transfer.GROUP_FIELDS:
            self.reject(lambda r,l:r[last].update({field:r[0][field]}),"cross-partition/domain")
        # Cross-role collision despite distinct same-role IDs.
        def alias(r,l):
            old=r[0]["actor_id"]
            for row in r:
                if row["actor_id"]==old:
                    row["actor_id"]="SYNTHETIC_distinct_actor"
            r[last]["actor_id"]=r[0]["speaker"]
        self.reject(alias,"cross-role actor/speaker")
        self.reject(lambda r,l:r[1].update(id=r[0]["id"]),"duplicate ID")

    def test_identifier_canonicalization(self):
        for field in ("id","speaker","actor_id","episode_id","character_id","event_id"):
            self.reject(lambda r,l:r[0].update({field:r[0][field]+" "}),"invalid synthetic identifiers")
        self.reject(lambda r,l:r[-1].update(speaker=r[0]["speaker"].replace("simulated","SIMULATED")),"cross-partition/domain speaker leakage")
        self.reject(lambda r,l:r[1].update(episode_id=r[0]["episode_id"].replace("simulated","SIMULATED")),"noncanonical lexical")
        self.reject(lambda r,l:r[1].update(id=r[0]["id"].replace("simulated","SIMULATED")),"duplicate ID")

    def test_frozen_dependency_reference_and_wrong_artifact(self):
        ref=transfer.load_reference(REFERENCE)
        self.assertEqual(ref["scripted_scene_schema_version"],1)
        self.assertEqual(ref["scripted_fixture_reviewed_labels"],4)
        self.assertEqual(ref["actual_eligible_cases"],0)
        with tempfile.TemporaryDirectory() as d:
            wrong=Path(d)/"wrong.json"
            wrong.write_text(json.dumps({**ref,"actual_eligible_cases":1}))
            with self.assertRaisesRegex(ValueError,"dependency reference mismatch"):
                transfer.load_reference(wrong)
            with self.assertRaisesRegex(ValueError,"dependency artifact mismatch"):
                transfer.verify_dependency_files(ref,catalog=wrong)

    def test_support_gates(self):
        self.reject(lambda r,l:r[0]["features"].pop(transfer.SIGNALS[0]),"valid row missing")
        self.reject(lambda r,l:r[0].update(quality_state="cut_spanning"),"unsupported rows")
        self.reject(lambda r,l:r[0]["features"].update(character_proxy=True),"invalid nuisance metadata")
        self.reject(lambda r,l:r[0]["features"].update(signed_polarity_discrepancy=float('nan')),"invalid synthetic measurement")
        self.reject(lambda r,l:r[0]["features"].update(signed_polarity_discrepancy=10**1000),"invalid synthetic measurement")

    def test_equal_budgets_and_actual_warm_start(self):
        arms=self.report["arms"]
        for name,a in arms.items():
            stages=a["fit_receipts"]["stages"]
            self.assertEqual(len(stages),2)
            self.assertEqual(sum(s["iterations"] for s in stages),ITERATIONS)
            self.assertEqual([s["n"] for s in stages],[24,24])
            self.assertEqual(a["fit_receipts"]["calibration_count"],12)
            receipt=a["fit_receipts"]
            self.assertEqual(receipt["unique_fit_count"],len(set(receipt["unique_fit_ids"])))
            self.assertEqual(receipt["unique_fit_count"],48 if transfer.TRAIN_DOMAINS[name]==transfer.DOMAINS
                             and name!=transfer.SENSITIVITY_ARM else 24)
            self.assertEqual([s["unique_fit_count"] for s in stages],
                             [12,12] if name==transfer.SENSITIVITY_ARM else [24,24])
            self.assertEqual(stages[0]["initial_weights"],[0.] * len(stages[0]["initial_weights"]))
            self.assertEqual(stages[1]["initial_weights"],stages[0]["end_weights"])
            self.assertNotEqual(stages[0]["initial_weights"],stages[0]["end_weights"])
            self.assertNotEqual(stages[1]["end_weights"],stages[1]["initial_weights"])
            self.assertEqual(a["model"]["weights"],stages[1]["end_weights"])
        warm=arms["scripted_pretrain_simulated_real_fit"]["fit_receipts"]["stages"]
        scripted=arms["scripted_only"]["fit_receipts"]["stages"]
        real=arms["simulated_real_only"]["fit_receipts"]["stages"]
        self.assertEqual(warm[0],scripted[0])
        self.assertEqual(warm[1]["fit_ids_sha256"],real[1]["fit_ids_sha256"])
        self.assertNotEqual(warm[1]["initial_weights"],real[1]["initial_weights"])
        self.assertEqual(arms["scripted_only"]["fit_receipts"]["calibration_domain"],"simulated_scripted")
        self.assertEqual(arms["simulated_real_only"]["fit_receipts"]["calibration_ids_sha256"],arms["scripted_pretrain_simulated_real_fit"]["fit_receipts"]["calibration_ids_sha256"])

    def test_unique_example_sensitivity(self):
        sensitivity=self.report["arms"][transfer.SENSITIVITY_ARM]["fit_receipts"]
        ids=set(sensitivity["unique_fit_ids"])
        selected=[r for r in self.rows if r["id"] in ids]
        self.assertEqual(len(selected),24)
        self.assertTrue(all(r["split"]=="fit" for r in selected))
        for domain in transfer.DOMAINS:
            cohort=[r for r in selected if r["domain"]==domain]
            self.assertEqual(len(cohort),12)
            self.assertEqual(len({r["speaker"] for r in cohort}),6)
            self.assertEqual(sum(self.labels[r["id"]] for r in cohort),6)
            for r in cohort:
                self.assertTrue(all(v["id"] in ids for v in self.rows if v["speaker"]==r["speaker"]))
        for result in self.report["domains"].values():
            self.assertIn(f"{transfer.SENSITIVITY_ARM}_minus_simulated_real_only",result["paired_contrasts"])

    def test_stage_continuation_matches_existing_optimizer_on_same_data(self):
        x=[[-1., .3],[.2,-.4],[.8,.9],[-.2,.7]];y=[0,0,1,1]
        a=transfer.stage_fit(x,y,[0.,0.,0.]); b=transfer.stage_fit(x,y,a)
        self.assertEqual(b,logistic_fit(x,y))

    def test_labels_on_test_do_not_change_model(self):
        labels = {**self.labels, **{r["id"]:1-self.labels[r["id"]] for r in self.rows if r["split"]=="test"}}
        rerun=transfer.evaluate(self.rows,labels,self.catalog)
        self.assertEqual(rerun["arms"],self.report["arms"])
        for d in transfer.DOMAINS:
            for name in transfer.ARM_FEATURES:
                self.assertEqual(rerun["domains"][d]["arms"][name]["predictions"],self.report["domains"][d]["arms"][name]["predictions"])

    def test_coverage_metrics_and_nuisance_controls(self):
        for domain, result in self.report["domains"].items():
            self.assertEqual((result["planned"],result["matched"]),(16,14))
            self.assertEqual(result["exclusion_reasons"],{"missing_channel":1,"cut_spanning":1})
            for arm, a in result["arms"].items():
                metric=a["all_test_metrics"]
                self.assertEqual(metric["n"],16)
                self.assertEqual(metric["valid"],14)
                self.assertEqual(metric["positive_label"],"observable_mismatch")
                self.assertEqual(metric["support"],{"positive":8,"negative":8})
                self.assertEqual(a["matched_metrics"]["n"],14)
                self.assertEqual(a["raw_all_test_metrics"]["valid"],14)
                self.assertEqual(set(a["nuisance_counterfactuals"]),set(transfer.NUISANCES)|{"+".join(transfer.NUISANCES)})
                if arm in transfer.ARM_DOMAINS or arm==transfer.SENSITIVITY_ARM:
                    self.assertTrue(all(v["mean_abs_probability_delta"]==0 and v["decision_changes"]==0
                                        for v in a["nuisance_counterfactuals"].values()))
                if arm=="shortcut_only":
                    self.assertGreater(a["nuisance_counterfactuals"]["+".join(transfer.NUISANCES)]["mean_abs_probability_delta"],0)
            self.assertEqual(result["neutral_control"]["recall"],0)
            self.assertEqual(result["neutral_control"]["coverage"],0)
            self.assertEqual(result["neutral_control"]["valid"],14)
            for interval in result["paired_contrasts"].values():
                self.assertEqual(interval["n"],16)
                self.assertEqual(interval["n_common_valid"],14)
                self.assertEqual(interval["clusters"],8)
        self.assertEqual(self.report["protocol"]["dataset_kind"],"synthetic_only")
        self.assertIn("blocked",self.report["real_studies"]["spontaneous"])

    def test_trial_verdict_only_never_scores(self):
        row={"id":"SYNTHETIC_trial1","source_sha256":"0"*64,"speaker":"SYNTHETIC_speaker",
             "event_id":"SYNTHETIC_event","start_ms":100,"end_ms":200,
             "label_scope":"case_outcome_proxy","evidence_refs":["SYNTHETIC_ev"],
             "reviewer_ids":["SYNTHETIC_r1","SYNTHETIC_r2"],"rights_reviewed":True,
             "speaker_alignment_reviewed":True,"statement_complete_reviewed":True}
        verdict=transfer.screen_trial_provenance([row])
        self.assertEqual(verdict["records"][0]["disposition"],"excluded_case_outcome_proxy")
        specific={**row,"id":"SYNTHETIC_trial2","label_scope":"statement_specific"}
        declared=transfer.screen_trial_provenance([row,specific])
        self.assertEqual(declared["claim_level_scored"],0)
        self.assertEqual(declared["records"][1]["disposition"],"statement_review_declared_requires_independent_verification")
        blocked=transfer.screen_trial_provenance([{**specific,"reviewer_ids":[]}])
        self.assertEqual(blocked["records"][0]["disposition"],"blocked_missing_statement_evidence_or_review")
        with self.assertRaisesRegex(ValueError,"invalid trial evidence"):
            transfer.screen_trial_provenance([{**specific,"evidence_refs":["https://example.org"]}])

    def test_cli_reproduces_report_hash_and_requires_explicit_gate(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"fixture"
            subprocess.run([sys.executable,str(FIXTURE),str(out)],check=True)
            dest=Path(d)/"report.json"
            cmd=[sys.executable,"-m","veritaslab.transfer04","--catalog-reference",str(REFERENCE),"--cases",str(out/"cases.jsonl"),
                 "--labels",str(out/"labels.jsonl"),"--output",str(dest)]
            closed=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
            self.assertNotEqual(closed.returncode,0)
            self.assertFalse(dest.exists())
            subprocess.run(cmd+["--synthetic"],cwd=ROOT,check=True)
            value=json.loads(dest.read_text())
            expected=json.loads((ROOT/"datasets/transfer-v1/summary.synthetic.json").read_text())
            compact=runpy.run_path(str(ROOT/"datasets/transfer-v1/summarize.py"))["summarize"](dest)
            self.assertEqual(compact["inputs_sha256"],expected["inputs_sha256"])
            self.assertEqual(compact["implementation_sha256"],expected["implementation_sha256"])
            for domain,v in expected["domains"].items():
                for name,stats in v["arms"].items():
                    for key in ("brier","roc_auc","ece_5_bins","recall","coverage"):
                        self.assertAlmostEqual(stats[key],compact["domains"][domain]["arms"][name][key],places=10)
            self.assertEqual(value["domains"],self.report["domains"])
            self.assertEqual(value["arms"],self.report["arms"])
            # Never overwrite frozen results.
            self.assertNotEqual(subprocess.run(cmd+["--synthetic"],cwd=ROOT,capture_output=True).returncode,0)


if __name__ == "__main__":
    unittest.main()
