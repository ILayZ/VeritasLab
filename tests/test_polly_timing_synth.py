import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import warnings
import unittest
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

from veritaslab import polly_timing_synth as d


class SelectionTests(unittest.TestCase):
    def test_hash_before_parse(self):
        with patch.object(d.csv, "reader", side_effect=AssertionError):
            with self.assertRaisesRegex(d.Blocked, "^synthetic_digest_mismatch$"):
                d.parse_synthetic_csv(b"SECRET", "bad")
        out = io.StringIO(newline="")
        w = csv.writer(out)
        w.writerow(d.HEADER)
        for row in d.fixture():
            w.writerow([getattr(row,k) for k in d.HEADER])
        raw = out.getvalue().encode()
        self.assertEqual(d.parse_synthetic_csv(raw,hashlib.sha256(raw).hexdigest()),d.fixture())
        with self.assertRaisesRegex(d.Blocked,"^synthetic_schema_mismatch$"):
            raw=b"private,invalid\n"
            d.parse_synthetic_csv(raw,hashlib.sha256(raw).hexdigest())

    def test_alias_formats_and_host_boundary(self):
        id_ = "AbCdEf12345"
        urls = [
            f"https://www.youtube.com/watch?v={id_}&t=2",
            f"https://youtu.be/{id_}?t=2",
            f"https://youtube.com/shorts/{id_}",
            f"https://m.youtube.com/embed/{id_}",
            f"https://www.youtube-nocookie.com/embed/{id_}"]
        self.assertEqual(len({d.video_key(u) for u in urls}),1)
        self.assertIsNotNone(d.video_key(urls[0]))
        self.assertNotEqual(d.video_key(urls[0]),d.video_key(urls[0].replace(id_,id_.lower())))
        for u in [f"https://youtube.com.example.org/watch?v={id_}",
                  f"https://youtube.com/watch?v={id_}&v={id_}",
                  f"https://youtu.be/{id_}?v=x", f"https://youtube.com@elsewhere.test/watch?v={id_}",
                  f"https://youtu.be/{id_}/extra", f"https://youtu.be:80/{id_}"]:
            self.assertIsNone(d.video_key(u))
        rows=[]
        for i,u in enumerate(urls):
            rows.extend([d.Row(f"SYNTH-{i}-{j}",f"SYNTH-p{i}",u,label,str(j),str(j+2))
                         for j,label in enumerate(("F","T"))])
        _, report = d.select(rows)
        self.assertEqual((report["components_before_alias"],report["components_after_alias"]),(5,1))
        # Aliases unify the graph, never relax full URL pair eligibility.
        rows[1]=replace(rows[1],source=urls[1])
        _, report=d.select(rows)
        self.assertEqual(report["pairs"],4)
        self.assertEqual(report["exclusion_units"]["source_mismatch"],1)

    def test_excluded_bridge_and_missing_keys(self):
        rows=d.fixture()
        x,y=rows[4].source,rows[6].source
        rows.extend([d.Row("SYNTH-bridge-a","SYNTH-bridge",x,"F","0","1"),
                     d.Row("SYNTH-bridge-b","SYNTH-bridge",y,"F","0","1"),
                     d.Row("SYNTH-missing-a","",rows[8].source,"F","0","1"),
                     d.Row("SYNTH-missing-b","",rows[10].source,"F","0","1")])
        pairs,inv=d.select(rows)
        self.assertEqual(inv["pairs"],6)
        self.assertEqual(inv["components_after_alias"],4)
        self.assertEqual(inv["excluded_rows"]["not_one_f_one_t"],2)
        self.assertEqual(inv["excluded_rows"]["missing_person"],2)
        self.assertEqual(2*len(pairs)+sum(inv["excluded_rows"].values()),len(rows))
        self.assertEqual(pairs, d.select(list(reversed(rows)))[0])

    def test_exact_decimal_tie_and_touching(self):
        rows=[d.Row("SYNTH-a","SYNTH-p","https://example.invalid","F","10.1","12.3"),
              d.Row("SYNTH-b","SYNTH-p","https://example.invalid","T","5.1","7.3")]
        pair=d.select(rows)[0][0]
        self.assertEqual(pair.delta,(Fraction(5), Fraction(0)))
        self.assertTrue(pair.nonoverlap)
        rows[0]=replace(rows[0],start="7.3",end="9.5")
        self.assertTrue(d.select(rows)[0][0].nonoverlap)
        rows[0]=replace(rows[0],start="7.299999999999999999999999999999999")
        self.assertFalse(d.select(rows)[0][0].nonoverlap)

    def test_exclusions_precedence_and_no_leakage(self):
        rows=d.fixture()
        rows[0]=replace(rows[0],label="T",source="",start="NaN")
        rows[2]=replace(rows[2],source="bad",start="Infinity")
        rows[4]=replace(rows[4],start="NaN")
        _,inv=d.select(rows)
        self.assertEqual(inv["excluded_rows"],
                         dict(missing_person=0,not_one_f_one_t=2,source_mismatch=2,invalid_time=2))
        with self.assertRaisesRegex(d.Blocked,"^synthetic_rows_required$"):
            d.run_synthetic([replace(rows[0],person="PRIVATE")])
        with self.assertRaisesRegex(d.Blocked,"^duplicate_synthetic_row$"):
            d.run_synthetic([rows[0],rows[0]])

    def test_equal_or_reversed_time_rejected(self):
        rows=d.fixture()
        rows[0]=replace(rows[0],end=rows[0].start)
        rows[2]=replace(rows[2],end="-1")
        _, inv=d.select(rows)
        self.assertEqual(inv["excluded_rows"]["invalid_time"],4)
        self.assertEqual(inv["pairs"],4)

    def test_invalid_video_id_length(self):
        for url in ("https://youtube.com/watch?v=AbCdEf1234",
                    "https://youtu.be/AbCdEf1234",
                    "https://youtube.com/shorts/AbCdEf1234",
                    "https://youtube.com/embed/AbCdEf1234"):
            self.assertIsNone(d.video_key(url))

    def test_sign_scores(self):
        self.assertEqual([d._sign(v) for v in [-1e-15,-0.,0.,1e-15]],[-1,0,0,1])
        self.assertEqual([d._score(i,True) for i in [-1,0,1]],[0,.5,1])


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy","scipy","sklearn")),
                     "D-17 numerical checks require pinned experiments extra")
class NumericalTests(unittest.TestCase):
    def test_pinned_cli_fixture_matches_saved_full_aggregate(self):
        expected=json.loads((Path(__file__).resolve().parents[1] /
             "docs/research/polly-timing-d17-synthetic.json").read_text(encoding="utf-8"))
        self.assertEqual(d.run_synthetic(d.fixture()),expected)

    def test_pinned_rng_seeds_and_calls(self):
        import numpy as np
        pairs,_=d.select(d.fixture())
        result=d._evaluate(pairs)
        with patch.object(np.random,"PCG64",wraps=np.random.PCG64) as pcg:
            d._bootstrap(result)
            pcg.assert_called_once_with(181001)
        with patch.object(np.random,"PCG64",wraps=np.random.PCG64) as pcg, \
                patch.object(d,"SWAPS",3):
            d._swaps(pairs,result[0])
            pcg.assert_called_once_with(181002)
        with patch.object(np.random,"Generator") as gen,patch.object(d,"SWAPS",3):
            gen.return_value.integers.return_value=np.zeros(len(result[0]),dtype=int)
            d._swaps(pairs,result[0])
            self.assertEqual(gen.return_value.integers.call_count,3)
            for call in gen.return_value.integers.call_args_list:
                self.assertEqual(call.args,(0,2))
                self.assertEqual(call.kwargs,{"size":len(result[0])})

    def test_real_convergence_warning_blocks_main(self):
        from sklearn.exceptions import ConvergenceWarning
        def warn(*args,**kwargs):
            warnings.warn("synthetic warning",ConvergenceWarning)
        with patch("sklearn.linear_model.LogisticRegression.fit",side_effect=warn):
            result=d.run_synthetic(d.fixture())
        self.assertEqual(result["status"],"blocked")
        self.assertEqual(result["reason"],"nonconvergence")
        self.assertNotIn("main",result)

    def test_every_fold_excludes_entire_test_component(self):
        import numpy as np
        pairs,_=d.select(d.fixture())
        with patch.object(d,"_fold_prediction",wraps=d._fold_prediction) as fit:
            d._evaluate(pairs)
        groups=sorted({p.component for p in pairs})
        self.assertEqual(fit.call_count,len(groups)*len(d.ARMS))
        for i,g in enumerate(groups):
            expected_test=np.array([p.component==g for p in pairs])
            for call in fit.call_args_list[i*len(d.ARMS):(i+1)*len(d.ARMS)]:
                np.testing.assert_array_equal(call.args[2],~expected_test)
                np.testing.assert_array_equal(call.args[3],expected_test)

    def test_fold_zero_and_training_only(self):
        import numpy as np
        x=np.array([[1.,2.],[2.,1.],[0.,0.],[1e100,1e100]])
        y=np.array([1,0,1,1])
        train=np.array([True,True,False,False])
        pred,_=d._fold_prediction(x,y,train,~train,(0,1))
        self.assertEqual(pred[0],0)
        x[3]=[1.,2.]
        y[2:]=0
        pred2,_=d._fold_prediction(x,y,train,~train,(0,1))
        self.assertEqual(pred2[0],0)
        # Exact equality when unrelated held-out labels change.
        x[3]=[1.,2.]
        y[2:]=1
        self.assertEqual(pred2.tolist(),d._fold_prediction(x,y,train,~train,(0,1))[0].tolist())
        # Train RMS cannot be salvaged by valid test features.
        x[:2,0]=0
        with self.assertRaisesRegex(d.Blocked,"invalid_train_rms"):
            d._fold_prediction(x,y,train,~train,(0,))

    def test_scale_and_both_orientations_contract(self):
        import numpy as np
        x=np.array([[3.,4.],[4.,3.],[10000.,5000.],[0.,0.]])
        y=np.array([1,0,1,0])
        train=np.array([True,True,False,False])
        with patch("sklearn.linear_model.LogisticRegression") as constructor:
            model=constructor.return_value
            model.coef_=np.array([[1.,-1.]])
            model.decision_function.side_effect=lambda z: z @ model.coef_[0]
            pred,_=d._fold_prediction(x,y,train,~train,(0,1))
            tx,ty=model.fit.call_args.args
            rms=np.sqrt(12.5)
            np.testing.assert_allclose(tx,np.vstack([x[:2],-x[:2]])/rms)
            np.testing.assert_array_equal(ty,[1,0,0,1])
            np.testing.assert_allclose(model.decision_function.call_args.args[0],x[2:]/rms)
            self.assertEqual(pred.tolist(),[1,0])
            self.assertEqual(constructor.call_args.kwargs,
                dict(C=1.,fit_intercept=False,solver="lbfgs",tol=1e-7,max_iter=2000))

    def test_nonoverlap_supported_and_refit(self):
        rows=d.fixture()
        # Separate the two sides in every group without changing the source graph.
        rows=[replace(r,start=str(int(r.start)+20),end=str(int(r.end)+20))
              if r.row.endswith("a") else r for r in rows]
        pairs,_=d.select(rows)
        self.assertTrue(all(p.nonoverlap for p in pairs))
        report=d._sensitivity(pairs)
        self.assertEqual(report["nonoverlap_refit"]["status"],"ok")
        self.assertEqual(report["nonoverlap_refit"]["pairs"],6)
        self.assertEqual(report["delete_component_refit"]["status"],"ok")

    def test_permutation_and_swap_invariance(self):
        rows=d.fixture()
        result=d._evaluate(d.select(rows)[0])
        base=d._summarize(result)
        self.assertEqual(base,d._summarize(d._evaluate(d.select(rows[::-1])[0])))
        swapped=[replace(r,row=r.row[:-1]+("b" if r.row.endswith("a") else "a")) for r in rows]
        self.assertEqual(base,d._summarize(d._evaluate(d.select(swapped)[0])))
        self.assertEqual(d._bootstrap(result),d._bootstrap(d._evaluate(d.select(rows[::-1])[0])))

    def test_component_swap_refits(self):
        pairs,_=d.select(d.fixture())
        base=d._evaluate(pairs)
        with patch.object(d,"_fold_prediction",wraps=d._fold_prediction) as fit:
            result=d._evaluate(pairs,[1]*len(base[0]))
        self.assertEqual(fit.call_count,len(base[0])*len(d.ARMS))
        # Invert all targets: learned margins invert, scores unchanged.
        for a in d.ARMS:
            self.assertEqual(result[2][a].tolist(),(-base[2][a]).tolist())
            self.assertEqual(result[3][a].tolist(),base[3][a].tolist())

    def test_diagnostic_failure_preserves_main(self):
        pairs,_=d.select(d.fixture())
        result=d._evaluate(pairs)
        with patch.object(d,"SWAPS",3),patch.object(d,"_evaluate",
             side_effect=[result,d.Blocked("nonconvergence"),result]) as fit:
            diagnostic=d._swaps(pairs,result[0])
        self.assertEqual(diagnostic,dict(status="unavailable",replicates=3,failed=1,
                                         reasons={"nonconvergence":1}))
        self.assertEqual(fit.call_count,3)
        with patch.object(d,"SWAPS",2),patch.object(d,"_swaps",return_value=diagnostic):
            report=d.run_synthetic(d.fixture())
        self.assertEqual(report["main"],d._summarize(result))
        self.assertEqual(report["status"],"ok")
        self.assertNotIn("median_pp",report["label_swap_diagnostic"])

    def test_main_fail_closed(self):
        with patch.object(d,"_fold_prediction",side_effect=d.Blocked("nonconvergence")):
            report=d.run_synthetic(d.fixture())
        self.assertEqual(report["status"],"blocked")
        self.assertNotIn("main",report)
        self.assertNotIn("bootstrap",report)
        self.assertEqual(d.run_synthetic(d.fixture()[:2])["reason"],"insufficient_components")

    def test_fixed_forecast_bootstrap_pair_denominator(self):
        import numpy as np
        groups=[("person","SYNTH-a"),("person","SYNTH-b")]
        g=np.array([0,0,1])
        s={"both":np.array([1.,1.,0.]),"start":np.array([0.,0.,1.])}
        report=d._bootstrap((groups,g,{},s,{}))
        self.assertEqual(report["replicates"],10_000)
        self.assertEqual(report["conditional_fixed_forecast_95_pp"],[-100.,100.])
        # Mixed draw must be 100/3, not group-average zero.
        with patch.object(np.random,"Generator") as gen:
            gen.return_value.integers.return_value=np.array([[0,1]]*10_000)
            self.assertEqual(d._bootstrap((groups,g,{},s,{}))["conditional_fixed_forecast_95_pp"],
                             [100/3,100/3])


if __name__=="__main__":
    unittest.main()
