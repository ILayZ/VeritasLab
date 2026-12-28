"""D-10 invented visual observations only; no recordings or detector weights."""
import dataclasses
from fractions import Fraction
import hashlib
import importlib.util
import importlib.metadata
import unittest

from veritaslab.rlt_visual import (
    Box, Clip, Frame, prepare, motion_features, memberships, audit_partition,
    make_folds, fold_preprocess, synthetic_clips, run_synthetic, sample_slots,
    fixture_resize64, opencv_resize64, detect_boxes, numeric_partitions, interval,
    d11_support, contrast_status,
)


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def frame(at, seed=0, *, faces=None, captions=None, reviewed=True, target=True, mask=True):
    pixels = tuple(tuple((seed + 11*y + 7*x) % 256 for x in range(8)) for y in range(8))
    return Frame(at, pixels, (Box(2, 2, 6, 6),) if faces is None else faces,
                 (Box(0, 6, 8, 8),) if captions is None else captions,
                 reviewed, target, mask)


def clip(i, speaker=None, case=None, source=None, frames=None):
    return Clip(str(i), speaker or f"speaker{i}", case or f"case{i}",
                source or f"source{i}", digest(f"clip{i}"), "witness",
                7000, tuple(frame(j*200, i*31+j) for j in range(4)) if frames is None else frames)


def quick(clips, **kwargs):
    return prepare(clips, min_transitions=1, min_fraction=0, **kwargs)


def modify(f, box, delta):
    return dataclasses.replace(f, pixels=tuple(tuple((v+delta)%256 if box.contains(x,y) else v
                                                       for x,v in enumerate(row)) for y,row in enumerate(f.pixels)))


class VisualQC(unittest.TestCase):
    def test_faces_missing_multiple_and_unreviewed(self):
        normal = frame(0)
        for probe, reason in [
            (dataclasses.replace(normal, faces=()), "face_missing"),
            (dataclasses.replace(normal, faces=(*normal.faces, Box(0,0,2,2))), "multiple_faces"),
            (dataclasses.replace(normal, target_reviewed=False), "target_unreviewed"),
            (dataclasses.replace(normal, captions_reviewed=False), "captions_unreviewed"),
            (dataclasses.replace(normal, captions=(Box(3,3,7,7),)), "caption_overlaps_face"),
        ]:
            with self.subTest(reason=reason):
                result = quick([clip(0, frames=(probe, dataclasses.replace(probe, at_ms=200)))])
                self.assertEqual(result.exclusions[0], reason)
                self.assertEqual(result.rows, ())

    def test_caption_and_background_pixels_isolated(self):
        a,b = frame(0,1), frame(200,2)
        r = quick([clip(1,frames=(a,b))]).rows[0]
        self.assertEqual(len(r.face),32)
        self.assertEqual(len(r.background),32)
        c = quick([clip(1,frames=(modify(a,a.captions[0],91),b))]).rows[0]
        self.assertEqual((r.face,r.background),(c.face,c.background))
        c = quick([clip(1,frames=(modify(a,a.faces[0],81),b))]).rows[0]
        self.assertEqual(r.background,c.background)
        c = quick([clip(1,frames=(modify(a,Box(0,0,2,2),91),b))]).rows[0]
        self.assertEqual(r.face,c.face)

    def test_moving_masks_have_no_motion_edges_in_background(self):
        base = frame(0,1)
        a = modify(dataclasses.replace(base,faces=(Box(0,0,4,4),)),Box(0,0,4,4),71)
        b = modify(dataclasses.replace(base,at_ms=200,faces=(Box(2,0,6,4),)),Box(2,0,6,4),91)
        r = quick([clip(1,frames=(a,b))]).rows[0]
        self.assertEqual(r.background,(0.,)*32)
        self.assertTrue(any(r.face))

    def test_unreliable_background_remains_missing_on_primary_support(self):
        a,b=frame(0,1),frame(200,2,mask=False)
        p=quick([clip(1,frames=(a,b))])
        self.assertEqual(len(p.rows),1)
        self.assertIsNone(p.rows[0].background)
        self.assertEqual(p.background_unavailable,{0:"background_mask_unreviewed"})

    def test_constant_pixels_distinct_pts_are_zero_motion(self):
        a=frame(0,1)
        b=dataclasses.replace(a,at_ms=200)
        r=quick([clip(1,frames=(a,b))])
        self.assertEqual(r.transitions[0],(1,1))
        self.assertEqual(r.rows[0].face,(0.,)*32)

    def test_single_cross_clip_pixel_overlap_is_diagnostic_not_dedup(self):
        rows=[clip(1),clip(2),clip(3)]
        rows[1]=dataclasses.replace(rows[1],frames=(rows[0].frames[0],*rows[1].frames[1:]))
        result=quick(rows)
        self.assertEqual(result.exclusions,{})
        self.assertEqual([r.index for r in result.rows],[0,1,2])
        self.assertEqual(result.groups["pixel_overlap"][0],result.groups["pixel_overlap"][1])
        self.assertNotEqual(result.groups["component"][0],result.groups["component"][1])
        overlaps=audit_partition(result,[0,2],[1],"component")
        self.assertEqual(overlaps["pixel_overlap"],1)

    def test_exact_dedup_and_conflicting_metadata(self):
        a,b=clip(1),clip(2)
        b=dataclasses.replace(a,id=b.id,digest=b.digest)
        p=quick([a,b])
        keep=0 if a.digest<b.digest else 1
        self.assertEqual([r.index for r in p.rows],[keep])
        self.assertEqual(p.exclusions,{1-keep:"exact_duplicate"})
        self.assertEqual(p.groups["component"][0],p.groups["component"][1])
        conflict=quick([a,dataclasses.replace(b,speaker="different")])
        self.assertEqual(conflict.rows,())
        self.assertEqual(conflict.exclusions,{0:"duplicate_metadata_conflict",1:"duplicate_metadata_conflict"})
        tied=quick([dataclasses.replace(a,id="z"),dataclasses.replace(a,id="a")])
        self.assertEqual([r.index for r in tied.rows],[1])

    def test_equal_pts_keeps_first_and_bad_pts_quarantine_only_clip(self):
        a,b,c=frame(0,1),frame(0,2),frame(200,3)
        p=quick([clip(0,frames=(a,b,c))])
        self.assertEqual(p.frame_reasons["equal_pts_ignored"],1)
        self.assertEqual(sample_slots((a,b,c)),(a,c))
        self.assertEqual(p.rows[0].face,quick([clip(0,frames=(a,c))]).rows[0].face)
        for f,reason in [((frame(250),frame(0)),"decreasing_pts"),
                         ((frame(None),frame(0)),"missing_pts")]:
            result=quick([clip(1,frames=f),clip(2)])
            self.assertEqual(result.exclusions,{0:reason})
            self.assertEqual([r.index for r in result.rows],[1])

    def test_bad_manifest_fails_closed(self):
        a,b=clip(1),clip(2)
        for x in [dataclasses.replace(b,id=a.id),
                  dataclasses.replace(b,speaker=""),
                  dataclasses.replace(b,frames=(frame(0,faces=(Box(0,0,9,9),)),))]:
            with self.subTest(x=x):
                with self.assertRaises(ValueError):
                    quick([a,x])

    def test_background_threshold_exact_twenty_five_percent(self):
        face=(Box(0,0,4,8),)
        caps=(Box(4,0,6,8),)
        a,b=frame(0,1,faces=face,captions=caps),frame(200,2,faces=face,captions=caps)
        self.assertIsNotNone(quick([clip(1,frames=(a,b))]).rows[0].background)
        c=dataclasses.replace(b,captions=(*caps,Box(6,0,7,1)))
        p=quick([clip(1,frames=(a,c))])
        self.assertEqual(p.background_unavailable,{0:"insufficient_unmasked_background"})
        self.assertIsNone(p.rows[0].background)

    def test_exact_half_open_rational_pts_and_long_gaps(self):
        origin=Fraction(1001,3)
        f=[frame(origin+x,i) for i,x in enumerate((0,199,200,399,600,2000))]
        slots=sample_slots(f)
        self.assertEqual(len(slots),11)
        self.assertIs(slots[0],f[0])
        self.assertIs(slots[1],f[2])
        self.assertIsNone(slots[2])
        self.assertIs(slots[3],f[4])
        self.assertEqual(sum(v is None for v in slots),7)
        p=quick([clip(1,frames=tuple(f))])
        self.assertEqual(p.transitions[0],(1,10))

    def test_disappearing_face_not_bridged(self):
        a,b,c,d=frame(0,1),frame(200,2,faces=()),frame(400,3),frame(600,4)
        p=quick([clip(1,frames=(a,b,c,d))])
        self.assertEqual(p.transitions[0],(1,3))
        self.assertEqual(p.rows[0].face,quick([clip(1,frames=(c,d))]).rows[0].face)

    def test_thresholds_exact_twenty_and_seventy_percent(self):
        def fixture(valid,total):
            return [clip(1,frames=tuple(frame(j*200,j,faces=() if j>=valid else None) for j in range(total)))]
        at70=prepare(fixture(22,31))
        self.assertEqual(at70.transitions[0],(21,30))
        self.assertEqual(len(at70.rows),1)
        below70=prepare(fixture(21,30))
        self.assertEqual(below70.exclusions[0],"insufficient_valid_transitions")
        at20=prepare(fixture(21,21))
        self.assertEqual(at20.transitions[0],(20,20))
        self.assertEqual(len(at20.rows),1)
        below20=prepare(fixture(20,20))
        self.assertEqual(below20.exclusions[0],"insufficient_valid_transitions")

    def test_known_block_motion_and_population_sd(self):
        blank=tuple((0,)*64 for _ in range(64))
        white=tuple(tuple(255 if x<16 and y<16 else 0 for x in range(64)) for y in range(64))
        v=motion_features([(blank,white),(white,white)])
        self.assertEqual(v[:2],(.5,.5))
        self.assertEqual(v[2:],(0.,)*30)

    def test_camera_and_box_motion_can_change_features_without_behavior(self):
        a=frame(0,5)
        b=dataclasses.replace(a,at_ms=200,faces=(Box(3,2,7,6),))
        row=quick([clip(1,frames=(a,b))]).rows[0]
        self.assertTrue(any(row.face))
        self.assertEqual(len(row.box),8)
        self.assertEqual(row.box[0],.125)
        moved=dataclasses.replace(a,at_ms=200,pixels=tuple(row[1:]+row[:1] for row in a.pixels))
        row=quick([clip(1,frames=(a,moved))]).rows[0]
        self.assertTrue(any(row.face))
        self.assertEqual(row.box,(0.,)*8)


class GroupAndFit(unittest.TestCase):
    def test_joint_grouping_keeps_bridge_from_filtered_clip(self):
        a=clip(0,speaker="A",case="X")
        bridge=clip(1,speaker="A",case="Y",frames=(frame(0,199,faces=()),))
        b=clip(2,speaker="B",case="Y")
        c=clip(3)
        p=quick([a,bridge,b,c])
        g=memberships([a,bridge,b,c])
        self.assertEqual(g["component"][0],g["component"][2])
        with self.assertRaisesRegex(ValueError,"overlap"):
            audit_partition(p,[0,3],[2],"component")
        self.assertEqual(audit_partition(p,[0,3],[2],"speaker")["component"],1)

    def test_invalid_folds_and_missing_control_fail_closed(self):
        p=quick([clip(i) for i in range(6)])
        with self.assertRaisesRegex(ValueError,"partition"):
            audit_partition(p,[0,1],[1,2],"component")
        with self.assertRaisesRegex(ValueError,"partition"):
            numeric_partitions(p,[0,1],[2,3],"component","face")
        rows=tuple(dataclasses.replace(r,background=None) if r.index==3 else r for r in p.rows)
        with self.assertRaisesRegex(ValueError,"unavailable"):
            numeric_partitions(dataclasses.replace(p,rows=rows),[0,1,2],[3,4,5],"component","background")

    def test_train_only_preprocessing_ignores_test_extremes(self):
        class SpyScaler:
            def fit(self,X):
                self.seen=X
            def transform(self,X):
                return X
        p=quick([clip(i) for i in range(4)])
        fit,_,_=fold_preprocess(p,[0,1],[2,3],"component","face",SpyScaler)
        rows=tuple(dataclasses.replace(r,face=(1e6,)*32) if r.index==3 else r for r in p.rows)
        fit2,_,changed_test=fold_preprocess(dataclasses.replace(p,rows=rows),[0,1],[2,3],"component","face",SpyScaler)
        self.assertEqual(fit.seen,fit2.seen)
        self.assertEqual(len(fit.seen),2)
        self.assertGreater(max(changed_test[-1]),100)
        with self.assertRaisesRegex(ValueError,"partition"):
            fold_preprocess(p,[0,1,2],[2,3],"component","face",SpyScaler)

    def test_support_and_signal_gates_at_exact_boundaries(self):
        labels=[0]*60+[1]*20
        groups=list(range(24))*3+list(range(8))
        self.assertTrue(d11_support(labels,groups))
        self.assertFalse(d11_support(labels[:-1],groups[:-1]))
        self.assertFalse(d11_support([0]*61+[1]*19,groups))
        self.assertFalse(d11_support(labels,[i%23 for i in range(80)]))
        self.assertEqual(contrast_status([.5,.7],[.01,.2],.2,[.01,.4]),"initial_signal_not_established")
        self.assertEqual(contrast_status([.51,.7],[0.,.2],.2,[.01,.4]),"initial_signal_not_established")
        self.assertEqual(contrast_status([.51,.7],[.01,.2],.1,[.01,.4]),"project_drop_criterion_met")
        self.assertEqual(contrast_status([.51,.7],[.01,.2],.099,[.01,.4]),"insufficient_direction_evidence")
        self.assertEqual(contrast_status([.51,.7],[.01,.2],.2,[0.,.4]),"insufficient_direction_evidence")


@unittest.skipUnless(importlib.util.find_spec("sklearn"),"optional numeric experiments dependencies")
class NumericTests(unittest.TestCase):
    def test_fold_audit_exact_oof_and_order_invariance(self):
        clips=[clip(i) for i in range(12)]
        p=quick(clips)
        labels={i:i%2 for i in range(12)}
        reverse=quick(list(reversed(clips)))
        reversed_labels={i:(11-i)%2 for i in range(12)}
        for protocol in ("random","speaker","case","component"):
            folds=make_folds(p,labels,protocol,3,10)
            other=make_folds(reverse,reversed_labels,protocol,3,10)
            self.assertEqual(sorted(i for _,te in folds for i in te),list(range(12)))
            self.assertTrue(all(audit_partition(p,tr,te,protocol)["component"]==0 for tr,te in folds))
            self.assertEqual([[p.digests[i] for i in te] for _,te in folds],
                             [[reverse.digests[i] for i in te] for _,te in other])

    def test_exact_fit_only_scaler(self):
        from sklearn.preprocessing import StandardScaler
        p=quick([clip(i) for i in range(4)])
        fit,_,_=fold_preprocess(p,[0,1],[2,3],"component","face",StandardScaler)
        changed=dataclasses.replace(p,rows=tuple(dataclasses.replace(r,face=(1e9,)*32) if r.index==3 else r for r in p.rows))
        fit2,_,_=fold_preprocess(changed,[0,1],[2,3],"component","face",StandardScaler)
        self.assertTrue((fit.mean_==fit2.mean_).all())
        self.assertTrue((fit.scale_==fit2.scale_).all())
        self.assertEqual(fit.n_samples_seen_,2)

    def test_synthetic_entry_outputs_aggregate_only(self):
        r=run_synthetic(seeds=(0,),folds=8,bootstrap=100)
        self.assertTrue(r["synthetic_only"])
        self.assertFalse(r["d11_support_gate_passed"])
        expected={"face","background","box","role","speaker_lookup","case_lookup","length","majority","random"}
        for protocol in ("random","speaker","component"):
            p=r["protocols"][protocol]
            self.assertEqual(set(p["accuracy"]),expected)
            self.assertEqual(p["n"],r["eligible_clips"])
            self.assertEqual(p["train_only_preprocessors"],32)
        self.assertEqual(r["protocols"]["component"]["overlap"]["component"],0)
        self.assertEqual(len(r["protocols"]["component"]["fold_sizes"]),8)
        self.assertIn("random_minus_component_face_ci",r)
        self.assertNotIn("predictions",r)
        self.assertGreater(len(synthetic_clips()[0]),10)
        self.assertEqual(interval([0,0,0,0],["a","a","b","b"],resamples=100),[0.,0.])


try:
    pinned_opencv=importlib.metadata.version("opencv-python")=="4.12.0.88"
except importlib.metadata.PackageNotFoundError:
    pinned_opencv=False


@unittest.skipUnless(pinned_opencv,"optional pinned OpenCV")
class OpenCVTests(unittest.TestCase):
    def test_pinned_resize_and_haar_on_invented_pixels(self):
        pixels=frame(0).pixels
        self.assertEqual(opencv_resize64(pixels),fixture_resize64(pixels))
        boxes,sha=detect_boxes(tuple((0,)*64 for _ in range(64)))
        self.assertEqual(boxes,())
        self.assertEqual(sha,"0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0")


if __name__=="__main__":
    unittest.main()
