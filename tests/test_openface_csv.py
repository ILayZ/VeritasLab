import csv
import tempfile
import unittest
from pathlib import Path

from veritaslab.face_features import CHANNELS, aggregate, canonical, digest
from veritaslab.openface_csv import import_frames, timestamp_ms


class OpenFaceCSVTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.csv=self.root/"detector.csv"
        self.manifest=self.root/"run.json"
        self.names=CHANNELS["openface_au_v1"]
        self.window={
            "id":"SYNTHETIC_01","media_sha256":"a"*64,"start_ms":3000,"end_ms":4000,
            "target_track":"7","alignment_reviewed":True,"shot_inventory_reviewed":True,
            "schema":"openface_au_v1",
        }
        self.rows=[
            [i+1,7,f"{0.05+i*.1:.3f}",.99,1,*[.05+i*.1]*len(self.names)]
            for i in range(10)
        ]
        self.meta={
            "media_sha256":"a"*64,"source_time_origin_ms":3000,
            "all_faces_reviewed":True,"shot_inventory_reviewed":True,"cut_times_ms":[],
            "detector_version":"SYNTHETIC MOCK OpenFace CSV","detector_config_sha256":"b"*64,
        }

    def write(self):
        with self.csv.open("w",newline="",encoding="utf-8") as file:
            writer=csv.writer(file)
            writer.writerow(["frame"," face_id","timestamp","confidence","success",*self.names])
            writer.writerows(self.rows)
        self.meta["csv_sha256"]=digest(self.csv)
        self.manifest.write_text(canonical(self.meta)+"\n")
        self.window["tracking_run_sha256"]=digest(self.manifest)

    def convert(self):
        self.write()
        return import_frames([self.window],self.csv,self.manifest)

    def test_import_absolute_time_and_known_velocity(self):
        rows=self.convert()
        self.assertEqual(len(rows),10)
        self.assertEqual(rows[0]["timestamp_ms"],3050)
        self.assertEqual(rows[-1]["timestamp_ms"],3950)
        self.assertEqual(rows[0]["track_id"],"7")
        r=aggregate(self.window,rows)
        self.assertEqual(r["status"],"valid")
        self.assertAlmostEqual(r["features"]["AU01_r.mean_abs_velocity_per_s"],1)
        self.assertEqual(timestamp_ms("0.0015",3000),3002)

    def test_cut_between_frames_and_missing_face_block(self):
        self.meta["cut_times_ms"]=[3990]
        self.rows[4][4]=0
        self.rows[4][5:]=[""]*len(self.names)
        rows=self.convert()
        self.assertTrue(rows[-1]["cut"])
        self.assertEqual(rows[4]["face_count"],0)
        reasons=aggregate(self.window,rows)["quality"]["reasons"]
        self.assertIn("cut_in_window",reasons)
        self.assertIn("missing_or_multiple_faces",reasons)

    def test_multiple_candidates_are_blocked(self):
        other=list(self.rows[3]);other[1]=8
        self.rows.insert(4,other)
        rows=self.convert()
        self.assertEqual(rows[3]["face_count"],2)
        self.assertIn("missing_or_multiple_faces",aggregate(self.window,rows)["quality"]["reasons"])

    def test_pinned_reviewed_input_and_monotonicity(self):
        self.write()
        self.csv.write_text("tampered")
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            import_frames([self.window],self.csv,self.manifest)
        self.meta["all_faces_reviewed"]=False
        with self.assertRaisesRegex(ValueError,"Unreviewed"):
            self.convert()
        self.meta["all_faces_reviewed"]=True
        self.rows[2][2]="0.01"
        with self.assertRaisesRegex(ValueError,"monotonic"):
            self.convert()
        self.rows[2][2]="0.250"
        skipped=self.rows.pop(2)
        with self.assertRaisesRegex(ValueError,"Missing CSV frame index"):
            self.convert()
        self.rows.insert(2,skipped)
        self.rows.insert(3,list(self.rows[2]))
        with self.assertRaisesRegex(ValueError,"Duplicate ephemeral"):
            self.convert()


if __name__=="__main__":
    unittest.main()
