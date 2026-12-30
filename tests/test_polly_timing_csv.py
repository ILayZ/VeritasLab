import csv
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from veritaslab import polly_timing_csv as a, polly_timing_synth as d


def table():
    data = [["subject_name","video_url","clip_start","clip_end","label",
             "verification_url","country","language"]]
    for r in d.fixture():
        data.append([r.person,r.source,"00:"+r.start.zfill(2),"00:"+r.end.zfill(2),r.label,"","",""])
    data[1][1] = data[2][1] = "https://music.youtube.com/live/AbCdEf12345"
    data[1][5] = "private\nmarker"
    for i in range(136):
        data.append(["extra"+str(i//2),"https://youtu.be/short","00:01","00:02",
                     "FT"[i%2],"","",""])
    data[13][2] = "00:60"
    data[15][0] = ""
    for r in data[17:]:
        r[1] = ""
    return data


def encode(data):
    buf = io.StringIO(newline="")
    csv.writer(buf).writerows(data)
    return buf.getvalue().encode()


def synthetic(data):
    raw = encode(data)
    with patch.object(a, "OFFICIAL_SHA256", hashlib.sha256(raw).hexdigest()):
        return a.parse_official_csv(raw)


class Adapter(unittest.TestCase):
    def test_clock_strip(self):
        self.assertEqual(a.clock(" 1:00 "), "60")
        for value in ("1: 00", "１:00", "0:60"):
            self.assertEqual(a.clock(value), "")

    def test_failure_codes_before_read(self):
        cases = [({}, [], "version_mismatch"),
                 (a.PINNED, ["a"*40, " M veritaslab/example.py"], "unverified_revision"),
                 (a.PINNED, RuntimeError("private marker"), "calculation_failed")]
        for stack, result, code in cases:
            with self.subTest(code=code), patch.object(a, "versions", return_value=stack), \
                 patch.object(a.subprocess, "check_output", side_effect=result), \
                 patch.object(Path, "read_bytes") as read, \
                 patch("sys.stderr", new_callable=io.StringIO) as err, \
                 patch("sys.stdout", new_callable=io.StringIO) as out:
                self.assertEqual(a.main(["dataset.csv"]), 1)
                read.assert_not_called()
                self.assertEqual(out.getvalue(), "")
                self.assertEqual(err.getvalue(), code + "\n")

    def test_header_and_exclusions(self):
        rows, audit = synthetic(table())
        self.assertEqual(len(set(r.row for r in rows)), 148)
        self.assertEqual(rows[0].row, hashlib.sha256(encode(table())).hexdigest()+":001")
        self.assertEqual(rows[-1].row[-4:], ":148")
        self.assertEqual(d.select(rows)[1]["excluded_rows"],
                         dict(missing_person=1, not_one_f_one_t=1, source_mismatch=132, invalid_time=2))
        self.assertEqual(audit["verification_present"], {"F":1,"T":0})
        self.assertEqual(audit["youtube_unresolved"], 4)
        self.assertEqual(audit["other_platform"], 8)

    def test_invalid_input(self):
        for i,j,value in [(0,2,"start"),(0,1,"label"),(1,4,"X")]:
            data = table()
            data[i][j] = value
            with self.assertRaises(d.Blocked):
                synthetic(data)
        for data in [table()[:-1],table()+[table()[1]],table()[:-1]+[[]],
                     table()[:-1]+[[""]*8],table()[:-1]+[["F"]]]:
            with self.assertRaises(d.Blocked):
                synthetic(data)

    def test_no_override(self):
        with patch("csv.reader", side_effect=AssertionError):
            with self.assertRaisesRegex(d.Blocked,"sha256"):
                a.parse_official_csv(b"\xff")
            for key in ("expected_rows","expected_sha256"):
                with self.assertRaises(TypeError):
                    a.parse_official_csv(b"", **{key:0})
        with patch.object(Path,"read_bytes",side_effect=AssertionError):
            self.assertEqual(a.main(["dataset.csv","--expected-rows","1"]), 1)
            with patch.object(a,"versions",return_value={}):
                self.assertEqual(a.main(["dataset.csv"]),1)

    def test_aliases(self):
        for u in ["https://music.youtube.com/watch?v=AbCdEf12345",
                  "https://youtube.com/live/AbCdEf12345"]:
            self.assertEqual(d.video_key(u), ("video","youtube","AbCdEf12345"))
        for u in ["https://@youtu.be/AbCdEf12345","https://youtu.be:/AbCdEf12345",
                  "https://youtu.be/short"]:
            self.assertIsNone(d.video_key(u))

    def test_report(self):
        if a.versions() != a.PINNED:
            self.skipTest("requires pinned numerical stack")
        raw = encode(table())
        digest = hashlib.sha256(raw).hexdigest()
        out = io.StringIO()
        with patch.object(a,"OFFICIAL_SHA256",digest), patch.object(a,"revision",return_value="a"*40), \
             patch.object(Path,"read_bytes",return_value=raw), patch("sys.stdout",out):
            self.assertEqual(a.main(["dataset.csv"]),0)
        report = json.loads(out.getvalue())
        self.assertNotRegex(out.getvalue(), "marker|extra|SYNTH-|AbCdEf|https://|:001")
        self.assertEqual(report["receipt"]["sha256"],digest)
        golden = json.loads((Path(__file__).parents[1] /
            "docs/research/polly-timing-d17-synthetic.json").read_text())
        for key in ("main","bootstrap","label_swap_diagnostic","sensitivity"):
            self.assertEqual(report[key],golden[key])
        self.assertEqual(report["inventory"]["components_after_alias"],5)
