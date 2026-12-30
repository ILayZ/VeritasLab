import csv
import hashlib
import io
import unittest
from unittest.mock import patch

from veritaslab import polly_timing_csv as a
from veritaslab.polly_timing_synth import Blocked


def raw_rows(n=148):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["source_row_key", "subject_name", "video_url", "label",
                     "start", "end", "verification_url"])
    for i in range(n):
        writer.writerow([f"row-{i}", f"subject-{i // 2}",
                         "https://youtube.com/watch?v=AbCdEf12345",
                         "F" if i % 2 == 0 else "T", "00:00", "00:01",
                         "" if i % 3 else "https://verify.invalid/item"])
    return out.getvalue().encode()


class OfficialAdapterTests(unittest.TestCase):
    def test_hash_before_decode_or_parse(self):
        raw = b"not utf8: \xff"
        with patch.object(a.csv, "reader", side_effect=AssertionError):
            with self.assertRaisesRegex(Blocked, "^official_digest_mismatch$"):
                a.parse_official_csv(raw)
        digest = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(Blocked, "^csv_utf8$"):
            a.parse_official_csv(raw, expected_sha256=digest, expected_rows=None)

    def test_expected_hash_and_row_count(self):
        raw = raw_rows()
        digest = hashlib.sha256(raw).hexdigest()
        rows, receipt = a.parse_official_csv(raw, expected_sha256=digest)
        self.assertEqual(len(rows), 148)
        self.assertEqual(receipt.sha256, digest)
        self.assertEqual(receipt.row_count, 148)
        self.assertEqual(receipt.verification_url_present, 50)
        self.assertEqual(receipt.verification_url_missing, 98)
        self.assertEqual(receipt.unsupported_video_url_count, 0)
        self.assertEqual(a.to_timing_rows(rows)[0].row, "row-0")

    def test_rejects_bad_digest_without_exposing_input(self):
        raw = raw_rows()
        with self.assertRaisesRegex(Blocked, "^official_digest_mismatch$"):
            a.parse_official_csv(raw, expected_sha256="0" * 64)

    def test_strict_clock_and_interval(self):
        raw = raw_rows(2).replace(b"00:00,00:01", b"60:00,1:00:01")
        digest = hashlib.sha256(raw).hexdigest()
        rows, _ = a.parse_official_csv(raw, expected_sha256=digest, expected_rows=2)
        self.assertEqual((rows[0].start, rows[0].end), ("3600", "3601"))
        bad = raw_rows(2).replace(b"00:00,00:01", b"1:60,00:01")
        with self.assertRaisesRegex(Blocked, "^invalid_clock$"):
            a.parse_official_csv(bad, expected_sha256=hashlib.sha256(bad).hexdigest(),
                                 expected_rows=2)

    def test_aliases_and_unsupported_url_aggregate(self):
        raw = raw_rows(2).replace(b"source_row_key,subject_name,video_url,label,start,end,verification_url",
                                  b"row,person,source,selection,start_time,end_time,verification_url")
        raw = raw.replace(b"https://youtube.com/watch?v=AbCdEf12345",
                          b"https://example.invalid/private")
        digest = hashlib.sha256(raw).hexdigest()
        rows, receipt = a.parse_official_csv(raw, expected_sha256=digest, expected_rows=2)
        self.assertEqual(rows[0].source_row_key, "row-0")
        self.assertEqual(receipt.unsupported_video_url_count, 2)

    def test_duplicate_keys_and_shape_fail_closed(self):
        raw = raw_rows(2).replace(b"row-1,subject-0", b"row-0,subject-0")
        with self.assertRaisesRegex(Blocked, "^csv_duplicate_row_key$"):
            a.parse_official_csv(raw, expected_sha256=hashlib.sha256(raw).hexdigest(),
                                 expected_rows=2)
        bad = raw_rows(2).replace(b"row-1,subject-0,https://youtube.com/watch?v=AbCdEf12345,T,00:00,00:01,",
                                  b"row-1,subject-0,https://youtube.com/watch?v=AbCdEf12345,T,00:00,")
        with self.assertRaisesRegex(Blocked, "^csv_row_shape$"):
            a.parse_official_csv(bad, expected_sha256=hashlib.sha256(bad).hexdigest(),
                                 expected_rows=2)

    def test_no_network_and_no_row_output(self):
        raw = raw_rows(2)
        digest = hashlib.sha256(raw).hexdigest()
        with patch("veritaslab.polly_timing_csv.urlsplit", wraps=a.urlsplit) as split:
            rows, receipt = a.parse_official_csv(raw, expected_sha256=digest, expected_rows=2)
            self.assertEqual(split.call_count, 2)
        self.assertNotIn("subject-0", repr(receipt))
        self.assertNotIn("AbCdEf12345", repr(receipt))
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
