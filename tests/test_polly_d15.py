"""D-15 synthetic CSV contract; no actual POLLY inputs, paths or hashes."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from veritaslab import polly_d15 as d

PROTOCOL = (Path(__file__).parent / "fixtures/polly_d15/a14-candidate.md").read_bytes()
PIN = {"protocol": PROTOCOL, "protocol_head": d.PROTOCOL_HEAD}


class D15Tests(unittest.TestCase):
    def setUp(self):
        self.bundle = d.synthetic_fixture()
        self.receipt = d.synthetic_receipt(self.bundle, scope="D-13", **PIN)

    def validate(self, bundle=None, receipt=None, *, scope="D-13"):
        bundle = self.bundle if bundle is None else bundle
        # Rebinding fixture receipts deliberately isolates structural checks.
        receipt = d.synthetic_receipt(bundle, scope=scope, **PIN) if receipt is None else receipt
        return d.validate_synthetic(bundle, receipt, scope=scope, **PIN)

    def alter_rows(self, field, transform):
        schema = {"original":d.RAW, "derived":d.DERIVED, "manifest":d.MANIFEST}[field]
        rows = d._parse(getattr(self.bundle, field), schema)
        transform(rows)
        return replace(self.bundle, **{field:d._encode(schema, rows)})

    def _rebind_original_rows(self, transform):
        """Mutate fictional records and reissue a fully consistent fake binding."""
        raw = d._parse(self.bundle.original, d.RAW)
        transform(raw)
        original = d._encode(d.RAW, raw)
        sha = hashlib.sha256(original).hexdigest()
        derived = d._parse(self.bundle.derived, d.DERIVED)
        manifest = d._parse(self.bundle.manifest, d.MANIFEST)
        for row, dr, mr in zip(raw, derived, manifest):
            dr.update(row)
            mr["fixture_tag"] = row["fixture_tag"]
            dr["source_dataset_sha256"] = mr["source_dataset_sha256"] = sha
            dr["clip_sha256"] = mr["clip_sha256"] = d._fixture_clip_digest(row["fixture_tag"])
        return d.SyntheticCSV(original, d._encode(d.DERIVED,derived), d._encode(d.MANIFEST,manifest))

    def test_exact_candidate_and_implementation_receipt_pins(self):
        self.assertEqual(hashlib.sha256(PROTOCOL).hexdigest(), d.PROTOCOL_SHA256)
        self.assertEqual(self.receipt["binding"]["protocol_head"], "1e78788507928c4e89a12c47a13508ec6af6f70c")
        self.assertEqual(self.receipt["binding"]["implementation_sha256"], hashlib.sha256(Path(d.__file__).read_bytes()).hexdigest())
        for protocol, head in ((PROTOCOL, "295744a5726646eb5c1d0ca902119643dbe03604"),
                               (PROTOCOL+b"\n", d.PROTOCOL_HEAD), (b"fake", d.PROTOCOL_HEAD)):
            with self.assertRaisesRegex(d.Blocked, "^candidate_protocol_mismatch_re_review_required$"):
                d.validate_synthetic(self.bundle, self.receipt, scope="D-13", protocol=protocol, protocol_head=head)
            with self.assertRaisesRegex(d.Blocked, "^candidate_protocol_mismatch_re_review_required$"):
                d.synthetic_receipt(self.bundle, scope="D-13", protocol=protocol, protocol_head=head)
        for key in ("protocol_head","protocol_sha256","implementation_sha256"):
            receipt = copy.deepcopy(self.receipt)
            receipt["binding"][key] = "0"*64
            for attestation in receipt["attestations"].values():
                attestation["binding"][key] = "0"*64
            with self.assertRaisesRegex(d.Blocked,"^receipt_binding_mismatch$"):
                self.validate(receipt=receipt)
            for role in d.ROLES:
                receipt = copy.deepcopy(self.receipt)
                receipt["attestations"][role]["binding"][key] = "0"*64
                with self.assertRaisesRegex(d.Blocked,"^attestation_binding_mismatch$"):
                    self.validate(receipt=receipt)
        with patch.object(d, "implementation_sha256", return_value="1"*64):
            with self.assertRaisesRegex(d.Blocked,"^receipt_binding_mismatch$"):
                self.validate(receipt=self.receipt)
        for error in (PermissionError("private path"), FileNotFoundError("missing path")):
            with patch.object(d.Path,"read_bytes",side_effect=error):
                with self.assertRaisesRegex(d.Blocked,"^implementation_source_unreadable$"):
                    self.validate(receipt=self.receipt)

    def test_precise_malformed_header_and_lone_cr(self):
        changes = (
            (self.bundle.original.replace(b"fixture_tag,subject_name",b"fixture_tag,fixture_tag",1), "unexpected_csv_header"),
            (self.bundle.original.replace(b"\r\n",b"\r",1), "invalid_csv_record_boundary"),
        )
        for changed, expected in changes:
            bad = replace(self.bundle,original=changed)
            with self.subTest(expected=expected), self.assertRaisesRegex(d.Blocked,"^"+expected+"$"):
                self.validate(bad)

    def test_fictional_label_time_and_duplicate_tag_exact_reasons(self):
        for field,value,reason in (
            ("label","X","invalid_selection_label"),
            ("clip_start","UNMARKED-TIME","non_synthetic_timestamp"),
            ("clip_end","3.14159","non_synthetic_timestamp"),
        ):
            bad = self._rebind_original_rows(lambda rows: rows[0].update({field:value}))
            with self.subTest(field=field), self.assertRaisesRegex(d.Blocked,"^"+reason+"$"):
                self.validate(bad)
        bad = self._rebind_original_rows(lambda rows: rows[1].update(fixture_tag=rows[0]["fixture_tag"]))
        with self.assertRaisesRegex(d.Blocked,"^duplicate_synthetic_fixture_tag$"):
            self.validate(bad)
        for value in ("", " \t ", "1:60", "SYNTH-INVALID-TIME"):
            bad = self._rebind_original_rows(lambda rows: rows[0].update(clip_start=value))
            self.assertTrue(self.validate(bad)["bijective"])

    def test_non_synthetic_attestation_exact_reason(self):
        for role in d.ROLES:
            for field in ("name","ref"):
                receipt = copy.deepcopy(self.receipt)
                receipt["attestations"][role][field] = "ordinary-reviewer"
                with self.subTest(role=role,field=field), self.assertRaisesRegex(d.Blocked,"^non_synthetic_attestation$"):
                    self.validate(receipt=receipt)

    def test_exact_148_logical_records_quoted_multiline(self):
        result = self.validate()
        self.assertEqual(result, {"status":"SYNTHETIC_CSV_REHEARSAL_ONLY", "scope":"D-13",
            "original_logical_records":148, "derived_logical_records":148,
            "manifest_logical_records":148, "bijective":True,
            "factuality_status_all":"U", "real_execution_authorized":False})
        # The quoted CRLF creates an extra physical line, not a logical record.
        self.assertEqual(len(self.bundle.original.splitlines()), 150)
        parsed = d._parse(self.bundle.original, d.RAW)
        self.assertEqual(parsed[6]["fixture_note"], 'SYNTH-NOTE-007\r\nSYNTH-SECOND-LINE, "quoted"')
        self.assertEqual(parsed[7]["fixture_tag"], "SYNTH-ROW-008")
        derived = d._parse(self.bundle.derived, d.DERIVED)
        self.assertEqual(derived[7]["source_logical_record"], "8")
        self.assertEqual(derived[7]["fixture_tag"], "SYNTH-ROW-008")
        # Invalid/missing times are retained exactly for downstream D-14;
        # adapter validity is not a contrast eligibility decision.
        for n, field, expected_value in ((9, "clip_start", ""), (11, "clip_start", "1:60"),
                                         (13, "clip_end", "SYNTH-INVALID-TIME")):
            self.assertEqual(parsed[n-1][field], expected_value)
            self.assertEqual(derived[n-1][field], expected_value)
        expected = hashlib.sha256(self.bundle.original).hexdigest()
        self.assertTrue(all(row["source_dataset_sha256"] == expected for row in derived))
        # Reports contain no input-level identifiers, raw hashes or values.
        serialized = json.dumps(result)
        for value in (expected, parsed[6]["fixture_note"], parsed[0]["subject_name"],
                      parsed[0]["video_url"], derived[0]["clip_sha256"]):
            self.assertNotIn(value, serialized)

    def test_missing_extra_and_empty_records_all_three(self):
        for field in ("original", "derived", "manifest"):
            for transform in (lambda r:r.pop(), lambda r:r.append(r[-1].copy())):
                with self.subTest(field=field,transform=transform), self.assertRaises(d.Blocked):
                    self.validate(self.alter_rows(field,transform))
            original = getattr(self.bundle,field)
            for changed in (original+b"\r\n", original+b",,,\r\n"):
                bad = replace(self.bundle, **{field:changed})
                with self.assertRaisesRegex(d.Blocked, "empty_or_corrupt_csv_record"):
                    self.validate(bad)

    def test_malformed_csv_and_duplicate_header(self):
        for data in (
            self.bundle.original.replace(b"SYNTH-ROW-001",b'SYNTH-"ROW-001',1),
            self.bundle.original.replace(b"SYNTH-ROW-001",b'"SYNTH-ROW-001"x',1),
            self.bundle.original.replace(b"SYNTH-ROW-001",b'"SYNTH-ROW-001',1),
            self.bundle.original.replace(b"SYNTH-ROW-001",b"SYNTH-ROW-001\x00",1),
            self.bundle.original.replace(b"SYNTH-ROW-001",b"SYNTH-ROW-001\xff",1),
            self.bundle.original.replace(b"fixture_tag,subject_name",b"fixture_tag,fixture_tag",1),
            self.bundle.original.replace(b"fixture_tag,subject_name",b"subject_name,fixture_tag",1),
            self.bundle.original.replace(b"\r\n",b"\r",1),
        ):
            with self.subTest(data=data[:30]), self.assertRaises(d.Blocked):
                self.validate(replace(self.bundle, original=data))

    def test_exact_byte_digests_receipt_mismatch(self):
        for field in ("original","derived","manifest"):
            data = getattr(self.bundle,field)
            self.assertTrue(data.endswith(b"\r\n"))
            # Removing the optional final line terminator preserves parsed rows,
            # but must invalidate the receipt for the exact bytes.
            changed = replace(self.bundle, **{field:data[:-2]})
            with self.assertRaisesRegex(d.Blocked,"receipt_binding_mismatch"):
                self.validate(changed, self.receipt)
        for field in ("original","derived","manifest"):
            self.assertEqual(self.receipt["binding"]["input_sha256"][field],
                             hashlib.sha256(getattr(self.bundle,field)).hexdigest())

    def test_logical_row_keys_canonical_and_bijective(self):
        for field in ("derived","manifest"):
            for v in ("0","149","01"," 1","1 ","+1","1.0","١","9999"):
                bad = self.alter_rows(field,lambda rows:rows[0].update(source_logical_record=v))
                with self.subTest(field=field,v=v), self.assertRaisesRegex(d.Blocked,"invalid_source_logical_record"):
                    self.validate(bad)
            bad = self.alter_rows(field,lambda rows:rows[1].update(source_logical_record=rows[0]["source_logical_record"]))
            with self.assertRaisesRegex(d.Blocked,"duplicate_source_key"):
                self.validate(bad)
            bad = self.alter_rows(field,lambda rows:rows[0].update(source_dataset_sha256="0"*64))
            with self.assertRaisesRegex(d.Blocked,"source_digest_key_mismatch"):
                self.validate(bad)

    def test_original_row_order_is_anchored(self):
        bad = self.alter_rows("original",lambda rows: rows.reverse())
        with self.assertRaisesRegex(d.Blocked,"receipt_binding_mismatch"):
            self.validate(bad,self.receipt)
        # Even with a synthetic reissued receipt, stale source keys fail.
        with self.assertRaisesRegex(d.Blocked,"source_digest_key_mismatch"):
            self.validate(bad)

    def test_derived_and_manifest_permutation_does_not_change_correspondence(self):
        for field in ("derived","manifest"):
            bad = self.alter_rows(field,lambda rows: random.Random(13).shuffle(rows))
            with self.assertRaisesRegex(d.Blocked,"receipt_binding_mismatch"):
                self.validate(bad,self.receipt)
            self.assertEqual(self.validate(bad),self.validate())

    def test_swap_keys_without_fields_is_detected(self):
        def swap_keys(rows):
            rows[0]["source_logical_record"], rows[1]["source_logical_record"] = (
                rows[1]["source_logical_record"], rows[0]["source_logical_record"])
        bad = self.alter_rows("derived",swap_keys)
        with self.assertRaisesRegex(d.Blocked,"derived_original_field_mismatch"):
            self.validate(bad)
        bad = self.alter_rows("manifest",swap_keys)
        with self.assertRaisesRegex(d.Blocked,"manifest_original_key_mismatch"):
            self.validate(bad)

    def test_raw_fields_preserve_whitespace_labels_and_time(self):
        # The fictional schema is intentionally exact: no normalization in adapter.
        for field in ("subject_name","video_url","clip_start","verification_url"):
            bad = self.alter_rows("derived",lambda rows:rows[0].update({field:rows[0][field].strip()}))
            with self.subTest(field=field), self.assertRaisesRegex(d.Blocked,"derived_original_field_mismatch"):
                self.validate(bad)
        for field,value in (("label","T"),("clip_end","3:00"),("fixture_note","SYNTH-NOTE-002")):
            bad = self.alter_rows("derived",lambda rows:rows[0].update({field:value}))
            with self.assertRaisesRegex(d.Blocked,"derived_original_field_mismatch"):
                self.validate(bad)
        bad = self.alter_rows("derived",lambda rows:rows[0].update(claim_factuality_status="F"))
        with self.assertRaisesRegex(d.Blocked,"factuality_status_not_unknown"):
            self.validate(bad)

    def test_hash_binding_collision_and_dual_substitution(self):
        derived = d._parse(self.bundle.derived,d.DERIVED)
        manifest = d._parse(self.bundle.manifest,d.MANIFEST)
        for bad_hash in ("", "A"*64, derived[0]["clip_sha256"]):
            dc,mc = copy.deepcopy(derived),copy.deepcopy(manifest)
            dc[1]["clip_sha256"] = mc[1]["clip_sha256"] = bad_hash
            bad = replace(self.bundle,derived=d._encode(d.DERIVED,dc),manifest=d._encode(d.MANIFEST,mc))
            with self.assertRaisesRegex(d.Blocked,"missing_duplicate_or_conflicting_clip_digest"):
                self.validate(bad)
        for rows in (derived,manifest):
            rows[0]["clip_sha256"], rows[1]["clip_sha256"] = rows[1]["clip_sha256"], rows[0]["clip_sha256"]
        bad = replace(self.bundle,derived=d._encode(d.DERIVED,derived),manifest=d._encode(d.MANIFEST,manifest))
        with self.assertRaisesRegex(d.Blocked,"synthetic_fixture_clip_binding_mismatch"):
            self.validate(bad)

    def test_unknown_provenance_access_review_and_binding_fail_closed(self):
        for role in d.ROLES:
            for field,value in (("provenance","UNKNOWN"),("access","UNKNOWN"),("decision","UNKNOWN")):
                receipt = copy.deepcopy(self.receipt)
                receipt["attestations"][role][field] = value
                with self.subTest(role=role,field=field), self.assertRaisesRegex(d.Blocked,"unknown_provenance_access_or_scope"):
                    self.validate(receipt=receipt)
            receipt = copy.deepcopy(self.receipt)
            receipt["attestations"][role]["binding"]["input_sha256"]["manifest"] = "0"*64
            with self.assertRaisesRegex(d.Blocked,"attestation_binding_mismatch"):
                self.validate(receipt=receipt)
        receipt = copy.deepcopy(self.receipt)
        receipt["attestations"]["executor_2"]["name"] = receipt["attestations"]["executor_1"]["name"]
        with self.assertRaisesRegex(d.Blocked,"non_independent_attestation"):
            self.validate(receipt=receipt)
        receipt = copy.deepcopy(self.receipt)
        del receipt["attestations"]["independent_review"]
        with self.assertRaisesRegex(d.Blocked,"missing_synthetic_attestation"):
            self.validate(receipt=receipt)

    def test_scope_separation_not_actual_admission(self):
        m = d.synthetic_receipt(self.bundle,scope="M-13", **PIN)
        self.assertFalse(self.validate(receipt=m,scope="M-13")["real_execution_authorized"])
        for receipt, scope in ((m,"D-13"),(self.receipt,"M-13")):
            with self.assertRaisesRegex(d.Blocked,"receipt_binding_mismatch"):
                self.validate(receipt=receipt,scope=scope)
        receipt = copy.deepcopy(self.receipt)
        receipt["attestations"]["written_scope_approval"]["decision"] = "SYNTHETIC_M-13_ONLY"
        with self.assertRaisesRegex(d.Blocked,"unknown_provenance_access_or_scope"):
            self.validate(receipt=receipt)
        with self.assertRaisesRegex(d.Blocked,"invalid_scope"):
            self.validate(scope="REAL-D-13")

    def test_synthetic_boundary_and_no_paths(self):
        for path in ("/tmp/example.csv", b"/tmp/example.csv"):
            with self.assertRaises(d.Blocked):
                d.validate_synthetic(path, self.receipt, scope="D-13", **PIN)
        with self.assertRaisesRegex(d.Blocked,"in_memory_bytes_required"):
            self.validate(replace(self.bundle, original="/tmp/example.csv"))
        # Rebind fake original and both keyed inputs to isolate fixture gate.
        raw = d._parse(self.bundle.original,d.RAW)
        for field,new in (("subject_name","OrdinaryName"),("video_url","https://youtu.be/AbC_123-xyZ"),
                          ("fixture_tag","ORDINARY"),("fixture_note","Unmarked text"),
                          ("verification_url","https://example.com/claim")):
            modified=copy.deepcopy(raw)
            modified[0][field]=new
            original=d._encode(d.RAW,modified)
            sha=hashlib.sha256(original).hexdigest()
            derived=d._parse(self.bundle.derived,d.DERIVED)
            manifest=d._parse(self.bundle.manifest,d.MANIFEST)
            for row in derived+manifest:
                row["source_dataset_sha256"]=sha
            derived[0][field]=new
            if field=="fixture_tag":
                manifest[0][field]=new
            bad=d.SyntheticCSV(original,d._encode(d.DERIVED,derived),d._encode(d.MANIFEST,manifest))
            with self.subTest(field=field), self.assertRaisesRegex(d.Blocked,"non_synthetic_"):
                self.validate(bad)


if __name__ == "__main__":
    unittest.main()
