# D-11 preparation · streaming adapter (synthetic only)

Refs #95, A-11 v2 (#97), D-10 (#99). This PR implements the one-clip
memory boundary, not a real experiment or a change to the frozen A-11
method. No RLT recording, label, identifiable image or real prediction
has been opened or used by the adapter.

- The proposed local FFmpeg adapter checks the input's SHA-256 before and
  after decoding; excludes attached pictures, fails on ambiguous primary
  streams, dynamic dimensions, truncated output, decode error or frame/
  metadata mismatch. It pairs the decoded bytes with the integer display
  PTS from the filter's time base (exact Fraction milliseconds), never
  estimates PTS from FPS or OpenCV position. No auto-rotation or output
  frame-rate conversion. Only local file/pipe protocols enabled.
- Decoder errors are fatal even on exit status zero: reject any FFmpeg
  error/fatal/panic severity or corruption warning, and any FFprobe
  error-level stderr. Independently validate the last displayed PTS plus
  final-frame duration against the selected video stream's
  start_pts + duration_ts in its rational time base, not nb_frames or
  container length. For streams without those fields, a separately
  established exact absolute endpoint in milliseconds is mandatory. If
  supplied with stream metadata, both are checked. The provisional
  tolerance is one final-frame period; if showinfo lacks a positive
  duration, a positive nominal r_frame_rate supplies that period only for
  the tail check, never to reconstruct display PTS. This check tolerates
  a single-frame discrepancy and does not guarantee every original frame
  survived or that metadata itself is accurate. Unavailable endpoint,
  missing final PTS, unavailable duration/period, decoder error, or
  longer discrepancy aborts the entire preparation, not a silently
  shortened row. Whether an individual defective real clip may be
  excluded instead of aborting the experiment must be approved and
  frozen label-blind by the protocol owner before real preparation.
- Decoder success and an endpoint match are not proof of source integrity.
  Corruption that predates the manifest freeze can decode without an
  error, with the expected number of frames but altered pixels. In
  Claude's independent FFmpeg 6.1.1 synthetic re-review of `f8bc9ea`,
  139/160 mutated copies of one generated H.264 file were rejected;
  21/160 retained all 250 frames but decoded 1–235 frames differently
  without an error. This deliberately corrupted single-fixture exercise
  is not an estimate of real RLT corruption prevalence or detection rate.
  Manifest SHA-256 binds the verified bytes from the freeze onward; it
  cannot establish whether those bytes were already corrupted.
- decoder_receipt() reports exact executable SHA-256 and full -version
  output for both FFmpeg and FFprobe; expected_decoder, when supplied,
  is checked before decoding. The real runner must require an externally
  pinned receipt (including execution environment/shared-library versions,
  which executable hashes alone cannot establish); the synthetic adapter
  deliberately does not choose the final A-11 toolchain.
- All decoded pixel hashes contribute to sequence identity and the pixel
  overlap diagnostic, including frames outside the selected 5 Hz slots.
  The streaming equal_pts_ignored counter covers the full decoded
  sequence, whereas the legacy D-10 counter covers supplied selected
  frames only; do not compare these counts as identical populations.
  Per-frame relative PTS and selected review observations are retained
  compactly. Component construction still precedes exclusion, including
  conflicting duplicate groups and discarded bridge clips.
- Only the first frame in each occupied 200 ms slot reaches a review
  callback. The callback cannot change the grayscale pixels or PTS.
  The original D-10 thresholds, missing-slot semantics and motion/box
  features are reused. The callback is an interface for independently
  reviewed observations, not an automatic approval; absent target,
  caption or mask review must stay false. The fixed mask union is
  rasterized by rectangle slices, equivalent to the original pixel test.
- Each clip's slots are discarded before opening the next clip; only
  compact feature rows, digests and QC metadata remain across the corpus.
  This is bounded in raw-frame memory by the largest single clip, not
  independent of clip length. Individual frame hashes are O(frame count).

## Synthetic verification

CPython 3.12.16; pinned A-11 OpenCV 4.12.0.88 / NumPy 2.2.6 / SciPy
1.15.3 / sklearn 1.8.0; FFmpeg 7.1.6. Run:

```sh
python -m pip install --only-binary=:all: -r experiments/visual/requirements.lock
python -m unittest discover -s tests -p 'test_rlt_visual*.py' -v
```

The generated FFV1 tests cover exact raw gray/PTS equality and a
nonzero-start variable-rate stream with a deliberate time gap, with fixture
endpoints independently known. Generated H.264 MP4 with B-frames tests
healthy exact PTS, a 300-byte XOR corruption at 60% of the file, an
error-level stderr message on an independently simulated exit-zero decoder,
and silent tail mismatch against both stream metadata and an external
endpoint. In the local FFmpeg 7.1.6 reproduction corrupted MP4 emitted
decoder errors and exited nonzero (183); the wrapper independently tests
Claude's reported 6.1.1 exit-zero regression. The exact local receipt is
FFmpeg SHA-256 `51ed6e2755d9e0a99607670e0783784be02bde417c933e7fc41ec5693b450983`,
FFprobe SHA-256 `026397cbb06826b42acfaf121526b77b4b08645ef4dd394a43ac0d0b8233f5b1`;
both versions 7.1.6-0+deb13u1. These document the synthetic run only,
not an approved frozen real decoder. Additional
tests compare D-10 output against streaming, preserve differing
unsampled-frame identities and duplicate metadata quarantine, reject
missing/decreasing/out-of-duration PTS, reject changed review pixels/PTS,
and prove selected Frame objects are released before the next decode.

A local synthetic memory measurement used an invented FFmpeg test pattern
(480×360, 25 fps, 28 seconds = 700 decoded frames, 140 selected slots),
fixed invented face rectangle, no captions. Same file was presented in
one or three manifest entries with compatible metadata, so only one row
survives exact dedup in either run. All 139 adjacent transitions are valid
on the kept row. Measured parent Python process peak RSS and wall time:

| Manifest entries | Decoded frames | Peak RSS MiB | Wall seconds |
|---:|---:|---:|---:|
| 1 | 700 | 286.8 | 10.22 |
| 3 | 2100 | 288.0 | 32.11 |

FFmpeg child RSS is not included. This is a technical fixture, not evidence
of classification quality or a benchmark of actual RLT durations/codecs.

## Before opening real RLT videos (not authorized by this PR)

1. Confirm rights specifically for video processing, private derived
   features, and aggregate research reporting; no assumption from public
   availability or feature-level license.
2. Astra to fix exact decoder/version, grayscale conversion (FFmpeg
   gray conversion vs OpenCV) and orientation, duration provenance and
   the current out_of_clip_pts condition, plus uint8 INTER_AREA rounding
   before normalization. D-10's integer duration is retained provisionally;
   do not silently infer or round real duration. Any changed behavior
   requires new tests before the real run. Also freeze endpoint provenance,
   the tail tolerance / duration fallback, exact decoder receipt, and
   whether individual decode failures abort the corpus or receive a
   preregistered exclusion reason. Current adapter aborts on such failures.
3. Freeze a label-blind manifest (all 121 source files and groups,
   derivative relationships, exact hashes, approved duration and frame
   review plan) with independent reviewed selected-slot target/overlay masks.
   After confirming rights and before freezing the manifest, check the
   exact source bytes against publisher-provided checksums when available;
   otherwise compare SHA-256 against a separately acquired authorized
   copy when available. Matching copies alone establish agreement, not
   proof of origin or absence of source-level corruption. Record the
   provenance and any unavailable or mismatched verification separately,
   and handle unresolved integrity cases under A-11's preregistered,
   label-blind policy; decoder success is not a substitute. No retrieval
   or real media review is authorized by this preparation PR.
   Bind actual reviews and frozen fold receipts to digests. Do not equate
   a Haar detection with speaker identity or a lack of captions.
4. Independently validate the streaming implementation; implement and
   preflight the complete D-11 evaluation entry point, including alternate
   component IDs, frozen fold indices and 200 fixed noise matrices, on
   synthetic inputs. Fail closed if counts/control/support or any
   preregistration gate are unmet; no retuning based on the test labels.
5. The real endpoint is the RLT judicial proxy, not factual statement
   truth or intent. No private inputs, per-clip outputs or identifiers
   in GitHub. Keep case components and report attrition even if no
   eligible run is possible.

Neither actual D-11 fitting nor scoring was performed.
