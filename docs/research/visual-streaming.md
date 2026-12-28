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
- All decoded pixel hashes contribute to sequence identity and the pixel
  overlap diagnostic, including frames outside the selected 5 Hz slots.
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
nonzero-start variable-rate stream with a deliberate time gap. Additional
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
   requires new tests before the real run.
3. Freeze a label-blind manifest (all 121 source files and groups,
   derivative relationships, exact hashes, approved duration and frame
   review plan) with independent reviewed selected-slot target/overlay masks.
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
