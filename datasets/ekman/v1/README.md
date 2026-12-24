# EKMAN-01: hypothesis catalog v1.0.0

This version inventories **48 numbered episodes** and reviews seven author-attributed episode commentaries, with one attempted retrieval unavailable and 40 episodes not reviewed. It is a representative first-pass catalog, **not a complete survey of the television series**, and not a source of veracity, intent, or emotion ground truth. No footage, full transcripts, training materials, images or proprietary FACS manual are included. No model was trained and no lie-detection performance was measured.

## Sources and coverage

Reviewed 2026-12-24: the [Paul Ekman Group project page](https://www.paulekman.com/projects/lie-to-me/) (indexed description confirming his consultant role; direct retrieval unsuccessful), the [commentary index](https://lietome.com/the-science-of-lie-to-me/), the three season guides linked in `catalog.json`, and seven numbered pages cited at the record level. The Season 1 guide lists only 12 episode titles; it is not proof of page availability for the full series. The 48-number scope is 13/22/13. Review comprised commentary text, never viewing scenes; no exact screen timestamps or first-party validated movement labels are claimed. For the one unavailable page and all unreviewed episodes see `coverage.json`. Review status does not imply comprehensive extraction of every topic discussed by the author. All cue descriptions and source summaries are original paraphrases; locators refer to commentary headings, not dialogue.

| Status | Count |
|---|---:|
| Reviewed episode commentary | 7 |
| Retrieval attempted, unavailable | 1 |
| Not reviewed | 40 |
| Stable technique IDs | 14 |
| Exploratory | 11 |
| Excluded from prediction | 3 |
| Independently validated deception rules | 0 |

Deduplication is by measurable cue or inference restriction, not episode mention. For example, fleeting movements discussed in S01E01/S01E02 are `EK-MICRO`; absence of expression in S01E02/S02E17 belongs to one explicitly excluded record (`EK-LOW-EXPRESSION`), not two rules. `EK-GAZE` explicitly rejects the standalone eye-aversion myth; its only proposed measurement is a within-speaker comparison with confound controls. `EK-CAUSE-TARGET` prevents guessing what caused affect. Where the source itself disputes the dramatic reading, the scripted claim and correction are separated. Even exploratory rows are **not** authorized truth heuristics; the next evidence-matrix task (#29) evaluates movement, emotion and veracity separately. Excluded rows can support measurement-quality or negative controls, never an inferred truth/intent label. Research measures must be reviewed independently before scoring.

## Schema and reproducibility

`catalog.json` contains `schema_version` (integer), `catalog_version` (major 1), `review_date`, the source-scope audit, complete numbered `episodes` inventory, and sorted `techniques`. Each technique has a stable `technique_id`, measurable `observable_cue`, `proposed_interpretation` (attributed conjecture or explicit restriction), `alternative_explanations` (at least two), `measurable_features` (candidate measurements, not validated AU mappings), `disposition`, `evidence_gap`, and `sources`. Every source record provides `episode_id`, canonical URL, heading locator, `attribution` and a paraphrased `summary`.

- `ekman_commentary`: attributable to the retrieved commentary, no independent validation implied.
- `scripted_dramatization`: dramatic inference discussed in the commentary, not verified footage.
- `project_hypothesis`: a candidate operationalization proposed by this project, not attributable to Ekman.

IDs must remain stable when further episodes are reviewed; merge repeated mentions into the same row. The schema validator enforces structural/provenance consistency, not scientific truth, the semantic accuracy of human paraphrases, or availability of URLs in future. Search performs case-insensitive token matching plus exact episode/attribution/disposition filters; the output retains full records. No remote access is needed for verification.

```sh
python -m veritaslab.ekman_catalog validate
python -m veritaslab.ekman_catalog coverage > /tmp/ekman-coverage.json
diff datasets/ekman/v1/coverage.json /tmp/ekman-coverage.json
python -m veritaslab.ekman_catalog search 'head speech' --episode S01E01
python -m veritaslab.ekman_catalog search --disposition excluded
python -m unittest discover -s tests -p test_ekman_catalog.py -v
```

Missing dependencies for empirical assessment: independent reviewed samples and physical timestamps, authorization to use any third-party media, scientific evidence matrix (#29), and preregistered endpoint-specific comparisons. Do not mark the catalog's hypotheses as confirmed by tests of this schema.
