# External corpus metadata screening (#3 / EVAL-03)

The current screen identifies candidate cohorts; **no external real cases are admitted to confirmatory evaluation**. No recordings were downloaded or copied to GitHub. All POLLY rows remain quarantined, including rows without exact overlap candidates. Use authorized local research tables only; do not publish raw metadata or transcripts. The script outputs only aggregates and input hashes. To reproduce using your authorized private files:

```sh
python -m veritaslab.external_corpus_screen --table /path/to/private/dataset.csv \
  --transcripts /path/to/private/Transcripts.zip --repo-root . > /tmp/polly-screen.json
diff experiments/eval03/external-screen/polly-screen.json /tmp/polly-screen.json
```

- **POLLY** ([author dataset](https://www.mbolonkin.info/research/polly/), [README](https://www.mbolonkin.info/research/polly/dataset/README.txt)): obtained metadata table has 148 records and 76 speakers, different from published 146/73; 73/75 false + 1/73 true verification URL fields populated, 147 valid time spans and one malformed. 148 automated transcript filename associations with 21 extras, 68 MTurk associations. 72 paired speakers, 59 paired on same canonical video source. No exact normalized speaker/source-pointer/text fingerprint candidate overlaps with v3.1, but aliases, translations, related events and paraphrase leakage remain possible. No independent full question-answer, fact evidence audit or media alignment. Rights restricted to research terms. No candidate eligible. See `polly-screen.json`.
- **DECEPTIcON** ([paper](https://doi.org/10.1109/TAFFC.2025.3591205)): 202 statements/100 figures, PolitiFact six editorial categories. Authors indicated linked metadata would be released, but public manifest not found. No imported records; independent statement-level verification and event deduplication required.
- **QEvasion** ([dataset project](https://github.com/konstantinosftw/Question-Evasion)): question-evasion/clarity labels only, not factuality.
- **Real-life Trial** ([author project](https://lit.eecs.umich.edu/deceptiondetection/)): 121 clips, much of label provenance case-outcome proxy. Exclude from claim-level scoring until specific statements independently verified. Consider separate transfer cohort #36.
- **MU3D** #30 requires owner-signed access; no authorized recordings received. Instructed truth/falsehood and emotional valence are not independently verified claim factuality.
- **Box of Lies** #31 metadata-only archive has 25 EAF/68 round descriptions, independent object adjudication and alignment unverified. Keep game dialogue endpoint separate.
- **Scripted scenes** #32 may support reviewed movement observations with separate narrative labels. No claim-accuracy evaluation of acted dialogue.
- **Holmes** retrospective WSJ/CNBC tests known a priori, not confirmatory cases; no model selection against the known target exchanges.
