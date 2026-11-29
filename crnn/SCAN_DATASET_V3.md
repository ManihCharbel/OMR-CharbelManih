# Scan-derived Arabic dataset V3 — 2026-11-17

This release creates **new labelled score pairs**, not just noisy or resized
versions of the old training images. It reads the raw scans in
`/home/charbelmanih/Documents/Dataset`, verifies their recorded SHA256 hashes,
deskews page crops, extracts staffs and runs the independent CRNN to save drafts.
No SMT model or SMT weights were used for recognition. Existing model-free
MuseScore/cropping utilities were reused.

The unverified drafts seed deliberately authored 24-note exercises. Fractional
pitches are planted explicitly (-11/25 slash-flat, +1/2 quarter-sharp), with varied
keys, 3/4, 6/8, 10/16 and 15/16 meters, 32nd notes, dotted rhythms, complete bars,
rest padding and repeated pitches with carried accidentals. The authoring rule
is fixed and identical for training and reserved-source test pages.

These are **new synthetic exercises**, not corrected or certified transcriptions
of the source book. The authored MusicXML defines their reference labels.

## Source assignment and actual new data

| Cohort | Source pages | Raw staff drafts | New pairs | Notes | Microtones |
| --- | --- | ---: | ---: | ---: | ---: |
| New training | 036_right, 038_right, 041_left, 043_left, 053_left, 054_left, 056_right, 068_left | 16 | 64 | 1,536 | 256 |
| Reserved synthetic test | 059_left, 062_right | 4 | 16 | 384 | 64 |

All training source pages belonged to the legacy training source groups and were
excluded from legacy validation/test groups. The two reserved test spreads were
absent from **all** earlier train/validation/test source groups. A prose-only
candidate page was discarded during geometry setup, before predictions or test
scoring. Final assignments are saved in `source_assignment.json`.

Every relative and variant from a source spread inherits its split. Reserved
pairs live in a separate directory and never enter the active training manifest.
Source spread IDs, raw scan SHA256, exact image/XML/event duplicates and high
image-similarity flags were checked across the new test and every active example.
All checkable guards passed. Source isolation does not prove piece isolation:
compositions can continue on different pages, and piece identities remain unknown.

## Quality checks and review

Each authored XML is imported once into MuseScore 4.7.7 and exported as PNG, SVG
and reference XML. The checks require exact rational pitched events to survive
import/re-export, complete measure timing, one staff/page, correct fractional
accidental names where explicit, and exact CRNN target encode/decode roundtrip.
Entire ink bounds are retained, including ledger lines, stems and signs.

All 80 examples passed. I visually inspected every score against its event table
on 20 four-example review sheets. Four scores with wide justified engraving were
also inspected in full-resolution sections. Their complete, legible original
images remain unchanged. `visual_review.json` records image/reference hashes and
review decisions. This is assistant/AI review, not independent human certification.

Source raw scans are unchanged. Setup failures and numerical/review records are
retained; no failed or unreviewed pair was admitted.

## Local locations

- `datasets/arabic_scan_expansion_v3/`: all 20 raw staff crops, CRNN inputs and
  predictions, original-file hashes, authored edits, 80 renderings and reviews.
- `datasets/arabic_expansion_v3/paired_dataset/`: active combined corpus,
  **154 train / 8 validation / 10 legacy test**, 172 pairs total. Training has
  3,266 notes and 718 microtones, versus 1,730 and 462 before this release.
- `datasets/arabic_scan_holdout_v1/paired_dataset/test/`: separate **16-pair**
  reserved-source synthetic test, with 384 notes and 64 microtones (32 per alteration).
- `datasets/crnn_v3_preprocessing/` and `crnn_holdout_v1_preprocessing/`: native
  CRNN image views. These are caches of existing pairs, not more labelled examples.
- `datasets/arabic_expansion_v3/leakage_audit.json` and
  `datasets/arabic_scan_holdout_v1/source_isolation_audit.json`: separation evidence.

The previous V1/V2 corpora, archives, references and model runs remain unchanged.
The new active 172-pair dataset contains the same old 108 pairs plus 64 new ones.
Together with the separate new test there are 188 unique pairs: 44 legacy,
128 synthetic training and 16 synthetic test. Do not add cohort/release/cache
sizes together as if they were different examples.

## Training protocol

`crnn/runs/new_scan_training_protocol_006.json` was written before the new test
baseline and before training. Continue from `augmented_arabic_005/pilot/best.pt`
for 20,000 full-data updates at 3e-5 (CNN 6e-6), seed 41, with train-only image
variation and threefold replay of original legacy microtone staffs. New output
classes, if needed, come from training labels only; old class IDs and blank ID
are preserved.

Selection uses the existing eight validation staffs: Arabic pitch recall first,
then complete-note F1 and lower NER, requiring F1 at least parent minus 0.03.
The parent remains candidate zero. The fresh synthetic test is scored before
training and again only after validation selection; it never sets vocabulary,
hyperparameters, stopping or checkpoint choice. The fixed 10-example legacy test
is reported separately and remains exploratory because it has been reused.

The run and raw before/after results are in `crnn/runs/new_scan_data_006/`.
The selected checkpoint is under its `pilot/` folder; report exact measured
results from metadata rather than interpreting synthetic training accuracy as
held-out accuracy. Original-book transcription accuracy is still unmeasured.

## Completed run and measured results

The run completed all **20,000** full-data updates. Validation chose update
**16,000**, with exact Arabic pitch recall **1/8** (parent 0/8), complete-note F1
0.78378 (parent 0.80109, above the declared 0.77109 floor). Source snapshots,
parent checkpoint, inherited pairs and preprocessing arrays were verified.
The unchanged 2,858-class vocabulary represented all new training targets;
no output class was added from the new test. Reload reproduced validation exactly.

| Test set and metric | Before new-data training | Selected model afterward |
| --- | ---: | ---: |
| Legacy test: complete notes | 188/248 (75.8%) | 191/248 (77.0%) |
| Legacy test: Arabic pitch | 2/12 (16.7%) | 2/12 (16.7%) |
| Legacy test: Arabic pitch and duration | 1/12 | 2/12 |
| New source synthetic test: complete notes | 79/384 (20.6%) | 127/384 (33.1%) |
| New source synthetic test: Arabic pitch | 2/64 (3.1%) | 4/64 (6.3%) |
| New source synthetic test: Arabic pitch and duration | 1/64 | 2/64 |

On the new test, each fractional alteration improved from 1/32 to 2/32 pitches.
On the legacy test, slash-flat fell from 1/8 to 0/8 and quarter-sharp rose from
1/4 to 2/4. Therefore the unchanged legacy Arabic total hides different errors.
Neither result establishes reliable Arabic recognition.

The new test is difficult even for ordinary notes: it includes dense rhythms,
implicit accidental repeats and many low ledger-line pitches in treble clef.
A measured diagnostic slice finds only 26/145 complete octave-3 events after
training, compared with 12/145 before. This locates a substantial error group;
it does not isolate a causal explanation. See `fresh_diagnostics.json`.

The selected model recognizes 527/683 synthetic **training** microtones (77.2%).
This is not held-out accuracy. The separate test improved modestly but remains
poor, despite all rendered labels being exact and all source checks passing.
Source-book transcription still requires independent annotation before any
raw-scan accuracy claim is possible.

The new test was scored once before training and once after selection. The fixed
training protocol was not changed after inspecting those new test scores. It is
now a used evaluation set; future experiments must not present it as untouched.

Selected checkpoint: `crnn/runs/new_scan_data_006/pilot/best.pt`. Both the parent
and previous experiments remain intact. `before_after.csv`, `metadata.json`,
`verification.json` and raw per-case alignments accompany it. All 34 selected
validation/legacy/new-test predictions, plus all 16 new-test baseline predictions,
have MusicXML exports checked for exact pitched-event roundtrip.

The ready local package is `datasets/arabic_scan_release_v3.zip` (25,096,449 bytes),
SHA256 `a7a1120a58c19c105201d5c12fce85b61b44248ec083c8e45892b20894dd30db`.
It includes the active pairs, reserved synthetic test and full new-cohort
provenance/reviews. Previous provenance archives remain available separately.
All artifacts remain local; datasets are outside model folders.

Twelve CRNN/data-creation contract tests passed. The generator and trainer preserve
rational pitches and complete bars, protect source files and source assignments,
and retain the existing output vocabulary. All before/after test images and
references have matching hashes. No extra augmentation views are counted as new
labelled examples.
