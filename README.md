# Arabic music OMR comparison lab

Five optical music recognition (OMR) systems were evaluated before and after
adaptation to Arabic accidentals on a common benchmark. The adapted **NotA**
detector led the V4 test with **98.76% exact pitch-and-duration recall** and
**98.65% exact Arabic pitch recall**. SMT led the four sequence models at
**93.36%** and **85.79%**, respectively. These results measure rendered,
monophonic treble staves. Accuracy on the original book scans is unmeasured.

**Publication scope:** This repository contains the project documentation, code, aggregate results, and a small gallery. Dataset pairs, full per-example exports, model weights, and archives are stored in the local research workspace.

**V4 notation examples:** [Twenty generated staves and MusicXML references](examples/v4-notation/) illustrate the accidental mix reported for the lab copy. Across these examples, 6% of notes carry a printed natural sign.

**Handoff:** Start with the [experiment decisions](#experiment-decisions-and-handoff)
for the rationale, rejected runs, and open questions. Use
[EXPERIMENT_MEMORY.json](EXPERIMENT_MEMORY.json) as the machine-readable index
and the run metadata linked below as the source of numerical results.

- [Three training phases and results](#three-training-phases-on-the-same-arabic-book-v4-test)
- [Dataset construction and split](#ready-dataset-arabic-book-v4-2026-11-20)
- [Decisions by model and rejected approaches](#experiment-decisions-and-handoff)
- [Annotated before-and-after gallery](#annotated-before-and-after-gallery)
- [Exact training commands and artifacts](#reproduce-the-v4-runs)
- [Run-by-run and operational reference](#full-project-reference-for-the-next-agent)

## Three training phases on the same Arabic Book V4 test

1. **Phase 1 — Released checkpoint.** Run the original upstream weights
   before any local fine-tuning.
2. **Phase 2 — After small-dataset training.** Use the selected checkpoint from
   the earlier local Arabic experiments on V2 or V3, before the large V4 run.
   The run metadata calls this the `parent`. SMT used V2, while CRNN and Zeus
   used V3. Page-omr and NotA skipped this phase and started V4 training
   directly from their released checkpoints.
3. **Phase 3 — After large-dataset training.** Use the validation-selected
   checkpoint from the V4 run.

Every score in the main comparison below uses the same **702 V4 test staves**,
**15,748 reference pitched notes**, and **2,520 reference fractional notes**,
regardless of which dataset was used to train the checkpoint. The
[historical results](#historical-model-results-on-the-small-dataset) show
what Phases 1 and 2 scored on their original 10-staff legacy test.

Each score is pooled over aligned notes. A complete
note requires the exact diatonic step, octave, alteration, and duration. Arabic
pitch recall measures the exact pitch among references with fractional
alterations. Arabic precision uses predicted fractional notes as its denominator.
See the alignment and handling of substitutions, insertions, and deletions in
[the shared evaluator](common/evaluate_notes.py).

| Model | Phase 1: Released — complete / Arabic pitch | Phase 2: After small dataset — complete / Arabic pitch | Phase 3: V4 complete | Phase 3: V4 Arabic pitch | Phase 3: V4 Arabic complete | Phase 3: V4 Arabic precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NotA | 8.41%* / 0% | Skipped | 15,553/15,748 (98.76%) | 2,486/2,520 (98.65%) | 97.98% | 99.68% |
| SMT | 2.52% / 0% | 32.58% / 27.30% | 14,703/15,748 (93.36%) | 2,162/2,520 (85.79%) | 85.71% | 94.49% |
| Zeus | 61.08% / 0% | 63.50% / 85.75% | 14,244/15,748 (90.45%) | 2,127/2,520 (84.40%) | 82.78% | 72.89% |
| page-omr | 1.66% / 0% | Skipped | 13,462/15,748 (85.48%) | 1,993/2,520 (79.09%) | 76.94% | 78.07% |
| PrIMuS CRNN | 19.40% / 0% | 36.82% / 21.15% | 12,960/15,748 (82.30%) | 835/2,520 (33.13%) | 31.79% | 63.55% |

\* Native NotA provides filled/open noteheads and three ordinary accidental
classes. The 8.41% rhythm proxy assigns quarter/half durations to those heads.
Its native pitch-only recall was 83.05%, and adapted pitch-only recall was
99.35%. Native NotA localized 2,509 of 2,520 Arabic signs but recovered zero
exact fractional pitches. The adapted detector classified 2,499 signs correctly
before staff pitch and note association. Exact Arabic pitch by sign was
1,252/1,260 for slash-flat and 1,234/1,260 for quarter-sharp.

### What each model learns

| Model | Image to notes | V4 adaptation |
| --- | --- | --- |
| NotA | YOLO11n detects boxes for noteheads and accidentals. A local reader derives pitch from staff geometry and links signs to notes to their right. | Five accidental classes and nine duration classes. MuseScore SVG locations supplied extra supervision. |
| SMT | ConvNeXt image features feed an autoregressive Transformer that emits AR-KERN tokens. | Freeze the image encoder and adapt the decoder from the previous Arabic checkpoint. |
| Zeus | A residual CNN and bidirectional LSTM encode the staff. An LSTM with content attention emits visual LMX tokens. | Tune encoder and decoder from the previous Arabic checkpoint with batch-normalization statistics fixed. |
| page-omr | DINOv2 patch features feed an autoregressive Transformer using BPE and exact Arabic AR-KERN events. | Freeze the image encoder and adapt the decoder from the published checkpoint. |
| PrIMuS CRNN | A CNN reads image columns and a bidirectional LSTM predicts a sequence via CTC. | Tune all trainable weights with batch-normalization statistics fixed and add fractional-pitch classes. |

NotA predicts pitched events for one treble staff. Barline, rest, key signature,
tie, polyphonic, and full MusicXML assembly are outside its output. All five
systems use different pretraining and objectives, and NotA also has box
supervision. The comparison therefore measures complete systems under this
benchmark protocol. The lower native SMT result includes 631 failed decodes on
this corpus under the fixed decoder and token-limit settings. Zeus gained
26.95 percentage points in complete-note recall over its parent, and Arabic
pitch precision rose from 41.87% to 72.89% while Arabic recall decreased from
85.75% to 84.40%. CRNN's complete-note gains were much larger than its Arabic
pitch gains. The old rare-class runs show a similar sensitivity to test format.

### Training and checkpoint selection

Each completed run made five passes. The four sequence runs used all 3,559
training staves per pass. NotA used 14,081 overlapping training tiles derived
from those staves and 4,217 validation tiles derived from the fixed validation
split. All models selected checkpoints using the 1,065 validation staves. For
the sequence models, decoded complete-note F1 was the primary criterion, with
Arabic complete-note recall and Arabic precision as tie-breakers. NotA selected
its detection confidence on validation as well (0.18). Test scoring followed
selection. The test set has since been reused for model comparison.

| Model | Updates in completed run | Updates in selected V4 checkpoint | Selected epoch | Recorded training time |
| --- | ---: | ---: | ---: | ---: |
| SMT | 2,250 | 2,250 | 5 | 330 s |
| CRNN | 1,555 | 1,555 | 5 | 172 s |
| Zeus | 1,145 | 1,145 | 5 | 341 s |
| page-omr | 1,485 | 891 | 3 | 156 s |
| NotA | 1,470 | 1,470 | 5 | 104 s |

The page-omr checkpoint omits the last two epochs. NotA also had an earlier,
discarded attempt that ran 294 batches before a Pandas checkpoint-save error.
The completed run restarted from native weights. Separate unsuccessful setup
runs for the four sequence models stopped before training updates. Training
times are recorded per run and exclude earlier checkpoint training, dataset
construction, and separate evaluation or publication work.

For the 148-staff subset from spreads 52 and 78, selected complete/Arabic pitch
recall was 99.49%/98.61% for NotA, 93.58%/84.13% for SMT, 93.13%/83.33% for
Zeus, 88.67%/82.94% for page-omr, and 83.67%/35.32% for CRNN. These spreads are
outside the older SMT/CRNN/Zeus benchmark anchors. The original page-omr
pilot had run inference on a crop from spread 78, and spread 52 neighbors an
older train anchor at spread 53.

- [Four sequence models, full baseline and test tables](BOOK_V4_TRAINING_REPORT.md)
- [NotA native glyph analysis and adapted results](NOTA_V4_REPORT.md)
- [Comparison CSV](artifacts/book_v4_training/comparison.csv), [alteration breakdown](artifacts/book_v4_training/alteration_breakdown.csv), [historical scores](artifacts/book_v4_training/historical_selected_scores.json)
- [SMT run](smt/runs/book_v4_002/metadata.json), [CRNN run](crnn/runs/book_v4_002/metadata.json), [Zeus run](zeus/runs/book_v4_002/metadata.json), [page-omr run](artifacts/page_omr/runs/book_v4_002/metadata.json), [NotA run](nota/runs/book_v4_001/metadata.json)
- [Experiment memory and provenance](EXPERIMENT_MEMORY.json)

## Ready dataset: Arabic Book V4 (2026-11-20)

Use **`datasets/arabic_book_v4/paired_dataset/`** for V4 training. Dataset
paths are shared across model folders. Historical V2/V3 results are given
below. The complete V4 baseline tables are in the [V4 training report](BOOK_V4_TRAINING_REPORT.md).
The fifth approach is documented in the [NotA V4 report](NOTA_V4_REPORT.md).

All **92 original files** in `Documents/Dataset` were inventoried and hashed:
183 page regions, including **173 music-bearing regions** and ten non-score
regions (covers, prose, portraits, contents, diagrams or blank). Extraction and
recovery produced **1,869 staff crops**. Every crop now has an authored synthetic
exercise. There are **8,808 generated pairs**, of which four exact duplicates
were removed, leaving **8,804 validated PNG–MusicXML pairs**. These comprise
8,612 source-derived authored pairs and 192 separately regenerated revisions of
the 188 earlier examples. Windows and variants are related examples, not 8,804
independent pieces. All older references and raw scans retain their hashes.

| Ready split | Pairs | Pitched notes | Fractional notes | Source spreads | Source families |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 3,559 | 79,609 | 12,568 | 36 | 34 |
| Validation | 1,065 | 24,303 | 3,750 | 11 | 9 |
| Test | 702 | 15,748 | 2,520 | 7 | 7 |
| Total | 5,326 | 119,660 | 18,838 | 54 | 50 |

The other **3,478 validated pairs** remain in `validated_candidates/` and are
listed in `split_quarantine.json`. Do not concatenate that folder, old releases,
or excluded sources into training: they contain relatives of evaluation data.
The candidate folder's original split directories are provenance, not approved
training partitions. Only `paired_dataset/` has the final frozen split.

Source families join entire scan spreads with shared 16-element diatonic pitch
or transposition-invariant interval fingerprints. Historical split anchors are
preserved; a conflicting historical train/test family (spreads 56 and 62) is
quarantined. Whole neighboring spreads form guard bands between splits, and
exclusions propagate to every member of a family. The final audit finds zero
cross-split source-family, spread, raw-file, parent, exact PNG/XML/event or
16-element fingerprint overlap, and no adjacent cross-split spreads. An extra
whole-melody similarity screen and notation-image screen found no flags at their
recorded thresholds. This is substantially stricter than random image splitting;
it does not certify musicological piece identities or unknown pretraining overlap.

New staff-derived exercises have four variants and four meters (4/4, 3/4, 6/8,
10/16), ordinary notes, dotted/short rhythms and complete triplet groups. Every
accepted image includes both **slash-flat −11/25** and **quarter-sharp +1/2**.
Every pitched note carries an explicit accidental, including natural cancellations.
This addresses the earlier hidden-cancellation ambiguity without rewriting the
old test references. Automatic checks passed for every accepted pair: authored
and rendered pitch/duration agreement, full measures, glyph-based LMX roundtrip,
rendered accidental shapes/counts, a single staff, and unclipped image bounds.
AI visual review covered **208 sampled pairs across all 173 music-bearing regions**,
including every difficult segmented recovery; it did not certify every image.

**These are authored synthetic scores, not verified transcriptions of the book.**
Zeus drafts supply pitch seeds; durations and unsupported alterations are explicitly
normalized and fractional signs deliberately inserted. Eleven failed whole-staff
drafts were retried as non-overlapping half-staff images; two retain partial-tile
coverage, recorded in provenance. Every new rendered image has its own checked
MusicXML truth. The V4 results above measure recognition of those rendered
scores. All examples contain fractional signs, explicit ordinary
accidentals, and one rendering style, so real-scan generalization still needs testing.

Training inputs are ready under `training_export/`: separate train/validation/test
JSONL files, visual LMX targets, a **62-token vocabulary fitted on train only**
(no unknown validation/test tokens), and **5,326 native Zeus image caches**.
Paths in those exports are relative to the V4 dataset root. Token IDs differ from
old checkpoints; remap output/embedding rows by token strings when adapting a
saved model. Existing historical training scripts still target their old corpora.
A minimal loader keeps test locked unless explicitly opened for final evaluation:

```bash
.venv-smt/bin/python scripts/book_loader_v4.py --split train
.venv-smt/bin/python scripts/book_loader_v4.py --split validation
# Only for final evaluation after model selection:
.venv-smt/bin/python scripts/book_loader_v4.py --split test --allow-test
```

Six generator/loader contract tests pass. The original workspace can recheck
the complete ready release with `.venv-smt/bin/python scripts/book_reports_v4.py verify`.
In a fresh checkout, regenerate the native Zeus arrays with
`python scripts/book_training_export_v4.py cache` in the Zeus native runtime
before using the loader. Dataset counts, source-by-source coverage and
provenance are saved in:

- Ready manifest (local: `datasets/arabic_book_v4/paired_dataset/manifest.json`)
- Source coverage CSV (local: `datasets/arabic_book_v4/source_coverage.csv`)
- [Strict split audit](artifacts/book_v4_training/dataset_audits/strict_leakage_audit.json)
- [Near-overlap screen](artifacts/book_v4_training/dataset_audits/near_overlap_audit.json)
- [Release verification](artifacts/book_v4_training/dataset_audits/release_verification.json)
- Visual sample record (local: `datasets/arabic_book_v4/visual_review/manifest.json`)

The frozen release manifest SHA-256 is
`3776ce95385af5a0f741589bf323166e26934960e144fc46acda58a210f0478c`.
The strict audit covers 54 ready spreads in 50 source families. It checked raw
file, parent seed, exact PNG, XML, and event hashes, as well as source-family,
neighboring-spread, and fingerprint boundaries. The extra near-overlap screen
checked 2,944 candidate melody pairs at similarity 0.92 and screened 1,241
parent images at similarity 0.985. Earlier glyph-based inspection identified
21 ambiguous fractional accidental carry cases in historical references.
Zeus excluded 16 old training examples from its visual-format run. The original
evaluation references remain preserved. [Historical disagreement evidence](zeus/runs/visual_semantic_disagreements.json)

## Experiment decisions and handoff

### Why the task and labels look this way

1. **Separate recognition of the original scans from recognition of rendered
   exercises.** The book scans lacked verified event labels. The early Oemer
   and page-omr pilots illustrated the risk of treating parseable model output
   as truth. A renderer faithfully drawing an incorrect predicted pitch creates
   a consistent image and XML pair while hiding that original scan error.
   The production data uses model output as a melody seed, then deliberately
   authors and renders a new score. [Archived source pilots](PAGE_OMR_HISTORY.md)
2. **Use a single staff crop to hold the reading task constant.** The input
   to V4 is a complete rendered row of music. The encoder sees the row and its
   symbols. MusicXML supplies labels and scoring references. The original
   scan, a close-up around one glyph, and the rendered model input are distinct
   artifacts. SMT normally normalizes staff spacing and pads to a 256-pixel
   canvas. CRNN preserves aspect ratio at height 128, Zeus uses its native
   height-96 transform, and page-omr uses a 672 × 112 canvas. NotA uses
   overlapping tiles to preserve symbol scale. Model-specific preprocessing
   is part of the comparison. [Sequence trainer](scripts/train_book_v4.py),
   [page-omr adapter](scripts/page_omr_book_v4.py), [NotA data adapter](nota/data.py)
3. **Check output capability before trying more training.** We kept the written
   note letter, octave, rational alteration and duration. In this corpus a
   slash-flat means −11/25 semitone and a quarter-sharp means +1/2 semitone.
   Several native vocabularies and the NotA class list lack these outputs.
   The baseline's zero exact Arabic recall cannot establish what the visual
   features already distinguish. For example, native NotA localized 2,509
   of 2,520 Arabic glyphs but had no correct fractional class for them.
   New output entries were tied to fixed reserves or training labels.
   [SMT encoding](smt/arabic_encoding.py), [NotA report](NOTA_V4_REPORT.md)
4. **Make effective pitch visible.** The Zeus audit exposed 21 historical
   examples where the visual carry of a fractional accidental disagreed with
   stored pitch. Sixteen were training examples. MuseScore import/export and
   consistent XML alone had missed that ambiguity. V4 writes accidentals
   explicitly, including natural cancellations, then checks both the authored
   events and rendered glyphs. This makes the reference easier to verify and
   favors systems that read visible signs locally. [Disagreement evidence](zeus/runs/visual_semantic_disagreements.json)
5. **Assign the split by source before training.** Derivatives of a staff,
   related source families and adjacent spreads can leak information even
   when PNGs differ. Group the full spread and known melodic relatives, keep
   the existing anchors, quarantine conflicts, and preserve the test set.
   The split audits support separation under the recorded checks. Complete
   composition identities and upstream pretraining exposure remain unknown.
   Source-family plan (local: `datasets/arabic_book_v4/source_family_split.json`),
   [strict audit](artifacts/book_v4_training/dataset_audits/strict_leakage_audit.json)

### SMT: diagnose the decoder and then extend it

- The native grandstaff checkpoint expected piano systems. On the original
  legacy test it emitted extra notes, often from its bass spine. The legacy
  CPU check returned 180/248 complete notes and 0/12 exact Arabic pitches.
  A separate retrospective header check found 9/10 ordinary keys and only
  1/9 exact written meters. Spacing and vertical placement also affected
  predictions in validation probes. These are different failure modes:
  staff layout, input geometry, notation vocabulary, and errors inside the
  melody. [Legacy baseline settings](smt/runs/fresh_baseline/run_metadata.json),
  [legacy header check](smt/transfer/OMR-CharbelManih/reports/diagnosis/header_analysis.json)
- The initial adaptation preserved old token IDs and initialized new Arabic
  rows from related natural-note embeddings and output weights where possible.
  An early CPU pilot got 114/248 complete legacy test notes and 0/12 Arabic
  pitches. The CPU pilot and subsequent GPU pilot used related-row
  initialization. The GPU pilot changed the training budget, learning rate,
  fractional weighting, and validation selection. It recovered 184/248 and
  3/12, selecting 1,200 of 1,500 updates. These runs verify that the decoder
  can learn the new representation. They do not isolate the contribution of
  each training change. [CPU pilot](smt/runs/cpu_pilot_001/metadata.json),
  [GPU pilot](smt/runs/gpu_pilot_001/metadata.json)
- The overall-focused continuation selected 1,000 of 6,000 updates and
  achieved 200/248 complete notes with 2/12 Arabic pitches. Later V1 and V2
  expansions added train-only rendered variants. They used Arabic-first
  validation selection under an overall F1 floor and retained both earlier
  checkpoints. V2 selected 7,500 of 8,000 updates and arrived at 191/248
  complete notes, 8/12 Arabic pitches and 7/12 complete Arabic events. Its
  Arabic precision was only 8/24, so scoring recall alone would overstate
  how reliably it used fractional signs. [Overall continuation](smt/runs/gpu_continuation_001/metadata.json),
  [V1 run](smt/runs/gpu_arabic_expansion_001/metadata.json),
  [V2 run](smt/runs/gpu_arabic_expansion_002/metadata.json), [dataset lineage](smt/DATASETS.md)
- For V4 the working hypothesis was that pretrained ConvNeXt features could
  support the new notation with decoder adaptation. We kept ConvNeXt frozen
  and updated all trainable decoder weights, including the embeddings and
  output head. Saved weight checks show an identical sampled encoder tensor
  and a changed decoder output tensor. The run confirms this setup works on
  V4. There is no matched V4 encoder-unfreezing experiment. The native V4
  score is sensitive to the decode cap and the layout mismatch.
  [Training code](scripts/train_book_v4.py), [weight checks](artifacts/book_v4_training/weight_checks.json)

### CRNN: vocabulary support was necessary and generalization remained hard

- We ran the released TensorFlow graph before converting it for training.
  The conversion reproduced the recorded native predictions. The new CTC
  classes preserve the old IDs and blank ID. The first adaptation held the
  CNN fixed and trained the recurrent recognizer and classifier. Test
  complete recall rose from 152/248 to 189/248, with 1/12 Arabic pitches
  recognized after adaptation. [Native metadata](crnn/runs/native_baseline_001/metadata.json),
  [first adaptation](crnn/runs/arabic_adaptation_002/metadata.json)
- The first replay and visual-adaptation attempts ran 6,000 and 3,000
  updates respectively, and both kept their starting checkpoint. A later
  continuation added image variation. The V3 round added 64 training
  pairs and held 16 new-source synthetic pairs apart. The longer 40,000
  update continuation still kept its starting checkpoint. The separate
  30,000-update rare-class arm selected update 22,250. Legacy Arabic pitch
  improved from 2/12 to 3/12, while the synthetic holdout dropped from
  4/64 to 3/64. Keep these negative and mixed results when explaining the
  choice to use more data and different supervision. [Replay](crnn/runs/arabic_replay_003/metadata.json),
  [visual adaptation](crnn/runs/visual_adaptation_004/metadata.json),
  [V3](crnn/SCAN_DATASET_V3.md), [continuation and sampler](crnn/EXTENDED_TRAINING_007_008.md)
- Validation diagnostics often found the right letter and octave with the
  wrong accidental. The joint pitch–alteration–duration classes were sparse
  even when the correct class existed in training. That motivates a separate
  accidental prediction task or glyph supervision. It does not establish
  CTC as the sole cause. V4 updated the CNN and recurrent recognizer, keeping
  batch-normalization running statistics fixed. V4 still had the weakest
  Arabic recall among the selected systems. [Error diagnosis](crnn/runs/generalization_diagnosis_007.json),
  [V4 metadata](crnn/runs/book_v4_002/metadata.json)

### Zeus: preserve visual notation where it agrees with effective pitch

- Zeus predicts Linear MusicXML with reusable pitch, duration and accidental
  tokens. We verified the native TensorFlow baseline and the conversion to
  PyTorch before adapting it. The native vocabulary had no exact Arabic
  signs. An exact semantic suffix made the inherited reference pitch
  representable, including cases where the glyph on the image remained
  ambiguous. The two semantic-target runs each attempted 8,000 updates
  and validation selected their available native candidate.
- The third approach retained the visual LMX grammar and removed the 16
  ambiguous train examples from that training view only. Validation selected
  5,500 of 6,000 updates from native weights. It recovered 11/12 Arabic
  pitches on the legacy test and 54/64 on the synthetic test. Arabic pitch
  precision was only 11/24 and 54/115 respectively. Preserve the false-positive
  evidence. The target format, training subset and optimization setup varied
  together, leaving their separate effects unresolved. [Zeus experimental report](zeus/README.md),
  [semantic arm](zeus/runs/arabic_adaptation_002/metadata.json),
  [continued semantic arm](zeus/runs/visual_adaptation_003/metadata.json),
  [selected visual arm](zeus/runs/visual_targets_004/metadata.json)
- V4 warm-started from the visual-target checkpoint and tuned the encoder
  and decoder. The selected V4 model recovered 34 fewer Arabic pitches than
  the parent but made markedly fewer false fractional predictions. Report
  the recall and precision trade-off. [V4 metadata](zeus/runs/book_v4_002/metadata.json)

### page-omr and NotA: two different kinds of adaptation

- **page-omr:** The archived checkpoint was trained for pages. We assessed it
  under our staff protocol, kept DINOv2 fixed, cached its features, and taught
  the decoder the staff format and exact Arabic events. The adapter preserves
  the original BPE vocabulary and expands the tied embedding/output layer.
  It verifies that the training targets survive tokenizer round-trips.
  The native baseline produced many failed decodes. The third V4 epoch won
  on validation, so the selected weights contain 891 of the 1,485 updates
  actually attempted. We did not compare frozen and unfrozen DINOv2 on V4.
  [Adapter](scripts/page_omr_book_v4.py), [run metadata](artifacts/page_omr/runs/book_v4_002/metadata.json)
- **NotA:** We changed from sequence generation to glyph detection with a
  YOLO11n checkpoint. MuseScore provides box geometry, which is matched
  to exact labeled events from MusicXML. The model learns accidentals and
  duration classes. The reader maps head height to treble staff pitch and
  associates signs with nearby notes to their right. This separates symbol
  detection, classification and note assembly. It also adds stronger spatial
  supervision than the sequence experiments received. The initial run
  failed at checkpoint saving. The successful run restarted from the native
  weights and validation chose both epoch and detection confidence. Native
  duration is a proxy using default head-shape values. [NotA training](nota/experiment.py),
  [target geometry](nota/data.py), [run metadata](nota/runs/book_v4_001/metadata.json)

### Why direct fine-tuning and what the comparison controls

Direct fine-tuning updates the model's existing trainable parameters by
backpropagating the loss on labeled batches. In V4, SMT, Zeus and page-omr
learned next-token prediction from the reference token history. CRNN used
CTC because the target notes have ordered labels without a frame-by-frame
alignment. NotA used a detector loss for boxes and classes. The sequence
trainer uses AdamW and puts selected convolutional and encoder parameters in
a group with one fifth of the base learning rate. The base V4 rates were
0.00016 for SMT, 0.00020 for CRNN, 0.00015 for Zeus, and 0.00009 for page-omr.
NotA used AdamW with base rate 0.001. During evaluation the sequence decoders generate
with their own past outputs. Frozen layers still compute features, but the
optimizer cannot modify them. [Sequence trainer](scripts/train_book_v4.py),
[page-omr loss](scripts/page_omr_book_v4.py), [NotA training](nota/experiment.py)

LoRA would learn small changes to selected pretrained matrices and could
reduce the number of trainable parameters. Supporting a new accidental would
still require compatible output labels and trainable parameters to predict
them, for example new embedding and output rows alongside decoder LoRA.
Direct adaptation was feasible with the available GPU and established a
working baseline. **LoRA, adapter-only training, and a matched V4 progressive
unfreezing study were never run.** An advantage for any of them remains an
open question. [Original LoRA paper](https://arxiv.org/abs/2106.09685)

The comparison shares V4 source splits and a pitched-event scoring contract.
It compares working systems with different pretrained checkpoints, losses,
batch sizes, preprocessing, target formats and supervision. The four
sequence systems ran five passes over the same staff pairs. NotA ran five
epochs over tiles from the train staves. Equal epoch counts do not imply
equal optimizer updates or compute. Recorded sequence training times include
within-loop validation and checkpoint writes. NotA's separately run
note-level checkpoint selection and final test are outside its trainer timer.
Read native, warm-start and selected rows on the same cohort. Historical
results and the V4 results use different benchmarks.

### Header symbols, full scores, and the annotated example

All V4 references start with treble clef and zero key-signature accidentals.
Their four time signatures are 3/4, 4/4, 6/8 and 10/16. The ready references
contain no 10/8 or repeat barlines. The prepared images write fractional
accidentals next to individual notes. This experiment does not establish
recognition of fractional key signatures, unusual headers, repeats, or
polyphony on raw scans. The SMT, page-omr and CRNN target adapters reject
fractional key signatures. The sequence outputs can carry barline markers,
but V4 does not report barline placement accuracy. NotA's local reader
does not build a measure, key signature or full score.

The same held-out staff, `078_left_staff06_w00_v1`, is shown below. The
prediction rows re-engrave saved pitched events in a common layout, so
they omit meter, rests and measure boundaries. Red boxes mark changed
predicted notes, purple marks insertions, and the blue box shows an omitted
reference note. This example was selected to illustrate kinds of errors.
Its scores do not replace the pooled benchmark. For full model outputs,
inspect the raw token streams or detector events in the run files.

[Open the earlier combined comparison](artifacts/v4_visual_comparison/five_model_comparison.png)

## Annotated before-and-after gallery

Each image shows **one model**. The top row is the exact rendered test input
with the reference notes. The bottom row is a MuseScore re-engraving of that
model's saved V4 predicted pitches and durations. The re-engraved row uses a
common layout, so its spacing, beams, measure boundaries and rests are
outside the comparison. Note numbers link corresponding positions across
the two rows.

**Green** highlights examples of correct notes, **red** marks a changed
pitch or duration, **blue** marks an omitted note on the input, and
**purple** marks an extra note on the prediction. Each label beneath the
staff says exactly what changed. The top-right counts cover the whole
staff. The same three held-out examples appear for every model to make
their predictions comparable. These examples illustrate error types
and do not replace the pooled test scores.

### SMT

![SMT comparison. The model kept note 5's rhythm but read the slash-flat as an ordinary flat. Green boxes identify exact note matches.](artifacts/v4_model_gallery/smt-1.png)

<details>
<summary>Two more SMT examples</summary>

![SMT input and prediction on staff 052-left](artifacts/v4_model_gallery/smt-2.png)

![SMT input and prediction on staff 078-right](artifacts/v4_model_gallery/smt-3.png)

</details>

### PrIMuS CRNN

![CRNN comparison. It read notes 5 and 8 as naturals and inserted fractional alterations on ordinary notes 21 and 22.](artifacts/v4_model_gallery/crnn-1.png)

<details>
<summary>Two more CRNN examples</summary>

![CRNN input and prediction on staff 052-left](artifacts/v4_model_gallery/crnn-2.png)

![CRNN input and prediction on staff 078-right](artifacts/v4_model_gallery/crnn-3.png)

</details>

### Zeus

![Zeus comparison. It misread accidentals and predicted an extra note. The extra note is purple.](artifacts/v4_model_gallery/zeus-1.png)

<details>
<summary>Two more Zeus examples</summary>

![Zeus input and prediction on staff 052-left](artifacts/v4_model_gallery/zeus-2.png)

![Zeus input and prediction on staff 078-right](artifacts/v4_model_gallery/zeus-3.png)

</details>

### page-omr

![Page-omr comparison. It got two Arabic pitches right but changed an ordinary natural into a quarter-sharp and appended six extra notes.](artifacts/v4_model_gallery/page-omr-3.png)

<details>
<summary>Two more page-omr examples</summary>

![Page-omr input and prediction on staff 078-left](artifacts/v4_model_gallery/page-omr-1.png)

![Page-omr input and prediction on staff 052-left](artifacts/v4_model_gallery/page-omr-2.png)

</details>

### NotA

![NotA comparison. The blue box shows G4 quarter-sharp at note 16, which is missing from the prediction.](artifacts/v4_model_gallery/nota-1.png)

<details>
<summary>Two more NotA examples</summary>

![NotA input and prediction on staff 052-left. The exact-note tally is 21 of 21.](artifacts/v4_model_gallery/nota-2.png)

![NotA input and prediction on staff 078-right](artifacts/v4_model_gallery/nota-3.png)

</details>

The [gallery generator](scripts/annotate_v4_examples.py) reads saved
`test_selected.json` records and rechecks the alignments, then verifies
that each prediction retains its exact pitched events through a MuseScore
round trip. Rebuilding requires the local authored SVGs for reference glyph
positions and the MuseScore install. It does not run or retrain the models.

## What a subsequent agent should verify first

1. Match the V4 manifest, split-plan and checkpoint identities to the run
   metadata. Verify the native and parent paths before training. Keep weights,
   source files and prior run directories immutable. Use fresh run names.
2. Pick a single question. For SMT or page-omr, compare direct decoder updates
   with decoder LoRA while keeping the output extension, checkpoint, data,
   decoding and selection rule fixed. A separate arm could unfreeze the last
   visual blocks at a lower learning rate. Record matched training exposure,
   trainable parameter counts, memory, time, and validation scores. These are
   proposed comparisons with no existing results.
3. For CRNN, a controlled glyph-supervision arm can use V4 train-only SVG boxes
   to test the accidental bottleneck. For Zeus, compare Arabic precision and
   recall together. Keep the primary complete-note objective visible and save
   failed and rejected candidates.
4. Use V4 validation for all tuning. When comparing final systems, record the
   already reused nature of V4 test. To establish original-book accuracy, build
   a separate, independently checked real-scan set with grouped composition
   identities and score exact pitches, durations, headers and measure boundaries
   as distinct outputs. Document the spelling and carry of fractional accidentals
   before marking a reference as ground truth.
5. For an audit trail, save the input hashes, checkpoint lineage, vocabulary
   mapping, optimizer step counts, training settings, validation decisions, raw
   decoded output, EOS/parse status, and per-event test alignments. A later
   correction to the evaluator should create a new score record rather than
   silently replacing previous results.

## Reproduce the V4 runs

Use the pinned dependency files under each model directory and the original
checkpoint paths specified in [the V4 trainer](scripts/train_book_v4.py).
The separate upstream sources, training runtimes and checkpoint licenses are
documented in [SMT](smt/README.md), [CRNN](crnn/README.md),
[Zeus](zeus/README.md), [page-omr](PAGE_OMR_HISTORY.md) and [NotA](NOTA_V4_REPORT.md).
Use fresh run names to preserve archived runs. Commands below assume an active
model environment and the expected native and warm-start weights.

```bash
python scripts/train_book_v4.py smt --epochs 5 --batch-size 8 --run reproduction_001
python scripts/train_book_v4.py crnn --epochs 5 --batch-size 12 --run reproduction_001
python scripts/train_book_v4.py zeus --epochs 5 --batch-size 16 --run reproduction_001
python scripts/train_book_v4.py page_omr --epochs 5 --batch-size 12 --run reproduction_001
```

The NotA phases are `baseline`, `train --epochs 5`, `select`, and `test`
in [the detector experiment](nota/experiment.py). Its paths are fixed to the
original run, so use a fresh checkout or working copy for retraining. Use the
released detector weights as the native start. The completed runtime used
Ultralytics 8.3.80, Torch 2.6.0+cu124, torchvision 0.21.0+cu124, and
Pandas 2.2.3. Detector labels come from SVG geometry and reference events in
[the data adapter](nota/data.py).
After extracting the detector training view on a new machine, replace the
`path:` entry in `datasets/arabic_book_v4/nota_detection_v1/data.yaml` with
the absolute path to that directory. Native setup also requires the published
NotA v3.0 checkpoint at `.model-cache/nota/native.pt`.

With the selected checkpoint installed, run the detector on a single staff:

```bash
python nota/predict.py path/to/staff.png output.json
```

The paper-trail files include native and adapted metadata, held-out aggregates,
and the historical run index. Reproduction also requires the dataset and
checkpoint files at the paths expected by the scripts. Original scans, transfer
packages, and local runtime caches are separate research inputs.

## What is shared on GitHub

The public repository contains the methods and training code, aggregate
metrics, run metadata, a small set of dataset illustrations, three annotated
before-and-after examples per model, the presentation, and the weekly reports.
The V4 dataset and its older releases remain on the research machine. So do
the downloadable archives, model weights, and complete per-example result
files. The published audit summaries preserve the dataset identity and split
counts for verification.

## Historical model results on the small dataset

These are Phases 1 and 2 scored on the original **10-staff legacy test**,
with 248 pitched notes and 12 Arabic notes. The Phase 2 values in the main
table above rescore the same selected small-dataset checkpoints on **V4**.
For example, the selected V2 SMT recognizes 8/12 Arabic pitches on the
legacy test and 688/2,520 on V4. The denominators describe different test
cohorts.

| Model | Phase 1: Released checkpoint — complete / Arabic pitch | Phase 2: Selected after small-dataset training — complete / Arabic pitch |
| --- | ---: | ---: |
| SMT | 180/248 (72.58%) / 0/12 | 191/248 (77.02%) / 8/12 (66.67%) |
| PrIMuS CRNN | 152/248 (61.29%) / 0/12 | 193/248 (77.82%) / 3/12 (25.00%) |
| Zeus | 184/248 (74.19%) / 0/12 | 194/248 (78.23%) / 11/12 (91.67%) |

SMT uses the reproduced CPU native baseline here. Its small-dataset phase
also produced an overall-focused alternative at 200/248 complete notes and
2/12 Arabic pitches. The V4 run initialized from the Arabic-focused V2
checkpoint shown in the table. [SMT baseline](smt/runs/fresh_baseline/run_metadata.json),
[selected legacy scores](artifacts/book_v4_training/historical_selected_scores.json)

Intermediate runs show how those Phase 2 checkpoints were reached:

| Experiment | Location | Method | Overall pitch + duration recall | Arabic pitch recall |
| --- | --- | --- | ---: | ---: |
| SMT, Arabic-focused selected model | [smt/](smt/README.md) | Transformer | 191/248 (77.0%) | 8/12 (66.7%) |
| Independent CRNN, native baseline | [crnn/](crnn/README.md) | CNN + BiLSTM + CTC | 152/248 (61.3%) | 0/12 |
| Independent CRNN, first adaptation | [crnn/](crnn/README.md) | CNN + BiLSTM + CTC | 189/248 (76.2%) | 1/12 (8.3%) |
| Independent CRNN, augmented continuation | [crnn/](crnn/CONTINUATION_005.md) | CNN + BiLSTM + CTC | 188/248 (75.8%) | 2/12 (16.7%) |
| Independent CRNN, newly created scan data | [crnn/](crnn/SCAN_DATASET_V3.md) | CNN + BiLSTM + CTC | 191/248 (77.0%) | 2/12 (16.7%) |
| Independent CRNN, further rare-class training | [crnn/](crnn/EXTENDED_TRAINING_007_008.md) | CNN + BiLSTM + CTC | 193/248 (77.8%) | 3/12 (25.0%) |
| Zeus, native baseline | [zeus/](zeus/README.md) | Residual CNN + BiLSTM + recurrent attention | 184/248 (74.2%) | 0/12 |
| Zeus, visual-format adaptation | [zeus/](zeus/README.md) | Residual CNN + BiLSTM + recurrent attention | 194/248 (78.2%) | 11/12 (91.7%) |

The earlier SMT overall-focused model remains available with 200/248 complete
notes (80.6%) and 2/12 microtonal pitches. All denominators use the same ten
exploratory held-out staff images; these are note recalls, not symbol accuracy.

Zeus completed 22,000 attempted full-data updates in three arms; validation
selected update 5,500 of the visual-format arm. That arm uses 138 training staffs
after 16 training-only visual/semantic quarantines. Existing test references stay
unchanged. Synthetic test complete-note recall rose 32.3% to 59.6%, and fractional
pitch recall 0/64 to 54/64. High recall coexists with false alterations: fractional
pitch precision is 45.8% on legacy and 47.0% on synthetic tests. [Full results,
data-quality findings, source verification and limitations](zeus/README.md).

CRNN baseline outputs were saved before training. After the first 13,000 updates,
ordinary note recognition improved, but Arabic generalization remained poor.
A further 20,000 updates with train-only image variation recovered one more test
microtonal pitch, while validation microtonal recall remained zero. The new
validation-selected checkpoint is retained alongside all prior models. A later
40,000-update unchanged continuation found no validation improvement; 30,000
updates with rare-class sampling improved legacy Arabic recall to 3/12, while
the separate synthetic Arabic test regressed from 4/64 to 3/64. These are mixed
generalization results. [Full results, limitations and commands](crnn/README.md).

Canonical organization:

- `smt/`: SMT source, recovered handoff, checkpoints, tools and historical runs.
- `crnn/`: independent model source, native baseline, training, inference and error analysis.
- `zeus/`: independent recurrent-attention model, verified native baseline, training and findings.
- `common/`: shared strict pitched-event evaluator; no model code.
- `datasets/`: shared local pairs, provenance, hash registry, archives and preprocessing caches.
- [SMT dataset registry](smt/DATASETS.md), [SMT result history](smt/RESULTS_HISTORY.md),
  [earlier page-OMR workspace](PAGE_OMR_HISTORY.md).

`experiments/smt` and `smt/datasets` are compatibility links. The original recovered
corpus also links to `datasets/legacy_44`, so historical commands and hashes work
without duplicating datasets inside the model folder.

The corpus used for the saved CRNN runs is `datasets/arabic_expansion_v3/paired_dataset`: 154 train,
8 validation, 10 legacy test. Its 64 new training pairs come from additional raw
scan staffs; a separate 16-pair source-disjoint synthetic test stays out of
training and selection. That new test improved from 20.6% to 33.1% complete-note
recall and 2/64 to 4/64 Arabic pitches. These are new rendered exercises, not
verified original-book transcriptions. These are the run-006 results; the later
selected run-008 model has 35.2% complete-note recall and 3/64 Arabic pitch recall
on this reused synthetic test. Earlier SMT runs still refer to V2. Every source
family and its synthetic variants stay in their assigned split.
Audits found no shared source pages/spreads or exact cross-split image/XML/event
duplicates. Piece identities remain unresolved and the test has been reused in
earlier rounds: results are exploratory, not proof of unseen-piece accuracy.

## Full project reference for the next agent

### Which source to trust and how the work fits together

- Start with the frozen V4 manifest, the split plan and the five completed
  `metadata.json` files for current results. A selected checkpoint may come
  from an earlier epoch or the starting candidate. Read the optimizer-step
  count in that checkpoint's lineage separately from the run's attempted
  update count.
- The memory file includes time-specific records. For example, statements
  under `v4_findings` about zero training describe the dataset release step.
  Its separate `V4_training` and `NotA` sections describe the subsequent
  completed runs. The initial no-training statements in the transferred SMT
  baseline also describe the checkpoint at that stage. Preserve phase dates
  when quoting from archived documents.
- The student described the first six weeks as research into Arabic music,
  maqam families and genres, exploring a maqam database and its JSON files,
  analyzing distances and ratios, and visualizing five-second audio examples
  across maqam families. No database name, formula, numerical result, or
  verified audio artifact for that early work is recovered in this OMR repo.
  The later project shifts from analyzing sound to reading notation images.
- The later reporting sequence is Week 7 dataset construction and untouched
  SMT evaluation, Week 8 Arabic SMT vocabulary and training, Week 9 PrIMuS
  CRNN, Week 10 Zeus, Week 11 V4 expansion and four-model retraining including
  page-omr, and Week 12 NotA and comparison. These are the reporting labels.
  Use the dates and identities saved in metadata for actual run chronology.

### How the dataset evolved

| Corpus or stage | What was built | Evaluation constraint |
| --- | --- | --- |
| Early Oemer and page-omr pilots | Cropped original scans, ran recognition and export, inspected lost accidentals and notation issues | No verified original-scan labels or raw-book accuracy claim |
| Legacy `legacy_44` | 44 inherited PNG–MusicXML pairs, split 26 train / 8 validation / 10 test | Preserve hashes and source split. The 10 test staves have 248 notes and 12 fractional pitches |
| V1 `arabic_expansion_v1` | 32 newly authored training examples from eight SMT draft crops. Combined split 58 / 8 / 10 | Related examples stay together. Legacy validation and test unchanged |
| V2 `arabic_expansion_v2` | 32 more authored examples. Combined split 90 / 8 / 10 | The V2 union contains both earlier training cohorts. Adding V1 separately would duplicate their examples |
| V3 `arabic_expansion_v3` | 64 additional training pairs. Combined split 154 / 8 / 10 | A separate 16-staff reserved-source test is under `arabic_scan_holdout_v1` with 384 notes and 64 fractional pitches |
| Zeus visual-format training view | 138 of the 154 V3 training staves after excluding 16 ambiguous targets | Train-only quality filter. The earlier data and evaluation references retain their hashes |
| V4 candidates | 8,808 authored pairs, including 192 revisions of 188 original examples. Four exact duplicates removed | 3,478 validated candidates remain outside the released split. Preserve them as provenance |
| V4 ready | 5,326 pairs, split 3,559 / 1,065 / 702 | The only approved V4 training input is the `train` partition of the ready directory |

[Early page-omr work](PAGE_OMR_HISTORY.md), [legacy to V2](smt/DATASETS.md),
[V3 and reserve test](crnn/SCAN_DATASET_V3.md), [Zeus visual audit](zeus/README.md),
[V4 release](artifacts/book_v4_training/dataset_audits/release_verification.json)

The source-coverage ledger accounts for all 92 original files. Of these,
89 contain music. The 173 music-bearing regions yielded 1,869 staff crops.
The three ready splits correspond to 36, 11, and 7 distinct original files
respectively. For example, 35 music-bearing files produced source material
but contribute no ready pairs after split exclusions. A raw spread may
contain two page regions, and one staff can contribute multiple windows,
variants, or historical revisions. Count files, regions, staves, and pairs
separately. Source coverage CSV (local: `datasets/arabic_book_v4/source_coverage.csv`)

The dataset build produced 1,852 successful adapted Zeus whole-staff drafts
and another six successful native retries. Eleven staffs went through the
segmented recovery route. Nine had full tile coverage and two retained
partial coverage. Those numbers are successful draft decodes, which can
still contain transcription errors. Treat the crop, recognizer draft,
authored XML, rendered PNG, and re-exported XML as distinct provenance
layers. The V4 trainer uses the last two paired artifacts. Coverage ledger (local: `datasets/arabic_book_v4/coverage_ledger.json`)

The following script map describes the build in engineering order. Recovery
passes can loop back to extraction or inference. Rebuilding writes under
the dataset root. Keep the frozen release and its original records in a
separate checkout or workspace before rerunning any generation step.

| Stage | Entry points | Work performed |
| --- | --- | --- |
| Inventory, page geometry, crop recovery | [geometry](scripts/book_geometry_v4.py), [geometry recovery](scripts/book_recover_geometry_v4.py), [dense recovery](scripts/book_recover_dense_v4.py), [projection recovery](scripts/book_projection_recovery_v4.py), [parallel recrop](scripts/book_recrop_parallel_v4.py) | Hash inputs, separate left and right page regions, estimate staff lines and deskew, preserve notation outside the staff bounds |
| Drafts | [pipeline](scripts/book_pipeline_v4.py), [draft retries](scripts/book_recover_drafts_v4.py) | Preprocess staff images, run Zeus, save raw tokens and parsed drafts, retry using native weights and segmented crops as needed |
| Authoring and rendering | [pipeline](scripts/book_pipeline_v4.py), [audit](scripts/book_audit_v4.py) | Normalize seeds, author rhythms and explicit signs, export PNG, SVG and XML with MuseScore, check exact events, timing, glyphs, staff count, and visible bounds |
| Admission and split | [family split](scripts/book_split_v4.py), [near-overlap audit](scripts/book_near_overlap_v4.py), [verification](scripts/book_reports_v4.py) | Group families, carry over anchors, apply neighbor buffers, record excluded candidates, review a visual sample, and verify the ready release |
| Model-ready views | [targets and native cache](scripts/book_training_export_v4.py), [strict loader](scripts/book_loader_v4.py), [NotA detector view](nota/data.py) | Preserve fixed memberships, fit the shared LMX export vocabulary on train, build model-specific targets and transforms, and derive train/validation glyph boxes |

### Historical run ledger

The numbers below come from each run's metadata. All legacy scores use the
same 248 reference notes and 12 Arabic pitches. The synthetic test column
uses 384 notes and 64 Arabic pitches. Each displayed test pair is **complete
notes / exact Arabic pitches** as counts. A dash indicates a metric absent
from that run's metadata. The selected-update column counts only the
updates added in that row. A zero indicates that the available earlier
checkpoint won on validation.

| Run | Main change | Attempted | Selected from this run | Legacy test correct | Reserved synthetic test correct |
| --- | --- | ---: | ---: | ---: | ---: |
| [SMT CPU pilot](smt/runs/cpu_pilot_001/metadata.json) | Initial decoder training | 300 | Fixed end, rejected | 114 / 0 | — |
| [SMT GPU pilot](smt/runs/gpu_pilot_001/metadata.json) | Fractional-event weighting and validation selection | 1,500 | 1,200 | 184 / 3 | — |
| [SMT continuation](smt/runs/gpu_continuation_001/metadata.json) | Overall-focused continuation | 6,000 | 1,000 | 200 / 2 | — |
| [SMT V1](smt/runs/gpu_arabic_expansion_001/metadata.json) | New examples and Arabic-first validation with F1 guard | 5,000 | 2,500 | 193 / 4 | — |
| [SMT V2](smt/runs/gpu_arabic_expansion_002/metadata.json) | More synthetic examples with the same fixed holdout | 8,000 | 7,500 | 191 / 8 | — |
| [CRNN first adaptation](crnn/runs/arabic_adaptation_002/metadata.json) | Frozen CNN, extended CTC classifier | 4,000 | 3,000 | 189 / 1 | — |
| [CRNN replay](crnn/runs/arabic_replay_003/metadata.json) | Upweight Arabic staves by replay | 6,000 | 0 | 189 / 1 | — |
| [CRNN visual adaptation](crnn/runs/visual_adaptation_004/metadata.json) | Tune CNN together with recognition layers | 3,000 | 0 | 189 / 1 | — |
| [CRNN variation](crnn/runs/augmented_arabic_005/metadata.json) | Train-only image variation and Arabic replay | 20,000 | 12,000 | 188 / 2 | — |
| [CRNN V3](crnn/runs/new_scan_data_006/metadata.json) | Add 64 new training pairs | 20,000 | 16,000 | 191 / 2 | 127 / 4 |
| [CRNN long continuation](crnn/runs/long_continuation_007/metadata.json) | Continue same recipe | 40,000 | 0 | 191 / 2 | 127 / 4 |
| [CRNN rare-class arm](crnn/runs/rare_class_sampling_008/metadata.json) | Sample sparse fractional classes | 30,000 | 22,250 | 193 / 3 | 135 / 3 |
| [Zeus semantic targets](zeus/runs/arabic_adaptation_002/metadata.json) | Add exact suffixes with encoder frozen | 8,000 | 0 | 184 / 0 | 124 / 0 |
| [Zeus continued semantic targets](zeus/runs/visual_adaptation_003/metadata.json) | Adapt encoder and add prediction conflict recovery | 8,000 | 0 | 184 / 0 | 124 / 0 |
| [Zeus visual targets](zeus/runs/visual_targets_004/metadata.json) | Fresh native warm start, visual grammar and training quality filter | 6,000 | 5,500 | 194 / 11 | 229 / 54 |

**Effort before V4.** The four main small-dataset SMT GPU runs attempted
20,500 updates, of which 12,200 are in the lineage that initialized V4.
The separate CPU pilot was rejected. The seven listed CRNN runs attempted
123,000 updates, with 53,250 in its V4 parent's lineage. The three Zeus
arms attempted 22,000, with 5,500 in its V4 parent's lineage. These totals
exclude short engineering gates and discarded setup/timing probes.
The [V4 training table](#training-and-checkpoint-selection) reports the
later V4 optimizer updates separately.

### Scoring and reading conspicuous errors

| Field | How to read it |
| --- | --- |
| `N` and `M` | Number of reference and predicted pitched events in the cohort |
| `C`, `S`, `D`, `I` | Exact matches, substitutions, deletions and insertions from ordered minimum-edit alignment |
| Complete-note recall, precision and F1 | `C/N`, `C/M`, and `2C/(N+M)` respectively. Complete means letter, octave, exact alteration and duration |
| Note error rate | `(S+D+I)/N`. Insertions can make it exceed 100% |
| Exact Arabic pitch recall | Reference notes with fractional alteration and correct letter, octave and alteration divided by all fractional references |
| Exact Arabic note recall | Same reference denominator, also requiring exact duration |
| Arabic pitch precision | Correct aligned Arabic pitches divided by predicted fractional events. A zero denominator means undefined, even when a stored pooled field uses zero as a convention |
| Failed parse or decode | Report separately. A failed sequence is scored as empty, leaving its reference notes in the denominator |

Pool counts before dividing. Keep `N = C + S + D` and `M = C + S + I`.
Inspect substitutions for which dimensions failed. A pitch match can survive
a duration error. The shared evaluator grades effective pitched events and
therefore does not measure graphical symbols, repeat interpretation, note
engraving, full score reconstruction, or maqam classification.
[Evaluator](common/evaluate_notes.py), [full V4 tables](BOOK_V4_TRAINING_REPORT.md)

The final V4 test contains 1,260 references per sign. A miss in this table is
a reference pitch that was omitted or aligned to an incorrect pitch. Track
extra fractional predictions separately through precision.

| Selected model | Slash-flat right / missed | Quarter-sharp right / missed |
| --- | ---: | ---: |
| SMT | 1,064 / 196 | 1,098 / 162 |
| CRNN | 542 / 718 | 293 / 967 |
| Zeus | 885 / 375 | 1,242 / 18 |
| page-omr | 957 / 303 | 1,036 / 224 |
| NotA | 1,252 / 8 | 1,234 / 26 |

Zeus led on quarter-sharps by eight correct pitches despite NotA leading
on both signs combined. On the illustrated staff alone, page-omr got all
four Arabic pitches right, while NotA omitted G4 quarter-sharp at note 16.
SMT read note 5 as an ordinary flat, CRNN read notes 5 and 8 as naturals,
and Zeus added one pitched event. The single illustration intentionally
shows different mistakes. Use the pooled results to rank models on this
benchmark. [Sequence breakdown](artifacts/book_v4_training/alteration_breakdown.csv),
[NotA breakdown](NOTA_V4_REPORT.md),
[annotated sample](artifacts/v4_visual_comparison/five_model_comparison.png)

### Checkpoint and runtime map

Paths are relative to the repository root. Original run metadata includes
absolute paths from the machine that executed it. Use the relative paths
below or remap explicitly on a different machine.

| Model | Released or converted native weights | Checkpoint entering V4 | Validation-selected V4 artifact |
| --- | --- | --- | --- |
| SMT | `smt/checkpoints/original/` | `smt/runs/gpu_arabic_expansion_002/pilot/best/` | `smt/runs/book_v4_002/best/` |
| CRNN | `crnn/checkpoints/pretrained_torch.pt` | `crnn/runs/rare_class_sampling_008/pilot/best.pt` | `crnn/runs/book_v4_002/best.pt` |
| Zeus | `zeus/checkpoints/pretrained_torch.pt` | `zeus/runs/visual_targets_004/pilot/best.pt` | `zeus/runs/book_v4_002/best.pt` |
| page-omr | `.model-cache/page-omr/7288d08f80ea652f0368b2ec8bfea0ca87dbdcb6/` | Same released checkpoint | `artifacts/page_omr/runs/book_v4_002/best.pt` |
| NotA | `.model-cache/nota/native.pt` | Same released checkpoint | `nota/runs/book_v4_001/training/weights/epoch4.pt` |

All five successful V4 runs used an RTX 4090 and Torch 2.6.0+cu124. The four
sequence vocabularies in the V4 metadata contain 22,148 SMT, 2,944 CRNN,
174 Zeus, and 4,393 page-omr entries. The separate 62-token training export
is a dataset representation. Preserve each checkpoint's actual token IDs
with its weights. NotA predicts 14 classes: five accidental classes and
nine note-duration classes. For NotA, `epoch4.pt` is the zero-indexed
filename for the fifth completed epoch. [Sequence run index](artifacts/book_v4_training/comparison.json),
[NotA training metadata](nota/runs/book_v4_001/metadata.json)

The sequence trainer uses seed 53, finite-loss checks and gradient clipping
at norm 5. It uses bfloat16 autocast for SMT and page-omr, and batches
variable-width SMT, CRNN and Zeus images by similar widths. SMT's incremental
decoder checks its scores against the full decoder on a short probe. Read
the saved run configuration before changing arbitrary decode lengths or
matching defaults. New settings affect the comparison and should get their
own run record. [Training loop](scripts/train_book_v4.py),
[incremental SMT](scripts/smt_incremental_v4.py)

### Artifacts and reproducibility checks

- **Available in Git:** training, evaluation and data-preparation code,
  aggregate results, run metadata, audit summaries, and the selected
  illustration images. Use the metadata for benchmark numbers.
- **Local research workspace:** the original scans under `~/Documents/Dataset`,
  the paired corpora under `datasets/`, full per-example output JSON,
  model checkpoints, and the archives under `artifacts/github_release_v4/`.
  Keep these files local. Verify local archives with
  `sha256sum -c SHA256SUMS` from that directory. Optimizer files correspond
  to their saved last epoch. Only the ready V4 train partition is approved
  for V4 training.
- **Reports and presentation:** The [weekly report bundle](weekly_reports/Charbel_Manih_Weeks07-12.zip)
  contains the six weekly reports. The [OMR PowerPoint](presentations/Charbel_Manih_Arabic_Music_Recognition.pptx)
  has ten
  main slides timed for 7:35 after the maqam introduction and two backup
  slides. Use its speaker notes for the opening transition, the key errors
  to point at, and the limits to explain. These files contain presentation
  material rather than extra experiments.
- **Teaching and inspection materials:** [Dataset examples](artifacts/dataset_examples_v4.png)
  shows the original scan crop beside a derived training staff and separate
  validation/test examples. The local visualization bundle at `artifacts/v4_visual_comparison/five_model_comparison_files.zip`
  contains the source crop, exact test input, reference MusicXML, five
  re-engraved prediction XML files, and aligned errors. The visualized
  prediction XML normalizes engraving and preserves the scored pitches and
  durations. `artifacts/visualizations/smt/smt-from-image-to-note.html`
  teaches the three SMT stages using the same example. Its feature grid is
  schematic. The displayed note token and mistake are measured.
- **Local reference verification:** `scripts/book_reports_v4.py verify`
  checks the complete workspace release, including cache and raw-file
  integrity. Once you have the local paired files and its manifest, the read-only check
  below verifies every ready pair.

```bash
python3 - <<'PY'
import hashlib
import json
from collections import Counter
from pathlib import Path

data = Path("datasets/arabic_book_v4")
manifest = data / "paired_dataset/manifest.json"
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
verification = json.loads((data / "release_verification.json").read_text())
assert digest(manifest) == verification["manifest_sha256"]
rows = json.loads(manifest.read_text())["records"]
assert Counter(r["split"] for r in rows) == {"train": 3559, "validation": 1065, "test": 702}
for row in rows:
    assert digest(data / row["image"]) == row["image_sha256"], row["id"]
    assert digest(data / row["reference"]) == row["reference_sha256"], row["id"]
print("Verified the 5,326 frozen image–MusicXML pairs.")
PY
```

### Open questions and experiment boundaries

- **Generalization:** establish an independently verified real-scan benchmark
  including different sources, authentic accidental carry, excerpts without
  planted fractional notes, and composition-level identities. The known
  teacher/author/renderer choices can favor the prepared domain. Keep the
  current V4 scores for reproducibility and label any future benchmark as a
  separate cohort.
- **Notation scope:** measure clef, key signatures, 10/8 or other meters,
  repeats, measure boundaries, chords, and score assembly independently.
  Keep fractional key signatures and their effect on subsequent pitches
  separate from visible note-local accidentals. NotA's current note reader
  assumes a monophonic treble staff and explicit signs.
- **Attribution:** keep architecture, training exposure, label supervision,
  and preprocessing constant when testing a single change. A useful control
  for NotA is to vary the spatial supervision in a matched comparison. A
  useful control for sequence models is to vary direct tuning versus LoRA
  with the same vocabulary and warm start. Record run budgets and parameter
  counts, and reuse validation for selection rather than the V4 test.
- **Publication:** the GitHub destination is `ManihCharbel/OMR-CharbelManih`,
  the same repository formerly under `mastercoder67`. Only publish the documentation, code, results summaries, and selected
  examples to `main`. Keep model weights, full run outputs, archives, and
  datasets local. Preserve upstream attribution.
