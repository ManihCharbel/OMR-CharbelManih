# Independent OMR experiment: CNN–LSTM–CTC

## Further Arabic training: runs 007–008

Completed **70,000 additional updates**: 40,000 with the unchanged method did
not improve validation; a separate 30,000-update rare-class sampling arm selected
update 22,250. Validation Arabic pitch rose from 1/8 to 2/8, with complete-note
F1 declining from 0.7838 to 0.7717, within the declared floor.
Legacy test complete-note recall rose **77.0% → 77.8% (193/248)** and Arabic pitch
**16.7% → 25.0% (3/12)**. The separate synthetic test improved overall
**33.1% → 35.2%**, but Arabic pitch regressed **4/64 → 3/64**. Generalization is
mixed, and SMT still has higher legacy Arabic recall (8/12).

Current validation-selected checkpoint: `runs/rare_class_sampling_008/pilot/best.pt`.
[Diagnosis, both experiments, complete results and limitations](EXTENDED_TRAINING_007_008.md).
All data stays local. Neither reused test enters optimization or selection.

## New scan-derived data and training

Created and reviewed **64 new training pairs** from additional raw scan staffs,
and a separate **16-pair synthetic test** from previously unused source spreads.
The active CRNN corpus is now `datasets/arabic_expansion_v3/paired_dataset`:
154 train, 8 validation, 10 legacy test. Datasets stay outside this model folder.

After 20,000 updates on the expanded training set, validation selected update
16,000. Legacy complete-note recall is **191/248 (77.0%)**, with Arabic pitch
recall **2/12**. On the reserved source synthetic test, complete-note recall
improved from **79/384 to 127/384 (33.1%)** and Arabic pitch from **2/64 to 4/64**.
These low scores show that Arabic generalization remains weak. The new test was
excluded from training and checkpoint selection; source isolation does not
establish piece isolation or original-book transcription accuracy.

[Dataset provenance, separation audits, protocol and full results](SCAN_DATASET_V3.md).
Checkpoint from this round: `runs/new_scan_data_006/pilot/best.pt`.
The sections below retain the previous rounds' results and checkpoints.

## Earlier continuation: run 005

Completed 20,000 more updates with train-only image augmentation and Arabic replay.
Validation selected update 12,000. Test Arabic pitch recall rose from 1/12 to
**2/12 (16.7%)**, while complete Arabic events remained 1/12 and all-note complete
recall dipped from 76.2% to 75.8%. Validation Arabic recall remained 0/8, so the
one-note test gain does not establish generalization. Both checkpoints are kept.
[Exact settings, metrics, limits and artifacts](CONTINUATION_005.md).

The validation-selected weights from that round are
`runs/augmented_arabic_005/pilot/best.pt`. The results below document the earlier
baseline and first adaptation; the continuation report and machine-readable
`experiment_summary.json` contain the latest comparison.

This is an independent implementation and adaptation of the authors' pretrained
[tf-end-to-end](https://github.com/OMR-Research/tf-end-to-end) semantic model from
[Calvo-Zaragoza and Rizo (2018)](https://doi.org/10.3390/app8040606). It uses four
convolutional blocks, independent two-layer forward/backward LSTM stacks and CTC
alignment/decoding. It contains no SMT or HOMR model, encoder or weights. The
strict pitched-event scoring contract and fixed dataset are shared for comparison.
The original model's MIT license is in `UPSTREAM_LICENSE`.

## Measured before/after results

The same 10 exploratory test staffs contain 248 pitched events, including 12
microtones. The model was run in its native TensorFlow graph **before training**.
Its unmodified vocabulary contains 1,781 symbols and no fractional pitches.

| Test metric | Native pretrained model | Validation-selected adaptation |
| --- | ---: | ---: |
| Correct pitch **and duration** | 152/248 (61.3%) | 189/248 (76.2%) |
| Correct pitch alone | 188/248 (75.8%) | 210/248 (84.7%) |
| Complete-note precision | 152/239 (63.6%) | 189/243 (77.8%) |
| Complete-note F1 | 0.6242 | 0.7699 |
| Exact Arabic/microtonal pitch | 0/12 | 1/12 (8.3%) |
| -11/25 slash-flat pitch | 0/8 | 0/8 |
| +1/2 quarter-sharp pitch | 0/4 | 1/4 |
| False fractional pitch on an ordinary reference note | 0 | 8 |
| Parse failures | 0 | 0 |

The adapted model predicts nine fractional events, with one correct aligned
microtonal pitch (11.1% precision). It improves ordinary-note recognition but is
still poor on Arabic microtones. The previous SMT Arabic experiment reached
8/12 microtonal pitches and 191/248 complete notes; this CRNN does not beat it.
All results use exact rational alterations: -0.44 is not rounded to -0.5 or -1.

## What was actually trained

- Untouched checkpoint baseline: `runs/native_baseline_001/` (validation and test
  raw tokens, logits, inputs, alignments, counts, metadata and checkpoint hashes).
- Faithful GPU conversion: `runs/conversion_verification_001/`. All 19 native
  predictions and all metrics match; maximum absolute logit difference 0.0005684.
  TF gate order, implicit forget bias, convolution layout and independent recurrent
  direction stacks are explicitly converted in `model.py`.
- `runs/arabic_adaptation_002/`: 4,000 decoder updates, LR 1e-4, frozen CNN,
  dropout 0.1, seed 41. Validation selected update **3,000**, using complete-note
  F1, then microtonal recall and lower NER. Validation F1 improved from 0.5831
  to 0.7629; validation microtones remained 0/8. The two-example gate recognized
  32/32 notes and 18/18 microtonal pitches, then its weights were discarded.
- `runs/arabic_replay_003/`: 6,000 further updates at 5e-5; legacy training staffs
  with microtones were replayed fourfold. Arabic validation recall was primary,
  subject to parent validation F1 minus 0.03. No candidate improved selection;
  **parent candidate zero was retained**.
- `runs/visual_adaptation_004/`: 3,000 updates adapting the CNN as well as recurrent
  layers, with twice the legacy microtonal replay. CNN LR was 1e-5, other layers
  5e-5, with native running-statistics batch normalization preserved. CNN weights
  did change (max 0.002599), but no candidate improved selection; **parent zero
  was retained**. This is a negative result, not a successful new checkpoint.

That is 13,000 full-data updates across three experiments, plus discarded small
engineering gates. Parent models, last checkpoints, optimizer states, source
snapshots and every validation checkpoint's measurements remain available. The
first adaptation weights are `runs/arabic_adaptation_002/pilot/best.pt`.

Two unsuccessful setup attempts are retained in `runs/failed_attempts.json`.
The official sanity sample matches all note events and every other semantic token
except a missing final barline; the initial strict gate rejection is preserved.
Repeated native logits were identical. No pitch/duration discrepancy was waived.

## Why Arabic notes are missed

`runs/comparison/error_analysis.json` records all 12 aligned Arabic test events,
before/after alteration confusions, duration confusions, deletions, validation
class coverage and explicit distinctions between findings and hypotheses.

The native model has a **representation ceiling**: fractional alterations have no
output classes, so correct Arabic pitches are impossible before modification.
Adaptation appends explicit exact pitch/duration classes and preserves every old
class and the original blank ID. A general reserve covers fractional steps,
octaves, durations and meter signatures; other additions come from training only.
Held-out labels never determine added classes. The new head has 2,858 classes.

After adaptation the model can emit microtones: it recognizes 393/427 synthetic
training microtones, and 22/35 legacy training microtones. Yet validation remains
0/8. All eight validation microtone targets occur in training, so a simple unseen
class explanation is insufficient. The large train/validation gap supports a
failure of generalization. Replaying legacy microtones and training the visual
CNN did not fix it in the tested configurations.

Plausible contributors include sparse joint pitch/alteration/duration classes,
simple authored synthetic exercises versus the legacy passages' short notes,
tuplets, ties and accidental context, and inherited effective pitches. These
experiments do **not** establish that any one factor causes the errors, or that
CTC itself cannot handle Arabic notation. Independent symbol annotations and
controlled glyph/context probes would be needed to isolate those causes.

## Dataset isolation and limits

All data is outside this folder, under `../datasets/`:

- `arabic_expansion_v2/paired_dataset/`: **90 train / 8 validation / 10 test**.
- `legacy_44/`: original immutable 26/8/10 paired corpus.
- `crnn_native_preprocessing_v1/`: the same 108 images transformed with the
  authors' exact OpenCV aspect-preserving height-128 resize and ink normalization.
  This is a preprocessing cache, not 108 additional labelled examples.

In these initial V2 experiments no synthetic validation/test data was introduced. `runs/pretraining_leakage_audit.json`
found no cross-split source spread/page, image, XML or exact event duplicates, and
no high image-similarity flags. All relatives stay in train. Before each training
run, every pair's image/reference hash and the audit manifest hash were verified.
Before final scoring, held-out hashes matched the native baseline; selected
validation metrics also reproduced after reload. `runs/verification.json` records
these checks and verifies that parent checkpoints and source snapshots are intact.

**Limits:** the legacy labels are unverified synthetic references and musical
piece boundaries are unknown. The test was used in previous SMT work and in each
of these exploratory rounds; it is not a fresh final benchmark. No independent
accuracy on raw book scans is claimed. A saved raw-crop inference example under
`runs/raw_scan_unverified_001/` has no reference or accuracy score.

## Reproduce and use

Native baseline runtime: repository-root `.venv-crnn` with the full lock in
`requirements-native.lock.txt` (TensorFlow CPU 2.18.0, OpenCV 4.11.0.86, NumPy 2.0.2).
GPU inference/training uses the existing pinned `.venv-smt` PyTorch 2.6.0+cu124
runtime; sharing the runtime does not share SMT model code or weights. See
`../smt/requirements-cuda.lock.txt` and `requirements-training.in`.

The original source is pinned at commit
`3c93ceaad2629ab34ee33499c32d9217a4e17ee4`; the author checkpoint URL, archive hash,
paper, selection rationale and rejected alternatives are in `research_sources.json`.
`native_baseline.py` extracts that checkpoint, saves the untouched baseline and
preprocessing cache, and exports native variables. `verify_conversion.py` verifies
the GPU conversion before writing `checkpoints/pretrained_torch.pt`. These setup
scripts refuse existing output directories; preserve releases before rerunning.

From the repository root:

```bash
.venv-smt/bin/python crnn/predict.py --image path/to/single_staff.png --checkpoint crnn/runs/rare_class_sampling_008/pilot/best.pt --output crnn/runs/my_prediction --device cpu
.venv-smt/bin/python crnn/diagnose.py
.venv-smt/bin/python -m pytest crnn/test_contract.py -q
```

Use `--device cuda` when GPU device access is available. The recognizer expects a
**single staff**, not a complete page; layout segmentation is a separate task.
`predict.py` writes raw semantic tokens, exact rational events, prediction MusicXML,
input/checkpoint hashes and unverified status. OpenCV preprocessing is delegated
to `.venv-crnn`, matching the native baseline, and the original image is untouched.

All 18 native and 18 selected adapted held-out predictions also have MusicXML
exports, checked against the raw tokens for exact pitch/duration roundtrip.
Ties/fermatas outside the event contract are disclosed as omitted metadata in
`musicxml_exports.json`; their raw tokens remain intact. These are uncorrected
predictions, not faithful full-notation reconstructions or new training references.

Everything stays local. Datasets, checkpoints and raw runs are ignored by Git;
no GitHub upload was performed.

Re-run adaptation into a new output directory:

```bash
.venv-smt/bin/python crnn/train.py --output crnn/runs/new_adaptation --steps 4000 --gate-steps 1000
```

`--parent PATH --legacy-micro-replay 4 --arabic-first` repeats the replay experiment;
`--train-cnn` enables the visual ablation. Continue to select using validation,
keep source families together, and preserve the native baseline. Repeated test
inspection cannot create a fresh benchmark.

`runs/rendered_comparison/before_after.png` shows the reference and before/after
MuseScore renders for `00019_R_s01`. This case illustrates the single correctly
recovered quarter-sharp; it is not representative of all 12 microtones. Import
and re-export preserved predicted events exactly in both previews, which were
visually inspected. These previews are never admitted as training labels.

All 75 relevant migration, SMT-contract, evaluator and CRNN-contract tests pass;
`runs/tests_migration_and_crnn.txt` records the result.
