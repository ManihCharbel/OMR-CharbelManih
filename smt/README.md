# SMT Arabic fine-tuning lab

Canonical folder: repository-root `smt/`. Actual datasets live in repository-root
`datasets/`; the local `datasets` link and old `experiments/smt` link preserve
historical paths. Checkpoints, source snapshots and existing result files were moved
without rewriting them. See `layout_migration.json` and `RESULTS_HISTORY.md`. 

This directory continues the SMT experiment in the supplied November 17 handoff.
It keeps the existing page-OMR work and its datasets intact. The recovered source,
44 image/XML pairs, old predictions and pinned weights are local ignored assets.
The archive SHA256 is `79ab07965c00d99c8c78f717d92aa956a88b9936941184a9ece272bdd1505abb`.

`prepare_lab.py` verifies all 315 transfer files and inventories the 92 raw scans
in Documents/Dataset without altering them. The raw scans are unannotated and are
not used as training labels. Source and run artifacts are under `runs/`.

## Environment and commands

Use CPython 3.12 and the isolated `.venv-smt` environment at the repository root.
The tested baseline versions are torch 2.6.0 (CUDA 12.4 build), transformers 4.49.0,
numpy 1.26.4, Pillow 11.1.0, safetensors 0.5.3, pytest 8.3.5 and loguru 0.7.3.
The CUDA build comes from the official [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/).
GPU execution requires device access outside this session's filesystem sandbox.

From the repository root:

```bash
.venv-smt/bin/python smt/recover_handoff.py /path/to/OMR_SMT_Complete_Lab_Handoff.pdf
.venv-smt/bin/python smt/transfer/OMR-CharbelManih/download_checkpoint.py --output smt/checkpoints/original
.venv-smt/bin/python -m pytest -q smt/transfer/OMR-CharbelManih/test_evaluate_notes.py smt/test_arabic_training.py smt/test_training_contract.py
.venv-smt/bin/python smt/prepare_lab.py
.venv-smt/bin/python smt/train_arabic.py --output smt/runs/arabic_pilot_001 --minutes 30
```

Skip recovery if the transfer is already extracted. Recovery uses the system
`pdfdetach` utility and refuses to overwrite the recovered directory.

The output directory must be new. The trainer verifies loading, vocabulary IDs,
original weight slices and complete save/reload weight equality before updating.
It uses batch size one and no padding; larger batches are deliberately unsupported.
Encoder features are cached with a frozen ConvNeXt encoder. The entire decoder is
trainable. Cross-entropy compares logits from `ids[:-1]` against `ids[1:]` directly;
the historical model's convenience `labels` argument is never used.
All stages use the historical staff-spacing normalization: 9 pixels, first staff
line at y=57, bilinear resizing on a 256-pixel-high white canvas, grayscale /255.

Two training examples (`00011_L_s07`, `00014_L_s04`) provide the initial overfit
gate, with both -11/25 and +1/2 alterations visibly present. The gate requires at
least 95% complete-note and microtonal pitch recall with successful EOS and parsing.
It is an engineering threshold for this experiment, not a historical research
success criterion. If it fails, the script saves the evidence and stops. If it
passes, a fresh expanded model receives a fixed 300-update pilot at 5e-5. The
overfit phase uses 300 updates at 3e-4. The current trainer selects the best trained
checkpoint by validation complete-note F1, then microtonal pitch recall, then lower
note error rate, at `--validation-every` intervals. With the default 300-update
budget and 300-update interval, this is the final checkpoint. Each phase writes loss logs,
optimizer/RNG state, weights, raw free-running predictions and strict metrics.
The optimizer/RNG state corresponds to `last`; `best` can be an earlier update.

The first CPU full-data pilot used a fixed final checkpoint, 300 updates at 5e-5,
unit event weights and no validation selection. It failed to generalize: validation
complete-note recall fell from 111/187 to 75/187 and microtonal recall stayed 0/8.
It is retained as a negative result, not a recommended recognition checkpoint.

The follow-up GPU experiment is preregistered at 1,500 pilot updates, 1e-4 decoder
learning rate, fractional-event loss weight 4 and validation every 300 updates,
with a 30-minute training budget. Its overfit phase uses 600 updates at 3e-4.
It starts from the same released checkpoint and related-row initialization, not
from the failed CPU pilot. The loss weight applies only to exact AR note targets;
reported strict metrics remain unweighted. This changes several training settings
together and is a practical follow-up, not an isolated causal ablation.

The completed GPU run selected update 1,200. Validation: 138/187 complete notes,
F1 0.7244 and 4/8 microtonal pitches; original validation F1 was 0.5236. Test:
184/248 complete notes, precision 0.6866, F1 0.7132, NER 0.3710, 3/12 microtonal
pitches and 190/236 ordinary pitches. The original GPU test result was 179/248,
precision 0.5375, F1 0.6162, NER 0.6210, 0/12 microtonal pitches and 184/236 ordinary
pitches. Both test runs finished without parsing failures or truncation. GPU
floating-point behavior changed one complete-note match relative to the exact CPU
reproduction of 180/248; that historical result remains unchanged.

The selected checkpoint is `runs/gpu_pilot_001/pilot/best/`. The final-update
checkpoint and its optimizer state remain in the same pilot directory. The tiny
GPU overfit result is 50/50 complete notes and 8/8 microtonal pitches. This establishes
engineering learnability on two training images, not held-out recognition accuracy.

The default initialization copies a related natural note's embedding/output rows
for each new fractional event, or 4/4 for new meters. Entries without a supported
related token fall back to released-row means. This affects initial parameters
only; fractional labels and decoded values remain exact. `--initialization mean`
reproduces the earlier diagnostic initialization. Its normalized 300-update tiny
run reached 0/8 microtonal events; related-row initialization reached 8/8 and 49/50
complete notes. These are training-set results, not held-out accuracy.

## Encoding scope

`ar-kern-events-v1` preserves all 20,578 original IDs and appends 1,542 entries.
Ordinary explicit note tokens remain kern. Fractional events use, for example,
`AR_N_B4_A-11of25_Q1of2`. Exact rational alteration and duration are decoded before
grading, preserving -0.44 separately from -0.5. All 44 original reference event
lists round-trip exactly. Ordinary notes, rests, clefs, ordinary key signatures,
meters and bar boundaries are retained in the target sequence.

A preregistered reserve covers the seven note names, octaves 2–6, alterations
-11/25, -1/2 and +1/2, and 13 durations, plus meters with numerators 1–32 and
denominators 1, 2, 4, 8, 16 and 32. Additional observed tokens are fitted to TRAIN
only. Held-out labels never fit token IDs. Unsupported targets fail explicitly.

This pilot does not serialize all of MusicXML: ties, slurs, articulations, beams,
accidental appearance and page layout are outside its output contract. Grace
events retain zero duration, but not their graphical duration. Chords, polyphonic
timing and fractional key signatures are rejected. Custom `.arkrn` output is not
standard kern and must not be passed directly to a standard score importer.
This is an exact pitched-event learning experiment, not full-score reconstruction.

## Scientific limits

The legacy 26/8/10 splits are page-based. Underlying piece identities have not
been established, so validation/test are exploratory, not a leakage-proven unseen
benchmark. The two tiny training pairs were inspected by the assistant, not human
certified. Other labels retain their inherited annotation status. No new scan
transcriptions or renderer-certified reference pairs are claimed.

The untouched saved baseline is 180/248 complete notes, 0/12 exact microtonal
pitches, with 85 insertions. `runs/reproduced_baseline/` holds a separately saved
rescore. `runs/fresh_baseline/` also reproduces all ten native predictions exactly
after newline normalization and gives identical counts. Strict recall, precision,
note error rate, ordinary pitch recall, exact
microtonal recall, parse failures and truncated outputs accompany training results.
The proposed repeated-error discount is not implemented or used for selection.
An overfit gain demonstrates memorization capacity only; held-out metrics decide
whether this limited pilot improved recognition.

Run `python smt/write_report.py` to collect actual completed run
measurements into `runs/report.json` and `runs/comparison.csv`.

To recognize a new staff crop with the selected model:

```bash
.venv-smt/bin/python smt/predict_arabic.py /path/to/staff.png --checkpoint smt/runs/gpu_pilot_001/pilot/best --output smt/runs/new_staff
```

Use `--device cpu` for CPU execution. The output directory must be new. Output
contains raw `.arkrn`, token JSON and parsed exact-event JSON, without a reference
score or automatic correction. This supports the trained staff-crop geometry,
not arbitrary unsegmented book pages. It does not export full MusicXML.

## Continuing training

`train_more.py` continues the selected weights without resizing the vocabulary or
changing the data split. It checks every training/validation pair fingerprint and
reproduces the parent validation scores before updating. It starts fresh AdamW
state because the parent's saved optimizer belongs to update 1,500, whereas its
selected weights belong to update 1,200. Encoder features remain frozen and the
exact fractional-event loss weight stays at 4.

```bash
.venv-smt/bin/python smt/train_more.py --parent smt/runs/gpu_pilot_001 --output smt/runs/gpu_continuation_001 --steps 6000 --lr 0.00005 --validation-every 500 --minutes 15
```

This continuation uses seed 17, a lower decoder learning rate, and validation every
500 additional updates. The parent is included as candidate zero. Selection uses
the same complete-note F1, microtonal recall and NER ordering as before; test data
is evaluated only after selection. Both the final weights and validation-selected
weights are retained, with source snapshots, optimizer/RNG state and raw outputs.

The completed continuation ran all 6,000 additional updates in 147.5 seconds,
including validation and final evaluation. Validation selected additional update
1,000 (2,200 cumulative selected updates), with F1 0.7760 versus the parent's
0.7244. Its test result is 200/248 complete notes (80.65% recall), 200/244 precision
(81.97%), F1 0.8130, NER 0.2056 and 201/236 ordinary pitches. There were no parse
failures or truncated outputs. Exact microtonal recognition fell from the parent's
3/12 to 2/12; the new model is not an improvement on every metric. Both are saved.

Use `runs/gpu_continuation_001/pilot/best/` for the extended checkpoint, or retain
`runs/gpu_pilot_001/pilot/best/` for the previous result. The newest test set was
evaluated once after the continuation's validation selection. It remains the same
exploratory test set already used in earlier experiments.

## Raw-scan Arabic expansion

`expand_arabic_data.py` implements the requested raw scan → SMT draft → deliberately
authored microtonal XML → MuseScore import → PNG plus re-exported XML workflow.
It uses the raw Documents/Dataset files, verifies their source hashes, deskews
derived page crops, and recognizes two staffs from each of 006_right, 008_left,
011_left and 014_left. These are already training-source pages. The raw scans,
draft predictions, authored XML and every synthetic edit are preserved separately.

Four variants from each of eight staff drafts give 32 new synthetic exercises.
Each has 16 pitched events and at least eight fractional events, with explicit
accidentals, ordinary keys, complete 8/8 or 15/16 bars, and rest padding. The
authored dyadic rhythm and planted pitches are intentional edits, not claimed
corrections of the book. Existing -11/25 slash-flat and +1/2 quarter-sharp semantics
are preserved exactly. All 512 pitched events survived MuseScore import/re-export
unchanged; measure durations and glyph names were checked. All final ink is kept,
including ledger lines and high stems. Source transcription remains unverified.

The official MuseScore 4.7.7 x86_64 AppImage SHA256 is
`8597105814359676483807ce4c4051eaf439bd723ebccaa9160632f56c05a02d`.
The extracted application is `tools/musescore/squashfs-root/AppRun`; rendering uses
`-platform offscreen -r 150 -j job.json`. Version 4.7.7 rejects the historical `-s`
flag. Each batch job exports MusicXML, PNG and SVG from one imported score.

All 32 image/XML pairs were inspected on eight review sheets with adjacent exact
event tables. `visual_review.json` records AI review and SHA256 hashes per pair;
this is not independent human certification. `admit_expansion.py` refuses stale,
missing or rejected reviews and checks vocabulary coverage before copying pairs
into the combined dataset. The original 26/8/10 pairs are copied without changes;
all 32 new pairs are train-only. The combined training set has 1,218 pitched events,
including 295 fractional events (-11/25: 154, +1/2: 141), versus 35 previously.

Artifacts:

- `datasets/arabic_expansion_v1/paired_dataset/`: admitted 58/8/10 dataset.
- `datasets/arabic_expansion_v1/manifest.json`: generation and admission records.
- `datasets/arabic_expansion_v1/visual_review.json`: image-level review evidence.
- `datasets/arabic_expansion_v1/review_01.png` through `review_08.png`: previews.
- `datasets/arabic_expansion_v1.zip`: portable dataset and provenance package.

`train_expansion.py` continues the previous selected checkpoint with unchanged
vocabulary and frozen encoder, interleaving original examples and new synthetic
examples. A two-new-example overfit test passed with 32/32 notes and 18/18 exact
microtonal pitches. The actual full-data run resets to the parent weights, uses
5,000 updates at 5e-5, seed 29, fractional-event loss weight 4 and validation every
500 updates. Selection maximizes exact validation microtonal recall, then note F1,
while requiring note F1 to remain within 0.05 of the parent's validation F1. The
parent is included as candidate zero. The test set is evaluated after selection.

The selected Arabic-focused result is 5/8 validation microtonal pitches, with note
F1 0.7514. Test: 4/12 exact microtonal pitches (33.3%), 193/248 complete notes
(77.8% recall), 193/251 precision (76.9%), F1 0.7735, NER 0.2581, no parse failures
or truncation. This improves the parent's 2/12 microtonal recognition at the cost
of its 80.6% complete-note recall. Synthetic training recognition is separately
reported: 199/260 microtonal pitches, not a held-out accuracy result.

The checkpoint is `runs/gpu_arabic_expansion_001/pilot/best/`. Keep
`runs/gpu_continuation_001/pilot/best/` when comparing the prior overall performance.
Neither result establishes generalization to unseen pieces or reliable recognition
of raw book scans. All source-page families used by the expansion remain in train;
underlying piece identities and the legacy split's independence remain unresolved.


## Local V2 continuation and leakage controls

The active dataset is now `datasets/arabic_expansion_v2/paired_dataset/` (90/8/10).
See [DATASETS.md](DATASETS.md) for release lineage, hashes, provenance, audit limits,
all new measurements and the ordinary-note/microtonal tradeoff. All data stays
local, as requested; do not upload it without a new request.

`expand_arabic_data.py --staff-start 2 --variant-start 4` selects additional raw
staffs and new exercise variants. `merge_expansions.py` verifies admitted hashes
and rejects conflicting IDs or split changes. `register_datasets.py` refreshes the
local registry without double-counting the shared original 44 pairs.

`audit_dataset.py DATASET --output AUDIT.json` checks review freshness, hashes,
source-page/spread isolation, exact event duplicates and image similarity flags.
The trainer now invokes it before updates. Its `--minimum-validation-f1` argument
can fix a guard relative to an earlier baseline across continuations. For V2 it
was 0.7259562841530054; selection used validation only and chose update 7,500 of
8,000. Save/reload and inherited held-out fingerprints were verified. The new
checkpoint is `runs/gpu_arabic_expansion_002/pilot/best/`; exact Arabic pitch recall
is 8/12, complete Arabic events 7/12, with the limitations in DATASETS.md.
