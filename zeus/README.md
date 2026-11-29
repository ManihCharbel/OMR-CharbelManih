# Zeus: an independent recurrent-attention OMR experiment

This experiment uses the authors' **Zeus solo26** model and official
`ayce-2026-08-03.model` weights. It has a residual CNN, residual bidirectional
LSTM encoder, Bahdanau attention and an autoregressive LSTM decoder. Its LMX
output decomposes pitch, duration and accidental. It uses neither a Transformer
nor CTC, and no SMT, PrIMuS CRNN or HOMR model weights.

Official source: <https://github.com/OmniOMR/zeus>, commit
`02f2579811c4cb3a248ed59618fa6400b1774bff`. Original paper:
<https://doi.org/10.1007/978-3-031-70552-6_4>.
Pinned LMX commit: `87fca1c38bda83bc032596ab00af28412f92941d`.
The source is MIT; the selected official checkpoint is **CC BY-NC-SA 4.0**.
The original checkpoint and its license are retained. URLs, hashes, pretraining
description and rejected alternatives are in `research_sources.json`.

## Completed results

Completed **22,000 full-data updates across three arms**, plus three discarded
500-update engineering gates and ten discarded timing updates. Validation
selected **update 5,500 of the visual-format arm**, trained from native weights
on 138 staffs (2,885 pitched events, 655 fractional). The selected model's lineage
contains 5,500 full-data updates, not the sum of all attempted experiments.
The two 8,000-update semantic-suffix arms retained their native candidates.

| Metric | Native baseline | Selected adapted model |
| --- | ---: | ---: |
| Legacy complete pitch + duration | 184/248 (74.2%) | **194/248 (78.2%)** |
| Legacy fractional pitch | 0/12 | **11/12 (91.7%)** |
| Legacy fractional pitch + duration | 0/12 | **8/12 (66.7%)** |
| Synthetic complete pitch + duration | 124/384 (32.3%) | **229/384 (59.6%)** |
| Synthetic fractional pitch | 0/64 | **54/64 (84.4%)** |
| Synthetic fractional pitch + duration | 0/64 | **45/64 (70.3%)** |

Legacy complete-note precision is 78.9%, F1 0.7854. Fractional pitch precision is
**11/24 (45.8%)**, because 13 ordinary legacy notes receive false fractional
alterations. Synthetic fractional pitch precision is **54/115 (47.0%)**; 54
ordinary notes receive false fractionals, plus two fractional insertions and
five wrong fractional pitches aligned to microtonal references. High recall is
therefore not a claim of reliable accidental recognition.

The same legacy references give SMT's Arabic-focused checkpoint 191/248 complete
notes and 8/12 fractional pitches; the latest CRNN gives 193/248 and 3/12. Zeus
has higher fractional recall in this experiment. The separate SMT overall-focused
checkpoint still has higher complete-note recall, 200/248 (80.6%). Different
pretraining, targets, training subsets and selection histories prevent a causal
architecture ranking.

Current checkpoint: **`runs/visual_targets_004/pilot/best.pt`**.
`experiment_summary.json`, `runs/before_after.csv` and each run's metadata retain
all before/after and rejected-arm results. `runs/arabic_error_analysis.json`
retains every aligned fractional event and ordinary false fractional prediction.

### What worked and what still fails

The native vocabulary and decoder could not express the signs. Extending them
and actually training the model produced transfer to the held-out source
groups. Keeping the pretrained visual grammar and removing ambiguous training
targets worked better on validation than forcing a new semantic suffix after
every pitched note. That experiment bundles multiple changes and does not prove
which one caused the difference, or that recurrent attention alone beats CTC.

The selected model recognizes all eight validation fractional pitches and their
durations. On the legacy test it gets slash-flat **8/8** pitches (5/8 complete)
and quarter-sharp **3/4** (3/4 complete). The one missed fractional pitch is C5
+1/2 with duration 1/12, decoded as natural D5 with duration 1/8. Three other
fractionals have correct pitch but incorrect duration. The final selected model
needed **zero ambiguous-note drops** on validation and either test, so its gains
are not produced by the conflict-recovery filter. On the synthetic test,
both alteration types have **27/32** correct pitches.

Of the 13 false fractional legacy notes, nine have explicitly mispredicted signs
and four inherit a fractional alteration from an earlier predicted sign. None
matches the recorded reference ambiguity cases. Only three of the 54 synthetic
false fractionals match those ambiguities; those reference limitations do not
explain most of the model's false positives. The weighted fractional objective
and replay are plausible contributors to overprediction, not isolated causes.

All three runs passed actual-update/source/parent checks; all **188** original
image/reference pairs and cached arrays retain their hashes. Both first CNN and
head weights changed in the visual arm; vocabulary additions came only from
training. Reload exactly reproduced selected validation. **Eight contract tests
passed.** CPU single-image inference also matches the saved GPU token stream on
a fixed validation example.

`runs/rendered_validation_comparison/comparison.png` shows that example's
reference and native/adapted predictions. All three streams survived MuseScore
import/re-export with exact pitched events unchanged. AI visual inspection sees
the recovered fractional sign **and** an extra sign, wrong meter and rhythm
errors in the adapted output. This is an illustrative failure/success case,
not aggregate accuracy or a certified full-score reconstruction. Its renders
are never used as training references.

## Baseline saved before adaptation

| Fixed evaluation | Complete pitch + duration | Exact fractional pitch |
| --- | ---: | ---: |
| Legacy, 10 staffs | 184/248 (74.2%) | 0/12 |
| Separate synthetic, 16 staffs | 124/384 (32.3%) | 0/64 |
| Validation, eight staffs | 132/187 (70.6%) | 0/8 |

Raw native predictions, MusicXML, exact alignments and pooled metrics are under
`runs/native_baseline_001/`. The checkpoint's 168-token vocabulary has neither
`slash-flat` nor `quarter-sharp`; its native decoder also lacks fractional
accidental semantics. Zero exact Arabic pitch recall is therefore an output
representation limitation before adaptation, not evidence that the image
encoder cannot distinguish those signs.

## Runtime and conversion verification

The unchanged upstream graph loads under existing TensorFlow 2.18 with an isolated
legacy-Keras 2.18 compatibility layer. Upstream declares TF 2.12/Python 3.10;
this compatibility runtime is recorded rather than described as the original
training runtime. A larger isolated TF-2.12/CUDA installation was interrupted
before use. Previous experiment environments were not modified.

Actual local GPU training uses an independently converted PyTorch execution of
this same Zeus graph. **All 34 native decoded outputs match exactly**. Native
encoder features and teacher-forced logits were compared too; maximum logit
error is about 0.000031. See `runs/conversion_verification.json`. The conversion
preserves TF stride-two SAME padding, NHWC flattening order, residual summed
bidirectional LSTMs and the attention query's hidden/cell-state ordering.

Image preprocessing remains the official TF resize: **height 96**, width capped
at 1500, antialiasing, white equal to one. Documentation elsewhere in upstream
mentions a different solo height, so the actual checkpoint configuration is the
authority. Native and GPU paths consume identical hashed cached arrays.
The training runtime is the existing pinned `.venv-smt`; sharing a Python runtime
does not share SMT model code or weights. Native decoding uses `.venv-crnn` plus
the isolated `tools/native-runtime` layer. Both dependency inventories are saved
in this folder.

## Data and an additional quality finding

The existing V3 corpus has 154 training, eight validation and ten legacy test
staffs. The separate synthetic test has 16 staffs. All data remains under
`../datasets/`, outside model folders. No new labelled images were created in
this experiment: the caches and LMX files are derived views of existing pairs.

An exact LMX roundtrip check exposed **21 cases** in which glyph-based fractional
accidental carry disagrees with saved semantic pitch values: 16 training, one
validation and four test cases. An additional initial failure was an unsupported
meter numerator, 20. References and images remain unchanged. The event-level
disagreements are in `runs/visual_semantic_disagreements.json`.

The prior MuseScore/XML pitch roundtrips and AI image reviews did not establish
that every sheet was musically unambiguous. In particular, a later note can have
a natural semantic pitch without a visible cancellation after a fractional sign.
This is a data limitation relevant to earlier models too, not a reason to
silently rewrite held-out ground truth.

`datasets/zeus_lmx_v1` adds a separate exact alteration suffix to each pitched
note, while retaining visual accidental tokens. It roundtrips exact pitch and
duration for **all 188 existing pairs**. This makes semantic labels representable,
but cannot make an ambiguous image visually unambiguous.

`datasets/zeus_visual_lmx_v1` instead retains the pretrained visual LMX grammar.
It excludes the 16 ambiguous **training-only** cases, leaving 138 training
staffs, and verifies exact visual-to-semantic roundtrip on every admitted target.
It never changes validation/test membership, references or images. Its quarantine
file records source hashes and reasons. These views add zero new labelled images.

## Recorded training experiments

Every experiment begins with a two-staff overfit engineering gate. It must
recover at least 95% of complete notes and fractional pitches. Those 500-update
gate weights are discarded before full training. Gates already demonstrated
32/32 complete notes and 18/18 fractional pitches, establishing that the adapted
representation and loss can learn fractional labels.

- `arabic_adaptation_002`: 8,000 updates from verified native weights, frozen
  encoder, exact semantic suffixes, learning rate 1e-4.
- `visual_adaptation_003`: 8,000 updates from run 002's fixed last checkpoint,
  learning rate 3e-5, encoder 3e-6, unchanged semantic targets. Adds explicit
  per-note decoding recovery and keeps the native candidate available.
- `visual_targets_004`: 6,000 updates from verified native weights, visual-only
  LMX targets, the 138-staff training-only quality filter, learning rate 3e-5,
  encoder 3e-6. This arm changes representation and the training subset together;
  it does not isolate their separate causal effects.

Seed 53; AdamW; fractional visual/semantic tokens have loss weight four; legacy
microtone staffs receive threefold replay. Encoder running BN moments are held
fixed. The full encoder can update its learned parameters in runs 003–004.
Protocols, source snapshots, parent hashes, training curves, last weights and
optimizer states are retained. Vocabulary additions use training labels only.

Selection maximizes validation fractional-pitch recall, then complete-note F1
and lower note error rate, with the starting native candidate included. The
fixed F1 floor is native validation F1 minus 0.03: **0.689346**. Trained models
that gain microtones while losing too much ordinary recognition are not promoted.
Both tests are scored only after validation selection. Failed trials remain in
the record.

An early strict decoder discarded a whole staff when one note contained
conflicting alteration suffixes. The later decoder drops only that ambiguous
predicted note and records a warning. Every reference note remains in the metric
denominator; no replacement pitch is invented. Parser recovery and optimization
are distinct changes, with starting validation measured before further training.

## Reproduce and use

From the repository root, use `zeus/predict.py` with a saved checkpoint:

```bash
.venv-smt/bin/python zeus/predict.py --image path/to/single_staff.png --checkpoint path/to/checkpoint.pt --output zeus/runs/my_prediction --device cpu
.venv-smt/bin/python -m pytest zeus/test_contract.py -q
```

Reproduce the selected visual-format experiment into a new directory:

```bash
.venv-smt/bin/python zeus/train.py --output zeus/runs/reproduce_visual --parent zeus/checkpoints/pretrained_torch.pt --visual-targets --training-quarantine datasets/zeus_visual_lmx_v1/quarantine.json --train-encoder --recover-conflicts --minimum-validation-f1 0.6893460490463215 --steps 6000 --lr 0.00003 --gate-steps 500
```

It saves the raw LMX stream, predicted MusicXML, exact semantic events, input and
checkpoint hashes, EOS state and decoder warnings. Images stay untouched.
Predictions are unverified outputs and are not admitted as new reference labels.
Notation completeness, ties, accidental glyph consistency, measure timing and
engraving are outside the shared exact pitched-event scoring contract.

## Limits

Both existing test sets have already been evaluated: these are **reused
exploratory tests**, not a fresh final benchmark. They remain outside gradients,
vocabulary construction, training-only quarantine and checkpoint selection.
Repeated experiment choices can also overfit the eight validation microtones.
Source-spread checks pass, but composition identities and upstream pretraining
overlap are unresolved. Authored synthetic exercises are not certified
transcriptions of the raw book. Raw-book accuracy is still unmeasured.

All work remains local. Read `../EXPERIMENT_MEMORY.json` for the cumulative
record across SMT, CRNN and Zeus.
