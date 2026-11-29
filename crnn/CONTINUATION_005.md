# Additional Arabic CRNN training — 2026-11-17

Completed 20,000 additional full-data updates from the previously selected CRNN,
plus a discarded 600-update two-example engineering gate. This brings attempted
full-data training across all CRNN experiments to 33,000 updates; it does not mean
all those updates belong to the selected checkpoint's lineage.

The new experiment trains both CNN and recurrent layers, replays the original
microtonal training staffs threefold, and uses random image scales, padding
translations, mild blur and noise on training tensors only. No dataset files or
labels were changed; augmentation creates no new labelled examples. Learning
rate: 3e-5 for recurrent layers/head, 6e-6 for CNN. Seed 41, batch one, native
running-statistics batch normalization retained, fresh AdamW from parent weights.

Checkpoint selection was declared before training: maximize validation Arabic
pitch recall, then complete-note F1 and lower NER, with F1 at least the parent's
0.7629427793 minus 0.03. Include the parent as candidate zero. All candidates had
0/8 validation Arabic pitch recall. Validation therefore selected update **12,000**
by F1: 0.80109, versus 0.76294 before continuation. The final update at 20,000
was not selected. Save/reload reproduced the selected validation metrics exactly.
Only then was that checkpoint scored on the fixed exploratory test.

| Test metric | Previous CRNN | Selected continuation |
| --- | ---: | ---: |
| Exact Arabic pitch | 1/12 (8.3%) | **2/12 (16.7%)** |
| Exact Arabic pitch and duration | 1/12 (8.3%) | 1/12 (8.3%) |
| -11/25 pitch | 0/8 | 1/8 |
| +1/2 pitch | 1/4 | 1/4 |
| All notes: exact pitch and duration | 189/248 (76.2%) | 188/248 (75.8%) |
| All notes: pitch alone | 210/248 (84.7%) | 205/248 (82.7%) |
| Complete-note precision | 189/243 (77.8%) | 188/245 (76.7%) |
| Complete-note F1 | 0.76986 | 0.76268 |
| False fractional pitches on ordinary references | 8 | 6 |
| Predicted fractional events | 9 | 9 |
| Exact Arabic pitch precision | 1/9 (11.1%) | 2/9 (22.2%) |

This gains one correct microtonal pitch, with wrong duration on the recovered
slash-flat. It does not improve complete Arabic events, and ordinary recognition
slightly declines. Zero validation Arabic recall and only 12 test microtones mean
this is **not evidence of reliable Arabic generalization**. The selected model
still recognizes 406/427 synthetic training microtones (95.1%), illustrating the
large training/held-out gap. These training scores are not test accuracy.

The corpus remains 90/8/10; every input, preprocessed array, target and split hash
matched the parent, and held-out image/XML hashes matched the untouched native
baseline. Augmentation never runs during validation/test. Existing limitations
remain: unverified legacy references, unknown piece boundaries and a test reused
across exploratory rounds. No new untouched benchmark is claimed.

Artifacts:

- `runs/augmented_arabic_005/pilot/best.pt`: selected checkpoint; parent retained.
- `runs/augmented_arabic_005/metadata.json`: exact setup, all metrics and selection.
- `runs/augmented_arabic_005/verification.json`: source/hash/reload checks.
- `runs/augmented_arabic_005/pilot/`: all validation candidates' measurements,
  raw outputs, alignments, final/selected weights and optimizer state.
- `runs/comparison/before_after.csv` and `error_analysis.json`: every completed round.
- All 18 selected validation/test predictions have exact-event MusicXML exports;
  non-graded notation omissions remain disclosed.

Seven CRNN contract tests pass, including the new augmentation guard checking
that source tensors stay unchanged, values remain valid, image content remains
present and CTC alignment capacity is preserved. The selected model, parent
checkpoint and source snapshots were verified. All data and models stay local.

Reproduce into a new directory from the repository root:

```bash
.venv-smt/bin/python crnn/train.py --output crnn/runs/new_augmented_trial --parent crnn/runs/arabic_adaptation_002/pilot/best.pt --steps 20000 --lr 0.00003 --gate-steps 600 --legacy-micro-replay 3 --arabic-first --train-cnn --augment
```
