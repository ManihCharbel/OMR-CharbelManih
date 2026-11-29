# Arabic OMR: pretrained SMT baseline

This project tests an independent alternative to homr on Arabic music notation.
It uses the released **Sheet Music Transformer (SMT), smt-grandstaff** checkpoint.
Original reference MusicXML stays unchanged; the model produces extended kern,
and an evaluator compares their musical note events. **No fine-tuning has been performed.**

## Completed test results

All **10 supplied test examples** completed on CPU. There are 248 reference
pitched-note events, including 12 microtonal events. Total measured processing
time was approximately 219 seconds (3 minutes 39 seconds).

| Measure | Result |
|---|---:|
| Complete-note recall: pitch AND duration correct | **72.58% (180/248)** |
| Complete-note precision | 54.05% (180/333) |
| Complete-note F1 | 61.96% |
| Note error rate, lower is better | 61.69% |
| Pitch recall, all reference notes | 74.19% |
| Duration recall | 90.32% |
| Ordinary-note pitch recall | **77.97% (184/236)** |
| Microtonal pitch recall | **0% (0/12)** |
| Microtonal complete-note recall | 0% (0/12) |
| Ordinary-note error rate | 59.75% |
| Microtonal note error rate | 100% |

Counts: **180 correct, 68 substitutions, 0 deletions, 85 insertions**. Extra notes
explain why recall is substantially higher than precision. Do not call 1 minus
note error rate an accuracy score.

These are **exploratory results on clean rendered staff images with unverified
source annotations**. They are not an original-book-scan benchmark. Two test
images were inspected during setup, and piece-level separation has not been
established. The supplied page-level splits are preserved. See the limitations
in [the evaluation explanation](docs/METRICS.md).

## Read the explanations

- [How the exact selected model works](docs/MODEL.md)
- [Metrics, worked examples, Arabic scores, and the original SMT evaluation](docs/METRICS.md)
- [Dataset provenance and checks](docs/DATASET.md)
- [Why this checkpoint struggles: measured error diagnosis and controlled checks](docs/DIAGNOSIS.md)
- [Machine-readable final summary](reports/baseline/summary.json)
- [Per-image scores](reports/baseline/results.csv)
- [Aligned mistakes with reference measure locations](reports/baseline/details.json)
- [Run settings and input fingerprints](reports/baseline/run_metadata.json)

## Dataset

`data/staff_dataset/` contains the original ZIP's contents, byte-for-byte:
44 PNG/MusicXML/token triples, split lists, metadata, and preview images.
There are 26 train, 8 validation, and 10 test examples. All examples remain
available, including Arabic accidentals. The original `.tokens` files came
from the teammate's pipeline; they are **not SMT labels** and are not used here.

Across all splits there are 1,141 pitched-note events: 35 use alteration -0.44
and 20 use +0.5. These values are never rounded or replaced with Western notes.
The current checkpoint lacks corresponding microtonal output classes, so its
zero exact microtonal recall reflects an output-representation limitation as
well as any visual-recognition issues.

## Reproduce the CPU test

Use standard CPython 3.12. From the repository root:

```sh
python -m venv .venv
# Activate .venv using your operating system's activation command.
python -m pip install -r requirements.txt
python download_checkpoint.py
python -m pytest -q
python evaluate_dataset.py --model checkpoints/smt-grandstaff --split test --output reports/reproduced
```

The model is loaded once per batch. The default inference preprocessing matches
staff spacing to 9 pixels and the first staff line to vertical position 57,
based on a published GrandStaff control and a validation check. It preserves
aspect ratio and pads with white; it never crops notation or edits XML. Use
`--raw-size` for a separately named unnormalized experiment. Source images stay
unchanged. Greedy decoding is limited to 512 output tokens; failures stay visible.

To recompute the published metrics without running the model:

```sh
python rescore_saved.py --dataset data/staff_dataset --report reports/baseline
```

The released checkpoint is pinned to commit
`2eb5a45c29d63bdf063cd0427175f57675e7da9e` and its weights are checked by SHA256.
Its compatible source is pinned to SMT commit
`fdeb7c371e1614f57a041a2e77895f47ff22e619`.
The loader refuses missing, unused, or mismatched weights. The only vendor
change limits a nontrainable positional tensor's allocation to the used feature
bounds; the values used during prediction are unchanged.

## Verification and status

The evaluator has **20 passing pytest cases**. An independent music21 check
matched the pitch/duration multiset of all 58 notes in a published Western
control. SMT matched 58/58 control notes; this single control verifies the setup,
not general recognition accuracy. All 44 references parsed and their note counts
matched the dataset audit. Byte-level source preservation is recorded in
`reports/source_integrity.json`.

Full paper-style CER/SER/LER utilities are supplied in `paper_metrics.py`, but
are **not claimed as measured on this lab dataset**: they require equivalent
reference and predicted kern serializations. The published main result is
note-event evaluation with exact XML reference pitches. See docs for why the
two types of score must not be conflated.

Fine-tuning is deferred until explicitly requested. No new vocabulary or trained
Arabic model is claimed. Large pretrained weights and environments are excluded;
the downloader reproduces the exact checkpoint.

## Sources and licenses

- [Official SMT repository](https://github.com/antoniorv6/SMT)
- [Original SMT paper, including Section 4.3 metrics](https://arxiv.org/html/2402.07596v2)
- [Checkpoint](https://huggingface.co/antoniorv6/smt-grandstaff)
- [Exact model source used](https://github.com/antoniorv6/SMT/blob/fdeb7c371e1614f57a041a2e77895f47ff22e619/smt_model/modeling_smt.py)
- [Exact upstream metric tokenization](https://github.com/antoniorv6/SMT/blob/fdeb7c371e1614f57a041a2e77895f47ff22e619/eval_functions.py)
- [Official kern representation](https://www.humdrum.org/Humdrum/representations/kern.rep.html)

Vendored SMT code retains its [MIT license](vendor/LICENSE-SMT). The dataset is
provided by the project team; including it here does not establish a new license
for its underlying musical works or scans.
