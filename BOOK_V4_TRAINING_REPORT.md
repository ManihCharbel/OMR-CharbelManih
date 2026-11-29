# Arabic Book V4 training results

Each run used five full passes through the same 3,559 V4 training pairs and all 1,065 validation pairs for selection. The selection criterion was decoded complete-note F1, then exact Arabic pitch plus duration recall, then Arabic pitch precision. The previous checkpoint was eligible. The test split was loaded only after checkpoint selection was written to metadata.

The rows represent three phases. **Native** is the released upstream checkpoint
before local training. **Parent** for SMT, CRNN and Zeus is the selected
checkpoint **after small-dataset Arabic training** on V2 or V3. **Selected**
is the checkpoint after large-dataset V4 training. Page-omr skipped the
small-dataset training phase, so its parent is the released checkpoint.
All rows here are scored on V4 rather than the earlier small test.

## Full V4 test (702 pairs)

| Model | Checkpoint | Overall pitch + duration | Arabic pitch | Arabic pitch + duration | Arabic pitch precision | Failed decodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SMT | native | 397/15,748 (2.52%) | 0/2,520 (0.00%) | 0/2,520 (0.00%) | 0.00% | 631 |
| SMT | parent | 5,130/15,748 (32.58%) | 688/2,520 (27.30%) | 591/2,520 (23.45%) | 17.50% | 1 |
| SMT | selected | 14,703/15,748 (93.36%) | 2,162/2,520 (85.79%) | 2,160/2,520 (85.71%) | 94.49% | 0 |
| CRNN | native | 3,055/15,748 (19.40%) | 0/2,520 (0.00%) | 0/2,520 (0.00%) | 0.00% | 62 |
| CRNN | parent | 5,799/15,748 (36.82%) | 533/2,520 (21.15%) | 328/2,520 (13.02%) | 14.49% | 19 |
| CRNN | selected | 12,960/15,748 (82.30%) | 835/2,520 (33.13%) | 801/2,520 (31.79%) | 63.55% | 0 |
| Zeus | native | 9,619/15,748 (61.08%) | 0/2,520 (0.00%) | 0/2,520 (0.00%) | 0.00% | 17 |
| Zeus | parent | 10,000/15,748 (63.50%) | 2,161/2,520 (85.75%) | 1,782/2,520 (70.71%) | 41.87% | 1 |
| Zeus | selected | 14,244/15,748 (90.45%) | 2,127/2,520 (84.40%) | 2,086/2,520 (82.78%) | 72.89% | 0 |
| page-omr | native | 261/15,748 (1.66%) | 0/2,520 (0.00%) | 0/2,520 (0.00%) | 0.00% | 162 |
| page-omr | parent | 261/15,748 (1.66%) | 0/2,520 (0.00%) | 0/2,520 (0.00%) | 0.00% | 162 |
| page-omr | selected | 13,462/15,748 (85.48%) | 1,993/2,520 (79.09%) | 1,939/2,520 (76.94%) | 78.07% | 1 |

## Source spreads 52 and 78 (148 pairs)

These spreads were outside the older SMT, CRNN and Zeus benchmark split anchors. The archived page-omr pilot previously ran inference on a crop from spread 78. Five other test spreads were used by older exploratory benchmarks. Spread 52 neighbors spread 53, which has a historical train anchor. The same two spreads are reported for all models.

| Model | Checkpoint | Overall pitch + duration | Arabic pitch | Arabic pitch + duration | Arabic pitch precision | Failed decodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SMT | native | 12/3,320 (0.36%) | 0/504 (0.00%) | 0/504 (0.00%) | 0.00% | 146 |
| SMT | parent | 1,212/3,320 (36.51%) | 146/504 (28.97%) | 120/504 (23.81%) | 20.89% | 0 |
| SMT | selected | 3,107/3,320 (93.58%) | 424/504 (84.13%) | 423/504 (83.93%) | 91.97% | 0 |
| CRNN | native | 630/3,320 (18.98%) | 0/504 (0.00%) | 0/504 (0.00%) | 0.00% | 8 |
| CRNN | parent | 1,076/3,320 (32.41%) | 109/504 (21.63%) | 59/504 (11.71%) | 13.78% | 5 |
| CRNN | selected | 2,778/3,320 (83.67%) | 178/504 (35.32%) | 169/504 (33.53%) | 62.24% | 0 |
| Zeus | native | 2,128/3,320 (64.10%) | 0/504 (0.00%) | 0/504 (0.00%) | 0.00% | 3 |
| Zeus | parent | 2,454/3,320 (73.92%) | 437/504 (86.71%) | 358/504 (71.03%) | 63.70% | 0 |
| Zeus | selected | 3,092/3,320 (93.13%) | 420/504 (83.33%) | 415/504 (82.34%) | 85.19% | 0 |
| page-omr | native | 70/3,320 (2.11%) | 0/504 (0.00%) | 0/504 (0.00%) | 0.00% | 21 |
| page-omr | parent | 70/3,320 (2.11%) | 0/504 (0.00%) | 0/504 (0.00%) | 0.00% | 21 |
| page-omr | selected | 2,944/3,320 (88.67%) | 418/504 (82.94%) | 411/504 (81.55%) | 80.54% | 1 |

## Checkpoint lineage and artifacts

| Model | V4 updates attempted | V4 updates in selected checkpoint | Selected epoch | Run metadata |
| --- | ---: | ---: | ---: | --- |
| SMT | 2,250 | 2,250 | 5 | [metadata](smt/runs/book_v4_002/metadata.json) |
| CRNN | 1,555 | 1,555 | 5 | [metadata](crnn/runs/book_v4_002/metadata.json) |
| Zeus | 1,145 | 1,145 | 5 | [metadata](zeus/runs/book_v4_002/metadata.json) |
| page-omr | 1,485 | 891 | 3 | [metadata](artifacts/page_omr/runs/book_v4_002/metadata.json) |

Updates are optimizer steps in the V4 run. Historical selected updates are recorded separately in [project memory](EXPERIMENT_MEMORY.json). Run folders contain checkpoint weights, tokenizer mappings, last-epoch optimizer state, validation curves, native/parent/selected test predictions and per-note alignments. [CSV comparison](artifacts/book_v4_training/comparison.csv), [per-accidental counts](artifacts/book_v4_training/alteration_breakdown.csv) and [historical metadata index](artifacts/book_v4_training/historical_run_index.json) are available locally. The previous selected checkpoints are also summarized on their original test in [historical selected scores](artifacts/book_v4_training/historical_selected_scores.json).

## Experimental details

- SMT and page-omr update the decoder while keeping their image encoders frozen. CRNN and Zeus update the image encoder and sequence model, with batch-normalization running statistics held fixed. Warm starts use the previously selected Arabic checkpoints for SMT, CRNN and Zeus. Page-omr starts from its archived native checkpoint.
- Existing token IDs are preserved. New vocabulary entries come from training targets or the pre-existing fixed notation reserves. Page-omr uses the existing BPE tokenizer plus exact AR-KERN event tokens and resizes staff images to a 672 × 112 canvas. Metrics use the same note alignment implementation for all four models.
- Autoregressive predictions without EOS at the fixed limit are scored as empty. Limits are 192 tokens for SMT, 260 for Zeus, and 320 sequence positions for page-omr. CRNN uses greedy CTC decoding. Native SMT often exceeds its fixed limit or produces multiple spines, so its V4 native score is sensitive to the evaluation setup.
- The split verification checked source-family and original-file grouping, neighboring spread buffers, exact duplicates and melody/image similarity. The test spreads have no recorded historical train anchor. Undetected composition overlap and upstream pretraining exposure remain possible.
- V4 measures performance on rendered exercises. Zeus helped supply melody seeds, so the corpus may favor its transcription style. Accuracy on the original scans and on notation without planted fractional signs is unmeasured.
- Oemer is a historical exploratory segmentation and rule pipeline. Its training needs segmentation and symbol labels, and its exporter supports only integer accidentals. It is outside this paired image–MusicXML fine-tuning experiment.

The first launch attempts are retained as diagnostic logs:

- [crnn/runs/book_v4_001.log](crnn/runs/book_v4_001.log) — Metric pooling included undefined per-example rates; stopped before updates.
- [zeus/runs/book_v4_001.log](zeus/runs/book_v4_001.log) — Metric pooling included undefined per-example rates; stopped before updates.
- [smt/runs/book_v4_001.log](smt/runs/book_v4_001.log) — Metric pooling included undefined per-example rates; stopped before updates.
- [artifacts/page_omr/runs/book_v4_001.log](artifacts/page_omr/runs/book_v4_001.log) — Notation converter dependency missing in GPU environment; stopped before updates.
