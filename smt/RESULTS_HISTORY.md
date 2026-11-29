# Arabic music OMR experiments

## Local dataset V2 and further Arabic training — 2026-11-17

Created and visually reviewed 32 more synthetic exercises from eight additional
raw training staffs, then merged them with V1. The active local dataset has 108
pairs: 90 training, 8 validation and 10 test, including 64 unique synthetic pairs
and 462 training microtonal events. Nothing was uploaded; the user cancelled the
GitHub request. Dataset identities, hashes, lineage and audit limits are recorded
in [experiments/smt/DATASETS.md](experiments/smt/DATASETS.md) and
`experiments/smt/datasets/dataset_registry.json`.

After 8,000 additional updates, validation selected update 7,500. Exploratory test
microtonal pitch recall improved from 4/12 to **8/12 (66.7%)**; 7/12 also had the
correct duration. Overall complete-note recall dipped from 193/248 (77.8%) to
191/248 (77.0%), with precision 74.6% and F1 0.7579. There are still 15 ordinary
reference notes incorrectly predicted with fractional alterations and one extra
fractional prediction. All synthetic training notes were memorized; that is not
a held-out accuracy claim. Previous models are retained.

The audit found no cross-split shared scan spreads/pages, exact image/XML/event
duplicates, or high image-similarity flags. All variants are train-only and the
legacy held-out fingerprints are unchanged. Piece identities remain unresolved,
and this test was used in prior rounds: these results are exploratory, not proof
of performance on unseen pieces. A pre-training audit now enforces the checkable
guards for future runs. The selected checkpoint is
`experiments/smt/runs/gpu_arabic_expansion_002/pilot/best/`.

## Expanded Arabic-note dataset and training — 2026-11-17

The requested raw-scan workflow is now implemented: eight staff crops from four
training-source scans in Documents/Dataset were deskewed and recognized by SMT;
the saved drafts seeded 32 deliberately authored microtonal exercises. MuseScore
4.7.7 exported each PNG and reference MusicXML from the same import. Exact event
round trips, complete measure timing, microtonal alterations and accidental names
were checked; all 32 final images were visually inspected with their event tables.
The initial crop clipped a high stem and was corrected before admission. Review
is by the assistant, not independent human certification. These are newly defined
synthetic scores, not verified transcriptions of the source book.

The new pairs contain 512 notes, including 260 fractional pitches. Together with
the original training set, there are now 58 training pairs with 295 microtonal
events, up from 35. All new variants stay in training; the original eight validation
and ten test examples are byte-for-byte unchanged. The dataset, source-crop
provenance, model drafts, synthetic edit logs, renderer records and visual review
are in `experiments/smt/datasets/arabic_expansion_v1/`. A portable local package is
`experiments/smt/datasets/arabic_expansion_v1.zip`.

A 5,000-update Arabic-focused GPU experiment selected by validation microtonal
recall, with a five-percentage-point validation-F1 guard. The selected checkpoint
recognized 4/12 exact microtonal pitches on the exploratory test set (33.3%), up
from the previous 2/12 (16.7%). Overall complete-note recall declined from 200/248
(80.6%) to 193/248 (77.8%); precision is 193/251 (76.9%). Both models are retained.
The Arabic-focused weights are in
`experiments/smt/runs/gpu_arabic_expansion_001/pilot/best/`; the prior overall model
remains in `experiments/smt/runs/gpu_continuation_001/pilot/best/`. Results remain
exploratory on a small legacy page split, with unresolved underlying piece identities.

## Extended SMT training — 2026-11-17

Completed 6,000 additional decoder updates from the first selected checkpoint,
with a lower 5e-5 learning rate and validation every 500 updates. Validation chose
the checkpoint after 1,000 additional updates (2,200 cumulative selected updates).
Test complete-note recall improved from 184/248 (74.2%) to 200/248 (80.6%), precision
from 68.7% to 82.0%, and F1 from 0.713 to 0.813. Insertions fell from 28 to 3.
Exact microtonal recognition declined from 3/12 to 2/12; this is an overall note
recognition improvement, with a microtonal tradeoff. Both checkpoints are retained.

The extended checkpoint is `experiments/smt/runs/gpu_continuation_001/pilot/best/`.
The continuation records, raw outputs, and all validation candidates are under
`experiments/smt/runs/gpu_continuation_001/`; `experiments/smt/runs/report.json`
and `comparison.csv` contain both experiments. These remain exploratory results
on the same small, page-split dataset. No labels or splits were changed.

## SMT training continuation — 2026-11-17

The PDF handoff's separate SMT project was recovered and its 315 files verified
byte-for-byte. The historical CPU baseline was reproduced with all ten native
predictions unchanged after newline normalization. Training now exists: an isolated
CUDA environment uses the RTX 4090, and the SMT decoder was fine-tuned on the
26 legacy paired training crops with exact fractional-pitch labels. The existing
page-OMR work below is preserved.

The 1,500-update GPU pilot selected update 1,200 using validation complete-note F1.
On the ten exploratory test crops, the original GPU model recognized 179/248
complete notes and 0/12 microtonal pitches; the selected trained model recognized
184/248 complete notes and 3/12 microtonal pitches. Precision improved from 53.8%
to 68.7%, note F1 from 0.616 to 0.713, and insertions fell from 85 to 28. The GPU
baseline differs by one complete note from the historical CPU result of 180/248.
The two-example overfit check reached 50/50 complete notes and 8/8 microtonal
pitches. These training-set scores do not establish generalization.

Code and reproduction instructions are in [experiments/smt/README.md](experiments/smt/README.md).
The selected local checkpoint is `experiments/smt/runs/gpu_pilot_001/pilot/best/`;
raw predictions, optimizer states, losses and selected-step records accompany it.
`experiments/smt/runs/report.json` and `comparison.csv` collect measured results,
including the unsuccessful first full-data CPU pilot. The isolated CUDA environment
passes dependency checks and all 58 SMT/encoding/training tests; the 15 existing
repository tests also pass.

The 92 raw scans were inventoried read-only and were not used as automatic labels.
The 44 legacy references remain unverified synthetic labels with page-level splits,
not a proven piece-disjoint benchmark. This is an initial pitched-event experiment,
not full MusicXML reconstruction or evidence of reliable general Arabic recognition.
All checkpoint and run artifacts are saved locally; no GitHub upload was performed.


Archived report: paths in this historical section are relative to the repository root.
