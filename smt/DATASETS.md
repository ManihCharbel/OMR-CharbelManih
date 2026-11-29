# Local Arabic dataset registry — 2026-11-17

The CRNN now uses V3 with 64 additional training pairs and a separate 16-pair
new source synthetic test. See [the V3 report](../crnn/SCAN_DATASET_V3.md) and
repository-root `datasets/dataset_registry.json`. This document retains the V1/V2
releases used by the saved SMT experiments.

All created data stays local. GitHub upload was cancelled by the user; no write
succeeded. Machine-readable lineage and hashes: `datasets/dataset_registry.json`.

| Dataset | Purpose | New synthetic pairs | Training / validation / test |
| --- | --- | ---: | --- |
| `arabic_expansion_v1` | Preserved first release | 32 | 58 / 8 / 10 |
| `arabic_expansion_v2_new` | This round's additional cohort plus original legacy pairs | 32 | 58 / 8 / 10 |
| `arabic_expansion_v2` | Active union of both cohorts | 64 total | 90 / 8 / 10 |

Each actual dataset folder is under repository-root `datasets/`; the old `experiments/smt/datasets/` path is a compatibility link. Train on
`arabic_expansion_v2/paired_dataset/`. V2 is a union, not another 64 new examples:
108 unique pairs = 44 legacy + 32 first-release + 32 additional exercises. All
64 synthetic PNGs, MusicXML files and exact event sequences are distinct. The
new cohort contributes 512 notes and 167 fractional events; the active training
set has 1,730 notes, including 462 fractional events (35 legacy + 427 synthetic).

Both cohorts derive from raw pages `006_right`, `008_left`, `011_left`,
`014_left` in Documents/Dataset, all legacy training sources. V1 used detected
staff01–02; this round uses staff03–04, saved new model predictions and variants
v4–v7. The added exercises vary key signatures (-2, -4, +1, 0 fifths), 8/8 or
15/16 meter, and planted microtone density. Each synthetic edit is logged; exact
-11/25 slash-flat and +1/2 quarter-sharp pitches are preserved. These authored
exercises are not certified transcriptions of the original music.

The original cohorts retain drafts, source/raw SHA256, crop geometry, model
identity, authored XML, edit logs, MuseScore render/re-export, numerical checks,
eight review sheets per cohort and image-level AI visual review hashes. V2 keeps
these under `cohorts/`; its `paired_dataset/manifest.json` is the admission record.
AI review is not independent human certification. The raw scan files are unchanged.

## Leakage audit

`arabic_expansion_v2/leakage_audit.json` records every pair's hashes and identities.
The following checks passed for both releases:

- No cross-split source page or raw scan spread overlap, including left/right pages.
- No cross-split example IDs, identical images, identical XML, or exact note-event sequences.
- No high image-similarity flags with the recorded 128×32 ink-cosine heuristic.
- All synthetic variants remain in training, with current accepted review hashes.
- Original validation and test image/XML fingerprints are unchanged from parent runs.

The current trainer runs this audit before any optimization and rejects failing
guards; tests exercise same-spread leakage, event duplicates with different XML
bytes, and stale reviews. For `gpu_arabic_expansion_002`, the audit was performed
during the run; its original executed source snapshot is preserved. The new
pre-training guard applies to future runs.

**Unresolved:** piece boundaries are unknown; different pages may contain the
same composition. The legacy test has also been evaluated in prior rounds, and
teacher checkpoints were selected using legacy validation. These are exploratory
results, not a fresh or certified piece-disjoint benchmark. No validation/test
source scans or labels were used to generate synthetic pairs. The audit does not
prove absence of every differently engraved or transposed musical duplicate.

## Local portable archives

- `arabic_expansion_v1.zip`: 13,773,226 bytes; SHA256
  `01aa3f6858bb0cb501b7790cc564b53a14a0517a00f607a095d3e6b61ff6c898`.
- `arabic_expansion_v2.zip`: 21,650,514 bytes; SHA256
  `fb4d539bfcfcff1fff3fc25559001e8994a4a70fefe71e0a58b462c958569320`.

The V1 archive remains unchanged. V2 includes the full combined paired dataset,
both cohorts' provenance/review artifacts and its leakage audit, without Qt config
caches. Archive metadata lives in the matching `.package.json` files.

## Training result

`runs/gpu_arabic_expansion_002/` records 8,000 additional full-data decoder updates
at 5e-5, microtonal target weight 4, seed 29, frozen encoder and unchanged vocabulary.
An 800-update two-example engineering gate was discarded before full training.
The gate reused two V1 examples; the newly added cohort was checked through the
full cohort's final training predictions and all rendering/admission checks.

Validation chose update 7,500, maximizing exact microtonal pitch recall, then
complete-note F1 and lower NER. The minimum validation F1 was fixed at
0.7259562841530054, retaining the earlier overall model's five-point guard rather
than letting the floor drift down with each continuation. Selected validation:
6/8 exact microtonal pitches and F1 0.782609. Save/reload reproduced this exactly.
The fixed exploratory test was evaluated after selection:

| Metric | Previous Arabic model | New model |
| --- | ---: | ---: |
| Exact microtonal pitch recall | 4/12 (33.3%) | 8/12 (66.7%) |
| Exact microtonal pitch and duration | 4/12 (33.3%) | 7/12 (58.3%) |
| Complete-note recall | 193/248 (77.8%) | 191/248 (77.0%) |
| Complete-note precision | 193/251 (76.9%) | 191/256 (74.6%) |
| Complete-note F1 | 0.7735 | 0.7579 |
| False fractional pitches on ordinary reference notes | 10 | 15 |
| Extra fractional predictions | 0 | 1 |

The new result separates -11/25 (5/8 pitch, 4/8 complete) and +1/2 (3/4 pitch,
3/4 complete). It predicts 24 fractional events; 8 have the correct aligned pitch
(33.3% microtonal pitch precision). Increased recall does not mean reliable
microtone detection. Raw alignments and `arabic_pitch_breakdown.json` retain all
errors. No parse failures or truncation occurred.

All 1,024 synthetic training notes, including 427 fractional events, were
recognized exactly. This is memorization of training examples, not a held-out
result. Keep the previous overall model (`gpu_continuation_001`, 200/248 complete
notes) and previous Arabic model for comparison; none were overwritten.

Selected checkpoint: `runs/gpu_arabic_expansion_002/pilot/best/`, SHA256
`b7d51ba1ee87e644588ca7c0fdf5b55f729c8506aed58e4afd2e1250540a918a`.
`verification.json` confirms source snapshot, parent checkpoint and V1 archive
integrity. The latest SMT tests pass: 69 tests, including three leakage guards.
