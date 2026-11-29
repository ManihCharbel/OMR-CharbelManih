# Project memory

Read `EXPERIMENT_MEMORY.json` and the linked current experiment reports before
answering questions about models, datasets, training or accuracy. Verify numeric
claims against each run's `metadata.json`; distinguish attempted updates from
updates in the selected checkpoint's lineage.

Publish only documentation, code, aggregate results, and the small selected
visual gallery. Keep datasets, full per-example exports, archives and model
weights local. Preserve prior runs and source scans. Retain upstream
attribution and terms.
Record native baselines before adaptation. Keep test examples out of training,
vocabulary construction and checkpoint selection; select with validation.
Both existing test sets are reused exploratory evaluations. Source-spread
separation does not establish composition-level independence or raw-book accuracy.

See `zeus/runs/visual_semantic_disagreements.json` for the later finding that
21 existing examples disagree under glyph-based fractional accidental carry.
Exact XML/render roundtrips did not certify visually unambiguous notation.
Preserve those references; record and justify any training-only quarantine.

The completed 2026-11-20 ready corpus is datasets/arabic_book_v4/paired_dataset
(3559 train / 1065 validation / 702 test). Read its release_verification.json,
strict_leakage_audit.json, near_overlap_audit.json and source_family_split.json.
Use ONLY those ready splits; validated_candidates and historical releases contain
excluded relatives and must not be concatenated into V4 training. Historical model
results use V2/V3. The V4 training report is BOOK_V4_TRAINING_REPORT.md, with
run and comparison paths in EXPERIMENT_MEMORY.json. Teacher seeds are unverified
book predictions; the checked targets describe newly authored rendered scores.
See README.md for source coverage, explicit accidental fixes and training exports.
