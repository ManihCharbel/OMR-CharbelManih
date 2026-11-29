# Previous page-OMR workspace handoff

## Saved checkpoint before logout — 2026-11-06

**Current objective:** build a new dataset from the original Arabic scans: scan → model prediction → MusicXML → newly rendered sheet image paired with that XML → recognition and musical-content comparison. The new images are the evaluation inputs; originals remain source backups. Authored diagnostic exercises are excluded from the active dataset.

**Completed:** selected and ran page-omr (independent of HOMR), selected Verovio/CairoSVG for rendering, screened all 92 scans into 170 score candidates, and completed a 10-page source pilot. Nine MusicXML exports produced 14 PNGs with 2,765 pitched-note events. Five examples passed the currently supported checks; four are quarantined and one further source page failed XML conversion. All nine XML exports contain **zero fractional pitches**. A separate browsable export re-rendered the five passing examples into five PNG/XML pairs with 1,543 notes; these are the same five examples, not additional pieces. All 15 current automated tests passed.

| Where to resume | Saved location |
| --- | --- |
| Active dataset and export pointers | `data/active_dataset.json` |
| Source-only pilot, XML, generated images, predictions and checks | `data/rebuilt_from_scans/v1/` |
| Per-source microtonal counts and failure | `data/rebuilt_from_scans/v1/microtonal_audit.csv` |
| Five checked image/XML pairs | `data/generated_sheets/v1/examples/` |
| Quick preview of those five sheets | `data/generated_sheets/v1/contact_sheet.jpg` |
| Crops and original-source provenance | `data/curation/manifest.json`, `data/curation/score_candidates/` |
| Original scan backups | `data/original/` |
| Earlier authored diagnostic experiment, inactive | `data/synthetic_dataset/v3/` |
| GPU/account check | `data/runtime_checks/gpu_session_2026-11-06.json` |

**First task on return:** select real Arabic excerpts, establish the collection's accidental-to-pitch mapping, and obtain corrected/verified XML with genuine half-flat and half-sharp coverage. Current exported XML loses this information; bulk conversion alone will not restore it. Original-scan note/rhythm accuracy is still unknown, and one observed time-signature error was 6/8 → 5/8. Rendering supports the tested quarter-tone glyphs, but full 100% notation fidelity has not been certified.

**Remaining work:** verify crop boundaries and actual piece identities; review/correct source-derived XML or test a pipeline that retains microtones; check rests, meter, measure divisions, onsets, ties, voices and collection-specific symbols; investigate the four quarantined examples and the 020_left conversion failure; recognize the accepted generated sheets and compare against their defining XML; finalize piece-level splits; expand toward roughly 100 verified examples; add six independent distortion conditions alongside clean images; finish CSV/JSON evaluation reports and expanded tests; then compare additional OMR models on the same fixed dataset. Detailed priorities and reproduction commands follow below.

**Logout status:** the rendering and test commands have finished; no batch was left running by this session. The RTX 4090 is available, but the installed recognition environment is CPU-only. CUDA setup and reliable background-service execution are still pending. Account lingering is disabled; this Codex session is not guaranteed to continue after logout. All project changes and generated files are saved locally. The large `data/` folders are Git-ignored; they have not been committed or uploaded as a remote backup.

This project investigates whether existing OMR systems preserve Arabic microtonal notation. The selected model is [page-omr](https://github.com/tobiashornbogen/page-omr), checkpoint [`tobiashornbogen/page-omr-a1-kern`](https://huggingface.co/tobiashornbogen/page-omr-a1-kern). It uses a DINOv2 encoder and a Transformer decoder to produce Humdrum **kern from score-page images. The earlier Oemer experiment is retained below as exploratory work; HOMR reuses Oemer segmentation, so Oemer is not the main model for the independent comparison.

## Chosen image generator and latest export

**Verovio 6.4.1 is the selected MusicXML-to-sheet renderer**, with CairoSVG producing PNG images. It is a notation renderer, not an OMR model. Page-omr reads the original scans; Verovio draws the defining XML. Verovio's [MusicXML import documentation](https://book.verovio.org/toolkit-reference/input-formats.html#musicxml) describes its import through MEI. The authored diagnostic confirmed rendering of the tested half-flat and half-sharp symbols, but those authored examples remain outside the active scan-derived dataset.

The latest easy-to-browse export is `data/generated_sheets/v1/`: **5 newly rendered PNGs with 5 matching MusicXML files, containing 1,543 pitched notes**. These are re-exports of the five checked examples in the source-only pilot, not five additional independent pieces. Each reference XML is byte-identical to its parent reference, and all five passed the current pitch, alteration, duration and visible-element checks. The contact sheet was visually inspected. They contain **zero fractional pitches** because their defining scan-derived XMLs contain none; no accidentals were invented. Four unsupported examples and the failed export remain in the source-pilot records.

Open `data/generated_sheets/v1/contact_sheet.jpg` for a preview, or `examples/scan_<page_id>/reference.musicxml` and `page_001.png` for individual pairs. Renderer options, software version, source provenance, exact note events and check results accompany each example. This export is a draft with supported checks, not a claim of 100% fidelity or verified transcription of the original scan.

To reproduce the export in a fresh directory:

```bash
.venv-page-omr/bin/python scripts/export_sheet_images.py --dataset data/rebuilt_from_scans/v1 --output data/generated_sheets/v2
.venv-page-omr/bin/python -m unittest discover -s tests
```

The current automated suite has **15 passing tests** covering pitch/duration comparison, insertions/deletions, exact fractional values, missing rendered quarter-tone elements, and scan-export auditing. This verifies those calculations and checks, not the musical correctness of the original-scan transcriptions.

## GPU and working while another user is logged in

Host checks on 2026-11-06 confirmed an **NVIDIA GeForce RTX 4090, 24,564 MiB VRAM, driver 580.178.04**. The current environment has **PyTorch 2.6.0+cpu**, with no CUDA runtime and `torch.cuda.is_available() == False`. All recognition tests reported so far ran on CPU. Installing and checking a separate CUDA-capable environment is still pending; having a GPU in the machine does not make the current environment use it. Verovio/CairoSVG rendering uses CPU and does not need that installation.

The account check returned `State=active`, `Linger=no`. Switching users while leaving this account logged in generally leaves its processes running, provided the computer remains awake, but continued operation of this Codex session is not guaranteed. Logging out can terminate the application/session and jobs. The login manager's process policy and the user manager's linger setting matter; see the [systemd logout-process documentation](https://github.com/systemd/systemd/blob/main/man/logind.conf.xml) and [user-service persistence documentation](https://github.com/systemd/systemd/blob/main/man/loginctl.xml). A deliberately configured standalone service would be needed for a reliable logout-surviving batch workflow. No persistence settings or services were changed in this work. Another user's GPU workloads would share the card's resources.

## Work record and next steps

Completed work includes preserving and screening the 92 original scans, creating 170 score candidate crops, exploring Oemer and its runtime/notation limitations, setting up and running the independent page-omr checkpoint, auditing ten original source pages, generating the nine available XML/image examples, and exporting the five that passed current checks. The earlier 12 authored microtonal exercises were a separate diagnostic experiment. Recognition of two of those exercises recovered 32/32 ordinary note events and 0/32 microtonal note events in the current pipeline; this is not a real-scan accuracy result. Source-pilot counts, failures and the archived experiments are detailed below.

Next work, in order:

1. Verify a small selection of actual Arabic score excerpts and document the meaning and appearance of their accidentals. Resolve the collection's slash-flat signs and any `-0.44` versus `-0.5` tuning choices explicitly.
2. Obtain corrected, verified scan-derived XML containing both half-flats and half-sharps. Review model drafts against the scans or test a recognition/output pipeline capable of retaining those pitches. The current unmodified export has zero fractional pitches and cannot supply the required microtonal coverage by itself.
3. Broaden rendering checks to rests, meter, measure boundaries, onset timing, ties, voices and collection-specific glyphs. Investigate the four unsupported examples and the 020_left MusicXML conversion failure. Visually review complete rendered pages before admitting them.
4. Rerun recognition on the accepted new sheet images and compare it against their defining XML. Report ordinary and microtonal performance separately; distinguish visual recognition errors from representation/export losses.
5. Identify underlying pieces, assign splits by piece, and then expand toward the initially discussed roughly 100 examples. Crops, pages and variants of the same piece must stay together. The final number of verified independent pieces is not established.
6. Generate reproducible rotation, blur, shadow, noise, fading and compression conditions directly from each clean image. Combined with clean images this gives seven conditions, without treating them as independent pieces.
7. Complete per-image and pooled reports (`results.csv`, `details.json`, `summary.csv`, run metadata), add meaningful tests for the expanded evaluation scope, and compare additional models on the same fixed references.

CUDA inference and a logout-surviving batch service are optional infrastructure work if larger runs need them. Their setup and verification have not been completed. The README should be updated whenever a completed stage, result, limitation or plan changes.

## Active dataset: rebuilt from original scans

The active dataset is now `data/rebuilt_from_scans/v1/`, recorded in `data/active_dataset.json`. This is a first source-only pilot of 10 original scan pages distributed across the book, not a completed conversion of all 170 score candidates. The authored exercises described below are an earlier diagnostic experiment and are excluded from the active dataset. Original scans remain as source backups.

Completed pilot: **9 MusicXML files and 14 rendered PNGs, with 2,765 pitched-note events and zero fractional pitches**. Five XML/image examples pass the supported checks; four are quarantined because grace notes or multiple parts are outside the checker scope. The tenth source prediction (020_left) reached EOS normally but its MusicXML conversion failed; it is recorded in `failures.json`. None of the nine exported XMLs contains a half-flat or half-sharp. This pilot therefore does not yet provide the microtonal coverage needed for the Arabic-focused benchmark.

The actual pipeline is **original scan crop → page-omr's native kern text → exported MusicXML → newly rendered PNG**. Each exported MusicXML defines the new sheet, even if it differs from the scan. JSON files contain metadata and audits; they are not the model's native musical output. No Arabic accidentals are injected. Previously completed predictions from three source pages are reused with recorded provenance; seven additional source pages were selected for recognition.

Inside `examples/scan_<page_id>/`, open `reference.musicxml`, `page_001.png` (and further pages if present), `source_preview.jpg`, and `microtonal_audit.json`. The folder also preserves raw/repaired kern predictions and model metadata. The manifest groups every rendered page with its complete-score XML. Do not compare one rendered page with the full XML when a score spans several pages.

`dataset_metadata.json` reports totals, `microtonal_audit.csv` gives per-source counts, and `failures.json` records failed stages. `pair_status` separates pairs that pass the supported integrity checks from quarantined structures that the checker cannot assess. Passing checks concerns the generated XML/image pair, not transcription accuracy on the original scan or a blanket 100% optical guarantee. Unsupported structures and failed checks remain visible.

The audit preserves exact fractional alterations, separately counts half-flats (-0.5), half-sharps (+0.5), other fractional pitches, key alterations and displayed accidental names, and flags quarter-tone symbols with mismatching pitch values. A zero count means the exported XML contains no fractional pitches; it does not mean the composition is not Arabic or establish whether the model's visual recognition or its notation/export representation caused the loss. XML without microtonal coverage cannot supply a sufficient Arabic-microtone benchmark.

To repeat this pilot into a fresh directory:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-page-omr/bin/python scripts/build_from_scans.py --output data/rebuilt_from_scans/v2
```

Use `--pages 004_left 006_left ...` to choose other screened score candidates. Review crop boundaries and piece identities before expanding or assigning splits. The current release remains a draft pending musical review and microtonal coverage. Correct the scan-derived XML against the original notation, or use a pipeline that preserves the necessary symbols, before treating this as a verified Arabic benchmark. Distortion variants have not been generated.

## Earlier synthetic dataset and microtonal diagnostic (inactive)

The earlier experiment is preserved in `data/synthetic_dataset/v3/` for audit, outside the active dataset. Each example directory pairs `reference.musicxml` with `page_001.png`, plus exact note events, renderer import and validation records. The reference is written **before** image rendering and remains unchanged during recognition. `microtonal_contact_sheet.jpg` previews the 12 authored exercises.

| Subset | Examples | Reference content |
| --- | --- | --- |
| `synthetic_microtonal` | 12 | 384 pitched notes: 96 half-flats, 96 half-sharps, 192 ordinary notes |
| `scan_derived` | 32 | Model-defined ordinary-notation baselines from two scan pages, including overlapping excerpts; zero fractional notes |
| `authored_control` | 1 | Four-note diagnostic with two fractional notes |

The microtonal exercises use explicit `quarter-flat` / `quarter-sharp` signs and exact alterations `-0.5` / `+0.5` semitones. They are **authored notation tests, not transcriptions of the Arabic collection or verified maqam compositions**. The collection includes different-looking slash-flat signs; those require a separately verified glyph/pitch mapping. MusicXML distinguishes [accidental appearance](https://www.w3.org/2021/06/musicxml40/musicxml-reference/data-types/accidental-value/) from [numerical alteration](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/alter/). Do not silently substitute one historical tuning convention for another.

All 45 examples passed the supported pitch-spelling, exact alteration, displayed duration and SVG-element checks. Each microtonal example additionally requires at least 25% fractional notes and both half-flat and half-sharp coverage; the current examples each contain 50%. The 12-exercise contact sheet and the first two larger previews were visually inspected. This is not certification of every optical detail. One additional seed was excluded because its grace-note structure is outside the integrity checker's supported scope; see `failures.json`.

The first two XML → image → page-omr → XML tests are in `data/page_omr/roundtrip_microtonal_01/` and `roundtrip_microtonal_02/`. Each has a saved input, effective model-resolution preview, prediction, run metadata and `evaluation.json`.

| Pooled result on these two authored examples | Count |
| --- | --- |
| Correct ordinary pitch-and-duration events | 32 / 32 |
| Correct half-flat events | 0 / 16 |
| Correct half-sharp events | 0 / 16 |
| Complete-event alignment | 32 correct, 32 substitutions, 0 deletions, 0 insertions |
| Reference / predicted note counts | 64 / 64 |

This small controlled test demonstrates microtonal loss in the current model/export pipeline. It does not establish accuracy on original scans or isolate visual recognition from representation/export limitations. The reference microtones are retained, so this loss is measurable rather than erased from the dataset. For authentic Arabic-piece references, correct the first XML against the original scan and verify every fractional pitch and symbol before admitting it. Uncorrected model output cannot provide that ground truth.

To create a fresh dataset directory and repeat a test using the installed offline environment:

```bash
.venv-page-omr/bin/python scripts/build_synthetic_dataset.py --output data/synthetic_dataset/v4
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-page-omr/bin/python scripts/run_page_omr.py --image data/synthetic_dataset/v4/examples/microtonal_01/page_001.png --output data/page_omr/roundtrip_v4_01 --device cpu
.venv-page-omr/bin/python scripts/compare_musicxml.py data/synthetic_dataset/v4/examples/microtonal_01/reference.musicxml data/page_omr/roundtrip_v4_01/prediction_repaired.musicxml --output data/page_omr/roundtrip_v4_01/evaluation.json
```

The comparison aligns ordered pitched-note events using exact fractional values. It reports C/S/D/I, precision, recall, note error rate and separate ordinary/microtonal/half-flat/half-sharp denominators. It does not score rests, onset timing, ties or layout. Unsupported score structures produce an explicit failure rather than a fabricated score. Keep overlapping full scores, excerpts and all variants of the same source together; splits remain unassigned pending piece identification. These 45 examples are not 45 independent pieces.

## Scan screening and cropping

All 92 original images are retained in `data/original/`. Screening their 183 page regions found 170 score candidates, 3 theory/scale pages kept separately in the manifest, and 10 non-score regions excluded from score candidates. No original was deleted. `data/curation/score_candidates/` contains full-resolution page crops, with provenance in `data/curation/manifest.json`. Contact sheets show the screening; 52 short music regions have lower prose/illustrations removed. Crop and gutter flags still require full-resolution review before admission to a real-scan benchmark.

Cropping is appropriate when a page contains useful music. The model preserves aspect ratio, resizes and pads to 518 × 728; a crop does not need that exact size. Removing irrelevant material gives notation more of the available resolution. Preserve clefs, key signatures, ledger lines and complete staves. Generated PNGs similarly remove empty outer paper with a 32-pixel margin; crop coordinates are recorded, and SVG originals are retained. Reproduce scan candidates using `python3 scripts/curate_scans.py`.

## Selected model: page-omr

The source is in `third_party/page-omr/`, pinned for setup to commit `e369a44a8232ddcf0ddd915f7e07b19cdcb91b61`. Python 3.12 is isolated in `.venv-page-omr/`; Oemer's inference dependencies remain separate. Downloaded model files are under `.model-cache/`. These large local directories are excluded from Git.

`scripts/fetch_page_omr.py` downloads the public checkpoint at an explicit Hugging Face revision and records file hashes. `scripts/run_page_omr.py` preserves the input image, crop provenance, source/checkpoint versions, package versions, token IDs, raw decoded **kern, postprocessed **kern, and repaired **kern as separate files. It checks that all checkpoint weights load strictly, records EOS termination versus length-limit truncation, and attempts separate raw/repaired renders and a repaired MusicXML export. Outputs go into `data/page_omr/` for browsing in VS Code. They are draft predictions; accuracy remains null until independently verified references exist.

After environment setup and checkpoint download, run:

```bash
.venv-page-omr/bin/python scripts/run_page_omr.py
```

For a fresh Python 3.12 environment after cloning the pinned source, install the recorded CPU dependencies with:

```bash
python3.12 -m venv .venv-page-omr
.venv-page-omr/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-page-omr.lock.txt
.venv-page-omr/bin/python scripts/fetch_page_omr.py
.venv-page-omr/bin/python scripts/run_page_omr.py --device cpu
```

The first inference also needs the public `facebook/dinov2-base` encoder initialization files; the loader downloads them into `.model-cache/huggingface/`. The final trained encoder weights are loaded from the page-omr checkpoint, and strict loading checks every checkpoint key. Setup used a project-local Python 3.12 interpreter downloaded through uv because the system Python is 3.14.

The default input is `data/pilot/pilot_left_page.png`, the left score page from scan `00012`. Pass `--image path/to/page.png` for another page. Device selection defaults to CUDA when available, otherwise CPU; `--device cpu` or `--device cuda` makes that explicit. The host RTX 4090 was verified to work, but initial CUDA package downloads repeatedly interrupted, so the first test uses CPU PyTorch. A future CUDA run needs both a GPU-enabled PyTorch installation and host GPU access. The default decoding settings are greedy generation, maximum 3072 tokens, seed 0, FP16 on CUDA and FP32 on CPU. The upstream image processor fits the image into 518 × 728 pixels with white padding; the runner saves `model_input_preview.png` so loss of visible detail can be investigated.

This is an initial inference experiment, not evidence that the model supports Arabic microtonal accidentals. Vocabulary, note decoding, and format conversion must be audited before drawing microtonal accuracy conclusions. The original raw prediction stays available even if optional repair or export changes the result.

Representation finding: standard **kern pitch encoding uses semitone accidentals; Humdrum's [kern command reference](https://www.humdrum.org/tool/kern/index.html) documents rounding continuous pitches to equal-tempered semitone values. Humdrum can carry microtonal offsets using additional representations such as [**Dcent spines](https://extras.humdrum.org/man/hum2mid/), but that does not establish that this checkpoint generates them or that its conversion path preserves them. Treat this as a limitation to audit separately from visual recognition. Do not infer quarter-tone support merely from a successful **kern or MusicXML export.

### First page-omr result

The first CPU run is in `data/page_omr/run_001/`; its terminal log is `data/page_omr/run_001.log`.

| Check | Observed result |
| --- | --- |
| Checkpoint revision | `7288d08f80ea652f0368b2ec8bfea0ca87dbdcb6` |
| Loading | All checkpoint keys matched strictly |
| Model parameters | 184,233,216 |
| Recognition device / precision | CPU / FP32 |
| Recognition time | 17.65 seconds; initial load/render run 22.71 seconds |
| Generated length | 754 tokens including special tokens; EOS reached, no truncation |
| Repair | Raw, postprocessed, and repaired text are identical in this run |
| Rendering | One page from each raw/repaired prediction |
| MusicXML export | 296 pitched-note events, 60 measures, alteration values -1 and 0 |
| Accuracy | Not measured; no independent reference transcription |

Open `comparison.png` for the original scan and generated notation side by side, `prediction_raw.krn` for the model transcription, `prediction_repaired.musicxml` for the converted draft, and `run_metadata.json` for settings and provenance. `model_input_preview.png` shows the downsampled page seen by the model. A visual check confirms that the scan's opening **6/8** meter was predicted as **5/8** (`*M5/8`). This is one observed error, not an exhaustive error count. The input and generated score use different line wrapping.

Initial MusicXML export failed because upstream's evaluation package imported the optional `zss` module. After installing it, only export was retried from the saved transcription; recognition was not rerun. The original failure and metadata snapshot are preserved, and export software versions are recorded separately. Setup's repeated CUDA download interruptions led to using CPU PyTorch for this pilot; they are not recognition failures. The completed environment passes `uv pip check`.

The first source audit used commit `dbe2a933d630d0f74805d717960eb259473f5978`, package version 0.1.8. No accuracy result exists until independently verified references are available.

The local dataset contains 92 image files (5,873,248,032 bytes). A sample of 12 images shows scanned two-page spreads, including notation, prose, and illustrations. File count is not piece count. Copies of all originals are available in `data/original/` inside this project for browsing in VS Code. The source files remain in `/home/charbelmanih/Documents/Dataset`.

The `data/pilot/` folder contains a snapshot of the pilot crop, prediction, rendered sheet images, and logs. The `data/rendering_probe/` folder contains the diagnostic sheet images; its XML is in `examples/accidental_probe.musicxml`. Existing manifests retain their original artifact paths. New runs still write to `artifacts/`, and the preparation script now reads `data/original/` by default. The `data/` folder is excluded from Git because it contains large local image files.

## Why Oemer is a useful first baseline

Its documented pipeline uses two U-Net segmentation networks to separate staff lines and musical symbol groups. Geometric processing locates staves, notes and groups. SVM classifiers distinguish individual symbols, and further rules infer rhythm and assemble MusicXML. This lets us investigate failures at multiple stages instead of reporting only one score. See the upstream [technical description](https://github.com/BreezeWhite/oemer#technical-details).

There is already a decisive representation limitation:

| Component | Inspected implementation | Consequence |
| --- | --- | --- |
| Accidental classification | `SfnType`: flat, sharp, natural | No half-flat or half-sharp class |
| Note serialization | `decode_note`: alteration 0, +1, or -1 | No fractional pitch alteration output |
| Key handling | Conventional sharp/flat key orders | Arabic microtonal key signatures need separate review |

Sources at the inspected revision: [symbol classes](https://github.com/BreezeWhite/oemer/blob/dbe2a933d630d0f74805d717960eb259473f5978/oemer/symbol_extraction.py#L41), [note export](https://github.com/BreezeWhite/oemer/blob/dbe2a933d630d0f74805d717960eb259473f5978/oemer/build_system.py#L901), and [key handling](https://github.com/BreezeWhite/oemer/blob/dbe2a933d630d0f74805d717960eb259473f5978/oemer/build_system.py#L23).

Therefore, unmodified Oemer cannot correctly encode notes requiring fractional alterations. This is a source-code conclusion, not a measured microtonal accuracy result. A symbol could still be located visually and then misclassified or incorrectly serialized. Detecting a blob is different from recovering its meaning.

HOMR and [Polyphonic-TrOMR](https://github.com/NetEase/Polyphonic-TrOMR) also share lineage. [Audiveris](https://github.com/Audiveris/audiveris) is a useful later comparison with a different hybrid architecture. None should be called the best on this dataset without the same verified test set.

## Run the pilot

The scripts inventory image dimensions, crop the left page from image `00012`, and record an inference attempt. This crop is a reproducible smoke test, not a representative benchmark or a certified microtonal example.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock.txt
git clone https://github.com/BreezeWhite/oemer.git /tmp/omr-oemer-source
git -C /tmp/omr-oemer-source checkout dbe2a933d630d0f74805d717960eb259473f5978
.venv/bin/python -m pip install --no-deps /tmp/omr-oemer-source
.venv/bin/python scripts/pilot.py prepare
.venv/bin/python scripts/fetch_checkpoints.py
MPLCONFIGDIR=/tmp/omr-matplotlib .venv/bin/python scripts/pilot.py run
```

The dependency lock uses CPU ONNX Runtime. Upstream Linux packaging requests `onnxruntime-gpu`; `--no-deps` deliberately substitutes the CPU package and omits type-only stubs. Consequently `pip check` will report those upstream metadata requirements as unsatisfied. This is not a claim that upstream officially supports Python 3.14. The actual inference attempt and package versions are recorded locally. The runner applies a 15-minute timeout, and records failure instead of silently dropping a page.

The initial attempt with ONNX Runtime 1.31.1 failed before recognition: the official graph's `ConvTranspose` node was rejected because its padding attributes contain negative values. Version 1.23.2 has no wheel for this Python environment. The lock therefore records 1.24.1 for the subsequent compatibility trial, which loads the graph successfully. Model weights and recognition code were not changed.

The next attempt completed both neural segmentation passes, then crashed in staff detection with OpenCV 5: `HoughLinesP` returned `(N,4)` while Oemer expects `(N,1,4)`. OpenCV 4.14.0 restores that expected shape in a direct check and is pinned for the retry. Upstream SVM pickles were created using scikit-learn 1.2.0; loading them with 1.9.1 raises version warnings. A smoke test can run under this environment, but publication results need a validated estimator environment; successful loading alone does not establish cross-version equivalence.

The third attempt completed in 150.45 seconds and exported 292 pitched-note events across 53 measures, with explicit alteration values `-1` and `0`. This is an output count, not a count of correct notes. The run logged invalid-note, empty-mean and unsigned-subtraction overflow warnings. The XML has divisions=16, no time-signature element, and a maximum duration of 65,532 divisions (4,095.75 quarter notes), which is a serious sanity-check failure. The source crop visibly starts in 6/8. These observations do not establish a complete musical error count, but they show why parseable output cannot be treated as verified ground truth. The raw prediction is preserved at `artifacts/pilot/run_20261106T163306993817Z/pilot_left_page.musicxml`.

Verovio rendered that prediction into two pages under `artifacts/pilot/rendered_prediction/`, while reporting severe compression of system spacing. Those pages are a draft rendering demonstration, not suitable benchmark references. The duration overflow's root cause has not been fully isolated; retain it as a separate implementation/runtime finding rather than attributing it to microtonal recognition.

Outputs are under `artifacts/pilot/`: `inventory.json`, `manifest.json`, `pilot_left_page.png`, checkpoint hashes, and a separate timestamped run folder containing `inference.log`, `run_metadata.json`, and any predictions. `accuracy` remains null because the source has no verified XML. These generated artifacts and the environment are ignored by Git. The manifest has no piece identity or split assignment yet.

## Render a sheet from XML

```bash
.venv/bin/python scripts/render_prediction.py path/to/prediction.musicxml artifacts/rendered_prediction
```

Use a new output directory each time. The renderer produces SVG and white-background PNG pages plus `render_manifest.json`, recording the source XML hash, renderer versions, options, and complete-score page grouping. Predictions remain unverified; this command does not certify an annotation or check rendering fidelity automatically. Verovio imports MusicXML into its internal representation, so review import warnings and the rendered content. See its [input documentation](https://book.verovio.org/toolkit-reference/input-formats.html#musicxml).

The authored diagnostic file `examples/accidental_probe.musicxml` contains B-flat, B half-flat, F half-sharp and F-sharp. It is not a transcription of a dataset scan. Rendering it with the following command provides a small image/XML example; its four visible glyphs were inspected during setup. This demonstrates one supported glyph convention, not all symbols in the Arabic collection.

```bash
.venv/bin/python scripts/render_prediction.py examples/accidental_probe.musicxml artifacts/accidental_probe
```

## Build references that answer the research question

There are two different experiments:

1. **Original-scan recognition:** transcribe and independently check a small selection of original excerpts, including the actual half-flat and half-sharp glyphs found in the collection. A model can supply a draft, but every evaluated event must be checked against the scan. Preserve its raw prediction before correction. Use this set to measure accuracy on real Arabic scores.
2. **Controlled rendering:** render verified MusicXML and apply reproducible distortions. This measures recognition of those generated scores. An uncorrected model prediction can be rendered too, but label it a pseudo-label experiment. Any microtones omitted by that model remain absent from its generated dataset.

For example, if a scan contains B half-flat and the model exports B-flat, a renderer will correctly draw B-flat. The generated image and XML agree, but the original Arabic pitch has been lost. Testing against that XML does not reveal the mistake on the scan. Rendering all model predictions before evaluation can systematically omit the very symbols under study.

Rendering is deterministic with fixed software, fonts and settings, but it is not a blanket 100% fidelity guarantee. Check visible accidentals, note durations, voices, ties and page grouping. XML supports fractional semitone alterations; symbol appearance is a separate property. For a documented equal quarter-tone convention, half-flat uses `alter=-0.5` and half-sharp `alter=0.5`, with matching accidental glyphs. Do not equate `-0.44` with `-0.5` or assume that convention describes every maqam performance. See the [MusicXML alteration specification](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/alter/) and [accidental symbol specification](https://www.w3.org/2021/06/musicxml40/musicxml-reference/data-types/accidental-value/).

Start with a few short excerpts containing ordinary accidentals, half-flats, and half-sharps; verify enough of each category to report its denominator. Select pieces before splitting; keep pages, excerpts and variants of the same piece together. Exclude prose-only pages from the score benchmark. A single page prediction must be compared against that page's transcription.

## Report ordinary and microtonal performance separately

Align musical events before counting errors. Preserve exact duration units and fractional alterations. One aligned event with wrong pitch and duration is one substitution, with both diagnostic flags.

| Result | Required reporting |
| --- | --- |
| Complete notes | Recall `C/N`, precision `C/M`, error rate `(S+D+I)/N` |
| Reference microtonal notes | Correct complete events / reference microtonal events |
| Microtonal pitch | Correct pitch / reference microtonal events, duration evaluated separately |
| Half-flat and half-sharp | Separate counts and recalls for each |
| False microtones | Predicted fractional alterations on ordinary reference events, plus extra predicted microtonal events |
| Visible accidental signs | Separate symbol-level detection/classification, requiring symbol annotations |
| Reliability | Missing, invalid, empty and failed predictions remain visible |

Evaluate effective pitch even when an alteration is inherited from a key signature or earlier accidental. A count of visible quarter-tone signs is not a count of all microtonal notes. Avoid integer MIDI conversion, which can erase fractional pitch information.

Enforce `N=C+S+D` and `M=C+S+I`; sum counts before computing pooled metrics. Publish denominators, results per condition, and ordinary/microtonal results side by side. A small class-balanced summary can supplement pooled results; it must not replace the individual class scores. Undefined ratios are null. Do not label `1-error_rate` as accuracy.

Explain failures using the earliest supported evidence: crop/layout, segmentation, staff position or clef, symbol vocabulary, symbol-to-note attachment, rhythm inference, accidental propagation, or export. Compare a scan and a verified clean rendering of the same passage to help separate image-quality effects from representation limitations. Keep preprocessing settings and model versions fixed for fair model comparisons.
