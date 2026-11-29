# Fifth OMR experiment on Arabic Book V4

The fifth model uses the published NotA v3.0 YOLO11n checkpoint. NotA predicts individual bounding boxes and symbol classes. The local reader groups detections by horizontal position, computes diatonic pitch from a five-line treble staff, and attaches each accidental to a nearby notehead to its right. The adapted detector classifies each pitched notehead by its exact duration. Its predictions can be inspected as boxes directly on the image.

[NotA v3.0 checkpoints and native classes](https://github.com/v-dvorak/omr-layout-analysis/releases/tag/nota-v3.0) · [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)

## Native Arabic support

The actual native checkpoint has five outputs: two notehead shapes, flat, natural, and sharp. It recovered 0/3,750 Arabic pitches on the full validation set before training. Its exact pitch recall over all validation notes was 82.37%. NotA has no native rhythm field. The baseline pitch-duration score uses quarter/half defaults for filled/open noteheads, so it is a rhythm proxy. The unmodified weights and layout decoding results remain separately saved.

## Held-out results

| Stage | Scope | Overall pitch + duration | Arabic pitch recall | Arabic pitch + duration | Arabic pitch precision |
| --- | --- | ---: | ---: | ---: | ---: |
| native | all (702 staffs) | 8.41% | 0.00% | 0.00% | undefined |
| native | spreads_52_78 (148 staffs) | 11.84% | 0.00% | 0.00% | undefined |
| selected | all (702 staffs) | 98.76% | 98.65% | 97.98% | 99.68% |
| selected | spreads_52_78 (148 staffs) | 99.49% | 98.61% | 98.41% | 100.00% |

Overall selected exact notes were **15,553/15,748**. Arabic exact pitches were **2,486/2,520**. A correct Arabic pitch includes its diatonic step, octave and exact fractional alteration. The complete-note measure additionally requires exact duration.

| Arabic alteration | Reference count | Predicted count | Exact pitch | Exact pitch + duration |
| --- | ---: | ---: | ---: | ---: |
| -11/25 | 1260 | 1256 | 1252 | 1241 |
| 1/2 | 1260 | 1238 | 1234 | 1228 |

| Glyph group | Native localized | Adapted localized | Adapted exact class |
| --- | ---: | ---: | ---: |
| head | 15,736/15,748 | 15,734/15,748 | 15,640/15,748 |
| ordinary sign | 13,213/13,228 | 12,919/13,228 | 12,918/13,228 |
| arabic sign | 2,509/2,520 | 2,499/2,520 | 2,499/2,520 |

Localization counts a detection near the rendered glyph center, even when its class is wrong. For noteheads, an exact class in the adapted model is the correct duration. For accidentals, the class check precedes association with a note and assignment of staff pitch. The renderer coordinates served as diagnostic references only after checkpoint selection.

## How the five models read the same images

| Model | Image representation | Recognition and assembly |
| --- | --- | --- |
| SMT | ConvNeXt feature map | Autoregressive Transformer produces AR-KERN tokens. |
| PrIMuS CRNN | CNN features along image columns | BiLSTM with CTC frame classification and sequence collapse. |
| Zeus | Residual CNN with bidirectional recurrent encoder | LSTM with content attention produces visual LMX tokens one at a time. |
| page-omr | DINOv2 patch embeddings | Autoregressive Transformer with BPE and added exact Arabic events. |
| NotA + local notation reader | YOLO11n spatial feature maps | Parallel symbol and duration box detection, staff geometry, and explicit note–accidental association. |

The design differences suggest different error mechanisms. A sequence model can use prior notes and notation context, while a local detector relies on scale, staff geometry and visible cues such as beams, dots and tuplet markings. The detector makes it possible to separate missed symbols from misclassified ones. The studies use different pretraining, output formats, losses and model sizes, so the scores cannot isolate architecture as a causal variable.

## Adaptation and split controls

The adapter used 14,081 overlapping image tiles derived from all 3,559 V4 train staffs. All V4 source families retained their fixed splits. MuseScore SVG boxes were projected into the V4 PNG crop and aligned with ordered exact MusicXML events. Every accepted training notehead was checked against the staff position implied by its reference pitch. The labels comprise five accidental classes and nine duration classes. Tiling and SVG boxes add supervision that the previous four models did not use.

The successful run used 5 epochs and 1,470 optimizer updates. Validation selected epoch 5 (1,470 updates) at confidence 0.18. Validation used all 1,065 staffs. The initial attempt processed one epoch before a Pandas compatibility error prevented checkpoint saving. The successful run restarted from the unchanged published weights. The test was scored after the checkpoint and threshold were frozen. Original V4 and earlier results remain separately preserved.

The experiment supports one rendered, monophonic treble staff with explicit accidentals. It measures pitched notes and durations. Measure, rest, tie, key signature, and full score assembly are outside the output. The test uses the same synthetic V4 cohort as earlier experiments. The source-family audit found no overlap under its recorded checks. Original scan performance and unknown pretraining overlap remain unmeasured.

[Run metadata](nota/runs/book_v4_001/metadata.json) · Local Native test (`nota/runs/book_v4_001/test_native.json`) · Local Adapted test (`nota/runs/book_v4_001/test_selected.json`) · [Training CSV](nota/runs/book_v4_001/training/results.csv) · [Same-image detection overlay](nota/runs/book_v4_001/test_detection_example.png) · [Earlier four models](BOOK_V4_TRAINING_REPORT.md)

## All five selected checkpoints on the V4 test

| Model | Overall pitch + duration | Arabic pitch recall | Arabic pitch + duration | Arabic pitch precision |
| --- | ---: | ---: | ---: | ---: |
| SMT | 93.36% | 85.79% | 85.71% | 94.49% |
| CRNN | 82.30% | 33.13% | 31.79% | 63.55% |
| Zeus | 90.45% | 84.40% | 82.78% | 72.89% |
| page-omr | 85.48% | 79.09% | 76.94% | 78.07% |
| NotA | 98.76% | 98.65% | 97.98% | 99.68% |
