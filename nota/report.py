"""Verify the frozen test results and write report-ready architecture comparisons."""
import csv
import json
from pathlib import Path

from experiment import RUN, NATIVE
from data import MANIFEST, ROOT, V4, digest, manifest, write


def percentages(metrics):
    return [f"{metrics[field]:.2%}" if metrics[field] is not None else 'undefined'
            for field in ('overall', 'arabic_pitch', 'arabic_complete', 'arabic_precision')]


def main():
    info = json.loads((RUN/'metadata.json').read_text())
    assert info['status'] == 'complete'
    assert info['source_manifest_sha256'] == digest(MANIFEST)
    assert info['native_sha256'] == digest(NATIVE)
    assert info['selected_sha256'] == digest(Path(info['selected']['checkpoint']))
    rows = manifest()
    expected = {r['id'] for r in rows if r['split']=='test'}
    records = info['test_results']
    for name, stats in records.items():
        details = json.loads((RUN/f'test_{name}.json').read_text())
        assert details['summary'] == stats
        assert {r['id'] for r in details['examples']} == expected
        assert len(details['examples']) == 702
        for key in ['N','M','C','microtonal_reference','microtonal_pitch_correct','microtonal_complete_correct']:
            assert stats['all'][key] == sum(r['counts'][key] for r in details['examples'])
        for key in ('N', 'microtonal_reference'):
            assert stats['all'][key] == {'N':15748, 'microtonal_reference':2520}[key]

    selected = records['selected']['all']
    native = records['native']['all']
    local = RUN.relative_to(ROOT)
    val_native = json.loads((RUN/'validation_native.json').read_text())['summary']['all']
    lines = [
        '# Fifth OMR experiment on Arabic Book V4',
        '',
        'The fifth model uses the published NotA v3.0 YOLO11n checkpoint. NotA predicts '
        'individual bounding boxes and symbol classes. The local reader groups detections '
        'by horizontal position, computes diatonic pitch from a five-line treble staff, '
        'and attaches each accidental to a nearby notehead to its right. The adapted '
        'detector classifies each pitched notehead by its exact duration. Its predictions can '
        'be inspected as boxes directly on the image.',
        '',
        '[NotA v3.0 checkpoints and native classes](https://github.com/v-dvorak/omr-layout-analysis/releases/tag/nota-v3.0) · '
        '[YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)',
        '',
        '## Native Arabic support',
        '',
        f"The actual native checkpoint has five outputs: two notehead shapes, flat, natural, and sharp. "
        f"It recovered {val_native['microtonal_pitch_correct']:,}/{val_native['microtonal_reference']:,} Arabic pitches "
        f"on the full validation set before training. Its exact pitch recall over all validation notes was "
        f"{val_native['pitch_recall']:.2%}. NotA has no native rhythm field. The baseline pitch-duration score "
        'uses quarter/half defaults for filled/open noteheads, so it is a rhythm proxy. '
        'The unmodified weights and layout decoding results remain separately saved.',
        '',
        '## Held-out results',
        '',
        '| Stage | Scope | Overall pitch + duration | Arabic pitch recall | Arabic pitch + duration | Arabic pitch precision |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for stage, scores in records.items():
        for cohort in ['all','spreads_52_78']:
            score = scores[cohort]
            lines.append(f"| {stage} | {cohort} ({score['examples']} staffs) | "+' | '.join(percentages(score))+' |')
    lines.extend([
        '',
        f"Overall selected exact notes were **{selected['C']:,}/{selected['N']:,}**. "
        f"Arabic exact pitches were **{selected['microtonal_pitch_correct']:,}/{selected['microtonal_reference']:,}**. "
        'A correct Arabic pitch includes its diatonic step, octave and exact fractional alteration. '
        'The complete-note measure additionally requires exact duration.',
        '',
        '| Arabic alteration | Reference count | Predicted count | Exact pitch | Exact pitch + duration |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for alteration, values in records['selected']['by_alteration'].items():
        lines.append(f"| {alteration} | {values['reference']} | {values['predicted']} | {values['exact_pitch']} | {values['exact_pitch_duration']} |")
    lines.extend([
        '',
        '| Glyph group | Native localized | Adapted localized | Adapted exact class |',
        '| --- | ---: | ---: | ---: |',
    ])
    nd = records['native']['diagnostics']
    ad = records['selected']['diagnostics']
    for group in ('head', 'ordinary_sign', 'arabic_sign'):
        total = ad[group+'_total']
        lines.append(f"| {group.replace('_',' ')} | {nd.get(group+'_localized',0):,}/{total:,} | "
                     f"{ad.get(group+'_localized',0):,}/{total:,} | {ad.get(group+'_class_correct',0):,}/{total:,} |")
    lines.extend([
        '',
        'Localization counts a detection near the rendered glyph center, even when its class is wrong. '
        'For noteheads, an exact class in the adapted model is the correct duration. '
        'For accidentals, the class check precedes association with a note and assignment of staff pitch. '
        'The renderer coordinates served as diagnostic references only after checkpoint selection.',
        '',
        '## How the five models read the same images',
        '',
        '| Model | Image representation | Recognition and assembly |',
        '| --- | --- | --- |',
        '| SMT | ConvNeXt feature map | Autoregressive Transformer produces AR-KERN tokens. |',
        '| PrIMuS CRNN | CNN features along image columns | BiLSTM with CTC frame classification and sequence collapse. |',
        '| Zeus | Residual CNN with bidirectional recurrent encoder | LSTM with content attention produces visual LMX tokens one at a time. |',
        '| page-omr | DINOv2 patch embeddings | Autoregressive Transformer with BPE and added exact Arabic events. |',
        '| NotA + local notation reader | YOLO11n spatial feature maps | Parallel symbol and duration box detection, staff geometry, and explicit note–accidental association. |',
        '',
        'The design differences suggest different error mechanisms. A sequence model can use '
        'prior notes and notation context, while a local detector relies on scale, staff geometry '
        'and visible cues such as beams, dots and tuplet markings. The detector makes it possible '
        'to separate missed symbols from misclassified ones. The studies use different pretraining, '
        'output formats, losses and model sizes, so the scores cannot isolate architecture as a causal variable.',
        '',
        '## Adaptation and split controls',
        '',
        f"The adapter used {info['training_view']['counts']['train_tiles']:,} overlapping image tiles "
        'derived from all 3,559 V4 train staffs. All V4 source families retained their fixed splits. '
        'MuseScore SVG boxes were projected into the V4 PNG crop and aligned with ordered exact MusicXML events. '
        'Every accepted training notehead was checked against the staff position implied by its reference pitch. '
        'The labels comprise five accidental classes and nine duration classes. Tiling and SVG boxes add supervision '
        'that the previous four models did not use.',
        '',
        f"The successful run used {info['epochs_attempted']} epochs and "
        f"{info['updates_attempted_completed_run']:,} optimizer updates. Validation selected epoch "
        f"{info['selected']['epoch']} ({info['selected_updates']:,} updates) at confidence "
        f"{info['selected']['threshold']}. Validation used all 1,065 staffs. The initial attempt "
        'processed one epoch before a Pandas compatibility error prevented checkpoint saving. '
        'The successful run restarted from the unchanged published weights. The test was scored after '
        'the checkpoint and threshold were frozen. Original V4 and earlier results remain separately preserved.',
        '',
        'The experiment supports one rendered, monophonic treble staff with explicit accidentals. '
        'It measures pitched notes and durations. Measure, rest, tie, key signature, and full score assembly '
        'are outside the output. The test uses the same synthetic V4 cohort as earlier experiments. '
        'The source-family audit found no overlap under its recorded checks. Original scan performance and '
        'unknown pretraining overlap remain unmeasured.',
        '',
        f'[Run metadata]({local}/metadata.json) · [Native test]({local}/test_native.json) · '
        f'[Adapted test]({local}/test_selected.json) · [Training CSV]({local}/training/results.csv) · '
        f'[Same-image detection overlay]({local}/test_detection_example.png) · '
        '[Earlier four models](BOOK_V4_TRAINING_REPORT.md)',
    ])
    lines.extend([
        '',
        '## All five selected checkpoints on the V4 test',
        '',
        '| Model | Overall pitch + duration | Arabic pitch recall | Arabic pitch + duration | Arabic pitch precision |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    original = ROOT/'artifacts/book_v4_training/comparison.csv'
    with original.open() as stream:
        for row in csv.DictReader(stream):
            if row['stage'] == 'selected' and row['scope'] == 'all':
                metrics = [float(row[key]) for key in ('overall_recall', 'arabic_pitch_recall',
                           'arabic_complete_recall', 'arabic_pitch_precision')]
                lines.append(f"| {row['model']} | "+' | '.join(f'{value:.2%}' for value in metrics)+' |')
    lines.append('| NotA | '+' | '.join(percentages(selected))+' |')
    report = ROOT/'NOTA_V4_REPORT.md'
    report.write_text('\n'.join(lines)+'\n')
    csv_path = RUN/'comparison.csv'
    with csv_path.open('w',newline='') as stream:
        columns = ['stage','scope','examples','C','N','overall','microtonal_pitch_correct','microtonal_reference',
                   'arabic_pitch','arabic_complete','arabic_precision','pitch_recall','parse_failures']
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        for stage,scores in records.items():
            for cohort in ('all','spreads_52_78'):
                writer.writerow(dict(stage=stage,scope=cohort,**scores[cohort]))

    memory_path = ROOT/'EXPERIMENT_MEMORY.json'
    memory = json.loads(memory_path.read_text())
    memory['NotA'] = dict(report=report.name,run=str(local),native_checkpoint=str(NATIVE.relative_to(ROOT)),
        native_sha256=info['native_sha256'],selected_checkpoint=info['selected']['checkpoint'],
        completed_run_updates=info['updates_attempted_completed_run'],selected_updates=info['selected_updates'],
        native_test=native,adapted_test=selected,arabic_by_alteration=records['selected']['by_alteration'],
        task='Spatial detection and geometry-based monophonic note reading',
        historical_models_preserved=True)
    if 'NotA' not in memory['datasets']['models_trained_on_v4']:
        memory['datasets']['models_trained_on_v4'].append('NotA')
    write(memory_path,memory)
    readme = ROOT/'README.md'
    content = readme.read_text()
    pointer = 'The fifth approach is documented in the [NotA V4 report](NOTA_V4_REPORT.md).'
    if pointer not in content:
        anchor='The later V4 results are in the [V4 training report](BOOK_V4_TRAINING_REPORT.md).'
        assert anchor in content
        readme.write_text(content.replace(anchor,anchor+'\n'+pointer))
    print(report, percentages(native), percentages(selected))


if __name__ == '__main__':
    main()
