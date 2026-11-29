"""Write report-ready pooled metrics from completed Book V4 run metadata."""
import csv
import json
from pathlib import Path

from book_pipeline_v4 import OUT, ROOT, sha

RUNS = {
    'SMT': 'smt/runs/book_v4_002',
    'CRNN': 'crnn/runs/book_v4_002',
    'Zeus': 'zeus/runs/book_v4_002',
    'page-omr': 'artifacts/page_omr/runs/book_v4_002',
}


def main():
    destination = ROOT / 'artifacts/book_v4_training'
    destination.mkdir(parents=True, exist_ok=True)
    dataset = OUT / 'paired_dataset/manifest.json'
    digest = sha(dataset)
    audit = json.loads((OUT/'strict_leakage_audit.json').read_text())
    assert audit['passed'] and audit['manifest_sha256'] == digest
    assert all(value == 0 for value in audit['overlap_counts'].values())
    historical_index = {}
    for folder in ['smt/runs', 'crnn/runs', 'zeus/runs', 'data/page_omr', 'artifacts/pilot']:
        paths = sorted((ROOT/folder).rglob('*metadata.json'))
        historical_index[folder] = {
            str(path.relative_to(ROOT)): sha(path) for path in paths
            if not any(part.startswith('book_v4_') for part in path.parts)
        }
    assert audit['cross_split_neighboring_spreads'] == 0
    assert audit['cross_split_16_pitch_or_interval_fingerprints'] == 0
    near = json.loads((OUT/'near_overlap_audit.json').read_text())
    assert near['manifest_sha256'] == digest and not near['suspected_melodies'] and not near['suspected_images']
    split = json.loads((OUT/'source_family_split.json').read_text())
    assert sha(OUT/'source_family_split.json') == audit['split_plan_sha256']
    manifest = json.loads(dataset.read_text())
    by_split = {name: {row['id']: row for row in manifest['records'] if row['split'] == name}
                for name in ['train', 'validation', 'test']}
    for row in by_split['test'].values():
        assert 'train' not in split['historical_anchors'][str(row['source_spread'])]
    comparisons = []
    alteration_breakdown = []
    for name, location in RUNS.items():
        root = ROOT/location
        metadata = json.loads((root/'metadata.json').read_text())
        assert metadata['status'] == 'complete', (name, metadata['status'])
        assert metadata['corpus_sha256'] == digest
        assert metadata['split_plan_sha256'] == audit['split_plan_sha256']
        assert len(metadata['history']) == metadata['args']['epochs'] == 5
        assert all(epoch['train_examples'] == 3559 for epoch in metadata['history'])
        def rank(score):
            return score['f1'], score['arabic_complete'], score['arabic_precision']
        scores = [metadata['validation_parent']] + [epoch['validation'] for epoch in metadata['history']]
        assert metadata['selected_epoch'] == max(range(len(scores)), key=lambda epoch: rank(scores[epoch]))
        checkpoint = Path(metadata['selected_checkpoint'])
        identity = {f.name: sha(f) for f in sorted(checkpoint.glob('*')) if f.is_file()} if checkpoint.is_dir() else sha(checkpoint)
        assert identity == metadata['selected_identity']
        inputs = json.loads((root/'input_manifest.json').read_text())
        assert set(inputs) == {'train', 'validation'}
        for cohort, rows in inputs.items():
            assert len(rows) == len(by_split[cohort])
            assert {row['id'] for row in rows} == by_split[cohort].keys()
            for row in rows:
                expected = by_split[cohort][row['id']]
                assert row['image_sha256'] == expected['image_sha256']
                assert row['reference_sha256'] == expected['reference_sha256']
        for stage in ['native', 'parent', 'selected']:
            result = json.loads((root/f'test_{stage}.json').read_text())
            if 'test_results' in metadata:
                assert metadata['test_results'][stage] == result['summary']
            total = result['summary']['all']
            assert (total['examples'], total['N'], total['microtonal_reference']) == (702, 15748, 2520)
            for key in ('N', 'C', 'M', 'microtonal_reference', 'microtonal_pitch_correct', 'microtonal_complete_correct'):
                assert total[key] == sum(row['counts'][key] for row in result['examples'])
            assert len(result['examples']) == 702
            assert {row['id'] for row in result['examples']} == by_split['test'].keys()
            assert all(row['spread'] == by_split['test'][row['id']]['source_spread'] for row in result['examples'])
            for alteration in ('-11/25', '1/2'):
                ref_count = correct_pitch = correct_complete = predicted_count = 0
                for example in result['examples']:
                    for alignment in example['alignment']:
                        ref, pred = alignment['reference'], alignment['prediction']
                        predicted_count += int(pred is not None and pred[2] == alteration)
                        if ref is not None and ref[2] == alteration:
                            ref_count += 1
                            correct_pitch += int(pred is not None and ref[:3] == pred[:3])
                            correct_complete += int(ref == pred)
                alteration_breakdown.append(dict(model=name, stage=stage, alteration=alteration,
                    reference_count=ref_count, predicted_count=predicted_count,
                    correct_pitch=correct_pitch, correct_pitch_and_duration=correct_complete))
            for scope, score in result['summary'].items():
                comparisons.append(dict(model=name, stage=stage, scope=scope,
                    test_pairs=score['examples'], exact_notes=score['C'], reference_notes=score['N'],
                    overall_recall=score['overall'], overall_f1=score['f1'],
                    arabic_pitch_correct=score['microtonal_pitch_correct'],
                    arabic_complete_correct=score['microtonal_complete_correct'],
                    reference_arabic=score['microtonal_reference'], arabic_pitch_recall=score['arabic_pitch'],
                    arabic_complete_recall=score['arabic_complete'], arabic_pitch_precision=score['arabic_precision'],
                    parse_failures=score['parse_failures'], attempted_v4_updates=metadata['attempted_updates'] if stage=='selected' else 0,
                    selected_v4_updates=metadata.get('selected_updates',0) if stage=='selected' else 0,
                    selected_epoch=metadata['selected_epoch'] if stage=='selected' else 0,
                    run_path=location))
    with (destination/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    with (destination/'alteration_breakdown.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(alteration_breakdown[0]))
        writer.writeheader()
        writer.writerows(alteration_breakdown)
    (destination/'comparison.json').write_text(json.dumps(dict(dataset_sha256=digest, runs=RUNS, rows=comparisons),indent=2)+'\n')
    (destination/'historical_run_index.json').write_text(json.dumps(historical_index,indent=2)+'\n')
    historical = {}
    for name, location, key_path in [
        ('SMT', 'smt/runs/gpu_arabic_expansion_002/metadata.json', ('pilot', 'test')),
        ('CRNN', 'crnn/runs/rare_class_sampling_008/metadata.json', ('test',)),
        ('Zeus', 'zeus/runs/visual_targets_004/metadata.json', ('test',)),
    ]:
        score = json.loads((ROOT/location).read_text())
        for key in key_path:
            score = score[key]
        historical[name] = {'legacy_10_staff_test':score, 'source':location}
    (destination/'historical_selected_scores.json').write_text(json.dumps(historical,indent=2)+'\n')
    failed_attempts = {
        'crnn/runs/book_v4_001.log': 'Metric pooling included undefined per-example rates; stopped before updates.',
        'zeus/runs/book_v4_001.log': 'Metric pooling included undefined per-example rates; stopped before updates.',
        'smt/runs/book_v4_001.log': 'Metric pooling included undefined per-example rates; stopped before updates.',
        'artifacts/page_omr/runs/book_v4_001.log': 'Notation converter dependency missing in GPU environment; stopped before updates.',
    }
    def table(scope):
        lines = [
            '| Model | Checkpoint | Overall pitch + duration | Arabic pitch | Arabic pitch + duration | Arabic pitch precision | Failed decodes |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
        ]
        for row in comparisons:
            if row['scope'] != scope:
                continue
            overall = f"{row['exact_notes']:,}/{row['reference_notes']:,} ({row['overall_recall']:.2%})"
            arabic = f"{row['arabic_pitch_correct']:,}/{row['reference_arabic']:,} ({row['arabic_pitch_recall']:.2%})"
            complete = f"{row['arabic_complete_correct']:,}/{row['reference_arabic']:,} ({row['arabic_complete_recall']:.2%})"
            precision = f"{row['arabic_pitch_precision']:.2%}"
            lines.append(f"| {row['model']} | {row['stage']} | {overall} | {arabic} | {complete} | {precision} | {row['parse_failures']} |")
        return '\n'.join(lines)
    text = [
        '# Arabic Book V4 training results',
        '',
        'Each run used five full passes through the same 3,559 V4 training pairs and all 1,065 validation pairs for selection. '
        'The selection criterion was decoded complete-note F1, then exact Arabic pitch plus duration recall, then Arabic pitch precision. '
        'The previous checkpoint was eligible. The test split was loaded only after checkpoint selection was written to metadata.',
        '',
        '## Full V4 test (702 pairs)',
        '',
        table('all'),
        '',
        '## Source spreads 52 and 78 (148 pairs)',
        '',
        'These spreads were outside the older SMT, CRNN and Zeus benchmark split anchors. '
        'The archived page-omr pilot previously ran inference on a crop from spread 78. '
        'Five other test spreads were used by older exploratory benchmarks. Spread 52 neighbors spread 53, '
        'which has a historical train anchor. The same two spreads are reported for all models.',
        '',
        table('previously_unbenchmarked_spreads_52_78'),
        '',
        '## Checkpoint lineage and artifacts',
        '',
        '| Model | V4 updates attempted | V4 updates in selected checkpoint | Selected epoch | Run metadata |',
        '| --- | ---: | ---: | ---: | --- |',
    ]
    for name, location in RUNS.items():
        metadata = json.loads((ROOT/location/'metadata.json').read_text())
        text.append(f"| {name} | {metadata['attempted_updates']:,} | {metadata.get('selected_updates', 0):,} | "
                    f"{metadata['selected_epoch']} | [metadata]({location}/metadata.json) |")
    text.extend([
        '',
        'Updates are optimizer steps in the V4 run. Historical selected updates are recorded separately in '
        '[project memory](EXPERIMENT_MEMORY.json). Run folders contain checkpoint weights, tokenizer mappings, '
        'last-epoch optimizer state, validation curves, native/parent/selected test predictions and per-note alignments. '
        '[CSV comparison](artifacts/book_v4_training/comparison.csv), '
        '[per-accidental counts](artifacts/book_v4_training/alteration_breakdown.csv) and '
        '[historical metadata index](artifacts/book_v4_training/historical_run_index.json) are available locally. '
        'The previous selected checkpoints are also summarized on their original test in '
        '[historical selected scores](artifacts/book_v4_training/historical_selected_scores.json).',
        '',
        '## Experimental details',
        '',
        '- SMT and page-omr update the decoder while keeping their image encoders frozen. CRNN and Zeus update the image encoder and sequence model, with batch-normalization running statistics held fixed. Warm starts use the previously selected Arabic checkpoints for SMT, CRNN and Zeus. Page-omr starts from its archived native checkpoint.',
        '- Existing token IDs are preserved. New vocabulary entries come from training targets or the pre-existing fixed notation reserves. Page-omr uses the existing BPE tokenizer plus exact AR-KERN event tokens and resizes staff images to a 672 × 112 canvas. Metrics use the same note alignment implementation for all four models.',
        '- Autoregressive predictions without EOS at the fixed limit are scored as empty. Limits are 192 tokens for SMT, 260 for Zeus, and 320 sequence positions for page-omr. CRNN uses greedy CTC decoding. Native SMT often exceeds its fixed limit or produces multiple spines, so its V4 native score is sensitive to the evaluation setup.',
        '- The split verification checked source-family and original-file grouping, neighboring spread buffers, exact duplicates and melody/image similarity. The test spreads have no recorded historical train anchor. Undetected composition overlap and upstream pretraining exposure remain possible.',
        '- V4 measures performance on rendered exercises. Zeus helped supply melody seeds, so the corpus may favor its transcription style. Accuracy on the original scans and on notation without planted fractional signs is unmeasured.',
        '- Oemer is a historical exploratory segmentation and rule pipeline. Its training needs segmentation and symbol labels, and its exporter supports only integer accidentals. It is outside this paired image–MusicXML fine-tuning experiment.',
        '',
        'The first launch attempts are retained as diagnostic logs:',
        '',
    ])
    text.extend(f'- [{path}]({path}) — {reason}' for path, reason in failed_attempts.items())
    (ROOT/'BOOK_V4_TRAINING_REPORT.md').write_text('\n'.join(text)+'\n')
    memory_path = ROOT/'EXPERIMENT_MEMORY.json'
    memory = json.loads(memory_path.read_text())
    memory['V4_training'] = {
        'report':'BOOK_V4_TRAINING_REPORT.md',
        'results_csv':'artifacts/book_v4_training/comparison.csv',
        'results_json':'artifacts/book_v4_training/comparison.json',
        'historical_run_index':'artifacts/book_v4_training/historical_run_index.json',
        'alteration_breakdown':'artifacts/book_v4_training/alteration_breakdown.csv',
        'weight_checks':'artifacts/book_v4_training/weight_checks.json',
        'runs': RUNS,
        'selection':'V4 validation only, all 1065 examples, full decoded metrics',
        'dataset_manifest_sha256':digest,
        'test_pairs':702,
        'secondary_test_spreads':[52,78],
        'failed_attempts':failed_attempts,
    }
    memory['datasets']['models_trained_on_v4'] = list(RUNS)
    memory_path.write_text(json.dumps(memory,indent=2)+'\n')
    readme = ROOT/'README.md'
    current = readme.read_text()
    current = current.replace(
        'refer to their historical V2/V3 corpora; no model was trained on V4 in this build.',
        'refer to their historical V2/V3 corpora. The later V4 results are in the '
        '[V4 training report](BOOK_V4_TRAINING_REPORT.md).',
    )
    readme.write_text(current)
    print(destination)


if __name__=='__main__':
    main()
