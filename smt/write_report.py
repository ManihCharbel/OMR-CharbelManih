"""Collect actual saved measurements; never fills absent metrics with guesses."""
import csv
import json
from pathlib import Path
from arabic_encoding import BASE, target_tokens


def main():
    root = Path(__file__).parent/'runs'
    rows = []
    runs = []
    for path in sorted(root.glob('*/metadata.json')):
        meta = json.loads(path.read_text())
        item=dict(run=path.parent.name, metadata=str(path), device=meta['device'],
                         initialization=meta['initialization'],
                         diagnostic_only=meta.get('diagnostic_only', False),
                         overfit_passed=meta.get('overfit', {}).get('passed'),
                         dataset_counts=meta.get('dataset_counts'),
                         selection=meta.get('pilot',{}).get('selection',{}).get('criterion'),
                         elapsed_seconds=meta.get('elapsed_seconds'))
        manifest=path.parent/'dataset_manifest.json'
        if manifest.exists():
            train_tokens={t for r in json.loads(manifest.read_text()) if r['split']=='train' for t in r['tokens']}
            dataset=Path(meta.get('args',{}).get('dataset',str(BASE/'data/staff_dataset')))
            test_tokens=[t for f in (dataset/'test').glob('*.musicxml') for t in target_tokens(f) if t.startswith('AR_N_')]
            item['test_microtonal_training_coverage']=dict(events=len(test_tokens),unseen_events=sum(t not in train_tokens for t in test_tokens),
                                                         unseen_token_types=sorted(set(test_tokens)-train_tokens))
        runs.append(item)
        for stage, metrics in [('overfit_train', meta.get('overfit', {}).get('metrics')),
                               ('original_test', meta.get('original_test')),
                               ('pilot_validation', meta.get('pilot', {}).get('validation')),
                               ('synthetic_train', meta.get('pilot', {}).get('synthetic_train')),
                               ('pilot_test', meta.get('pilot', {}).get('test'))]:
            if metrics is None:
                continue
            metrics = dict(metrics)
            metrics.setdefault('complete_note_f1', 2*metrics['C']/(metrics['N']+metrics['M']))
            rows.append(dict(run=path.parent.name, stage=stage, **{k: metrics.get(k) for k in (
                'N', 'M', 'C', 'S', 'D', 'I', 'microtonal_reference', 'microtonal_pitch_correct',
                'ordinary_reference', 'ordinary_pitch_correct', 'complete_note_recall',
                'complete_note_precision', 'complete_note_f1', 'note_error_rate',
                'microtonal_pitch_recall', 'ordinary_pitch_recall', 'parse_failures', 'truncated')}))
    report = dict(date='2026-11-17', runs=runs, comparisons=rows,
                  limits=['Legacy labels are unverified synthetic references.',
                          'Page splits do not prove separation of underlying pieces.',
                          'Exploratory test was inspected previously; not a pristine benchmark.',
                          'Tiny training recall measures memorization, not generalization.',
                          'AR-KERN pilot preserves pitched events, not all MusicXML notation.',
                          'Microtonal token coverage is reported separately for each run and does not imply recognition accuracy.',
                          'New image/XML pairs are AI-reviewed synthetic exercises, not human-certified transcriptions of raw scans.'],
                  source_inventory=str(root/'source_inventory.json'))
    (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    if rows:
        with (root/'comparison.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print(json.dumps(dict(report=str(root/'report.json'), runs=len(runs), measurements=len(rows))))


if __name__ == '__main__':
    main()
