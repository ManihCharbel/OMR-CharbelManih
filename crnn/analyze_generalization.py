"""Reproduce training/validation diagnostics without consulting test errors."""
import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
from PIL import Image

from events import decode, targets
from metrics import save, sha


def micro(event):
    return Fraction(event[2]).denominator != 1


def inspect(directory, suffix):
    cases = []
    for path in sorted(directory.glob('*' + suffix)):
        result = json.loads(path.read_text())
        for row in result.get('alignment', []):
            ref, pred = row['reference'], row['prediction']
            if ref is not None and micro(ref):
                cases.append(dict(id=result['id'], reference=ref, prediction=pred))
    errors = [row for row in cases if row['prediction'] is None or row['reference'][:3] != row['prediction'][:3]]
    same_position = [row for row in errors if row['prediction'] is not None and row['reference'][:2] == row['prediction'][:2]]
    return dict(events=cases, references=len(cases), exact_pitch_correct=len(cases)-len(errors),
                pitch_errors=len(errors), errors_with_correct_letter_and_octave=len(same_position),
                errors_only_in_alteration=sum(row['reference'][3] == row['prediction'][3] for row in same_position))


def staff_geometry(dataset):
    """Measure original line geometry; express it in the CRNN resized view."""
    records = []
    for path in sorted(dataset.glob('*/*.png')):
        if path.parent.name not in ('train', 'validation'):
            continue
        with Image.open(path) as image:
            pixels = np.array(image.convert('L'))
        groups = []
        for y in np.where((pixels < 128).mean(axis=1) > .8)[0]:
            if not groups or y > groups[-1][-1]+1:
                groups.append([int(y)])
            else:
                groups[-1].append(int(y))
        centers = [float(np.mean(g)) for g in groups]
        candidates = [centers[i:i+5] for i in range(len(centers)-4)]
        candidates = [g for g in candidates if min(np.diff(g)) > 2 and max(np.diff(g))/min(np.diff(g)) < 1.2]
        if not candidates:
            records.append(dict(id=path.stem, split=path.parent.name, detected=False))
            continue
        lines = min(candidates, key=lambda g: np.std(np.diff(g)))
        scale = 128/pixels.shape[0]
        records.append(dict(id=path.stem, split=path.parent.name, detected=True,
                            resized_spacing=float(np.median(np.diff(lines)))*scale,
                            resized_top=lines[0]*scale))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    run = root / 'crnn/runs/new_scan_data_006'
    dataset = root / 'datasets/arabic_expansion_v3/paired_dataset'
    counts = Counter(token for path in (dataset/'train').glob('*.musicxml') for token in targets(path))
    fractional = {}
    for token, count in counts.items():
        if token.startswith('exact-') and any(micro(event) for event in decode([token])):
            fractional[token] = count
    coverage = []
    for path in sorted((dataset/'validation').glob('*.musicxml')):
        for token in targets(path):
            if token.startswith('exact-') and any(micro(event) for event in decode([token])):
                coverage.append(dict(id=path.stem, token=token, training_occurrences=counts[token]))
    metadata = json.loads((run/'metadata.json').read_text())
    result = dict(
        inputs={'dataset_manifest_sha256': sha(dataset/'manifest.json'), 'parent_metadata_sha256': sha(run/'metadata.json')},
        training_microtones=sum(fractional.values()), training_joint_microtone_classes=len(fractional),
        joint_classes_with_at_most_5_occurrences=sum(n <= 5 for n in fractional.values()),
        training_class_counts=fractional, validation_class_coverage=coverage,
        train_validation_staff_geometry=staff_geometry(dataset),
        crnn_validation=inspect(run/'pilot/validation', '.json'),
        smt_validation=inspect(root/'smt/runs/gpu_arabic_expansion_002/pilot/validation_predictions', '.evaluation.json'),
        synthetic_training_metrics=metadata['synthetic_train'],
        validation_metrics=metadata['validation'],
        confirmed=[
            'Both compared validation outputs use the same eight legacy reference staffs; exact per-event results are retained.',
            'The adapted CRNN can emit fractional pitches and fits training microtones much better than validation microtones.',
            'Each observed validation microtone class occurs in training; absent target classes alone do not explain the errors.',
            'CRNN output classes combine letter, octave, alteration and duration. Training observations are divided across joint classes.',
            'SMT also uses joint fractional-note tokens, so joint-label sparsity is a shared limitation, not evidence that CTC alone causes the gap.',
            'The CRNN uses height-128 whole-crop resizing and four 2x pooling stages; SMT uses staff-aligned height-256 preprocessing.',
            'Measured legacy training/validation CRNN line spacing is identical (10.67 pixels, top 42.92); synthetic training spacing ranges 7.66-14.45 pixels, top 26.00-62.03. Height 128 alone does not prove smaller accidental glyphs than SMT.',
            'The training objectives differ: ordinary CTC loss here versus explicitly weighted microtone tokens in the SMT run.'
        ],
        hypotheses=[
            'Sparse joint labels and strong ordinary-note pretraining may favor ordinary alterations on unfamiliar contexts.',
            'Different visual normalization may make accidental details harder to transfer.',
            'Explicit versus carried accidentals and dense rhythms may require musical context not learned from the authored exercises.'
        ],
        limits=[
            'These observations do not isolate architecture as a cause: pretraining, preprocessing, data and losses also differ.',
            'Eight validation microtones provide a noisy selection signal; repeated experiment selection can overfit validation.',
            'Previously reported test sets are reused exploratory evaluations, not pristine final benchmarks.',
            'Source-spread checks do not establish composition-level independence; raw-book accuracy is not measured.'
        ])
    save(args.output, result)
    print(json.dumps({k: result[k] for k in ('training_microtones','training_joint_microtone_classes','joint_classes_with_at_most_5_occurrences','validation_class_coverage')}, indent=2))
    for name in ('crnn_validation', 'smt_validation'):
        print(name, {k:v for k,v in result[name].items() if k != 'events'})


if __name__ == '__main__':
    main()
