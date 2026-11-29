"""Align supported single-part pitched-note sequences using exact fractional values."""
import argparse
import hashlib
from fractions import Fraction
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from score_integrity import xml_events, musical_tuple


def compare(reference, prediction):
    expected = list(map(musical_tuple, reference))
    observed = list(map(musical_tuple, prediction))
    n, m = len(expected), len(observed)
    distance = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        distance[i][0] = i
    for j in range(m + 1):
        distance[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            distance[i][j] = min(distance[i-1][j-1] + (expected[i-1] != observed[j-1]),
                                 distance[i-1][j] + 1, distance[i][j-1] + 1)
    i, j = n, m
    alignment = []
    # Deterministic tie rule: diagonal, deletion, insertion. Alignment ambiguity
    # remains possible for repeated passages; preserve the complete alignment.
    while i or j:
        if i and j and distance[i][j] == distance[i-1][j-1] + (expected[i-1] != observed[j-1]):
            alignment.append(('C' if expected[i-1] == observed[j-1] else 'S', i-1, j-1))
            i, j = i-1, j-1
        elif i and distance[i][j] == distance[i-1][j] + 1:
            alignment.append(('D', i-1, None))
            i -= 1
        else:
            alignment.append(('I', None, j-1))
            j -= 1
    alignment.reverse()
    counts = dict(C=0, S=0, D=0, I=0)
    classes = {k: dict(reference_notes=0, correct_complete=0, correct_pitch=0)
               for k in ['ordinary', 'microtonal', 'half_flat', 'half_sharp']}
    false_microtones = 0
    details = []
    for operation, a, b in alignment:
        counts[operation] += 1
        ref = expected[a] if a is not None else None
        pred = observed[b] if b is not None else None
        pitch_ok = ref is not None and pred is not None and ref[:3] == pred[:3]
        duration_ok = ref is not None and pred is not None and ref[3] == pred[3]
        if ref is not None:
            categories = ['ordinary' if ref[2].denominator == 1 else 'microtonal']
            if ref[2] == Fraction(-1, 2):
                categories.append('half_flat')
            elif ref[2] == Fraction(1, 2):
                categories.append('half_sharp')
            for category in categories:
                classes[category]['reference_notes'] += 1
                classes[category]['correct_complete'] += operation == 'C'
                classes[category]['correct_pitch'] += pitch_ok
        if pred is not None and pred[2].denominator != 1 and (ref is None or ref[2].denominator == 1):
            false_microtones += 1
        details.append(dict(operation=operation, reference_index=a, prediction_index=b,
                            pitch_correct=pitch_ok, duration_correct=duration_ok))
    for values in classes.values():
        total = values['reference_notes']
        values['complete_recall'] = values['correct_complete'] / total if total else None
        values['pitch_recall'] = values['correct_pitch'] / total if total else None
    assert n == counts['C'] + counts['S'] + counts['D']
    assert m == counts['C'] + counts['S'] + counts['I']
    return dict(status='evaluated', reference_notes=n, predicted_notes=m, counts=counts,
                recall=counts['C']/n if n else None, precision=counts['C']/m if m else None,
                note_error_rate=(counts['S']+counts['D']+counts['I'])/n if n else None,
                by_class=classes, false_microtonal_predictions=false_microtones, alignment=details,
                scope='Ordered pitched-note spelling, exact alteration and duration; rests, onsets, ties, layout and symbols not scored.',
                alignment_method='Unit-cost Levenshtein; equal-cost ties prefer diagonal then deletion then insertion.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('prediction', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(xml_events(ET.parse(args.reference).getroot()),
                         xml_events(ET.parse(args.prediction).getroot()))
    except (ValueError, ET.ParseError, OSError) as error:
        result = dict(status='unsupported_or_failed', error=str(error))
    result.update(reference_xml=str(args.reference), prediction_xml=str(args.prediction))
    result['file_sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for name, path in [('reference', args.reference), ('prediction', args.prediction)]
                             if path.is_file()}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'alignment'}, indent=2))


if __name__ == '__main__':
    main()
