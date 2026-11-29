import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_musicxml import compare


def note(step='c', alter='0', duration='1'):
    return dict(step=step, octave=4, alteration=alter, duration=duration)


class NoteComparisonTests(unittest.TestCase):
    def test_fractional_pitch_is_not_rounded(self):
        result = compare([note(alter='-0.5')], [note(alter='-0.44')])
        self.assertEqual(result['counts'], dict(C=0, S=1, D=0, I=0))
        self.assertEqual(result['by_class']['half_flat']['pitch_recall'], 0)

    def test_wrong_pitch_and_duration_count_once(self):
        result = compare([note()], [note('d', duration='2')])
        self.assertEqual(result['counts']['S'], 1)
        self.assertFalse(result['alignment'][0]['pitch_correct'])
        self.assertFalse(result['alignment'][0]['duration_correct'])

    def test_insertions_deletions_and_correct_event(self):
        self.assertEqual(compare([note(), note('d')], [note()])['counts']['D'], 1)
        self.assertEqual(compare([note()], [note(), note('d')])['counts']['I'], 1)
        self.assertEqual(compare([note()], [note()])['counts']['C'], 1)

    def test_microtonal_pitch_separate_from_duration(self):
        result = compare([note(alter='0.5')], [note(alter='0.5', duration='2')])
        self.assertEqual(result['by_class']['half_sharp']['pitch_recall'], 1)
        self.assertEqual(result['by_class']['half_sharp']['complete_recall'], 0)

    def test_empty_prediction_retains_reference_denominator(self):
        result = compare([note(alter='-0.5')], [])
        self.assertEqual(result['counts']['D'], 1)
        self.assertEqual(result['by_class']['microtonal']['reference_notes'], 1)
        self.assertIsNone(result['precision'])


if __name__ == '__main__':
    unittest.main()
