import sys
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_from_scans import audit_xml


def score(alter, accidental=''):
    return ET.fromstring(f'<score-partwise><part><measure number="1"><note><pitch><step>B</step><alter>{alter}</alter><octave>4</octave></pitch>{accidental}</note></measure></part></score-partwise>')


class ScanAuditTests(unittest.TestCase):
    def test_empty_export_is_a_failure(self):
        with self.assertRaises(ValueError):
            audit_xml(ET.fromstring('<score-partwise/>'))

    def test_ordinary_flat_is_not_a_half_flat(self):
        result = audit_xml(score('-1'))
        self.assertEqual(result['fractional_pitch_events'], 0)

    def test_non_quarter_microtone_is_not_rounded(self):
        result = audit_xml(score('-0.44'))
        self.assertEqual(result['fractional_pitch_events'], 1)
        self.assertEqual(result['half_flat_events'], 0)
        self.assertEqual(result['fractional_note_details'][0]['alteration'], '-11/25')

    def test_half_flat_and_half_sharp_count_exactly(self):
        self.assertEqual(audit_xml(score('-0.5'))['half_flat_events'], 1)
        self.assertEqual(audit_xml(score('0.5'))['half_sharp_events'], 1)

    def test_symbol_without_matching_pitch_is_flagged(self):
        result = audit_xml(score('0', '<accidental>quarter-flat</accidental>'))
        self.assertEqual(result['fractional_pitch_events'], 0)
        self.assertEqual(len(result['quarter_tone_symbol_pitch_mismatches']), 1)


if __name__ == '__main__':
    unittest.main()
