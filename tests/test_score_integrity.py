import sys
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from score_integrity import check_render


class RenderIntegrityTests(unittest.TestCase):
    def check(self, step='c', dur='4', alter='0', accidental='', include_glyph=True):
        xml = ET.fromstring(f'<score-partwise><part><measure><attributes><divisions>1</divisions></attributes><note><pitch><step>C</step><octave>4</octave><alter>{alter}</alter></pitch><duration>1</duration></note></measure></part></score-partwise>')
        mei = f'<mei xmlns="http://www.music-encoding.org/ns/mei"><note xml:id="note1" pname="{step}" oct="4" dur="{dur}">{accidental}</note></mei>'
        glyph = '<g id="acc1"/>' if include_glyph else ''
        svg = f'<svg><g id="note1"/>{glyph}</svg>'
        return check_render(xml, mei, [svg])[0]

    def test_matching_note(self):
        self.assertEqual(self.check()['status'], 'passed')

    def test_wrong_pitch_rejected(self):
        self.assertEqual(self.check(step='d')['status'], 'failed')

    def test_displayed_duration_mismatch_rejected(self):
        self.assertEqual(self.check(dur='8')['status'], 'failed')

    def test_half_flat_preserved(self):
        result = self.check(alter='-0.5', accidental='<accid xml:id="acc1" accid="1qf" accid.ges="fu"/>')
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['fractional_notes'], 1)

    def test_missing_quarter_tone_glyph_rejected(self):
        result = self.check(alter='-0.5', accidental='<accid xml:id="acc1" accid="1qf" accid.ges="fu"/>', include_glyph=False)
        self.assertEqual(result['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
