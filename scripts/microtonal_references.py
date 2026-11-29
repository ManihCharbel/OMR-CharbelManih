"""Authored notation exercises with guaranteed fractional pitch coverage.

These exercise Arabic-relevant half-flat/half-sharp notation. They are not
transcriptions of the scans or claims of authentic maqam compositions.
"""
import xml.etree.ElementTree as ET


def exercises():
    for variant in range(12):
        root = ET.Element('score-partwise', version='4.0')
        work = ET.SubElement(root, 'work')
        ET.SubElement(work, 'work-title').text = f'Microtonal notation exercise {variant + 1:02}'
        listing = ET.SubElement(root, 'part-list')
        score_part = ET.SubElement(listing, 'score-part', id='P1')
        ET.SubElement(score_part, 'part-name').text = 'Quarter-tone exercise'
        part = ET.SubElement(root, 'part', id='P1')
        for bar in range(8):
            measure = ET.SubElement(part, 'measure', number=str(bar + 1))
            if bar == 0:
                attrs = ET.SubElement(measure, 'attributes')
                ET.SubElement(attrs, 'divisions').text = '2'
                key = ET.SubElement(attrs, 'key')
                ET.SubElement(key, 'fifths').text = '0'
                time = ET.SubElement(attrs, 'time')
                ET.SubElement(time, 'beats').text = '2' if variant % 2 else '4'
                ET.SubElement(time, 'beat-type').text = '4'
                clef = ET.SubElement(attrs, 'clef')
                ET.SubElement(clef, 'sign').text = 'G'
                ET.SubElement(clef, 'line').text = '2'
            for position in range(4):
                index = bar * 4 + position
                # Shift start and reverse alternate contours; cover all staff positions.
                degree = (variant + (index if variant % 3 else -index)) % 14
                step = 'CDEFGAB'[degree % 7]
                octave = 4 + degree // 7
                alter, sign = [('0', 'natural'), ('-0.5', 'quarter-flat'),
                               ('0', 'natural'), ('0.5', 'quarter-sharp')][(position + variant) % 4]
                note = ET.SubElement(measure, 'note')
                pitch = ET.SubElement(note, 'pitch')
                ET.SubElement(pitch, 'step').text = step
                ET.SubElement(pitch, 'alter').text = alter
                ET.SubElement(pitch, 'octave').text = str(octave)
                ET.SubElement(note, 'duration').text = '1' if variant % 2 else '2'
                ET.SubElement(note, 'type').text = 'eighth' if variant % 2 else 'quarter'
                # Explicit signs prevent accidental-state ambiguities in the control.
                ET.SubElement(note, 'accidental').text = sign
        barline = ET.SubElement(measure, 'barline', location='right')
        ET.SubElement(barline, 'bar-style').text = 'light-heavy'
        yield f'microtonal_{variant + 1:02}', root
