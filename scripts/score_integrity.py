"""Conservative note-level MusicXML -> Verovio MEI/SVG integrity checks.

Supported scope: one part/staff with chord pitch lists; no grace or backup/forward events.
This is a pitched-note/duration check, not a guarantee for every notation feature.
"""
from fractions import Fraction
import xml.etree.ElementTree as ET

NS = {'m': 'http://www.music-encoding.org/ns/mei'}
XML_ID = '{http://www.w3.org/XML/1998/namespace}id'
ALTER = {'n': Fraction(0), 's': Fraction(1), 'f': Fraction(-1),
         'ss': Fraction(2), 'x': Fraction(2), 'ff': Fraction(-2),
         '1qs': Fraction(1, 2), '1qf': Fraction(-1, 2),
         'su': Fraction(1, 2), 'fu': Fraction(-1, 2)}


def xml_events(root):
    parts = root.findall('part')
    if len(parts) != 1:
        raise ValueError('Integrity checker requires exactly one part')
    for tag in ['grace', 'backup', 'forward']:
        if root.find('.//' + tag) is not None:
            raise ValueError(f'Unsupported notation for this integrity checker: {tag}')
    if any(int(x.text) > 1 for x in root.findall('.//staves')):
        raise ValueError('Multiple staves require a separate integrity checker')
    events = []
    divisions = None
    for index, measure in enumerate(parts[0].findall('measure')):
        if measure.find('attributes/divisions') is not None:
            divisions = int(measure.findtext('attributes/divisions'))
        for note in measure.findall('note'):
            pitch = note.find('pitch')
            if pitch is None:
                continue
            if not divisions or note.find('duration') is None:
                raise ValueError('Pitched note has no duration or divisions')
            events.append(dict(step=pitch.findtext('step').lower(), octave=int(pitch.findtext('octave')),
                               alteration=str(Fraction(pitch.findtext('alter', '0'))),
                               duration=str(Fraction(note.findtext('duration')) / divisions),
                               measure_index=index, measure_number=measure.get('number')))
    if not events:
        raise ValueError('Reference has no pitched notes')
    return events


def musical_tuple(event):
    return (event['step'], event['octave'], Fraction(event['alteration']), Fraction(event['duration']))


def check_render(root, mei_text, svg_texts):
    expected = xml_events(root)
    mei = ET.fromstring(mei_text)
    parents = {child: parent for parent in mei.iter() for child in parent}
    rendered = []
    note_ids = []
    fractional_glyph_ids = []
    for note in mei.findall('.//m:note', NS):
        if note.get('grace') is not None:
            raise ValueError('Rendered grace note outside supported scope')
        accidental = note.find('m:accid', NS)
        accidental_attrs = accidental.attrib if accidental is not None else {}
        code = note.get('accid.ges') or accidental_attrs.get('accid.ges') or note.get('accid') or accidental_attrs.get('accid') or 'n'
        if code not in ALTER:
            raise ValueError(f'Unsupported rendered accidental: {code}')
        rhythm = note
        if not rhythm.get('dur') and parents[note].tag.endswith('}chord'):
            rhythm = parents[note]
        if not rhythm.get('dur') or not note.get('pname') or not note.get('oct'):
            raise ValueError('Rendered note lacks explicit pitch or visible duration')
        duration = Fraction(4, int(rhythm.get('dur')))
        dots = int(rhythm.get('dots', '0'))
        duration *= sum((Fraction(1, 2 ** i) for i in range(dots + 1)), Fraction(0))
        ancestor = parents.get(note)
        while ancestor is not None:
            if ancestor.tag.endswith('}tuplet'):
                duration *= Fraction(int(ancestor.get('numbase')), int(ancestor.get('num')))
            ancestor = parents.get(ancestor)
        rendered.append((note.get('pname'), int(note.get('oct')), ALTER[code], duration))
        note_ids.append(note.get(XML_ID))
        if ALTER[code].denominator != 1:
            # This pilot checker requires an explicit, visible fractional sign.
            if accidental is None or accidental_attrs.get('accid') not in {'1qs', '1qf'}:
                raise ValueError('Fractional alteration has no supported explicit displayed sign')
            fractional_glyph_ids.append(accidental.get(XML_ID))
    ids = {e.get('id') for svg in svg_texts for e in ET.fromstring(svg).iter() if e.get('id')}
    differences = [dict(event_index=i, expected=str(a), rendered=str(b))
                   for i, (a, b) in enumerate(zip(map(musical_tuple, expected), rendered)) if a != b]
    missing = [i for i in note_ids + fractional_glyph_ids if not i or i not in ids]
    passed = len(expected) == len(rendered) and not differences and not missing
    return dict(status='passed' if passed else 'failed', expected_notes=len(expected), rendered_notes=len(rendered),
                fractional_notes=sum(Fraction(e['alteration']).denominator != 1 for e in expected),
                differences=differences, missing_svg_ids=missing,
                scope='Pitched-note spelling, fractional alteration, displayed duration, visible note IDs; explicit quarter-tone signs supported. Not a full notation or optical fidelity certification.'), expected
