"""AR-KERN event pilot v1: exact pitches/durations, rests, clefs, keys, meters, bars.

Not a full MusicXML serialization: ties, ornaments, beams and layout are outside
the scored contract. Original XML is always retained. No HOMR .tokens are used.
"""
import re
import sys
from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET

BASE = Path(__file__).parent / 'transfer' / 'OMR-CharbelManih'
sys.path.insert(0, str(BASE))
from evaluate_notes import reference_events, kern_events

VERSION = 'ar-kern-events-v1'
AR = re.compile(r'AR_N_([A-G])(-?\d+)_A(-?\d+)of(\d+)_Q(\d+)of(\d+)')


def reciprocal(duration):
    if duration == 0:
        return '8', 'q'
    # Prefer ordinary dotted spellings already represented in released vocabulary.
    for dots in range(4):
        base = duration / sum((F(1, 2**d) for d in range(dots+1)), F(0))
        r = 4 / base
        if r.denominator == 1 and r > 0:
            return str(r.numerator) + '.' * dots, ''
    r = 4 / duration
    return f'{r.numerator}%{r.denominator}', ''


def note_token(event):
    step, octave, alter, duration = event
    if alter.denominator != 1:
        return (f'AR_N_{step}{octave}_A{alter.numerator}of{alter.denominator}'
                f'_Q{duration.numerator}of{duration.denominator}')
    pitch = step.lower() * (octave-3) if octave >= 4 else step * (4-octave)
    r, grace = reciprocal(duration)
    return r + pitch + ('#' * int(alter) if alter > 0 else '-' * int(-alter)) + grace


def decode_ar(token):
    m = AR.fullmatch(token)
    if not m:
        raise ValueError(f'Invalid AR event: {token}')
    s, o, a, ad, q, qd = m.groups()
    if int(ad) == 0 or int(qd) == 0:
        raise ValueError(f'Zero denominator in AR event: {token}')
    return s, int(o), F(int(a), int(ad)), F(int(q), int(qd))


def decode_tokens(tokens, require_header=False):
    # Legacy parser handles old event syntax. AR events are never sent through it.
    events = []
    import tempfile
    text = ''.join(tokens).replace('<b>', '\n').replace('<s>', ' ').replace('<t>', '\t')
    if require_header:
        header = next((line for line in text.splitlines() if line and not line.startswith('!')), '')
        if not header or any(t not in ('**kern', '**ekern_1.0') for t in header.split('\t')):
            raise ValueError('Missing or unsupported exclusive interpretation')
    cells = [cell for line in text.splitlines() for cell in line.split('\t')
             if cell and not cell.startswith(('!', '*', '=')) and cell != '.']
    for token in (token for cell in cells for token in cell.split()):
        if token.startswith('AR_'):
            events.append(decode_ar(token))
        elif token.startswith(('!', '*', '=')) or token == '.':
            continue
        else:
            # Use the unchanged strict parser, including its rejection policy.
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / 'event.krn'
                p.write_text('**kern\n' + token + '\n')
                events.extend(kern_events(p))
    return events


def target_tokens(path):
    root = ET.parse(path).getroot()
    for e in root.iter():
        e.tag = e.tag.split('}')[-1]
    parts = root.findall('part')
    if len(parts) != 1:
        raise ValueError('Pilot supports one part only')
    tokens = ['**ekern_1.0', '<b>']
    divisions = None
    for measure in parts[0].findall('measure'):
        for child in measure:
            if child.tag in ('backup', 'forward'):
                raise ValueError('Pilot excludes polyphonic timing')
            if child.tag == 'attributes':
                if child.findtext('divisions'):
                    divisions = F(child.findtext('divisions'))
                for clef in child.findall('clef'):
                    tokens += ['*clef' + clef.findtext('sign') + clef.findtext('line'), '<b>']
                for key in child.findall('key'):
                    if key.find('key-alter') is not None:
                        raise ValueError('Microtonal key signatures require a later encoding version')
                    fifths = int(key.findtext('fifths', '0'))
                    order = 'fcgdaeb' if fifths >= 0 else 'beadgcf'
                    tokens += ['*k[' + ''.join(s + ('#' if fifths >= 0 else '-') for s in order[:abs(fifths)]) + ']', '<b>']
                for time in child.findall('time'):
                    tokens += ['*M' + time.findtext('beats') + '/' + time.findtext('beat-type'), '<b>']
            if child.tag == 'note':
                if child.find('chord') is not None:
                    raise ValueError('Pilot excludes chords')
                duration = F(0) if child.find('grace') is not None else F(child.findtext('duration')) / divisions
                pitch = child.find('pitch')
                if pitch is not None:
                    event = (pitch.findtext('step'), int(pitch.findtext('octave')),
                             F(pitch.findtext('alter', '0')), duration)
                    token = note_token(event)
                elif child.find('rest') is not None:
                    r, grace = reciprocal(duration)
                    token = r + 'r' + grace
                else:
                    raise ValueError('Unpitched note unsupported')
                tokens += [token, '<b>']
        tokens += ['=', '<b>']
    tokens += ['*-', '<b>']
    if decode_tokens(tokens) != reference_events(path):
        raise ValueError(f'Lossy event target: {path}')
    return tokens


def expanded_vocabulary(old, targets):
    if sorted(old.values()) != list(range(len(old))):
        raise ValueError('Noncontiguous original vocabulary')
    new = dict(old)
    # Preregister a compositional reserve independently of held-out labels. Targets
    # still fail on anything outside this schema; never substitute or drop events.
    reserve = {f'*M{n}/{d}' for n in range(1, 33) for d in (1, 2, 4, 8, 16, 32)}
    durations = [F(0), F(1, 12), F(1, 8), F(1, 4), F(1, 3), F(1, 2), F(2, 3),
                 F(3, 4), F(1), F(3, 2), F(2), F(3), F(4)]
    reserve.update(note_token((s, o, a, q)) for s in 'ABCDEFG' for o in range(2, 7)
                   for a in (F(-11, 25), F(-1, 2), F(1, 2)) for q in durations)
    for t in sorted(({t for row in targets for t in row} | reserve) - old.keys()):
        new[t] = len(new)
    return new
