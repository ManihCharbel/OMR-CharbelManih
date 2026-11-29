"""Exact fractional accidentals layered over the pinned native LMX codec.

The upstream decoder stays unchanged. Temporary ordinary accidental placeholders
let it reconstruct rhythm/notation; original fractional glyph identities are
then restored with explicit within-measure state. Native mode uses only upstream.
"""
import copy
import io
from fractions import Fraction as F
from xml.etree import ElementTree as ET
import paths
import re
from lmx.tokenization.Encoder import Encoder
from lmx.tokenization.Decoder import Decoder, Token
from lmx.musicxml.part_to_score import part_to_score

FRACTIONAL = {'slash-flat': F(-11,25), 'quarter-sharp': F(1,2)}
PLACEHOLDERS = {'slash-flat': 'flat', 'quarter-sharp': 'sharp'}


class ExactEncoder(Encoder):
    def _emit(self, token):
        if token in FRACTIONAL or re.fullmatch(r'beats:[1-9]\d*',token):
            self.output_tokens.append(token)
        else:
            super()._emit(token)

    def _error(self, *values):
        if values and values[0]=='Unsupported accidental type:' and values[1] in FRACTIONAL:
            return
        super()._error(*values)

    def process_note(self, note, measure):
        super().process_note(note,measure)
        pitch = note.find('pitch')
        if pitch is not None:
            value = F(pitch.findtext('alter','0'))
            self.output_tokens.append(f'alter:{value.numerator}of{value.denominator}')


class ExactDecoder(Decoder):
    def __init__(self,*args,recover_conflicts=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.recover_conflicts=recover_conflicts

    def lex(self, text):
        self.fractional_positions = {}
        self.semantic_positions = {}
        self.meter_positions = {}
        mapped = []
        for i,t in enumerate(text.split(),1):
            if t in FRACTIONAL:
                self.fractional_positions[i] = t
            match = re.fullmatch(r'alter:(-?\d+)of(\d+)',t)
            if match:
                self.semantic_positions[i] = F(int(match[1]),int(match[2]))
                mapped.append('natural')
            elif re.fullmatch(r'beats:[1-9]\d*',t):
                self.meter_positions[i] = t.split(':')[1]
                mapped.append('beats:4')
            else:
                mapped.append(PLACEHOLDERS.get(t,t))
        return super().lex(' '.join(mapped))

    def process_attributes(self, tree, attributes):
        beats = [self.meter_positions[t.position] for t in tree.suffixes if t.position in self.meter_positions]
        result = super().process_attributes(tree,attributes)
        if beats:
            if len(beats)!=1:
                raise ValueError('Conflicting meter numerators')
            result.find('time/beats').text = beats[0]
        return result

    def process_note(self, tree):
        names = [self.fractional_positions[t.position] for t in tree.suffixes if t.position in self.fractional_positions]
        alters = [self.semantic_positions[t.position] for t in tree.suffixes if t.position in self.semantic_positions]
        tree.suffixes = [t for t in tree.suffixes if t.position not in self.semantic_positions]
        note = super().process_note(tree)
        if (len(names)>1 or len(alters)>1) and self.recover_conflicts:
            note.set('data-invalid-alteration','yes')
            print('Dropped ambiguous note: conflicting semantic/visual alteration tokens.',file=self._errout)
            return note
        if names:
            if len(names)!=1:
                raise ValueError('Conflicting fractional accidentals')
            note.set('data-fractional-accidental',names[0])
        if alters:
            if len(alters)!=1:
                raise ValueError('Conflicting semantic alterations')
            note.set('data-exact-alter',str(alters[0]))
        return note


def restore_fractional_state(part):
    tied = {}
    for measure in part.findall('measure'):
        active = {}
        for note in measure.findall('note'):
            if note.attrib.pop('data-invalid-alteration',None) is not None:
                measure.remove(note)
                continue
            pitch = note.find('pitch')
            if pitch is None:
                continue
            key = (note.findtext('staff','1'),pitch.findtext('step'),pitch.findtext('octave'))
            original = note.attrib.pop('data-fractional-accidental',None)
            semantic = note.attrib.pop('data-exact-alter',None)
            accidental = note.find('accidental')
            if original is not None:
                accidental.text = original
                active[key] = FRACTIONAL[original]
            elif accidental is not None:
                active.pop(key,None)
            value = active.get(key)
            tie_types = {t.get('type') for t in note.findall('tie')}
            if value is None and 'stop' in tie_types:
                value = tied.get(key)
            if semantic is not None:
                value = F(semantic)
            if value is not None:
                alter = pitch.find('alter')
                if alter is None:
                    alter = ET.Element('alter');pitch.insert(1,alter)
                alter.text = str(float(value))
            if 'start' in tie_types and value is not None:
                tied[key] = value
            elif 'stop' in tie_types:
                tied.pop(key,None)


def encode(path):
    root = ET.parse(path).getroot()
    parts = root.findall('part')
    if len(parts)!=1:
        raise ValueError('Expected one part')
    err = io.StringIO();encoder = ExactEncoder(errout=err)
    encoder.process_part(copy.deepcopy(parts[0]))
    return encoder.output_tokens,err.getvalue()


def decode(tokens, fractional=False, recover_conflicts=False):
    err = io.StringIO();decoder = ExactDecoder(errout=err,recover_conflicts=recover_conflicts) if fractional else Decoder(errout=err)
    decoder.process_text(' '.join(tokens))
    if fractional:
        restore_fractional_state(decoder.part_element)
    return part_to_score(decoder.part_element),err.getvalue()
