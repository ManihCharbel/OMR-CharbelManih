"""Contracts for the new corpus: complete meters, visible fractional state and no hidden cancellation."""
from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET
import pytest
import book_pipeline_v4 as p
from codec import encode,decode

@pytest.mark.parametrize('variant',range(4))
def test_authored_notation_is_complete_and_visually_decodable(tmp_path,variant):
 events=[('C',4,F(0),F(1,12)) for _ in range(24)]
 tree,expected,edits=p.authored(events,variant);xml=tmp_path/'reference.musicxml';tree.write(xml)
 assert p.reference_events(xml)==expected
 assert {F(-11,25),F(1,2)}<={e[2] for e in expected}
 assert len(tree.findall('.//pitch'))==len(tree.findall('.//accidental'))
 tokens,warnings=encode(xml);tokens=[t for t in tokens if not t.startswith('alter:')];recovered,warnings=decode(tokens,True);out=tmp_path/'decoded.musicxml';recovered.write(out)
 assert p.reference_events(out)==expected
 if variant==3:
  assert len(tree.findall('.//time-modification'))==3
  assert {e[3] for e in expected[:3]}<={F(1,3),F(1,6),F(1,12)}
 root=tree.getroot();meter=edits['meter'];num,den=map(int,meter.split('/'));capacity=F(num*4,den)
 for measure in root.findall('.//part/measure'):
  assert sum((F(n.findtext('duration'))/96 for n in measure.findall('note')),F(0))==capacity


def test_cancellation_changes_visible_pitch_state(tmp_path):
 tree,expected,_=p.authored([('C',4,F(0),F(1,4)) for _ in range(8)],0);xml=tmp_path/'good.musicxml';tree.write(xml)
 tokens,_=encode(xml);tokens=[t for t in tokens if not t.startswith('alter:')];out,_=decode(tokens,True);out.write(tmp_path/'good-out.musicxml');assert p.reference_events(tmp_path/'good-out.musicxml')==expected
 notes=[n for n in tree.findall('.//note') if n.find('pitch') is not None];assert expected[1][2]==F(-11,25) and expected[2][2]==0
 notes[2].remove(notes[2].find('accidental'));tree.write(xml)
 tokens,_=encode(xml);out,_=decode([t for t in tokens if not t.startswith('alter:')],True);out.write(tmp_path/'bad-out.musicxml')
 assert p.reference_events(tmp_path/'bad-out.musicxml')!=expected


def test_training_loader_keeps_test_locked():
 from book_loader_v4 import BookDataset
 with pytest.raises(ValueError,match='locked'):
  BookDataset('test')
