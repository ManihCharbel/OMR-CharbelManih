from pathlib import Path
from fractions import Fraction as F
from xml.etree import ElementTree as ET
import pytest
from create_scan_dataset import author,TRAIN_PAGES,HOLDOUT_PAGES
from events import targets,decode,reference_events


@pytest.mark.parametrize('variant,microtones',[(0,2),(1,4),(2,4),(3,6)])
def test_new_authored_contexts_preserve_exact_pitches_and_complete_bars(tmp_path,variant,microtones):
 source=[('C',4,F(0),F(1,3)),('D',5,F(-1),F(1,2)),('G',4,F(1,2),F(1,8))]*5
 before=list(source);record=dict(source_page='036_right',id='036_right_staff01')
 expected=author(record,source,variant,tmp_path);xml=tmp_path/'authored_input.musicxml'
 assert len(expected)==24 and source==before
 assert reference_events(xml)==expected and decode(targets(xml))==expected
 assert sum(e[2].denominator!=1 for e in expected)==microtones
 root=ET.parse(xml).getroot();time=root.find('.//time');capacity=F(int(time.findtext('beats'))*4,int(time.findtext('beat-type')))
 for m in root.findall('part/measure'):
  assert sum((F(n.findtext('duration'))/16 for n in m.findall('note')),F(0))==capacity


def test_reserved_source_spreads_are_separate_before_generation():
 train={int(p.split('_')[0]) for p in TRAIN_PAGES};fresh={int(p.split('_')[0]) for p in HOLDOUT_PAGES}
 assert len(train)==8 and len(fresh)==2 and train.isdisjoint(fresh)
 assert not train.intersection({12,17,19,73,26,47,80})
