import copy
from fractions import Fraction as F
from xml.etree import ElementTree as ET
import pytest
from expand_arabic_data import authored_xml
from arabic_encoding import reference_events, target_tokens


@pytest.mark.parametrize('variant',range(8))
def test_authored_pairs_preserve_exact_microtones_and_complete_measures(tmp_path, variant):
    events=[('C',4,F(0),F(1,3)),('D',5,F(-1),F(1,2))]*8
    before=copy.deepcopy(events)
    authored=authored_xml(dict(source_page='006_right'),events,variant,tmp_path)
    assert events==before
    path=tmp_path/'authored_input.musicxml'
    assert reference_events(path)==authored
    assert len(authored)==16
    inserted=8 if variant<4 else (4 if variant%2==0 else 5)
    assert sum(e[2]==F(-11,25) for e in authored)==(inserted+1)//2
    assert sum(e[2]==F(1,2) for e in authored)==inserted//2
    root=ET.parse(path).getroot();time=root.find('.//time')
    capacity=F(int(time.findtext('beats'))*4,int(time.findtext('beat-type')))
    for measure in root.findall('part/measure'):
        assert sum((F(n.findtext('duration'))/16 for n in measure.findall('note')),F(0))==capacity
    target_tokens(path)
