from fractions import Fraction as F
import pytest
from evaluate_notes import compare

A=('C',4,F(0),F(1))
B=('D',4,F(0),F(1))
C=('E',4,F(0),F(1))

@pytest.mark.parametrize('prediction,expected',[
    ([A,B,C],(3,0,0,0)),
    ([A,('D',4,F(1),F(1)),C],(2,1,0,0)),
    ([A,('D',4,F(0),F(2)),C],(2,1,0,0)),
    ([A,C],(2,0,1,0)),
    ([A,B,B,C],(3,0,0,1)),
    ([A,('D',4,F(1),F(2)),C],(2,1,0,0)),
    ([],(0,0,3,0)),
])
def test_edit_cases(prediction,expected):
    counts,_=compare([A,B,C],prediction)
    assert tuple(counts[k] for k in ('C','S','D','I'))==expected

def test_exact_microtones():
    r=[('E',4,F('-0.44'),F(1)),('F',4,F('0.5'),F(1))]
    p=[('E',4,F('-0.5'),F(1)),r[1]]
    counts,_=compare(r,p)
    assert counts['S']==1
    assert counts['microtonal_pitch_recall']==0.5

def test_empty_reference():
    counts,_=compare([],[])
    assert counts['note_error_rate'] is None
    assert counts['complete_note_recall'] is None

def test_error_rate_exceeds_one():
    counts,_=compare([A],[B,B,B])
    assert counts['note_error_rate']==3

def test_xml_preserves_alter_and_divisions(tmp_path):
    from evaluate_notes import reference_events
    p=tmp_path/'reference.musicxml'
    p.write_text('<score-partwise><part><measure><attributes><divisions>8</divisions></attributes>'
        '<note><pitch><step>E</step><alter>-0.44</alter><octave>4</octave></pitch><duration>12</duration></note>'
        '<note><grace/><pitch><step>F</step><alter>0.5</alter><octave>4</octave></pitch></note>'
        '</measure></part></score-partwise>')
    assert reference_events(p)==[('E',4,F('-0.44'),F('1.5')),('F',4,F('0.5'),F(0))]

def test_invalid_reference_rejected(tmp_path):
    from evaluate_notes import reference_events
    p=tmp_path/'bad.xml';p.write_text('<camera/>')
    with pytest.raises(ValueError):reference_events(p)

def test_extended_kern_chord_durations_and_grace(tmp_path):
    from evaluate_notes import kern_events
    p=tmp_path/'prediction.krn'
    p.write_text('**ekern_1.0\t**ekern_1.0\n*clefF4\t*clefG2\n16FLL] 2F[\t4r\n.\t8.e-\n.\t12cc#\n.\tanq\n*-\t*-\n')
    assert kern_events(p)==[('F',3,F(0),F('0.25')),('F',3,F(0),F(2)),
        ('E',4,F(-1),F('0.75')),('C',5,F(1),F(1,3)),('A',4,F(0),F(0))]

def test_unknown_spine_rejected(tmp_path):
    from evaluate_notes import kern_events
    p=tmp_path/'bad.krn';p.write_text('**unsupported\n4c\n*-')
    with pytest.raises(ValueError):kern_events(p)

def test_unrecognized_fractional_suffix_rejected(tmp_path):
    from evaluate_notes import kern_events
    p=tmp_path/'micro.krn';p.write_text('**kern\n4e-0.44\n*-')
    with pytest.raises(ValueError):kern_events(p)

def test_microtonal_pitch_versus_complete_note():
    r=[('E',4,F('-0.44'),F(1))]
    c,_=compare(r,[('E',4,F('-0.44'),F(2))])
    assert c['microtonal_pitch_recall']==1
    assert c['microtonal_complete_note_recall']==0
    assert c['S']==1

def test_aggregation_sums_counts():
    from evaluate_dataset import aggregate
    a,_=compare([A],[A]);b,_=compare([A,B,C],[])
    rows=[dict(**a,status='evaluated',seconds=1),dict(**b,status='failed',seconds=2)]
    t=aggregate(rows)
    assert t['complete_note_recall']==0.25
    assert t['note_error_rate']==0.75
    assert t['failed']==1

def test_tenuto_is_not_a_microtone(tmp_path):
    from evaluate_notes import kern_events
    p=tmp_path/'tenuto.krn';p.write_text('**kern\n4c~\n*-')
    assert kern_events(p)==[A]

def test_error_categories_partition_total():
    r=[A,('E',4,F('-0.44'),F(1))]
    c,_=compare(r,[B,('E',4,F(-1),F(1)),C])
    for op in ['S','D','I']:assert c[op]==c['ordinary_'+op]+c['microtonal_'+op]
    assert c['microtonal_note_error_rate']==1

def test_paper_metrics_identical_and_single_symbol_error():
    from paper_metrics import metrics
    assert metrics('4c 4d','4c 4d')==dict(CER=0,SER=0,LER=0)
    m=metrics('4c 4d','4c 4e')
    assert m['SER']==50
    assert m['LER']==100
