import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw
from audit_dataset import audit


def pair(root,ident,split,step='C',kind='legacy_unchanged'):
    d=root/split;d.mkdir(exist_ok=True)
    xml=d/(ident+'.musicxml');png=xml.with_suffix('.png')
    xml.write_text(f'<score-partwise><part-list/><part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes><note><pitch><step>{step}</step><octave>4</octave></pitch><duration>1</duration></note></measure></part></score-partwise>')
    im=Image.new('L',(100,50),255);draw=ImageDraw.Draw(im)
    draw.rectangle((10 if split=='train' else 60,10,20 if split=='train' else 75,40),fill=0);im.save(png)
    return dict(id=ident,split=split,kind=kind,reference_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),image_sha256=hashlib.sha256(png.read_bytes()).hexdigest())


def check(root,rows):
    (root/'manifest.json').write_text(json.dumps(dict(records=rows)))
    return audit(root)


def test_same_source_spread_is_flagged_even_with_different_pages(tmp_path):
    rows=[pair(tmp_path,'00006_L_s01','train'),pair(tmp_path,'00006_R_s02','test','D')]
    result=check(tmp_path,rows)
    assert result['status']=='review_required'
    assert result['cross_split_overlaps']['source_spread']=={'6':['test','train']}
    assert not result['cross_split_overlaps']['source_page']


def test_identical_note_sequences_across_sources_are_flagged(tmp_path):
    rows=[pair(tmp_path,'00006_L_s01','train'),pair(tmp_path,'00012_R_s02','test')]
    # Harmless XML whitespace defeats byte equality but must not defeat event audit.
    p=tmp_path/'test/00012_R_s02.musicxml';p.write_text(p.read_text()+'\n')
    rows[1]['reference_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    result=check(tmp_path,rows)
    assert result['cross_split_overlaps']['event_sha256']
    assert not result['cross_split_overlaps']['reference_sha256']
    assert result['status']=='review_required'


def test_stale_synthetic_review_cannot_pass(tmp_path):
    r=pair(tmp_path,'006_left_staff03_v4','train',kind='synthetic_microtonal_from_scan_model_draft')
    r.update(source_page='006_left',visual_review=dict(decision='accepted',image_sha256='stale',reference_sha256=r['reference_sha256']))
    result=check(tmp_path,[r])
    assert not result['all_synthetic_reviews_current']
    assert result['status']=='review_required'
