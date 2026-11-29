from pathlib import Path
from fractions import Fraction as F
import pytest
import torch
from events import targets,decode,exact,reference_events
from model import greedy
from metrics import score


def test_all_references_keep_fractional_pitch_and_exact_duration():
 root=Path(__file__).resolve().parents[1]/'datasets/arabic_expansion_v2/paired_dataset'
 paths=list(root.glob('*/*.musicxml'));assert len(paths)==108
 for path in paths:
  assert decode(targets(path))==reference_events(path)


def test_fractional_labels_are_not_rounded_to_western_notes():
 events=[('B',4,F(-11,25),F(1,12)),('F',5,F(1,2),F(3,4))]
 assert decode([exact(e) for e in events])==events
 assert decode(['note-Bb4_quarter','note-F#5_eighth.'])==[('B',4,F(-1),F(1)),('F',5,F(1),F(3,4))]


def test_ctc_repeats_separated_by_blank_are_retained():
 ids=[0,0,2,0,1,1,2];logits=torch.full((len(ids),1,3),-10.)
 for i,j in enumerate(ids):logits[i,0,j]=10
 assert greedy(logits,['a','b','<ctc_blank>'],2)==['a','a','b']


def test_malformed_pitch_cannot_disappear_silently():
 with pytest.raises(ValueError):decode(['note-Bquarterflat4_quarter'])


def test_failed_prediction_still_counts_all_reference_notes(tmp_path):
 path=tmp_path/'ref.musicxml';path.write_text('<score-partwise><part id="P1"><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>B</step><alter>-0.44</alter><octave>4</octave></pitch><duration>1</duration></note></measure></part></score-partwise>')
 metrics=score([dict(id='bad',split='test',reference_path=str(path),image_sha256='fixture',tokens=['note-Bquarterflat4_quarter'])],tmp_path/'scored')
 assert metrics['N']==1 and metrics['D']==1 and metrics['C']==0 and metrics['parse_failures']==1
 assert metrics['microtonal_reference']==1 and metrics['microtonal_pitch_correct']==0


def test_prediction_export_retains_microtones_tuplets_and_discloses_omissions(tmp_path):
 from musicxml import export
 tokens=['clef-G2','keySignature-BbM','timeSignature-10/16',exact(('B',4,F(-11,25),F(1,12))),'tie',exact(('F',5,F(1,2),F(1,2))),'rest-eighth_fermata','barline']
 path=tmp_path/'pred.musicxml';result=export(tokens,path)
 assert reference_events(path)==decode(tokens)
 assert result['omitted_nonpitched_tokens']==['tie','fermata:rest-eighth_fermata']
 assert result['divisions']%12==0


def test_training_augmentation_keeps_source_and_ctc_alignment_capacity():
 import random
 from train import augment_input
 random.seed(43);torch.manual_seed(43)
 source=torch.zeros(1,1,128,320);source[:,:,8:120,8:312]=.8;before=source.clone()
 for _ in range(8):
  changed=augment_input(source,20)
  assert torch.equal(source,before)
  assert changed.shape[-2]==128 and changed.shape[-1]//16>=20
  assert torch.isfinite(changed).all() and changed.min()>=0 and changed.max()<=1
  assert changed[0,0].max(0).values.gt(.5).sum()>250


def test_class_balancing_increases_rare_fractional_exposure_and_rejects_holdout():
 from train import micro_class_weights
 common=exact(('B',4,F(-11,25),F(1)))
 rare=exact(('C',5,F(1,2),F(1)))
 rows=[dict(split='train',labels=[common]) for _ in range(9)]
 rows += [dict(split='train',labels=[rare]),dict(split='train',labels=['note-D4_quarter'])]
 weights=micro_class_weights(rows)
 assert sum(weights)==pytest.approx(1.)
 assert weights[9]>weights[0]>weights[10]>0
 assert sum(weights[:9])>weights[9]  # half uniform retains frequent-note exposure
 with pytest.raises(ValueError,match='training rows only'):
  micro_class_weights(rows+[dict(split='validation',labels=[rare])])
