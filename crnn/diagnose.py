"""Explain observed errors and retain every aligned Arabic reference event."""
import json,csv
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from metrics import save,sha

BASE=Path(__file__).resolve().parent;ROOT=BASE.parent


def stage(directory):
 directory=Path(directory);micro=[];alter=Counter();duration=Counter();missing=0;same_pitch_wrong_duration=0;ordinary_pitch_errors=0
 for p in sorted(directory.glob('*.json')):
  if p.name=='summary.json':continue
  m=json.loads(p.read_text())
  if 'alignment' not in m:continue
  for r in m['alignment']:
   ref,pred=r['reference'],r['prediction']
   if ref is None:continue
   if pred is None:missing+=1
   else:
    if ref[3]!=pred[3]:duration[(ref[3],pred[3])]+=1
    same_pitch_wrong_duration+=int(ref[:3]==pred[:3] and ref[3]!=pred[3])
   if F(ref[2]).denominator!=1:
    item=dict(id=m['id'],**r);micro.append(item)
    alter[(ref[2],pred[2] if pred else 'deleted')]+=1
   else:ordinary_pitch_errors+=int(pred is None or ref[:3]!=pred[:3])
 return dict(microtonal_events=micro,microtonal_alteration_confusions=[dict(reference=a,predicted=b,count=c) for (a,b),c in alter.most_common()],
  duration_confusions=[dict(reference=a,predicted=b,count=c) for (a,b),c in duration.most_common()],missing_reference_events=missing,
  correct_pitch_wrong_duration=same_pitch_wrong_duration,ordinary_pitch_errors=ordinary_pitch_errors)


def main():
 native=BASE/'runs/native_baseline_001';adapt=BASE/'runs/arabic_adaptation_002';out=BASE/'runs/comparison';out.mkdir(exist_ok=True)
 results=[]
 stages=[('native_before_training',native),('adapted_4000',adapt),('legacy_replay_6000',BASE/'runs/arabic_replay_003'),('visual_cnn_3000',BASE/'runs/visual_adaptation_004')]
 continuation=BASE/'runs/augmented_arabic_005'
 if (continuation/'metadata.json').exists():
  extra=json.loads((continuation/'metadata.json').read_text())
  if 'test' in extra:stages.append(('augmented_arabic_20000',continuation))
 scan_run=BASE/'runs/new_scan_data_006'
 if (scan_run/'metadata.json').exists():
  scan=json.loads((scan_run/'metadata.json').read_text())
  if 'fresh_test_after' in scan:stages.append(('new_scan_pairs_20000',scan_run))
 for name,directory in [('long_continuation_40000','long_continuation_007'),('rare_class_sampling_30000','rare_class_sampling_008')]:
  path=BASE/'runs'/directory
  if (path/'metadata.json').exists() and 'test' in json.loads((path/'metadata.json').read_text()):stages.append((name,path))
 for name,path in stages:
  m=json.loads((path/'metadata.json').read_text());metrics=m['results']['test'] if name=='native_before_training' else m['test']
  results.append(dict(model=name,complete_correct=metrics['C'],reference=metrics['N'],predicted=metrics['M'],complete_recall=metrics['complete_note_recall'],precision=metrics['complete_note_precision'],f1=metrics['complete_note_f1'],pitch_recall=metrics['pitch_recall'],micro_correct=metrics['microtonal_pitch_correct'],micro_reference=metrics['microtonal_reference'],micro_recall=metrics['microtonal_pitch_recall'],false_micro=metrics['false_fractional_on_ordinary'],selected_step=m.get('selection',{}).get('best_step'),metadata_sha256=sha(path/'metadata.json')))
 with (out/'before_after.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 data=json.loads((adapt/'data_manifest.json').read_text());train_tokens=Counter(t for r in data if r['split']=='train' for t in r['labels'])
 coverage=[]
 for r in data:
  if r['split']=='validation':
   for t in r['labels']:
    if t.startswith('exact-') and ('a-11of25_' in t or 'a1of2_' in t):coverage.append(dict(id=r['id'],token=t,training_occurrences=train_tokens[t]))
 report=dict(results=results,native=stage(native/'test'),adapted=stage(adapt/'pilot/test'),validation_token_coverage=coverage,
  supported_findings=[
   'The native vocabulary contains no fractional alterations: exact Arabic pitch is unrepresentable before adaptation.',
   'After exact vocabulary extension, the two-example training gate recognizes 18/18 microtonal pitches: CTC can learn and emit these labels.',
   'Selected adapted model recognizes 393/427 synthetic training microtones and 22/35 legacy training microtones, versus 0/8 legacy validation and 1/12 test.',
   'All eight validation microtonal target token occurrences have training examples; zero validation recall is not explained by unseen validation target classes.',
   'Replay and CNN adaptation both failed to improve the validation selection criterion; their candidate-zero parent was retained. No better test checkpoint was cherry-picked.'
  ],hypotheses_not_proven=[
   'Sparse whole-note pitch/alteration/duration classes may encourage memorization rather than compositional accidental reading.',
   'Legacy passages include dense short notes, ties, tuplets and inherited accidentals; the new synthetic cohort has simpler authored dyadic rhythms and more explicit accidental glyphs.',
   'Representation and visual context mismatch can remain even when nominal glyphs are present in both train and validation.',
   'Inherited accidental errors may need stronger musical state modeling, but this experiment does not isolate a causal role of CTC versus transformer decoding.'
  ],limits=[
   'Only 12 test microtones; legacy references and underlying piece-disjointness remain unverified.',
   'No measured raw-book transcription accuracy without independent reference annotations.',
   'All continuation phases were motivated and selected on validation, but this is still a reused exploratory test, not a pristine final holdout.'
  ])
 if any(name=='augmented_arabic_20000' for name,_ in stages):
  report['augmented_continuation']=stage(continuation/'pilot/test')
  report['augmented_validation']=extra['validation']
  report['augmented_selection']=extra['selection']['best_step']
 if any(name=='new_scan_pairs_20000' for name,_ in stages):
  report['new_scan_training']=dict(legacy_test=stage(scan_run/'pilot/test'),fresh_test=stage(scan_run/'pilot/fresh_test'),fresh_before=scan['fresh_test_before'],fresh_after=scan['fresh_test_after'],validation=scan['validation'],selected_update=scan['selection']['best_step'])
 save(out/'error_analysis.json',report);print(json.dumps(results,indent=2))

if __name__=='__main__':main()
