"""Same strict pooled pitched-event metrics as the other experiments."""
import json,hashlib
from pathlib import Path
from fractions import Fraction as F
import paths
from evaluate_notes import reference_events,compare


def save(path,data):Path(path).write_text(json.dumps(data,indent=2,default=str)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(rows,output):
 output=Path(output);output.mkdir(parents=True,exist_ok=False)
 total={k:0 for k in ('N','M','C','S','D','I','microtonal_reference','microtonal_pitch_correct','microtonal_complete_correct','ordinary_reference','ordinary_pitch_correct')}
 failures=0;byalter={};false_micro=0;extra_micro=0;pred_micro=0
 for row in rows:
  error=row.get('error');events=[]
  try:
   if error:raise ValueError(error)
   events=reference_events(row['prediction_path'])
  except Exception as exc:error=str(exc);failures+=1
  ref=reference_events(row['reference_path']);counts,alignment=compare(ref,events)
  for k in total:total[k]+=counts[k]
  for a in alignment:
   r,p=a['reference'],a['prediction']
   if p and F(p[2]).denominator!=1:
    pred_micro+=1
    if r is None:extra_micro+=1
    elif F(r[2]).denominator==1:false_micro+=1
   if r and F(r[2]).denominator!=1:
    c=byalter.setdefault(str(r[2]),dict(reference=0,pitch_correct=0,complete_correct=0));c['reference']+=1
    c['pitch_correct']+=int(p is not None and r[:3]==p[:3]);c['complete_correct']+=int(r==p)
  save(output/(row['id']+'.json'),dict(id=row['id'],split=row['split'],image_sha256=row['image_sha256'],reference_sha256=sha(row['reference_path']),tokens=row['tokens'],parse_error=error,decoder_warnings=row.get('decoder_warnings',''),metrics=counts,alignment=alignment))
 N,M,C=total['N'],total['M'],total['C'];micro=total['microtonal_reference'];ordinary=total['ordinary_reference']
 total.update(complete_note_recall=C/N if N else None,complete_note_precision=C/M if M else None,complete_note_f1=2*C/(N+M) if N+M else None,
  note_error_rate=(total['S']+total['D']+total['I'])/N if N else None,pitch_recall=(total['ordinary_pitch_correct']+total['microtonal_pitch_correct'])/N if N else None,
  microtonal_pitch_recall=total['microtonal_pitch_correct']/micro if micro else None,microtonal_complete_recall=total['microtonal_complete_correct']/micro if micro else None,
  ordinary_pitch_recall=total['ordinary_pitch_correct']/ordinary if ordinary else None,parse_failures=failures,
  false_fractional_on_ordinary=false_micro,extra_fractional_predictions=extra_micro,predicted_fractional_events=pred_micro,
  microtonal_pitch_precision=total['microtonal_pitch_correct']/pred_micro if pred_micro else None,by_alteration=byalter)
 assert N==total['C']+total['S']+total['D'] and M==total['C']+total['S']+total['I']
 save(output/'summary.json',total);print(json.dumps(dict(output=str(output),**total)),flush=True);return total
