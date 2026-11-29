"""Reproducible pretrained baseline; keeps references unchanged and failures visible."""
import argparse
import contextlib
import csv
import hashlib
import json
import platform
import time
from datetime import datetime,timezone
from pathlib import Path
from evaluate_notes import reference_events,reference_positions,kern_events,compare
from run_smt import main as recognize

COUNT_FIELDS=['N','M','C','S','D','I','microtonal_reference','microtonal_pitch_correct',
 'microtonal_complete_correct','ordinary_reference','ordinary_pitch_correct',
 'pitch_substitutions','duration_substitutions','alteration_substitutions']
COUNT_FIELDS += [group+'_'+op for group in ['ordinary','microtonal'] for op in ['S','D','I']]

def aggregate(rows):
    totals={k:sum(r[k] for r in rows) for k in COUNT_FIELDS}
    n,m,c=totals['N'],totals['M'],totals['C'];a=totals['microtonal_reference']
    totals.update(complete_note_recall=c/n if n else None,
        complete_note_precision=c/m if m else None,complete_note_f1=2*c/(n+m) if n+m else None,
        note_error_rate=(totals['S']+totals['D']+totals['I'])/n if n else None,
        microtonal_pitch_recall=totals['microtonal_pitch_correct']/a if a else None,
        microtonal_complete_note_recall=totals['microtonal_complete_correct']/a if a else None,
        ordinary_pitch_recall=totals['ordinary_pitch_correct']/totals['ordinary_reference'] if totals['ordinary_reference'] else None,
        pitch_recall=(c+totals['S']-totals['pitch_substitutions'])/n if n else None,
        duration_recall=(c+totals['S']-totals['duration_substitutions'])/n if n else None,
        ordinary_note_error_rate=sum(totals['ordinary_'+op] for op in ['S','D','I'])/totals['ordinary_reference'] if totals['ordinary_reference'] else None,
        microtonal_note_error_rate=sum(totals['microtonal_'+op] for op in ['S','D','I'])/a if a else None,
        attempted=len(rows),successful=sum(r['status']=='evaluated' for r in rows),
        failed=sum(r['status']!='evaluated' for r in rows),
        total_seconds=sum(r['seconds'] for r in rows))
    return totals

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',default='data/staff_dataset');p.add_argument('--model',default='antoniorv6/smt-grandstaff')
    p.add_argument('--revision',default='2eb5a45c29d63bdf063cd0427175f57675e7da9e')
    p.add_argument('--split',choices=['test','validation','train','all'],default='test')
    p.add_argument('--output',default='reports/baseline');p.add_argument('--raw-size',action='store_true')
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    root=Path(a.dataset);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    files=sorted(root.glob('*/*.musicxml')) if a.split=='all' else sorted((root/a.split).glob('*.musicxml'))
    if not files:raise ValueError('No reference files in requested split')
    mode='raw_size' if a.raw_size else 'staff_spacing_9_top_57'
    metadata=dict(started_utc=datetime.now(timezone.utc).isoformat(),model=a.model,revision=a.revision,
       source_commit='fdeb7c371e1614f57a041a2e77895f47ff22e619',preprocessing=mode,
       split=a.split,decoding='greedy, maximum 512 output tokens',python=platform.python_version(),
       reference_status='unverified synthetic labels',training_performed=False,
       evaluation_scope='Pitched note events, exact written pitch and duration; grace duration zero; no repeat expansion.',
       failure_policy='Unusable/truncated output: score as empty prediction (all reference notes deleted); preserve status and logs.',
       test_caveat='Exploratory pilot: two test images were inspected during setup; not a pristine benchmark.')
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    rows=[];details={};fingerprints={}
    for refpath in files:
        image=refpath.with_suffix('.png');stem=refpath.stem;case=out/stem;case.mkdir(exist_ok=True)
        reference=reference_events(refpath)
        fingerprint=hashlib.sha256(refpath.read_bytes()+image.read_bytes()).hexdigest();fingerprints[stem]=fingerprint
        cache=case/'evaluation.json';start=time.time();error='';status='evaluated'
        if a.resume and cache.exists():
            old=json.loads(cache.read_text())
            if old['fingerprint']==fingerprint and old['mode']==mode and old['revision']==a.revision:
                rows.append(old['row']);details[stem]=old['details'];continue
        try:
            args=[str(image),'--model',a.model,'--revision',a.revision,'--output',str(case),'--max-tokens','512']
            if not a.raw_size:args+=['--staff-spacing','9','--staff-top','57']
            with (case/'inference.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                recognize(args)
            run=json.loads((case/(stem+'.run.json')).read_text())
            if run['possibly_truncated']:raise ValueError('Decoding reached 512-token limit')
            prediction=kern_events(case/(stem+'.krn'))
        except Exception as exc:
            status='failed';error=f'{type(exc).__name__}: {exc}';prediction=[]
        counts,alignment=compare(reference,prediction)
        positions=reference_positions(refpath)
        for item in alignment:
            index=item['reference_index']
            item['reference_position']=positions[index] if index is not None else None
        row=dict(id=stem,split=refpath.parent.name,status=status,reference_status='unverified',
            condition=mode,reference=str(refpath),image=str(image),prediction=str(case/(stem+'.krn')),
            **counts,seconds=time.time()-start,error=error)
        rows.append(row);details[stem]=alignment
        cache.write_text(json.dumps(dict(fingerprint=fingerprint,mode=mode,revision=a.revision,row=row,details=alignment),default=str,indent=2),encoding='utf-8')
        write_csv(out/'results.csv',rows)
        print(stem,status,f"recall={counts['complete_note_recall']:.3f}",f"{row['seconds']:.1f}s",flush=True)
    summary=aggregate(rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');write_csv(out/'summary.csv',[summary])
    (out/'details.json').write_text(json.dumps(details,default=str,indent=2),encoding='utf-8')
    metadata.update(finished_utc=datetime.now(timezone.utc).isoformat(),fingerprints=fingerprints)
    (out/'run_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
