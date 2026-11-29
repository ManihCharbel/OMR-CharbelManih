"""Pilot pitched-note-event evaluation. Rests/ties/layout are not graded."""
import argparse
import csv
import json
import re
from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as ET


def reference_events(path):
    root = ET.parse(path).getroot()
    for e in root.iter():
        e.tag = e.tag.split('}')[-1]
    events = []
    if root.tag != 'score-partwise':
        raise ValueError('Expected score-partwise MusicXML')
    for part in root.findall('part'):
        divisions = None
        for measure in part.findall('measure'):
            d = measure.findtext('attributes/divisions')
            if d:
                divisions = F(d)
            for n in measure.findall('note'):
                p = n.find('pitch')
                if p is None:
                    continue
                grace = n.find('grace') is not None
                if not grace and (divisions is None or n.findtext('duration') is None):
                    raise ValueError('Missing duration/divisions')
                events.append((p.findtext('step'), int(p.findtext('octave')),
                    F(p.findtext('alter','0')), F(0) if grace else F(n.findtext('duration'))/divisions))
    return events

def reference_positions(path):
    root=ET.parse(path).getroot()
    for e in root.iter():e.tag=e.tag.split('}')[-1]
    return [dict(part=part.get('id'),measure=measure.get('number'),note_in_measure=i+1)
        for part in root.findall('part') for measure in part.findall('measure')
        for i,n in enumerate(measure.findall('note')) if n.find('pitch') is not None]


def kern_events(path):
    # Read explicit pitched events from kern/ekern without flattening chords
    # through a Western-only score importer. Each chord member keeps its own
    # duration. Order is row, spine, chord member; rests/layout are not graded.
    text=Path(path).read_text(encoding='utf-8-sig')
    header=next((l for l in text.splitlines() if l and not l.startswith('!')), '')
    if not header or any(c not in ('**kern','**ekern_1.0') for c in header.split('\t')):
        raise ValueError('Unsupported exclusive interpretation; refusing a silent empty score')
    notes=[]
    for line in text.splitlines():
        for cell in line.split('\t'):
            if not cell or cell=='.' or cell.startswith(('!','*','=')):continue
            for token in cell.split():
                if 'r' in token:continue
                m=re.fullmatch(r'(\d+(?:%\d+)?\.*)?([A-Ga-g]+)([#n-]*)(.*)',token)
                if not m:raise ValueError(f'Unsupported event token: {token}')
                recip,pitch,acc,suffix=m.groups()
                if len(set(pitch))!=1 or '+' in suffix or any(c.isdigit() for c in suffix):
                    raise ValueError(f'Unsupported pitch encoding: {token}')
                if (('n' in acc and acc!='n') or ('#' in acc and '-' in acc)):
                    raise ValueError(f'Conflicting accidentals: {token}')
                if 'q' in suffix.lower():duration=F(0)
                elif recip:
                    digits=recip.rstrip('.');dots=len(recip)-len(digits)
                    if set(digits)=={'0'}:base=F(4*2**len(digits))
                    elif '%' in digits:
                        num,den=digits.split('%');base=F(4*int(den),int(num))
                    else:base=F(4,int(digits))
                    duration=base*sum((F(1,2**i) for i in range(dots+1)),F(0))
                else:raise ValueError(f'Implicit duration needs a spine-aware parser: {token}')
                alteration=F(acc.count('#')-acc.count('-'))
                octave=3+len(pitch) if pitch.islower() else 4-len(pitch)
                notes.append((pitch[0].upper(),octave,alteration,duration))
    return notes


def compare(ref, pred):
    n,m = len(ref),len(pred)
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0]=i
    for j in range(m+1): dp[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            dp[i][j]=min(dp[i-1][j-1]+(ref[i-1]!=pred[j-1]),dp[i-1][j]+1,dp[i][j-1]+1)
    i,j=n,m
    alignment=[]
    while i or j:
        if i and j and dp[i][j]==dp[i-1][j-1]+(ref[i-1]!=pred[j-1]):
            alignment.append((ref[i-1],pred[j-1]));i-=1;j-=1
        elif i and dp[i][j]==dp[i-1][j]+1:
            alignment.append((ref[i-1],None));i-=1
        else:
            alignment.append((None,pred[j-1]));j-=1
    alignment.reverse()
    counts=dict(N=n,M=m,C=0,S=0,D=0,I=0,microtonal_reference=0,microtonal_pitch_correct=0,
                microtonal_complete_correct=0,pitch_substitutions=0,duration_substitutions=0,
                alteration_substitutions=0)
    for group in ['ordinary','microtonal']:
        for op in ['S','D','I']:counts[group+'_'+op]=0
    details=[]
    ri=pi=0
    for r,p in alignment:
        kind='I' if r is None else 'D' if p is None else 'C' if r==p else 'S'
        counts[kind]+=1
        if kind!='C':
            event=p if r is None else r
            group='microtonal' if event[2].denominator!=1 else 'ordinary'
            counts[group+'_'+kind]+=1
        if r is not None and r[2].denominator!=1:
            counts['microtonal_reference']+=1
            counts['microtonal_pitch_correct']+=int(p is not None and r[:3]==p[:3])
            counts['microtonal_complete_correct']+=int(p is not None and r==p)
        if r is not None and p is not None:
            counts['pitch_substitutions']+=int(r[:3]!=p[:3])
            counts['duration_substitutions']+=int(r[3]!=p[3])
            counts['alteration_substitutions']+=int(r[2]!=p[2])
        details.append(dict(operation=kind,reference_index=ri if r else None,
            prediction_index=pi if p else None,reference=r,prediction=p))
        ri+=int(r is not None);pi+=int(p is not None)
    assert n==counts['C']+counts['S']+counts['D']
    assert m==counts['C']+counts['S']+counts['I']
    counts['complete_note_recall']=counts['C']/n if n else None
    counts['note_error_rate']=(counts['S']+counts['D']+counts['I'])/n if n else None
    k=counts['microtonal_reference']
    counts['microtonal_pitch_recall']=counts['microtonal_pitch_correct']/k if k else None
    counts['microtonal_complete_note_recall']=counts['microtonal_complete_correct']/k if k else None
    counts['complete_note_precision']=counts['C']/m if m else None
    counts['complete_note_f1']=2*counts['C']/(n+m) if n+m else None
    pitch_correct=counts['C']+counts['S']-counts['pitch_substitutions']
    counts['pitch_recall']=pitch_correct/n if n else None
    counts['duration_recall']=(counts['C']+counts['S']-counts['duration_substitutions'])/n if n else None
    counts['ordinary_reference']=n-k
    counts['ordinary_pitch_correct']=pitch_correct-counts['microtonal_pitch_correct']
    counts['ordinary_pitch_recall']=counts['ordinary_pitch_correct']/(n-k) if n-k else None
    counts['ordinary_note_error_rate']=sum(counts['ordinary_'+op] for op in ['S','D','I'])/(n-k) if n-k else None
    counts['microtonal_note_error_rate']=sum(counts['microtonal_'+op] for op in ['S','D','I'])/k if k else None
    return counts,details


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference');p.add_argument('prediction');p.add_argument('--output',default='evaluation')
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    counts,details=compare(reference_events(a.reference),kern_events(a.prediction))
    (out/'details.json').write_text(json.dumps(details,default=str,indent=2),encoding='utf-8')
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(counts));w.writeheader();w.writerow(counts)
    print(json.dumps(counts,indent=2))
