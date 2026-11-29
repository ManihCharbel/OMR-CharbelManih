import argparse,json,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from evaluate_notes import kern_events,reference_events,compare

def project(text,keep_origin):
    lines=text.splitlines();roots=[{i} for i in range(len(lines[0].split('\t')))];out=[];origins=[]
    for lineno,line in enumerate(lines,1):
        if not line:continue
        cells=line.split('\t')
        if line.startswith('!'):out.append(line);continue
        if len(cells)!=len(roots):raise ValueError(f'Line {lineno}: {len(cells)} columns, expected {len(roots)}')
        if not line.startswith(('*','=')):
            for cell,root in zip(cells,roots):
                if cell!='.':origins.extend([sorted(root)]*sum('r' not in t for t in cell.split()))
            out.append('\t'.join(c if keep_origin in root else '.' for c,root in zip(cells,roots)))
        else:out.append(line)
        if line.startswith('*'):
            swaps=[i for i,c in enumerate(cells) if c=='*x']
            if swaps:
                if len(swaps)!=2:raise ValueError('Unpaired exchange')
                i,j=swaps;roots[i],roots[j]=roots[j],roots[i]
            new=[];i=0
            while i<len(cells):
                cell=cells[i]
                if cell=='*v':
                    merged=set()
                    while i<len(cells) and cells[i]=='*v':merged|=roots[i];i+=1
                    new.append(merged);continue
                if cell=='*^':new.extend([roots[i].copy(),roots[i].copy()])
                elif cell=='*+':new.extend([roots[i].copy(),{-1}])
                elif cell!='*-':new.append(roots[i])
                i+=1
            roots=new
    return '\n'.join(out)+'\n',origins

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',default='.');parser.add_argument('--output',default='reports/diagnosis');args=parser.parse_args();root=Path(args.project);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=[];errors=Counter();origin_counts=Counter();all_counts=Counter();projection_errors=Counter();alteration_pairs=Counter()
    natural={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
    def midi(e):return 12*(e[1]+1)+natural[e[0]]+e[2]
    for case in sorted((root/'reports/baseline').glob('*/evaluation.json')):
        saved=json.loads(case.read_text());stem=saved['row']['id'];raw=case.parent/(stem+'.krn')
        ref=root/'data/staff_dataset/test'/(stem+'.musicxml');pred=kern_events(raw)
        reference=reference_events(ref);counts,details=compare(reference,pred)
        try:
            projected,origins=project(raw.read_text(),1)
            assert len(origins)==len(pred)
            for item in details:
                if item['operation']=='I':origin_counts[str(origins[item['prediction_index']])]+=1
            projected_file=out/(stem+'.treble_projection.krn');projected_file.write_text(projected)
            filtered=kern_events(projected_file);pc,pa=compare(reference,filtered)
            for item in pa:
                r,p=item['reference'],item['prediction']
                if r and p and r[:3]!=p[:3]:
                    projection_errors['pitch_substitutions']+=1
                    projection_errors['letter_wrong']+=r[0]!=p[0]
                    projection_errors['octave_wrong']+=r[1]!=p[1]
                    if r[:2]==p[:2] and r[2]!=p[2]:
                        projection_errors['alteration_only_wrong']+=1
                        alteration_pairs[str(r[2])+' -> '+str(p[2])]+=1
            rows.append(dict(id=stem,original=counts,treble_projection=pc))
            for k in ['N','M','C','S','D','I']:all_counts[k]+=pc[k]
        except Exception as e:rows.append(dict(id=stem,projection_error=str(e)))
        for d in details:
            r,p=d['reference'],d['prediction']
            if d['operation']=='S' and r[:3]!=p[:3]:
                errors['pitch_substitutions']+=1
                errors['letter_wrong']+=r[0]!=p[0]
                errors['octave_wrong']+=r[1]!=p[1]
                errors['alteration_wrong']+=r[2]!=p[2]
                errors['same_letter_octave_wrong_alteration']+=r[:2]==p[:2] and r[2]!=p[2]
                errors['microtonal_reference']+=r[2].denominator!=1
                errors['ordinary_reference']+=r[2].denominator==1
                errors['absolute_semitone_error_'+str(abs(midi(p)-midi(r)))]+=1
    n=all_counts['N'];m=all_counts['M'];c=all_counts['C']
    result=dict(insertion_origin_counts=dict(origin_counts),pitch_error_attributes=dict(errors),
        projected_pitch_error_attributes=dict(projection_errors),projected_alteration_only_pairs=dict(alteration_pairs),
        treble_projection_totals=dict(all_counts),
        treble_projection_complete_recall=c/n if n else None,
        treble_projection_precision=c/m if m else None,
        treble_projection_NER=(all_counts['S']+all_counts['D']+all_counts['I'])/n if n else None,
        caveat='Diagnostic projection of predicted treble-origin spines, not a new recognition run or published baseline. Attribute errors refer to the chosen note alignment.',rows=rows)
    (out/'error_analysis.json').write_text(json.dumps(result,default=str,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
