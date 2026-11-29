import argparse,json,sys,time
from pathlib import Path
from zipfile import ZipFile
from run_smt import main as infer
from evaluate_notes import reference_events,kern_events,compare
parser=argparse.ArgumentParser();parser.add_argument('--dataset',default='data/staff_dataset');parser.add_argument('--model',default='checkpoints/smt-grandstaff');parser.add_argument('--output',default='reports/diagnosis/geometry');args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
rows=[]
if __name__=='__main__':
    for stem in ['00026_R_s09','00047_R_s04']:
        source=Path(args.dataset)/'validation'
        image=source/(stem+'.png');xml=source/(stem+'.musicxml')
        reference=reference_events(xml)
        for spacing,top in [(9,57),(7,57),(11,57),(9,39),(9,75)]:
            target=out/stem/f'spacing_{spacing}_top_{top}';target.mkdir(parents=True,exist_ok=True)
            started=time.time();row=dict(id=stem,split='validation',spacing=spacing,top=top,status='evaluated')
            try:
                infer([str(image),'--model',args.model,'--revision','2eb5a45c29d63bdf063cd0427175f57675e7da9e',
                    '--output',str(target),'--max-tokens','256','--staff-spacing',str(spacing),'--staff-top',str(top)])
                meta=json.loads((target/(stem+'.run.json')).read_text())
                if meta['possibly_truncated']:raise ValueError('Decoding truncated')
                counts,_=compare(reference,kern_events(target/(stem+'.krn')))
                row.update(counts)
            except Exception as e:row.update(status='failed',error=str(e))
            row['seconds']=time.time()-started;rows.append(row)
            (out/'results.json').write_text(json.dumps(rows,indent=2))
            print(stem,spacing,top,row['status'],row.get('complete_note_recall'),round(row['seconds'],1),flush=True)
