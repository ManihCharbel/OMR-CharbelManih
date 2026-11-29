"""Recompute metrics from saved untouched predictions; performs no inference."""
import argparse,hashlib,json
from pathlib import Path
from evaluate_notes import reference_events,reference_positions,kern_events,compare
from evaluate_dataset import aggregate,write_csv

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',default='data/staff_dataset')
    p.add_argument('--report',default='reports/baseline');a=p.parse_args();out=Path(a.report)
    rows=[];details={}
    for cache in sorted(out.glob('*/evaluation.json')):
        saved=json.loads(cache.read_text());row=saved['row'];stem=row['id']
        ref=Path(a.dataset)/row['split']/(stem+'.musicxml');image=ref.with_suffix('.png')
        assert hashlib.sha256(ref.read_bytes()+image.read_bytes()).hexdigest()==saved['fingerprint']
        raw=cache.parent/(stem+'.krn');prediction=kern_events(raw) if row['status']=='evaluated' else []
        counts,alignment=compare(reference_events(ref),prediction);positions=reference_positions(ref)
        for item in alignment:
            idx=item['reference_index'];item['reference_position']=positions[idx] if idx is not None else None
        row.update(counts,reference=ref.as_posix(),image=image.as_posix(),prediction=raw.as_posix())
        saved.update(row=row,details=alignment);cache.write_text(json.dumps(saved,default=str,indent=2),encoding='utf-8')
        rows.append(row);details[stem]=alignment
    summary=aggregate(rows)
    write_csv(out/'results.csv',rows);write_csv(out/'summary.csv',[summary])
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (out/'details.json').write_text(json.dumps(details,default=str,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
