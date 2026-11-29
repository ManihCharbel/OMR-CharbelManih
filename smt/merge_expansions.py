"""Merge admitted cohorts; reject split changes and conflicting duplicate pairs."""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from arabic_encoding import reference_events
from train_arabic import save_json


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def merge(cohorts, output):
    output.mkdir(parents=True,exist_ok=False)
    records={}
    for split in ('train','validation','test'):(output/'paired_dataset'/split).mkdir(parents=True)
    for cohort in cohorts:
        manifest=json.loads((cohort/'paired_dataset/manifest.json').read_text())
        for row in manifest['records']:
            ident=row['id'];split=row['split']
            paths=[cohort/'paired_dataset'/split/(ident+ext) for ext in ('.png','.musicxml')]
            hashes=(sha(paths[0]),sha(paths[1]))
            if hashes!=(row['image_sha256'],row['reference_sha256']):raise ValueError('Stale admitted pair')
            if ident in records:
                old=records[ident]
                if (old['split'],old['image_sha256'],old['reference_sha256'])!=(split,*hashes):raise ValueError('Conflicting pair or split')
                continue
            if row['kind']!='legacy_unchanged' and split!='train':raise ValueError('Synthetic held-out leakage')
            records[ident]=row
            for path in paths:shutil.copy2(path,output/'paired_dataset'/split/path.name)
        shutil.copytree(cohort,output/'cohorts'/cohort.name,ignore=shutil.ignore_patterns('paired_dataset','qt_config'))
    counts={}
    for split in ('train','validation','test'):
        events=[e for p in (output/'paired_dataset'/split).glob('*.musicxml') for e in reference_events(p)]
        counts[split]=dict(examples=sum(r['split']==split for r in records.values()),pitched_events=len(events),
            fractional_events=sum(e[2].denominator!=1 for e in events),alteration_counts=dict(Counter(str(e[2]) for e in events)))
    save_json(output/'paired_dataset/manifest.json',dict(records=list(records.values()),counts=counts,
        legacy_splits_unchanged=True,cohorts=[c.name for c in cohorts],
        new_reference_scope='AI-reviewed authored synthetic exercises; original scan transcription unverified'))
    print(json.dumps(counts,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cohorts',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();merge(a.cohorts,a.output)
