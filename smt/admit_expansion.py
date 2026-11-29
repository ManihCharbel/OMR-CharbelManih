"""Admit explicitly AI-reviewed synthetic pairs without changing legacy splits."""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from arabic_encoding import BASE, reference_events, target_tokens
from train_arabic import save_json


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('expansion',type=Path);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args()
    root=a.expansion;manifest=json.loads((root/'manifest.json').read_text());review=json.loads((root/'visual_review.json').read_text())
    reviewed={r['id']:r for r in review['examples']};out=root/'paired_dataset'
    out.mkdir(exist_ok=False);legacy=BASE/'data/staff_dataset'
    vocabulary=json.loads((a.checkpoint/'config.json').read_text())['w2i']
    rows=[]
    for split in ('train','validation','test'):
        (out/split).mkdir()
        for ref in sorted((legacy/split).glob('*.musicxml')):
            image=ref.with_suffix('.png')
            for path in (ref,image):shutil.copy2(path,out/split/path.name)
            assert sha(ref)==sha(out/split/ref.name) and sha(image)==sha(out/split/image.name)
            rows.append(dict(id=ref.stem,split=split,kind='legacy_unchanged',
                             reference_sha256=sha(ref),image_sha256=sha(image)))
    for record in manifest['records']:
        ident=record['id'];r=reviewed[ident];d=root/'examples'/ident
        if r['decision']!='accepted' or r['image_sha256']!=sha(d/'image.png') or r['reference_sha256']!=sha(d/'reference.musicxml'):
            raise ValueError('Missing, rejected or stale visual review')
        tokens=target_tokens(d/'reference.musicxml')
        unknown=set(tokens)-vocabulary.keys()
        if unknown:raise ValueError(f'Unsupported target tokens: {unknown}')
        shutil.copy2(d/'reference.musicxml',out/'train'/f'{ident}.musicxml')
        shutil.copy2(d/'image.png',out/'train'/f'{ident}.png')
        record.update(accepted=True,visual_review='AI-reviewed, not independently human-certified')
        save_json(d/'record.json',record)
        rows.append(dict(id=ident,split='train',kind=record['kind'],source_group=record['source_group'],
                         source_page=record['source_page'],reference_sha256=sha(d/'reference.musicxml'),
                         image_sha256=sha(d/'image.png'),visual_review=r))
    counts={}
    for split in ('train','validation','test'):
        events=[e for f in (out/split).glob('*.musicxml') for e in reference_events(f)]
        counts[split]=dict(examples=sum(r['split']==split for r in rows),pitched_events=len(events),
                           fractional_events=sum(e[2].denominator!=1 for e in events),
                           alteration_counts=dict(Counter(str(e[2]) for e in events)))
    save_json(out/'manifest.json',dict(records=rows,counts=counts,legacy_splits_unchanged=True,
              new_source_groups='all train only; page identities inherited, piece boundaries unresolved',
              new_reference_scope='authored synthetic exercises; exact paired rendering, not verified book transcription'))
    manifest['admitted_pairs']=sum(r['accepted'] for r in manifest['records']);save_json(root/'manifest.json',manifest)
    print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
