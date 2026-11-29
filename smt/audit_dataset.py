"""Audit exact duplicates, image similarity and source-group separation locally.

Page/spread identity is checkable. Musical piece boundaries are still unresolved.
"""
import argparse
import hashlib
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from arabic_encoding import reference_events
from train_arabic import save_json


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def source_groups(row):
    if row['kind']=='legacy_unchanged':
        m=re.fullmatch(r'(\d+)_([LR])_s\d+',row['id'])
        if not m:raise ValueError('Unknown legacy source identity')
        spread=int(m[1]);side=m[2]
    else:
        m=re.fullmatch(r'(\d+)_(left|right)',row['source_page'])
        if not m:raise ValueError('Unknown synthetic source identity')
        spread=int(m[1]);side='L' if m[2]=='left' else 'R'
    return str(spread),f'{spread}_{side}'


def audit(dataset):
    manifest=json.loads((dataset/'manifest.json').read_text());rows=manifest['records']
    grouped={field:defaultdict(set) for field in ('id','image_sha256','reference_sha256','event_sha256','source_spread','source_page')}
    hashes_valid=True;reviews_valid=True;source_train_only=True;digests={};similar=[];thumbs={}
    split_counts=defaultdict(int)
    for row in rows:
        split=row['split'];split_counts[split]+=1
        xml=dataset/split/(row['id']+'.musicxml');png=xml.with_suffix('.png')
        events=reference_events(xml)
        imagehash,xmlhash=sha(png),sha(xml)
        hashes_valid &= (imagehash,xmlhash)==(row['image_sha256'],row['reference_sha256'])
        if row['kind']!='legacy_unchanged':
            source_train_only &= split=='train'
            review=row['visual_review']
            reviews_valid &= review['decision']=='accepted' and (review['image_sha256'],review['reference_sha256'])==(imagehash,xmlhash)
        spread,page=source_groups(row)
        eventhash=hashlib.sha256(json.dumps(events,default=str).encode()).hexdigest()
        vals=dict(id=row['id'],image_sha256=imagehash,reference_sha256=xmlhash,event_sha256=eventhash,source_spread=spread,source_page=page)
        for field,value in vals.items():grouped[field][value].add(split)
        digests[row['id']]=dict(split=split,**{k:v for k,v in vals.items() if k!='id'})
        im=Image.open(png).convert('L');im=im.resize((128,32),Image.Resampling.BILINEAR)
        thumbs[row['id']]=(np.asarray(im,dtype=np.float32)/255,split)
    overlaps={field:{v:sorted(s) for v,s in groups.items() if len(s)>1} for field,groups in grouped.items()}
    # Similarity is only a review flag, not a certificate or admission substitute.
    for (a,(ia,sa)),(b,(ib,sb)) in itertools.combinations(thumbs.items(),2):
        if sa==sb:continue
        aa=(1-ia).ravel();bb=(1-ib).ravel()
        cosine=float(np.dot(aa,bb)/(np.linalg.norm(aa)*np.linalg.norm(bb)+1e-12))
        if cosine>=.97:similar.append(dict(a=a,b=b,ink_cosine=cosine))
    passed=hashes_valid and reviews_valid and source_train_only and not any(overlaps.values()) and not similar
    return dict(status='passed_checkable_guards' if passed else 'review_required',dataset=str(dataset),manifest_sha256=sha(dataset/'manifest.json'),
        split_counts=dict(split_counts),all_pair_hashes_valid=bool(hashes_valid),all_synthetic_reviews_current=bool(reviews_valid),
        synthetic_train_only=bool(source_train_only),cross_split_overlaps=overlaps,high_image_similarity_flags=similar,
        image_similarity_method='cosine of resized grayscale ink (128x32), threshold 0.97; heuristic only',records=digests,
        limits=['Musical piece boundaries remain unidentified: different pages or spreads can contain the same composition.',
                'This legacy test has been evaluated in earlier rounds; it is exploratory, not a fresh final benchmark.',
                'Teacher weights were selected on legacy validation; no validation/test source scans or labels were used to author synthetic pairs.',
                'Exact event hashes and image similarity cannot exclude every transposed or differently engraved duplicate.'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.dataset);save_json(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
    if result['status']!='passed_checkable_guards':raise SystemExit(1)
