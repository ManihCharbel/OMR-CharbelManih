"""Isolate the newly generated source test from every prior/training source."""
import argparse,json
from pathlib import Path
from collections import defaultdict
from events import reference_events
from metrics import sha,save
import numpy as np
from PIL import Image


def spread(r):return int((r['id'] if r['kind']=='legacy_unchanged' else r['source_page']).split('_')[0])

def event_key(p):return json.dumps(reference_events(p),default=str)


def audit(training,fresh):
 train=json.loads((training/'manifest.json').read_text())['records'];test=json.loads((fresh/'manifest.json').read_text())['records']
 used={spread(r) for r in train};reserved={spread(r) for r in test};overlaps=used&reserved
 inventory=json.loads((Path(__file__).resolve().parents[1]/'data/curation/manifest.json').read_text())
 raw_hashes={int(r['page_id'].split('_')[0]):r['source_sha256'] for r in inventory}
 raw_overlap={raw_hashes[s] for s in used}&{raw_hashes[s] for s in reserved}
 prior={}
 for r in train:
  p=training/r['split']/(r['id']+'.musicxml');prior[r['id']]=dict(image=r['image_sha256'],reference=r['reference_sha256'],events=event_key(p))
 duplicates=[];similar=[]
 def ink(p):
  a=1-np.asarray(Image.open(p).convert('L').resize((128,32)),dtype=np.float32).ravel()/255
  return a/(np.linalg.norm(a)+1e-12)
 train_ink={r['id']:ink(training/r['split']/(r['id']+'.png')) for r in train}
 for r in test:
  assert r['split']=='test' and r['visual_review']['decision']=='accepted'
  p=fresh/'test'/(r['id']+'.musicxml');assert (sha(p),sha(p.with_suffix('.png')))==(r['reference_sha256'],r['image_sha256'])
  fields=dict(image=r['image_sha256'],reference=r['reference_sha256'],events=event_key(p))
  current_ink=ink(p.with_suffix('.png'))
  for ident,other in train_ink.items():
   cosine=float(np.dot(current_ink,other))
   if cosine>=.97:similar.append(dict(fresh_id=r['id'],other_id=ident,ink_cosine=cosine))
  for ident,values in prior.items():
   same=[k for k in fields if fields[k]==values[k]]
   if same:duplicates.append(dict(fresh_id=r['id'],other_id=ident,matching=same))
 return dict(status='passed' if not overlaps and not raw_overlap and not duplicates and not similar and test else 'failed',training_manifest_sha256=sha(training/'manifest.json'),fresh_manifest_sha256=sha(fresh/'manifest.json'),source_overlap=sorted(overlaps),raw_scan_hash_overlap=sorted(raw_overlap),cross_dataset_duplicates=duplicates,high_image_similarity_flags=similar,fresh_source_spreads=sorted(reserved),fresh_records=test,limits='Source spread isolation does not prove piece isolation; newly rendered synthetic tests do not measure original-book transcription accuracy.')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--training',type=Path,required=True);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();result=audit(a.training,a.fresh);save(a.output,result);print(result['status'],'fresh sources',result['fresh_source_spreads'])
 if result['status']!='passed':raise SystemExit(1)
