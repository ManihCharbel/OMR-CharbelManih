"""Admit reviewed new scan-derived scores, keeping new source holdout separate."""
import argparse,json,shutil
from pathlib import Path
from collections import Counter
from events import reference_events,targets
from metrics import save,sha


def counts(records,root):
 result={}
 for split in ('train','validation','test'):
  subset=[r for r in records if r['split']==split]
  events=[e for r in subset for e in reference_events(root/split/(r['id']+'.musicxml'))]
  result[split]=dict(examples=len(subset),pitched_events=len(events),fractional_events=sum(e[2].denominator!=1 for e in events),alteration_counts=dict(Counter(str(e[2]) for e in events)))
 return result


def main():
 p=argparse.ArgumentParser();p.add_argument('--cohort',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fresh-output',type=Path,required=True);a=p.parse_args()
 m=json.loads((a.cohort/'manifest.json').read_text());review=json.loads((a.cohort/'visual_review.json').read_text());byid={r['id']:r for r in review['examples']}
 assignments=json.loads((a.cohort/'source_assignment.json').read_text());train_pages=set(assignments['train_pages']);test_pages=set(assignments['new_test_pages']);assert train_pages.isdisjoint(test_pages)
 previous=json.loads((a.previous/'manifest.json').read_text());rows=list(previous['records']);seen={r['id'] for r in rows};fresh=[]
 for out in (a.output,a.fresh_output):
  out.mkdir(parents=True,exist_ok=False)
  for split in ('train','validation','test'):(out/split).mkdir()
 for r in rows:
  for suffix,field in [('.png','image_sha256'),('.musicxml','reference_sha256')]:
   path=a.previous/r['split']/(r['id']+suffix);assert sha(path)==r[field];shutil.copy2(path,a.output/r['split']/path.name)
 for r in m['records']:
  ident=r['id'];d=a.cohort/'examples'/ident;v=byid[ident]
  if v['decision']!='accepted':continue
  assert ident not in seen;seen.add(ident)
  assert (sha(d/'image.png'),sha(d/'reference.musicxml'))==(v['image_sha256'],v['reference_sha256'])
  targets(d/'reference.musicxml')
  is_test=r['source_page'] in test_pages
  assert r['split']==('test' if is_test else 'train')
  assert is_test or r['source_page'] in train_pages
  out=a.fresh_output if is_test else a.output
  for source,suffix in [('image.png','.png'),('reference.musicxml','.musicxml')]:shutil.copy2(d/source,out/r['split']/(ident+suffix))
  row=dict(id=ident,split=r['split'],kind=r['kind'],source_page=r['source_page'],source_group=r['source_group'],image_sha256=sha(d/'image.png'),reference_sha256=sha(d/'reference.musicxml'),visual_review=v,provenance_directory=str(d))
  (fresh if is_test else rows).append(row);r.update(accepted=True,visual_review='AI-reviewed; not independently human-certified');save(d/'record.json',r)
 save(a.output/'manifest.json',dict(records=rows,counts=counts(rows,a.output),parent=str(a.previous),new_cohort=str(a.cohort),legacy_splits_unchanged=True,scope='Train-only expansion; new source test is physically separate.'))
 save(a.fresh_output/'manifest.json',dict(records=fresh,counts=counts(fresh,a.fresh_output),source_pages=sorted(test_pages),scope='New source-disjoint synthetic test; original book transcription and piece boundaries unverified; never use for training or selection.'))
 m['admitted_train']=sum(r.get('accepted',False) and r['split']=='train' for r in m['records']);m['admitted_new_test']=len(fresh);save(a.cohort/'manifest.json',m)
 print(json.dumps(dict(training_dataset=counts(rows,a.output),fresh_dataset=counts(fresh,a.fresh_output)),indent=2))

if __name__=='__main__':main()
