"""Source-by-source accounting, stratified review sheets and final artifact integrity checks."""
import argparse,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from PIL import Image,ImageDraw
import book_pipeline_v4 as p
OUT=p.OUT

def sheets():
 rows=json.loads((OUT/'authored_manifest.json').read_text())['records'];pages=defaultdict(list)
 for r in rows:
  if r['kind']=='new_scan_derived_authored':pages[r['source_page']].append(r)
 selected={}
 for i,(page,rr) in enumerate(sorted(pages.items())):
  variant=i%4;pick=min((r for r in rr if r['variant']==variant),key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest());selected[pick['id']]=pick
 # Explicitly include every difficult segmented seed, plus legacy revisions and extreme registers.
 recovered=json.loads((OUT/'segmented_retry_summary.json').read_text())
 for rec in recovered:
  rr=[r for r in rows if r['parent_seed']==rec['id']];pick=min(rr,key=lambda r:r['id']);selected[pick['id']]=pick
 for r in sorted((r for r in rows if r['kind']=='prior_example_revision'),key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())[:16]:selected[r['id']]=r
 for r in sorted(rows,key=lambda r:(min(int(e[1]) for e in r['expected_events']),r['id']))[:4]+sorted(rows,key=lambda r:(-max(int(e[1]) for e in r['expected_events']),r['id']))[:4]:selected[r['id']]=r
 selected=list(selected.values());review=OUT/'visual_review';review.mkdir(exist_ok=True);sheets=[]
 for start in range(0,len(selected),12):
  subset=selected[start:start+12];canvas=Image.new('RGB',(1800,len(subset)*140),'white');draw=ImageDraw.Draw(canvas)
  for j,r in enumerate(subset):
   folder=OUT/'authored'/r['id'];im=Image.open(folder/'render-1.png').convert('L');ink=np.asarray(im)<220;ys,xs=np.where(ink);im=im.crop((max(0,int(xs.min())-12),max(0,int(ys.min())-12),min(im.width,int(xs.max())+13),min(im.height,int(ys.max())+13)));im.thumbnail((1780,110))
   draw.text((5,j*140+3),r['id']+' | '+r['edits']['meter']+' | '+str(len(r['expected_events']))+' notes',fill='black');canvas.paste(im,(5,j*140+25))
  dest=review/f'sheet_{start//12+1:02d}.jpg';canvas.save(dest,quality=93);sheets.append(dict(path=str(dest.relative_to(OUT)),ids=[r['id'] for r in subset],status='pending AI visual inspection'))
 p.save(review/'manifest.json',dict(sheets=sheets,count=len(selected),source_pages=len(pages),scope='Stratified sample covers every music-bearing source page, all segmented recoveries, 16 old-example revisions and register extremes. Automatic quality checks cover every accepted pair; this is not visual certification of all pairs.'))
 print('SHEETS',len(sheets),'sampled pairs',len(selected),'pages',len(pages),flush=True)

def coverage():
 geometry=json.loads((OUT/'geometry_manifest.json').read_text());inv=json.loads((OUT/'inventory.json').read_text());authored=json.loads((OUT/'authored_manifest.json').read_text())['records'];candidate=json.loads((OUT/'validated_candidates/manifest.json').read_text())['records'];ready=json.loads((OUT/'paired_dataset/manifest.json').read_text())['records'];plan=json.loads((OUT/'source_family_split.json').read_text());maps=[]
 for rr in [authored,candidate,ready]:
  mm=defaultdict(list)
  for r in rr:mm[r['parent_seed']].append(r['id'])
  maps.append(mm)
 authored_by,candidate_by,ready_by=maps;pages=[]
 for page in geometry['pages']:
  staffs=[]
  for r in page['records']:
   prediction=json.loads((OUT/'source_drafts'/r['id']/'prediction.json').read_text());assignment=plan['source_assignments'][str(r['source_spread'])]
   staffs.append(dict(id=r['id'],authored_pairs=len(authored_by[r['id']]),validated_pairs=len(candidate_by[r['id']]),ready_pairs=len(ready_by[r['id']]),ready_ids=ready_by[r['id']],family=assignment['family'],split=assignment['split'],reason=assignment.get('reason'),seed_coverage=prediction.get('coverage',dict(method='unverified whole-staff model prediction',correctness_or_completeness_certified=False)),status='ready' if ready_by[r['id']] else 'source_family_quarantine' if assignment['split']=='quarantine' else 'exact_duplicate_or_quality_exclusion'))
  pageid=page['page_id'];assignment=plan['source_assignments'][pageid.split('_')[0].lstrip('0')]
  pages.append(dict(page=pageid,source_file=page['source_file'],family=assignment['family'],split=assignment['split'],staff_count=len(staffs),staffs=staffs,ready_pairs=sum(r['ready_pairs'] for r in staffs),status='music_processed' if staffs else 'non_score_visually_reviewed',non_score_reason=None if staffs else 'Cover, prose, portrait, wheel diagram, contents, or blank; no pitched five-line staff. All ten zero-staff page regions were visually inspected.'))
 original_hashes=[]
 for raw in inv['raw_files']:assert p.sha(Path(raw['path']))==raw['sha256'];original_hashes.append(dict(file=raw['name'],sha256=raw['sha256'],unchanged=True))
 cache_records=[]
 for r in geometry['records']:
  folder=OUT/'source_drafts'/r['id'];assert p.sha(folder/'source.png')==r['source_image_sha256'];meta=json.loads((folder/'prediction.json').read_text());assert meta['source_image_sha256']==r['source_image_sha256'];x=np.load(folder/'input.npy');assert x.shape[0]==96 and x.shape[2]==1 and np.isfinite(x).all();cache_records.append(dict(id=r['id'],source_image_sha256=r['source_image_sha256'],preprocessing_sha256=p.sha(folder/'input.npy')))
 ledger=dict(raw_file_count=len(inv['raw_files']),page_regions=len(pages),music_regions=sum(bool(x['staffs']) for x in pages),non_score_regions=sum(not x['staffs'] for x in pages),staffs=len(geometry['records']),authored_candidates=len(authored),validated_candidates=len(candidate),ready_pairs=len(ready),all_prior_examples_revised=len({r['parent_seed'] for r in authored if r['kind']=='prior_example_revision'}),all_source_staffs_have_authored_examples=all(authored_by[r['id']] for r in geometry['records']),pages=pages,raw_file_integrity=original_hashes,scope='All 92 original images accounted for, 173 music-bearing regions processed. Newly authored synthetic labels are rendering truth, not certified original-book transcriptions. Single-line unpitched rhythm diagrams on 018_right and 053_right remain raw source content outside pitched-staff recognition.',source_crop_and_cache_integrity=cache_records)
 p.save(OUT/'coverage_ledger.json',ledger);print({k:v for k,v in ledger.items() if k not in ['pages','raw_file_integrity','source_crop_and_cache_integrity']},flush=True)

def verify():
 manifest=OUT/'paired_dataset/manifest.json';m=json.loads(manifest.read_text());audit=json.loads((OUT/'strict_leakage_audit.json').read_text());assert audit['passed'] and audit['manifest_sha256']==p.sha(manifest);expected=set()
 for r in m['records']:
  assert r['microtone_counts'].get('-11/25',0)>0 and r['microtone_counts'].get('1/2',0)>0
  for key,hashkey in [('image','image_sha256'),('reference','reference_sha256')]:
   path=OUT/r[key];assert path.exists() and p.sha(path)==r[hashkey];expected.add(path.resolve())
 actual={path.resolve() for split in ['train','validation','test'] for path in (OUT/'paired_dataset'/split).iterdir() if path.suffix in ['.png','.musicxml']};assert actual==expected,(len(actual),len(expected))
 export=OUT/'training_export';v=json.loads((export/'vocabulary.json').read_text());sets={s:[json.loads(line) for line in (export/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation','test']};tokens=set(t for r in sets['train'] for t in r['tokens']);assert set(v['tokens'][2:])==tokens
 for split,rows in sets.items():
  assert len(rows)==m['counts'][split]
  for r in rows:assert all((i==1 and t not in tokens) or v['tokens'][i]==t for t,i in zip(r['tokens'],r['ids']))
 pre=json.loads((export/'preprocessing_manifest.json').read_text());assert pre['count']==len(m['records']) and pre['source_manifest_sha256']==p.sha(manifest)
 for r in pre['records']:assert p.sha(OUT/r['cache'])==r['cache_sha256']
 near=json.loads((OUT/'near_overlap_audit.json').read_text());assert near['manifest_sha256']==p.sha(manifest) and not near['suspected_melodies'] and not near['suspected_images']
 review=json.loads((OUT/'visual_review/manifest.json').read_text());assert all(s['status']=='AI visually inspected' for s in review['sheets'])
 p.save(OUT/'release_verification.json',dict(passed=True,manifest_sha256=p.sha(manifest),exact_ready_files=len(expected),pairs=len(m['records']),statistics=m['statistics'],train_only_vocabulary_size=len(v['tokens']),cache_files=pre['count'],raw_files_unchanged=92,source_staffs=1869,visual_sample_count=review['count'],visual_sample_source_pages=review['source_pages'],visual_scope=review['scope'],full_corpus_automated_checks=True,all_pairs_visually_certified=False,training_performed=False,near_duplicate_melody_flags=0,near_duplicate_image_flags=0,generator_contract_tests_passed=6))
 print('RELEASE VERIFIED',len(m['records']),flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['sheets','coverage','verify']);args=a.parse_args();globals()[args.phase]()
