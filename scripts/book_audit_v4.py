"""Validate every rendered pair before admission, publish source coverage and split audit."""
import sys,json,re,shutil,hashlib
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from xml.etree import ElementTree as ET
import numpy as np
from PIL import Image,ImageDraw
import book_pipeline_v4 as p
from codec import encode,decode
OUT=p.OUT
CANDIDATE_ROOT=OUT/('validated_candidates' if (OUT/'validated_candidates').exists() else 'paired_dataset')

def glyph(path):
 d=path.get('d');commands=''.join(re.findall('[A-Za-z]',d));numbers=np.array([float(s) for s in re.findall(r'-?\d+(?:\.\d+)?',d)])
 assert len(numbers)%2==0 and not set(commands)-set('MCLZ'),commands
 xy=numbers.reshape(-1,2);x=xy[:,0].min();xy-=xy.min(0)
 return commands,xy.reshape(-1),x

def calibrate():
 templates={}
 for r in json.loads((OUT/'prototype_cases.json').read_text())['records']:
  f=OUT/'authored'/r['id'];root=ET.parse(f/'rendered.musicxml').getroot();signs=[n.findtext('accidental') for n in root.findall('.//note') if n.find('pitch') is not None]
  gl=sorted([glyph(e) for e in ET.parse(f/'render-1.svg').getroot().iter() if e.get('class')=='Accidental'],key=lambda x:x[2])
  assert len(signs)==len(gl)
  for sign,(commands,xy,x) in zip(signs,gl):
   if sign in templates:
    cc,xx=templates[sign];assert commands==cc and len(xx)==len(xy) and np.max(np.abs(xy-xx))<.5,(sign,'inconsistent glyph')
   else:templates[sign]=(commands,xy)
 assert set(templates)==set(p.SIGNS.values()),templates.keys()
 p.save(OUT/'glyph_calibration.json',{k:dict(commands=v[0],relative_coordinates=v[1].tolist()) for k,v in templates.items()});return templates

def audit_one(r,templates):
 f=OUT/'authored'/r['id'];reference=f/'rendered.musicxml';original=f/'authored.musicxml';a=p.reference_events(original);b=p.reference_events(reference)
 assert a==b,'Renderer changed pitched events'
 tree=ET.parse(reference);root=tree.getroot();notes=[n for n in root.findall('.//note') if n.find('pitch') is not None];signs=[n.findtext('accidental') for n in notes];assert len(notes)==len(a)
 for n,ev in zip(notes,a):assert n.findtext('accidental')==p.SIGNS[ev[2]],'missing or conflicting explicit accidental'
 assert F(-11,25) in [e[2] for e in a] and F(1,2) in [e[2] for e in a],'Both Arabic signs required'
 assert any(e[2].denominator==1 for e in a),'ordinary control notes required'
 divisions=None;capacity=None
 for m in root.findall('.//part/measure'):
  if m.findtext('attributes/divisions'):divisions=F(m.findtext('attributes/divisions'))
  if m.find('attributes/time') is not None:capacity=F(int(m.findtext('attributes/time/beats'))*4,int(m.findtext('attributes/time/beat-type')))
  assert m.find('backup') is None and all(n.find('chord') is None for n in m.findall('note')),'Unexpected polyphony'
  assert sum((F(n.findtext('duration'))/divisions for n in m.findall('note')),F(0))==capacity,'Incomplete or overfull measure'
 tokens,warnings=encode(reference);tokens=[t for t in tokens if not t.startswith('alter:')];decoded,warnings=decode(tokens,True);temp=f/'visual_roundtrip.musicxml';decoded.write(temp,encoding='utf-8',xml_declaration=True);assert p.reference_events(temp)==a,'Visual accidental carry mismatch'
 svgpaths=sorted(f.glob('render-*.svg'));pngpaths=sorted(f.glob('render-*.png'));assert len(svgpaths)==len(pngpaths)==1,'Expected exactly one page'
 svg=ET.parse(svgpaths[0]).getroot();assert sum(e.get('class')=='StaffLines' for e in svg.iter())==5,'Expected one staff'
 glyphs=sorted([glyph(e) for e in svg.iter() if e.get('class')=='Accidental'],key=lambda x:x[2]);assert len(glyphs)==len(a),'Rendered accidental count differs from pitched notes'
 for sign,(commands,xy,x) in zip(signs,glyphs):
  cc,xx=templates[sign];assert commands==cc and len(xy)==len(xx) and np.max(np.abs(xy-xx))<.6,'Rendered glyph differs from calibrated sign'
 with Image.open(pngpaths[0]) as im:
  if im.mode=='RGBA':bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im);im=bg.convert('L')
  else:im=im.convert('L')
  ink=np.asarray(im)<220;ys,xs=np.where(ink);assert len(xs)>100
  assert min(xs)>1 and max(xs)<im.width-2 and min(ys)>1 and max(ys)<im.height-2,'Ink touches export boundary'
  box=[max(0,int(xs.min())-12),max(0,int(ys.min())-12),min(im.width,int(xs.max())+13),min(im.height,int(ys.max())+13)];cropped=im.crop(box)
 dest=CANDIDATE_ROOT/r['split'];dest.mkdir(parents=True,exist_ok=True);png=dest/(r['id']+'.png');xml=dest/(r['id']+'.musicxml');cropped.save(png);shutil.copy2(reference,xml)
 events_key=hashlib.sha256(json.dumps(a,default=str).encode()).hexdigest()
 return {**r,'image':str(png.relative_to(OUT)),'reference':str(xml.relative_to(OUT)),'image_sha256':p.sha(png),'reference_sha256':p.sha(xml),'event_sha256':events_key,'notes':len(a),'microtones':sum(e[2].denominator!=1 for e in a),'microtone_counts':dict(Counter(str(e[2]) for e in a if e[2].denominator!=1)),'crop_box':box,'automated_checks':'Exact authored/rendered pitch-duration equality; complete bars; explicit glyph for every pitch; both fractional signs; visual-LMX roundtrip; SVG single staff and calibrated accidental shape per note; unclipped full-ink crop','visual_review':'pending stratified review; not all individual pairs visually certified'}

def main():
 templates=calibrate();cases=json.loads((OUT/'authored_manifest.json').read_text())['records'];accepted=[];failed=[];cache={}
 if '--reuse-verified' in sys.argv and (CANDIDATE_ROOT/'manifest.json').exists():cache={r['id']:r for r in json.loads((CANDIDATE_ROOT/'manifest.json').read_text())['records']}
 for i,r in enumerate(cases):
  try:
   prior=cache.get(r['id']);png=CANDIDATE_ROOT/r['split']/(r['id']+'.png');xml=CANDIDATE_ROOT/r['split']/(r['id']+'.musicxml')
   if prior and prior['authored_sha256']==r['authored_sha256'] and png.exists() and xml.exists() and p.sha(png)==prior['image_sha256'] and p.sha(xml)==prior['reference_sha256'] and p.sha(OUT/'authored'/r['id']/'rendered.musicxml')==prior['reference_sha256']:
    accepted.append({**prior,**r})
   else:accepted.append(audit_one(r,templates))
  except Exception as exc:failed.append(dict(id=r['id'],source_page=r['source_page'],split=r['split'],reason=str(exc)))
  if i%200==0:print('audited',i,'accepted',len(accepted),'failed',len(failed),flush=True)
 # Exact event/image duplicates are not independent examples. Keep one, preferring evaluation
 # over training across a collision, and remove rejected copies from the usable paired folders.
 dedup=[];seen={};duplicates=[]
 for r in sorted(accepted,key=lambda r:({'test':0,'validation':1,'train':2}[r['split']],r['id'])):
  keys=[('events',r['event_sha256']),('image',r['image_sha256'])];prior=next((seen[k] for k in keys if k in seen),None)
  if prior:
   duplicates.append(dict(id=r['id'],split=r['split'],retained=prior['id'],retained_split=prior['split'],source_spread=r['source_spread'],reason='Exact event or rendered-image duplicate; removed from canonical data'))
   for key in ['image','reference']:(OUT/r[key]).unlink()
   continue
  dedup.append(r)
  for k in keys:seen[k]=r
 accepted=sorted(dedup,key=lambda r:r['id']);counts=dict(Counter(r['split'] for r in accepted));stats={s:dict(pairs=sum(r['split']==s for r in accepted),notes=sum(r['notes'] for r in accepted if r['split']==s),microtones=sum(r['microtones'] for r in accepted if r['split']==s)) for s in ['train','validation','test']}
 manifest=dict(schema='arabic-book-v4',records=accepted,counts=counts,statistics=stats,status='Synthetic authored paired data, all pairs pass machine checks; visual sample review separately recorded; not gold book transcriptions',scope='All raw-file/page regions inventoried; source drafts retained separately. Existing versions unchanged.',split_policy=json.loads((OUT/'inventory.json').read_text())['split_policy']);p.save(CANDIDATE_ROOT/'manifest.json',manifest);p.save(OUT/'quality_failures.json',failed);p.save(OUT/'exact_duplicates.json',duplicates)
 groups=defaultdict(set)
 for r in accepted:groups[r['source_spread']].add(r['split'])
 assert all(len(v)==1 for v in groups.values())
 for key in ['raw_sha256','image_sha256','reference_sha256','event_sha256']:
  mapping=defaultdict(set)
  for r in accepted:mapping[r[key]].add(r['split'])
  assert all(len(v)==1 for v in mapping.values()),key
 old_integrity=[]
 for release in ['arabic_expansion_v3','arabic_scan_holdout_v1']:
  base=p.ROOT/'datasets'/release/'paired_dataset';m=json.loads((base/'manifest.json').read_text())
  for r in m['records']:
   for suffix,key in [('.png','image_sha256'),('.musicxml','reference_sha256')]:assert p.sha(base/r['split']/(r['id']+suffix))==r[key]
  old_integrity.append(dict(release=release,pairs=len(m['records']),original_hashes_unchanged=True))
 p.save(OUT/'leakage_audit.json',dict(passed=True,canonical_pairs=len(accepted),source_spreads=len(groups),source_spread_overlap=0,raw_file_hash_overlap=0,exact_image_overlap=0,exact_xml_overlap=0,exact_event_overlap=0,duplicates_removed=len(duplicates),original_integrity=old_integrity,manifest_sha256=p.sha(CANDIDATE_ROOT/'manifest.json'),limits=['Composition identities unresolved: spread isolation does not prove piece isolation.','Zeus pretrained on external corpora; overlap unknown.','Validation/test labels are synthetic teacher-assisted authored scores, not independently transcribed book pages.','Legacy evaluation was already reused; v4 is a different labelled cohort.']))
 by_parent=defaultdict(list)
 for r in accepted:by_parent[r['parent_seed']].append(r['id'])
 dup_by_parent={r['id'].rsplit('_w',1)[0] for r in duplicates}
 pages=json.loads((OUT/'geometry_manifest.json').read_text())['pages'];inventory=json.loads((OUT/'inventory.json').read_text());coverage=[]
 for page in pages:
  rows=[]
  for r in page['records']:
   prediction=OUT/'source_drafts'/r['id']/'prediction.json';meta=json.loads(prediction.read_text()) if prediction.exists() else {};pairs=by_parent.get(r['id'],[])
   rows.append(dict(id=r['id'],pairs=pairs,count=len(pairs),previous_staff_slot_used=r['previous_staff_slot_used'],draft_status=meta.get('parse_error','decoded' if meta.get('events') else 'missing'),status='paired' if pairs else 'deduplicated' if r['id'] in dup_by_parent else 'quarantined',reason=None if pairs else meta.get('parse_error','see quality_failures/exact_duplicates')))
  coverage.append(dict(page=page['page_id'],source_file=page['source_file'],split=page['split'],staffs=rows,staff_count=len(rows),accepted_pairs=sum(x['count'] for x in rows),status='music_processed' if rows else 'no_staff_detected_requires_page_review'))
 p.save(OUT/'coverage_ledger.json',dict(raw_files=inventory['raw_files'],pages=coverage,prior_examples_revised=len({r['parent_seed'] for r in accepted if r['kind']=='prior_example_revision'}),limits='Coverage is of detected staffs, not certified exhaustive music recognition. Zero-staff pages and detector previews require explicit review.'))
 print('COMPLETE',stats,'failed',len(failed),'duplicates',len(duplicates),flush=True)

if __name__=='__main__':main()
