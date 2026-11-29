"""Freeze conservative source-family splits; preserve every checked candidate outside ready splits.
Grouping and exclusions depend on source/provenance and melodies, never on model test accuracy.
"""
import json,hashlib,os,re,shutil
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction as F
import book_pipeline_v4 as p
OUT=p.OUT

class Groups:
 def __init__(self,items):self.parents={x:x for x in items}
 def find(self,x):
  while self.parents[x]!=x:self.parents[x]=self.parents[self.parents[x]];x=self.parents[x]
  return x
 def union(self,a,b):
  a,b=self.find(a),self.find(b)
  if a!=b:self.parents[max(a,b)]=min(a,b)

def source_sequences():
 sequences=[];anchors=defaultdict(set)
 for r in p.records():
  pred=OUT/'source_drafts'/r['id']/'prediction.json';m=json.loads(pred.read_text())
  if m.get('events') and not m.get('parse_error'):sequences.append((r['source_spread'],r['id'],m['events']))
 for release in ['arabic_expansion_v3','arabic_scan_holdout_v1']:
  base=p.ROOT/'datasets'/release/'paired_dataset'
  for r in json.loads((base/'manifest.json').read_text())['records']:
   spread=int(re.search(r'\d+',r.get('source_page',r['id']))[0]);anchors[spread].add(r['split']);sequences.append((spread,'historical:'+r['id'],p.reference_events(base/r['split']/(r['id']+'.musicxml'))))
 return sequences,anchors

def family_plan():
 inv=json.loads((OUT/'inventory.json').read_text());spreads=sorted({r['spread'] for r in inv['raw_files']});groups=Groups(spreads);sequences,anchors=source_sequences();seen={};links=[]
 # Sixteen ordered pitch identities or sixteen diatonic intervals. Fractional insertion,
 # rhythm rewriting, or transposition cannot evade the latter. Short/common motifs are
 # not equated with a composition identity; low-diversity patterns are not fingerprinted.
 for spread,ident,events in sorted(sequences,key=lambda r:(r[0],r[1])):
  notes=[int(e[1])*7+'CDEFGAB'.index(e[0]) for e in events]
  for mode,seq in [('absolute_diatonic_pitch',notes),('transposition_invariant_diatonic_intervals',[b-a for a,b in zip(notes,notes[1:])])]:
   for start in range(len(seq)-16+1):
    shingle=tuple(seq[start:start+16])
    if len(set(shingle))<4:continue
    key=mode,shingle
    if key in seen:
     other,other_id,other_start=seen[key]
     if spread!=other:
      if groups.find(spread)!=groups.find(other):links.append(dict(source=ident,source_spread=spread,other=other_id,other_spread=other,mode=mode,length=16,source_start=start,other_start=other_start))
      groups.union(spread,other)
    else:seen[key]=(spread,ident,start)
 families=defaultdict(list)
 for spread in spreads:families[groups.find(spread)].append(spread)
 plan={};family_rows=[]
 for group,members in sorted(families.items()):
  historic=set().union(*(anchors[s] for s in members));reason=None
  if len(historic)>1:split='quarantine';reason='Connected melody family contains conflicting historical train/validation/test anchors; kept out of all ready splits.'
  elif historic:split=next(iter(historic))
  else:
   draw=int(hashlib.sha256(('arabic-v4-family-split-53:'+','.join(map(str,members))).encode()).hexdigest()[:8],16)%100
   split='validation' if draw<10 else 'test' if draw<20 else 'train'
  for s in members:plan[s]=dict(family=f'family_{group:03d}',split=split,initial_split=split,reason=reason)
  family_rows.append(dict(id=f'family_{group:03d}',spreads=members,historical_anchors=sorted(historic),initial_split=split))
 # A source spread contains both page halves. Keep an additional entire neighboring
 # spread out at every cross-split boundary. Quarantine propagates to ALL family members.
 # Test takes priority over validation; evaluation takes priority over training.
 initial={s:r['split'] for s,r in plan.items()};exclude={}
 for s in spreads:
  current=initial[s]
  if current=='quarantine':continue
  for other in spreads:
   if abs(s-other)!=1:continue
   target=initial[other]
   if current=='train' and target in ('validation','test') or current=='validation' and target=='test':exclude[plan[s]['family']]=dict(reason='Adjacent-spread guard band at split boundary; entire melody family excluded.',neighbor=other,neighbor_split=target)
 for s,r in plan.items():
  if r['family'] in exclude:r.update(split='quarantine',reason=exclude[r['family']]['reason'],guard_neighbor=exclude[r['family']]['neighbor'])
 for row in family_rows:
  row['final_split']=plan[row['spreads'][0]]['split'];row['reason']=plan[row['spreads'][0]].get('reason')
 fingerprint=hashlib.sha256(json.dumps(sequences,default=str,sort_keys=True).encode()).hexdigest()
 result=dict(source_sequence_fingerprint=fingerprint,schema='arabic-v4-frozen-source-families',seed=53,source_assignments={str(k):v for k,v in plan.items()},families=family_rows,melody_links=links,historical_anchors={str(k):sorted(v) for k,v in anchors.items()},policy='Whole raw-spread families, 16-event pitch/interval duplicate grouping before splitting, historical anchors retained, conflicting-anchor families quarantined, adjacent full-spread guard bands. All derivatives inherit family split. No test accuracy or training outcomes used.',limitations='Conservative family and neighboring-spread isolation, not a proof of musicological composition identity; upstream pretraining overlap unknown.')
 path=OUT/'source_family_split.json'
 if path.exists():assert json.loads(path.read_text())==result,'Frozen split plan changed; require a versioned new plan'
 else:p.save(path,result)
 return result

def copy_pair(source,dest):
 dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert p.sha(source)==p.sha(dest);return
 os.link(source,dest)

def main():
 plan=family_plan();source=OUT/'validated_candidates'
 if not source.exists():
  assert (OUT/'paired_dataset/manifest.json').exists(),'Run complete candidate quality audit first'
  (OUT/'paired_dataset').rename(source)
 source_manifest=json.loads((source/'manifest.json').read_text());accepted=[];excluded=[]
 for r in source_manifest['records']:
  assignment=plan['source_assignments'][str(r['source_spread'])];split=assignment['split'];family=assignment['family']
  if split=='quarantine':excluded.append(dict(id=r['id'],source_spread=r['source_spread'],family=family,reason=assignment['reason'],candidate_split=r['split'],parent_seed=r['parent_seed']));continue
  updated={**r,'split':split,'source_family':family,'candidate_split':r['split']}
  for suffix,key in [('.png','image'),('.musicxml','reference')]:
   src=source/r['split']/(r['id']+suffix);dest=OUT/'paired_dataset'/split/(r['id']+suffix);copy_pair(src,dest);updated[key]=str(dest.relative_to(OUT))
  accepted.append(updated)
 # A family split change cannot create a duplicate; nevertheless recompute exact overlap.
 audit_keys=['source_family','source_spread','raw_sha256','parent_seed','image_sha256','reference_sha256','event_sha256']
 overlaps={}
 for key in audit_keys:
  mapping=defaultdict(set)
  for r in accepted:mapping[str(r[key])].add(r['split'])
  bad={k:sorted(v) for k,v in mapping.items() if len(v)>1};overlaps[key]=bad;assert not bad,(key,bad)
 spans={s:{r['source_spread'] for r in accepted if r['split']==s} for s in ['train','validation','test']}
 adjacent=[]
 for a,b in [('train','validation'),('train','test'),('validation','test')]:
  adjacent.extend((a,x,b,y) for x in spans[a] for y in spans[b] if abs(x-y)<=1)
 assert not adjacent,adjacent
 # Check the stronger melody grouping against only accepted seed families, including
 # exact original pitches before normalization/insertion, not just generated labels.
 sequences,anchors=source_sequences();retained={r['parent_seed']:r['split'] for r in accepted};retained_by_spread={r['source_spread']:r['split'] for r in accepted};melody_seen=defaultdict(set)
 for spread,ident,events in sequences:
  if spread not in retained_by_spread:continue
  seq=[int(e[1])*7+'CDEFGAB'.index(e[0]) for e in events]
  for mode,stream in [('pitch',seq),('interval',[b-a for a,b in zip(seq,seq[1:])])]:
   for j in range(len(stream)-15):
    sh=tuple(stream[j:j+16])
    if len(set(sh))>=4:melody_seen[(mode,sh)].add(retained_by_spread[spread])
 assert all(len(v)==1 for v in melody_seen.values())
 stats={s:dict(pairs=sum(r['split']==s for r in accepted),notes=sum(r['notes'] for r in accepted if r['split']==s),microtones=sum(r['microtones'] for r in accepted if r['split']==s),source_spreads=len(spans[s]),source_families=len({r['source_family'] for r in accepted if r['split']==s})) for s in ['train','validation','test']}
 assert stats['train']['pairs']>=1000 and stats['validation']['pairs']>=100 and stats['test']['pairs']>=100,stats
 manifest=dict(schema='arabic-book-v4-ready',records=accepted,counts={s:v['pairs'] for s,v in stats.items()},statistics=stats,split_plan_sha256=p.sha(OUT/'source_family_split.json'),policy=plan['policy'],quality='Every pair passed numeric pitch-duration, bar timing, explicit accidental, rendered glyph shape, visual-LMX and image-boundary checks. Stratified visual review recorded separately.',scope='Authored synthetic MusicXML/rendered PNG pairs, with both fractional signs in every image. Teacher drafts are not verified source transcriptions. All validated candidates retained separately, including quarantine.',vocabulary_policy='Build/fit vocabulary and normalization on train only; use validation for selection; do not read test labels during training or model selection.')
 p.save(OUT/'paired_dataset/manifest.json',manifest);p.save(OUT/'split_quarantine.json',excluded)
 p.save(OUT/'strict_leakage_audit.json',dict(passed=True,manifest_sha256=p.sha(OUT/'paired_dataset/manifest.json'),split_plan_sha256=p.sha(OUT/'source_family_split.json'),counts=stats,overlap_counts={k:len(v) for k,v in overlaps.items()},cross_split_neighboring_spreads=0,cross_split_16_pitch_or_interval_fingerprints=0,quarantined_pairs=len(excluded),all_validated_candidates=len(source_manifest['records']),policy=plan['policy'],limits=plan['limitations'],historical_data_not_modified=True))
 print('READY',json.dumps(stats),'quarantined',len(excluded),flush=True)
if __name__=='__main__':main()
