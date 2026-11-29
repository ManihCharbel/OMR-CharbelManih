"""Additional cross-split whole-melody and image near-duplicate screening."""
import json,hashlib
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
from PIL import Image
import book_pipeline_v4 as p
import book_split_v4 as split
OUT=p.OUT

def main():
 manifest=json.loads((OUT/'paired_dataset/manifest.json').read_text());byspread={r['source_spread']:r['split'] for r in manifest['records']};sources,_=split.source_sequences();rows=[];index=defaultdict(list);candidates=set()
 for spread,ident,events in sources:
  if spread not in byspread:continue
  pitches=tuple(int(e[1])*7+'CDEFGAB'.index(e[0]) for e in events);intervals=tuple(b-a for a,b in zip(pitches,pitches[1:]));row=dict(spread=spread,id=ident,split=byspread[spread],pitch=pitches,interval=intervals);i=len(rows);rows.append(row)
  if len(pitches)<20:continue
  keys=set()
  for mode,seq in [('pitch',pitches),('interval',intervals)]:
   for j in range(len(seq)-7):
    window=seq[j:j+8]
    if len(set(window))>=4:keys.add((mode,window))
  for key in keys:
   for other in index[key]:
    if rows[other]['split']!=row['split']:candidates.add((other,i))
   index[key].append(i)
 suspected=[];tested=0
 for i,j in sorted(candidates):
  a,b=rows[i],rows[j]
  if min(len(a['pitch']),len(b['pitch']))/max(len(a['pitch']),len(b['pitch']))<.8:continue
  tested+=1
  for mode in ['pitch','interval']:
   left,right=a[mode],b[mode];matcher=SequenceMatcher(None,left,right,autojunk=False);ratio=matcher.ratio();matching=sum(block.size for block in matcher.get_matching_blocks())
   if ratio>=.92 and matching>=20 and min(len(set(left)),len(set(right)))>=4:suspected.append(dict(source=a['id'],source_spread=a['spread'],source_split=a['split'],other=b['id'],other_spread=b['spread'],other_split=b['split'],mode=mode,similarity=ratio,matching_elements=matching))
 # Screen one variant/window per source parent; all sibling derivatives are grouped already.
 selected={}
 for r in manifest['records']:
  key=r['parent_seed']
  if key not in selected or (r['window'],r['variant'])<(selected[key]['window'],selected[key]['variant']):selected[key]=r
 samples=list(selected.values());features=[]
 for r in samples:
  with Image.open(OUT/r['image']) as im:
   arr=np.array(im.convert('L').resize((160,40),Image.Resampling.BILINEAR),dtype=np.float32);ink=(255-arr)/255
   # Suppress long staff-line rows; compare notation ink rather than shared white background.
   ink[ink.mean(1)>.45]=0;ink=ink[:,10:-4];vector=ink.flatten();vector/=max(np.linalg.norm(vector),1e-8);features.append(vector)
 x=np.stack(features);cosine=x@x.T;image_suspected=[]
 for i,r in enumerate(samples):
  for j in np.where(cosine[i,i+1:]>=.985)[0]+i+1:
   other=samples[int(j)]
   if r['split']!=other['split']:image_suspected.append(dict(source=r['id'],split=r['split'],source_spread=r['source_spread'],other=other['id'],other_split=other['split'],other_spread=other['source_spread'],cosine=float(cosine[i,j])))
 result=dict(source_sequences=len(rows),cross_split_shingle_candidates=len(candidates),similarity_pairs_tested=tested,melody_threshold=dict(ratio=.92,minimum_matching_elements=20,minimum_relative_length=.8,candidate_shingle=8),suspected_melodies=suspected,image_parents_screened=len(samples),image_threshold=.985,suspected_images=image_suspected,scope='Additional heuristic screen, not a certified composition identification algorithm. Exact duplicates, 16-event motifs, source families, and neighboring-spread isolation audited separately.',manifest_sha256=p.sha(OUT/'paired_dataset/manifest.json'))
 p.save(OUT/'near_overlap_audit.json',result);print('NEAR SCREEN',len(suspected),'melody flags',len(image_suspected),'image flags',tested,'pairs compared',flush=True)
if __name__=='__main__':main()
