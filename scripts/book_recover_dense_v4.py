"""Recover staffs interrupted by extra beam/text projection peaks; preserve established IDs."""
import json,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import book_geometry_v4 as g
BASE=g.OUT;REC=BASE/'geometry_recovery_dense';REC.mkdir(exist_ok=True)
shutil.copy2(BASE/'inventory.json',REC/'inventory.json')
# Change the detector to allow intervening beam/artifact peaks between staff lines.
source=Path(g.__file__).read_text().replace('projection>.12','projection>.035').replace('round(image.shape[1]*.075)','round(image.shape[1]*.04)').replace('>=4;xs','>=3;xs').replace('len(xs)<image.shape[1]*.12','len(xs)<image.shape[1]*.08');old="""for i in range(len(centers)-4):
  g=centers[i:i+5];diff=np.diff(g)
  if min(diff)<3 or max(diff)/min(diff)>1.22:continue"""
new="""for first in centers:
  possible=[]
  for second in centers:
   spacing=second-first
   if spacing<3 or spacing>16:continue
   gg=[first,second]
   for k in range(2,5):
    target=first+k*spacing;nearest=min(centers,key=lambda c:abs(c-target))
    if abs(nearest-target)>max(.65,spacing*.13):break
    gg.append(nearest)
   if len(gg)==5 and len(set(gg))==5:possible.append(gg)
  if not possible:continue
  g=min(possible,key=lambda gg:np.std(np.diff(gg))/np.mean(np.diff(gg)));diff=np.diff(g)
  if min(diff)<3 or max(diff)/min(diff)>1.35:continue"""
assert old in source
namespace={};exec(source.replace(old,new).split("if __name__==")[0],dict(g.__dict__),namespace)
g.lines=namespace['lines'];g.angle_and_lines.__globals__['lines']=g.lines
g.OUT=REC

def main():
 inv=json.loads((BASE/'inventory.json').read_text());pending=[r for r in inv['page_regions'] if not (REC/'page_geometry'/(r['page_id']+'.json')).exists()]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for r in pool.map(g.process_page,pending):print(r['page_id'],r['staff_count'],flush=True)
 # Match by absolute vertical staff center. Existing IDs stay unchanged.
 original=json.loads((BASE/'geometry_manifest.json').read_text());added=[]
 for page in original['pages']:
  recovery=json.loads((REC/'page_geometry'/(page['page_id']+'.json')).read_text())
  for candidate in recovery['records']:
   center=np.mean(candidate['staff_lines']);spacing=candidate['staff_spacing']
   if any(abs(center-np.mean(r['staff_lines']))<3*spacing for r in page['records']):continue
   ident=f'{page["page_id"]}_extra{len([r for r in page["records"] if "extra" in r["id"]])+1:02d}';old=candidate['id'];candidate['id']=ident;candidate['previous_staff_slot_used']=None;candidate['recovery']='Nonconsecutive projection peaks; no assumption of historical staff index match'
   shutil.copytree(REC/'source_drafts'/old,BASE/'source_drafts'/ident,dirs_exist_ok=True);g.save(BASE/'source_drafts'/ident/'source.json',candidate);page['records'].append(candidate);added.append(candidate)
  page['records'].sort(key=lambda r:np.mean(r['staff_lines']));page['staff_count']=len(page['records']);g.save(BASE/'page_geometry'/(page['page_id']+'.json'),page)
 original['records']=[r for p in original['pages'] for r in p['records']];original['total_staffs']=len(original['records']);g.save(BASE/'geometry_manifest.json',original);g.save(BASE/'dense_recovery_summary.json',dict(added=added,count=len(added)))
 print('ADDED',len(added),'TOTAL',len(original['records']),flush=True)
if __name__=='__main__':main()
