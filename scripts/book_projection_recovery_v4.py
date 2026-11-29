"""Template recovery checks five parallel supports without requiring isolated projection peaks."""
import json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2
from PIL import Image,ImageDraw
import book_geometry_v4 as g
BASE=g.OUT

def process(page):
 rr=page['records']
 if not rr:return []
 raw=Path('/home/charbelmanih/Documents/Dataset')/rr[0]['source_file']
 with Image.open(raw) as im:original=im.convert('L').crop(rr[0]['page_box'])
 scale=850/original.width;small=np.array(original.resize((850,round(original.height*scale))));h,w=small.shape
 space=float(np.median([r['staff_spacing'] for r in rr]))*scale;known=[sum(r['staff_lines'])/5*scale for r in rr];candidates=[];base=page['deskew']
 for angle in np.arange(base-2,base+2.01,.25):
  matrix=cv2.getRotationMatrix2D((w/2,h/2),float(angle),1.);rot=cv2.warpAffine(small,matrix,(w,h),borderValue=255)
  ink=(rot<190).astype(np.uint8);ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,3),np.uint8));hor=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,30),np.uint8));proj=hor[:,85:765].mean(1);centers=np.arange(h)
  bestscore=np.zeros(h);bestspace=np.zeros(h)
  for d in np.arange(space*.90,space*1.101,.15):
   responses=np.stack([np.interp(centers+k*d,np.arange(h),proj,left=0,right=0) for k in [-2,-1,0,1,2]])
   scores=responses.mean(0);scores[(responses>.08).sum(0)<4]=0;scores[scores<.30]=0;update=scores>bestscore;bestspace[update]=d;bestscore=np.maximum(bestscore,scores)
  # Search only the unexplained y regions, then nonmaximum suppress over staff height.
  for center in np.argsort(bestscore)[::-1]:
   q=bestscore[center]
   if q<.30:break
   if any(abs(center-c)<space*6 for c in known):continue
   d=bestspace[center];candidates.append((float(q),float(angle),float(d),float(center)))
 selected=[]
 for candidate in sorted(candidates,reverse=True):
  if any(abs(candidate[-1]-c[-1])<space*6 for c in selected):continue
  selected.append(candidate)
 result=[]
 for q,angle,d,center in sorted(selected,key=lambda c:c[-1]):
  # Existing supported staffs plus strong five-line template; source crop still an unverified draft.
  ident=f'{page["page_id"]}_template{len(result)+1:02d}';folder=BASE/'source_drafts'/ident
  if folder.exists():continue
  folder.mkdir();spacing=d/scale;cy=center/scale;box=[round(original.width*.015),max(0,round(cy-6*spacing)),round(original.width*.975),min(original.height,round(cy+6*spacing))]
  original.rotate(angle,resample=Image.Resampling.BILINEAR,fillcolor=255).crop(box).save(folder/'source.png')
  r=dict(rr[0],id=ident,deskew_degrees=angle,staff_lines=[(center+k*d)/scale for k in [-2,-1,0,1,2]],staff_spacing=spacing,staff_box=box,geometry_quality=q,source_image_sha256=g.sha(folder/'source.png'),previous_staff_slot_used=None,recovery='Five-line projection template; pending visual geometry review')
  g.save(folder/'source.json',r);result.append(r)
 return result

def main():
 m=json.loads((BASE/'geometry_manifest.json').read_text());pending=m['pages'];added=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for page,rows in zip(pending,pool.map(process,pending)):
   page['records'].extend(rows);page['records'].sort(key=lambda r:np.mean(r['staff_lines']));page['staff_count']=len(page['records']);added.extend(rows);g.save(BASE/'page_geometry'/(page['page_id']+'.json'),page);print(page['page_id'],'added',len(rows),flush=True)
 m['records']=[r for p in pending for r in p['records']];m['total_staffs']=len(m['records']);g.save(BASE/'geometry_manifest.json',m);g.save(BASE/'template_recovery_summary.json',dict(added=added,count=len(added)));print('ADDED',len(added),'TOTAL',len(m['records']),flush=True)
if __name__=='__main__':main()
