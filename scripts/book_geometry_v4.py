"""Inventory every raw image and extract every detected staff, with split provenance."""
import argparse,json,hashlib,re,math
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import cv2
ROOT=Path(__file__).resolve().parents[1];RAW=Path('/home/charbelmanih/Documents/Dataset');OUT=ROOT/'datasets/arabic_book_v4'

def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,default=str)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def group(ident):return int(re.search(r'(\d{3,5})(?:_|\.|$)',ident).group(1))

def inventory():
 rows=json.loads((ROOT/'data/curation/manifest.json').read_text());files=sorted(p for p in RAW.rglob('*') if p.is_file());known={Path(r['source_image']).name for r in rows};assert set(p.name for p in files)==known
 assignments={};used=defaultdict(set)
 for release in ('arabic_expansion_v3','arabic_scan_holdout_v1'):
  for r in json.loads((ROOT/'datasets'/release/'paired_dataset/manifest.json').read_text())['records']:
   if r['kind']=='legacy_unchanged':
    m=re.fullmatch(r'(\d+)_([LR])_s(\d+)',r['id']);spread=int(m[1]);page=f'{spread:03d}_{"left" if m[2]=="L" else "right"}';staff=int(m[3])
   else:
    spread=int(r['source_page'].split('_')[0]);page=r['source_page'];staff=int(re.search(r'staff(\d+)',r['id'])[1])
   if spread in assignments:assert assignments[spread]==r['split']
   assignments[spread]=r['split'];used[page].add(staff)
 records=[]
 for p in files:
  spread=int(re.search(r'(\d{4,5})\.(png|jpg)$',p.name)[1]);digest=sha(p)
  if spread not in assignments:
   h=int(hashlib.sha256(f'arabic-book-v4-split-53:{spread}'.encode()).hexdigest()[:8],16)%100
   assignments[spread]='validation' if h<10 else 'test' if h<20 else 'train'
  source_rows=[r for r in rows if Path(r['source_image']).name==p.name]
  assert all(r['source_sha256']==digest for r in source_rows)
  with Image.open(p) as im:size=list(im.size)
  records.append(dict(path=str(p),name=p.name,spread=spread,sha256=digest,size=size,bytes=p.stat().st_size,split=assignments[spread],pages=[r['page_id'] for r in source_rows]))
 save(OUT/'inventory.json',dict(raw_files=records,page_regions=rows,split_policy='Existing split anchors inherited at whole raw-spread level; previously unused spreads assigned by fixed SHA256 rule before recognition. All relatives inherit split.',assignments={str(k):v for k,v in assignments.items()},historically_used_staff_slots={k:sorted(v) for k,v in used.items()},limits='Source spread isolation only; composition identities unresolved. Inventory is all92files, including non-music pages.'))
 print('inventoried',len(files),'files',len(rows),'pages',flush=True)

def lines(image):
 # Long horizontal runs reject text baselines. Five parallel supports must overlap.
 ink=(image<185).astype(np.uint8)
 horizontal=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))
 horizontal=cv2.morphologyEx(horizontal,cv2.MORPH_OPEN,np.ones((1,max(30,round(image.shape[1]*.075))),np.uint8))
 projection=horizontal.mean(1);ys=np.where(projection>.12)[0];groups=[]
 for y in ys:
  if not groups or y>groups[-1][-1]+1:groups.append([int(y)])
  else:groups[-1].append(int(y))
 centers=[float(np.average(g,weights=projection[g])) for g in groups];candidates=[]
 for i in range(len(centers)-4):
  g=centers[i:i+5];diff=np.diff(g)
  if min(diff)<3 or max(diff)/min(diff)>1.22:continue
  support=[]
  for y in g:support.append(horizontal[max(0,round(y)-1):round(y)+2].max(0))
  common=np.sum(support,0)>=4;xs=np.where(common)[0]
  if len(xs)<image.shape[1]*.12:continue
  if xs[-1]-xs[0]<image.shape[1]*.2:continue
  quality=float(np.mean([projection[round(y)] for y in g]))
  candidates.append((g,int(xs[0]),int(xs[-1])+1,quality))
 result=[]
 for c in sorted(candidates,key=lambda c:-c[3]):
  if any(abs(c[0][0]-a[0][0])<3*np.median(np.diff(c[0])) for a in result):continue
  result.append(c)
 return sorted(result,key=lambda c:c[0][0])

def angle_and_lines(page):
 # Coarse then fine deskew; objective depends only on raw staff geometry.
 scale=min(1.,850/page.width);small=np.asarray(page.resize((round(page.width*scale),round(page.height*scale)),Image.Resampling.BILINEAR))
 def candidate(angle):
  h,w=small.shape;matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
  a=cv2.warpAffine(small,matrix,(w,h),flags=cv2.INTER_LINEAR,borderValue=255);g=lines(a)
  score=sum(q for _,_,_,q in g)
  return score,len(g),float(angle),g
 coarse=[candidate(a) for a in np.arange(-5,5.01,.5)];best=max(coarse,key=lambda a:(a[0],a[1]))
 fine=[candidate(a) for a in np.arange(best[2]-.4,best[2]+.401,.1)];best=max(fine+[best],key=lambda a:(a[0],a[1]))
 # Union local rotations: curved scans have different slopes on different staffs.
 base_angle=best[2];all_candidates=[]
 for angle in np.arange(base_angle-1.5,base_angle+1.501,.15):
  _,_,a,gg=candidate(angle)
  for g,x0,x1,q in gg:
   # A center estimate in the common deskewed coordinate frame.
   center=(sum(g)/5-small.shape[0]/2)*math.cos(math.radians(a-base_angle))+( (x0+x1)/2-small.shape[1]/2)*math.sin(math.radians(a-base_angle))+small.shape[0]/2
   all_candidates.append((q,g,x0,x1,a,center))
 selected=[]
 for q,g,x0,x1,a,center in sorted(all_candidates,reverse=True):
  if any(abs(center-other[-1])<3*np.median(np.diff(g)) for other in selected):continue
  selected.append((q,g,x0,x1,a,center))
 selected.sort(key=lambda r:r[-1])
 return base_angle,selected,scale

def process_page(row):
 inv=json.loads((OUT/'inventory.json').read_text());spread=int(row['page_id'].split('_')[0]);split=inv['assignments'][str(spread)];raw=RAW/Path(row['source_image']).name
 with Image.open(raw) as im:page=im.convert('L').crop(row['page_box'])
 angle,groups,scale=angle_and_lines(page);rotated=page.rotate(angle,resample=Image.Resampling.BILINEAR,fillcolor=255)
 # cv2/PIL share the angle convention, with half-pixel center differences immaterial at crop margins.
 preview=rotated.copy();preview.thumbnail((850,1300));canvas=preview.convert('RGB');draw=ImageDraw.Draw(canvas);sx=canvas.width/rotated.width;sy=canvas.height/rotated.height
 used=set(inv['historically_used_staff_slots'].get(row['page_id'],[]));records=[]
 for index,(q,g,x0,x1,local_angle,common_center) in enumerate(groups,1):
  staff=np.asarray(g)/scale;spacing=float(np.median(np.diff(staff)))
  # Keep surrounding ledger/stem area; constrain to midpoints between neighboring staves.
  top=staff[0]-4*spacing;bottom=staff[-1]+4*spacing
  if index>1:top=max(top,(groups[index-2][-1]/scale+common_center/scale)/2+2*spacing)
  if index<len(groups):bottom=min(bottom,(common_center/scale+groups[index][-1]/scale)/2-2*spacing)
  box=[max(0,int(x0/scale-2*spacing)),max(0,int(top)),min(rotated.width,int(x1/scale+2*spacing)),min(rotated.height,int(bottom))]
  ident=f'{row["page_id"]}_staff{index:02d}';folder=OUT/'source_drafts'/ident;folder.mkdir(parents=True,exist_ok=False)
  local_rotated=page.rotate(local_angle,resample=Image.Resampling.BILINEAR,fillcolor=255)
  crop=local_rotated.crop(box);crop.save(folder/'source.png')
  record=dict(id=ident,source_page=row['page_id'],source_spread=spread,split=split,source_file=raw.name,raw_sha256=row['source_sha256'],page_box=row['page_box'],deskew_degrees=round(local_angle,3),staff_box=box,staff_lines=staff.tolist(),staff_spacing=spacing,geometry_quality=q,source_image_sha256=sha(folder/'source.png'),previous_staff_slot_used=index in used,status='raw_staff_extracted_unverified')
  save(folder/'source.json',record);records.append(record)
  draw.rectangle([box[0]*sx,box[1]*sy,box[2]*sx,box[3]*sy],outline='red',width=2);draw.text((max(2,box[0]*sx),max(0,box[1]*sy)),str(index),fill='blue',stroke_width=1,stroke_fill='white')
 folder=OUT/'page_geometry';folder.mkdir(exist_ok=True);canvas.save(folder/(row['page_id']+'.jpg'),quality=88)
 result=dict(page_id=row['page_id'],split=split,prior_category=row['category'],staff_count=len(records),deskew=round(angle,3),source_file=raw.name,records=records,prior_reason=row.get('reason'),review='pending coverage review')
 save(folder/(row['page_id']+'.json'),result)
 return result

def extract(workers):
 inv=json.loads((OUT/'inventory.json').read_text());pending=[r for r in inv['page_regions'] if not (OUT/'page_geometry'/(r['page_id']+'.json')).exists()]
 with ProcessPoolExecutor(max_workers=workers) as pool:
  for r in pool.map(process_page,pending):print(r['page_id'],r['staff_count'],'staffs',r['prior_category'],flush=True)
 pages=[json.loads(p.read_text()) for p in sorted((OUT/'page_geometry').glob('*.json'))]
 save(OUT/'geometry_manifest.json',dict(pages=pages,records=[r for p in pages for r in p['records']],total_pages=len(pages),total_staffs=sum(p['staff_count'] for p in pages)))
 # All 183 page regions appear once in coverage sheets, including zero-detection pages.
 for start in range(0,len(pages),12):
  sheet=Image.new('RGB',(1800,2260),'#eeeeee');draw=ImageDraw.Draw(sheet)
  for j,p in enumerate(pages[start:start+12]):
   im=Image.open(OUT/'page_geometry'/(p['page_id']+'.jpg'));im.thumbnail((440,690));x=(j%4)*450;y=(j//4)*750
   draw.text((x+4,y+3),f'{p["page_id"]}: {p["staff_count"]} staffs | {p["prior_category"]}',fill='black');sheet.paste(im,(x,y+25))
  sheet.save(OUT/'page_geometry'/f'coverage_{start//12+1:02d}.jpg',quality=90)
 print('TOTAL',len(pages),'pages',sum(p['staff_count'] for p in pages),'staffs',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['inventory','extract']);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 inventory() if a.phase=='inventory' else extract(a.workers)
