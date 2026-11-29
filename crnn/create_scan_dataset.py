"""Raw scans -> independent CRNN drafts -> authored scores -> checked MuseScore pairs.

Shared image/render utilities are reused; no SMT model or weights are run.
New holdout source pages are locked before generation, and never enter training.
"""
import argparse,json,sys,random,subprocess,os,textwrap
from pathlib import Path
from fractions import Fraction as F
from xml.etree import ElementTree as ET
import numpy as np
import torch
from PIL import Image,ImageChops,ImageDraw,ImageFont
from events import decode,targets
from metrics import sha,save
from model import CRNN,greedy
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'smt'))
import expand_arabic_data as render_utils
TRAIN_PAGES=['036_right','038_right','041_left','043_left','053_left','054_left','056_right','068_left']
HOLDOUT_PAGES=['059_left','062_right']


def select_angles(output,pages):
 inventory={r['page_id']:r for r in json.loads((ROOT/'data/curation/manifest.json').read_text())};angles={};details=[]
 old=json.loads((ROOT/'datasets/arabic_expansion_v2/paired_dataset/manifest.json').read_text())['records']
 groups={s:set() for s in ('train','validation','test')}
 for r in old:
  source=r['id'] if r['kind']=='legacy_unchanged' else r['source_page']
  groups[r['split']].add(int(source.split('_')[0]))
 for page in pages:
  spread=int(page.split('_')[0]);split='test' if page in HOLDOUT_PAGES else 'train'
  if split=='train' and (spread in groups['validation'] or spread in groups['test']):raise ValueError('Held-out source selected for training')
  if split=='test' and any(spread in g for g in groups.values()):raise ValueError('Fresh source was previously used')
  r=inventory[page];raw=render_utils.RAW/Path(r['source_image']).name
  if sha(raw)!=r['source_sha256']:raise ValueError('Raw scan changed')
  image=Image.open(raw).convert('L').crop(r['crop_box']);image.thumbnail((1000,1400))
  candidates=[]
  for angle in np.arange(-4,4.01,.2):
   rotated=image.rotate(float(angle),resample=Image.Resampling.BILINEAR,fillcolor=255)
   lines=render_utils.staff_lines(rotated);projection=(np.array(rotated)<150).mean(1)
   score=sum(float(projection[max(0,round(y)-1):round(y)+2].max()) for g in lines for y in g)
   if len(lines)>=2:candidates.append((score,len(lines),float(angle)))
  if not candidates:raise ValueError('No usable staff geometry '+page)
  best=max(candidates);angles[page]=round(best[2],3);details.append(dict(page=page,split=split,deskew=angles[page],detected_staffs=best[1],raw_sha256=sha(raw)))
  print('geometry',page,angles[page],best[1],flush=True)
 save(output/'source_assignment.json',dict(pages=details,train_pages=TRAIN_PAGES,new_test_pages=HOLDOUT_PAGES,assignment='locked before model prediction; all variants inherit their raw spread split',piece_identity='unknown; only source-spread separation certified'))
 return angles


def note(measure,event=None,duration=F(1),explicit=False):
 n=ET.SubElement(measure,'note')
 if event is None:ET.SubElement(n,'rest')
 else:
  s,o,a,_=event;p=ET.SubElement(n,'pitch');ET.SubElement(p,'step').text=s
  if a:ET.SubElement(p,'alter').text=str(float(a))
  ET.SubElement(p,'octave').text=str(o)
 ET.SubElement(n,'duration').text=str(int(duration*16))
 types={F(4):'whole',F(2):'half',F(1):'quarter',F(3,4):'eighth',F(1,2):'eighth',F(1,4):'16th',F(1,8):'32nd'}
 ET.SubElement(n,'type').text=types[duration]
 if duration==F(3,4):ET.SubElement(n,'dot')
 if event is not None:
  if explicit:
   signs={F(-11,25):'slash-flat',F(1,2):'quarter-sharp'}
   ET.SubElement(n,'accidental').text=signs[a]
  ET.SubElement(n,'stem').text='up'


def author(record,events,variant,directory):
 root=ET.fromstring(f'<score-partwise version="4.0">{render_utils.PAGE_XML}<part-list><score-part id="P1"><part-name print-object="no"/></score-part></part-list><part id="P1"/></score-partwise>')
 part=root.find('part');meter=[(3,4),(6,8),(10,16),(15,16)][variant];key=[-2,-4,1,0][variant]
 capacity=F(4*meter[0],meter[1]);current=None;remaining=F(0);number=0;result=[];changes=[]
 # Deterministic per-source offset, independent of held-out recognition results.
 offset=int(record['source_page'].split('_')[0])+int(record['id'].split('staff')[-1])
 positions={0:[5,6],1:[3,4,15,16],2:[2,7,12,17],3:[1,2,9,10,17,18]}[variant]
 def measure():
  nonlocal number
  number+=1;m=ET.SubElement(part,'measure',number=str(number))
  if number==1:
   a=ET.SubElement(m,'attributes');ET.SubElement(a,'divisions').text='16';k=ET.SubElement(a,'key');ET.SubElement(k,'fifths').text=str(key)
   t=ET.SubElement(a,'time');ET.SubElement(t,'beats').text=str(meter[0]);ET.SubElement(t,'beat-type').text=str(meter[1]);c=ET.SubElement(a,'clef');ET.SubElement(c,'sign').text='G';ET.SubElement(c,'line').text='2'
  return m
 def fill():
  nonlocal remaining
  for q in (F(4),F(2),F(1),F(1,2),F(1,4),F(1,8)):
   while remaining>=q:note(current,duration=q);remaining-=q
  if remaining:raise ValueError('Non-dyadic bar remainder')
 for i in range(24):
  source=events[(i+variant*3)%len(events)];s,o,a,_=source
  o=max(3,min(5,o));a=a if a in (F(-1),F(0),F(1)) else F(0)
  q=(F(1,8),F(1,4),F(1,2),F(1,4),F(3,4),F(1,8),F(1))[(i+variant)%7]
  inserted=i in positions;inherited=False
  if inserted:
   j=positions.index(i);s='ABCDEFG'[(offset+(j//2 if variant!=2 else j)+variant)%7];o=4+((offset+variant+j//2)%2)
   a=F(-11,25) if (offset+variant+(j//2 if variant!=2 else j))%2==0 else F(1,2)
   # Paired repeats have a common duration, making accidental propagation learnable.
   if variant!=2:q=(F(1,4),F(1,2),F(1,8))[((j//2)+variant)%3]
   inherited=variant!=2 and j%2==1
  if current is None or q>remaining:
   if current is not None:fill()
   current=measure();remaining=capacity;inherited=False
  event=(s,o,a,q);result.append(event);note(current,event,q,explicit=inserted and not inherited);remaining-=q
  changes.append(dict(index=i,source_event=source,authored_event=event,planted_microtone=inserted,requested_implicit_repeat=inherited))
 fill();bar=ET.SubElement(current,'barline',location='right');ET.SubElement(bar,'bar-style').text='light-heavy'
 ET.indent(root);ET.ElementTree(root).write(directory/'authored_input.musicxml',encoding='utf-8',xml_declaration=True)
 save(directory/'synthetic_changes.json',dict(source=record,variant=variant,meter=meter,key_fifths=key,changes=changes,scope='New authored exercise seeded by unverified CRNN draft; not a corrected source-book transcription.'))
 return result


def render(directory,executable,expected):
 jobs=[{'in':str((directory/'authored_input.musicxml').resolve()),'out':[str((directory/'reference.musicxml').resolve()),str((directory/'render.png').resolve()),str((directory/'render.svg').resolve())]}]
 save(directory/'job.json',jobs);env=dict(os.environ,QT_QPA_PLATFORM='offscreen',XDG_CONFIG_HOME=str((directory/'qt_config').resolve()))
 p=subprocess.run([str(executable.resolve()),'-platform','offscreen','-r','150','-j',str((directory/'job.json').resolve())],env=env,capture_output=True,text=True,timeout=120)
 (directory/'renderer.log').write_text(p.stdout+'\n'+p.stderr)
 if p.returncode:raise ValueError('MuseScore failed')
 ref=directory/'reference.musicxml'
 from events import reference_events
 if reference_events(ref)!=expected:raise ValueError('MuseScore changed pitched events')
 images=list(directory.glob('render*.png'))
 if len(images)!=1:raise ValueError('Multiple rendered pages')
 im=Image.open(images[0]).convert('L');bbox=ImageChops.difference(im,Image.new('L',im.size,255)).getbbox()
 im=im.crop((max(0,bbox[0]-8),max(0,bbox[1]-8),min(im.width,bbox[2]+8),min(im.height,bbox[3]+8)))
 if len(render_utils.staff_lines(im,.7,3,1.3))!=1:raise ValueError('Multiple staffs or poor geometry')
 im.save(directory/'image.png');tree=ET.parse(ref).getroot();div=None;capacity=None;durations=[];fractional=[]
 for m in tree.findall('part/measure'):
  if m.findtext('attributes/divisions'):div=F(m.findtext('attributes/divisions'))
  if m.find('attributes/time') is not None:
   t=m.find('attributes/time');capacity=F(int(t.findtext('beats'))*4,int(t.findtext('beat-type')))
  q=sum((F(n.findtext('duration'))/div for n in m.findall('note')),F(0));durations.append(str(q))
  if q!=capacity:raise ValueError('Incomplete measure')
 for n in tree.findall('.//note'):
  a=F(n.findtext('pitch/alter','0'))
  if a.denominator!=1:
   sign=n.findtext('accidental')
   if sign is not None and sign!=('slash-flat' if a==F(-11,25) else 'quarter-sharp'):raise ValueError('Fractional accidental mismatch')
   fractional.append(dict(alter=str(a),accidental=sign))
 targets(ref)
 return dict(status='numerical_checks_passed_visual_review_pending',image_sha256=sha(directory/'image.png'),reference_sha256=sha(ref),pitched_events=len(expected),fractional_events=len(fractional),fractional_details=fractional,measure_durations=durations,renderer='MuseScore 4.7.7',events_unchanged=True,staff_count=1,crop='complete ink bbox + eight px')


def sheets(output,records):
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',12)
 from events import reference_events
 for start in range(0,len(records),4):
  canvas=Image.new('RGB',(1600,1120),'#eeeeee');draw=ImageDraw.Draw(canvas)
  for i,r in enumerate(records[start:start+4]):
   d=output/'examples'/r['id'];im=Image.open(d/'image.png').convert('RGB');im.thumbnail((1580,190))
   draw.text((10,i*280+4),r['id']+' | '+r['split']+' | '+str(r['checks']['fractional_events'])+' fractional',fill='black',font=font)
   labels=' '.join(f'{s}{o}[{a}]:{q}' for s,o,a,q in reference_events(d/'reference.musicxml'))
   for k,line in enumerate(textwrap.wrap(labels,210)):draw.text((10,i*280+23+k*14),line,font=font,fill='black')
   canvas.paste(im,(10,i*280+75))
  canvas.save(output/f'review_{start//4+1:02d}.png')


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--reuse-drafts',action='store_true');a=p.parse_args()
 if (a.output/'manifest.json').exists():
  previous=json.loads((a.output/'manifest.json').read_text())
  if previous.get('records') or (a.output/'visual_review.json').exists():raise ValueError('Refusing to overwrite generated or reviewed pairs; choose a new release directory')
 a.output.mkdir(parents=True,exist_ok=a.reuse_drafts);torch.set_num_threads(4);torch.manual_seed(53)
 if a.reuse_drafts:
  records=[json.loads(p.read_text()) for p in sorted((a.output/'drafts').glob('*/provenance.json'))];angles={}
 else:
  angles=select_angles(a.output,TRAIN_PAGES+HOLDOUT_PAGES);render_utils.PAGES=TRAIN_PAGES+HOLDOUT_PAGES;render_utils.ANGLES=angles;records=render_utils.raw_crops(a.output)
 ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True);model=CRNN(ckpt['height'],len(ckpt['vocabulary']));model.load_state_dict(ckpt['state_dict'],strict=True);model.cuda().eval()
 built=[];failures=[]
 for record in records:
  record['split']='test' if record['source_page'] in HOLDOUT_PAGES else 'train';d=Path(record['directory'])
  try:
   if a.reuse_drafts and (d/'tokens.json').exists():tokens=json.loads((d/'tokens.json').read_text())
   else:
    subprocess.run([str(ROOT/'.venv-crnn/bin/python'),str(ROOT/'crnn/preprocess_image.py'),'--image',str(d/'source_crop.png'),'--output',str(d/'crnn_input.npy'),'--height',str(ckpt['height'])],check=True)
    im=np.load(d/'crnn_input.npy')
    with torch.inference_mode():tokens=greedy(model(torch.from_numpy(im)[None,None].cuda()),ckpt['vocabulary'],ckpt['blank'])
    save(d/'tokens.json',tokens)
   events=[e for e in decode(tokens) if e[3]>0 and 3<=e[1]<=6]
   if len(events)<8:raise ValueError('Insufficient raw draft notes')
   save(d/'draft_events.json',events);record.update(checkpoint=str(a.checkpoint),checkpoint_sha256=sha(a.checkpoint),teacher='independent CRNN; no SMT inference',draft_status='unverified');save(d/'provenance.json',record)
   for variant in range(4):
    ident=record['id']+f'_c3v{variant}';dest=a.output/'examples'/ident;dest.mkdir(parents=True,exist_ok=a.reuse_drafts)
    try:
     expected=author(record,events,variant,dest);checks=render(dest,ROOT/'smt/tools/musescore/squashfs-root/AppRun',expected)
     r=dict(id=ident,source_page=record['source_page'],source_group=record['source_group'],split=record['split'],kind='synthetic_microtonal_from_scan_model_draft',checks=checks,visual_review='pending',accepted=False)
     save(dest/'record.json',r);built.append(r);print('checked',ident,record['split'],flush=True)
    except Exception as exc:failures.append(dict(id=ident,error=str(exc)));print('quarantined',ident,str(exc),flush=True)
  except Exception as exc:failures.append(dict(id=record['id'],error=str(exc)));print('draft failed',record['id'],str(exc),flush=True)
 sheets(a.output,built);save(a.output/'manifest.json',dict(records=built,failures=failures,assignment='All source relatives inherit source_assignment.json split; new test never admitted to training.',reference_scope='Authored synthetic scores; original book transcription unverified.'))

if __name__=='__main__':main()
