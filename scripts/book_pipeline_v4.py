"""Resumable local scan -> unverified Zeus draft -> explicitly authored paired score.
Never treats teacher predictions as certified transcriptions of the book.
"""
import os,sys,json,argparse,hashlib,math,re,subprocess
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'datasets/arabic_book_v4'
sys.path.insert(0,str(ROOT/'zeus'));sys.path.insert(0,str(ROOT/'common'))
from evaluate_notes import reference_events

def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,default=str)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records():return json.loads((OUT/'geometry_manifest.json').read_text())['records']
def child(p,tag,text=None,**attrs):
 e=ET.SubElement(p,tag,{k:str(v) for k,v in attrs.items()})
 if text is not None:e.text=str(text)
 return e

def recrop():
 from PIL import Image
 import cv2,numpy as np
 inv=json.loads((OUT/'inventory.json').read_text());pages=json.loads((OUT/'geometry_manifest.json').read_text())['pages'];result=[]
 for page in pages:
  rr=page['records']
  if not rr:continue
  raw=Path('/home/charbelmanih/Documents/Dataset')/rr[0]['source_file']
  with Image.open(raw) as im:original=im.convert('L').crop(rr[0]['page_box'])
  for j,r in enumerate(rr):
   spacing=r['staff_spacing'];g=r['staff_lines'];center=sum(g)/5
   top=g[0]-4*spacing;bottom=g[-1]+4*spacing
   if j:top=max(top,(sum(rr[j-1]['staff_lines'])/5+center)/2)
   if j+1<len(rr):bottom=min(bottom,(center+sum(rr[j+1]['staff_lines'])/5)/2)
   r['staff_box'][1]=max(0,math.floor(top));r['staff_box'][3]=min(original.height,math.ceil(bottom))
   folder=OUT/'source_drafts'/r['id'];r['staff_box'][0]=round(original.width*.01);r['staff_box'][2]=round(original.width*.98)
   # Warp directly into the small output crop, preserving full horizontal music extent.
   box=r['staff_box'];matrix=cv2.getRotationMatrix2D((original.width/2,original.height/2),r['deskew_degrees'],1.);matrix[:,2]-=[box[0],box[1]]
   pixels=cv2.warpAffine(np.asarray(original),matrix,(box[2]-box[0],box[3]-box[1]),flags=cv2.INTER_LINEAR,borderValue=255)
   Image.fromarray(pixels).save(folder/'source.png');r['source_image_sha256']=sha(folder/'source.png');save(folder/'source.json',r);result.append(r)
  save(OUT/'page_geometry'/(page['page_id']+'.json'),page);print('recrop',page['page_id'],len(rr),flush=True)
 save(OUT/'geometry_manifest.json',dict(pages=pages,records=result,total_pages=len(pages),total_staffs=len(result),recrop='Full four-space margins constrained by adjacent staff center midpoints'))
 print('recropped',len(result),flush=True)

def preprocess():
 import preprocess as native
 native.tf.config.threading.set_intra_op_parallelism_threads(2);native.tf.config.threading.set_inter_op_parallelism_threads(2)
 for i,r in enumerate(records()):
  folder=OUT/'source_drafts'/r['id'];dest=folder/'input.npy'
  if not dest.exists():native.np.save(dest,native.preprocess_image(native.tf.constant((folder/'source.png').read_bytes()),96,[],1500).numpy())
  if i%100==0:print('preprocessed',i,flush=True)
 print('preprocessed all',len(records()),flush=True)

def infer(native=False):
 import torch,numpy as np
 import paths
 from model import ZeusTorch
 from codec import decode
 torch.set_num_threads(4);ck=ROOT/('zeus/checkpoints/pretrained_torch.pt' if native else 'zeus/runs/visual_targets_004/pilot/best.pt');checkpoint=torch.load(ck,map_location='cpu',weights_only=True);vocab=checkpoint['vocabulary'];model=ZeusTorch(len(vocab));model.load_state_dict(checkpoint['state_dict']);model.cuda().eval();identity=sha(ck)
 status=Counter()
 for i,r in enumerate(records()):
  folder=OUT/'source_drafts'/r['id'];dest=folder/'prediction.json'
  if dest.exists():
   prior=json.loads(dest.read_text())
   if not native or not prior.get('parse_error'):status['cached']+=1;continue
   if (folder/'native_attempt.json').exists():status['native_already_attempted']+=1;continue
   save(folder/'adapted_failed_prediction.json',prior)
   for suffix in ['.lmx','.musicxml']:
    existing=folder/('prediction'+suffix)
    if existing.exists():(folder/('adapted_failed_prediction'+suffix)).write_bytes(existing.read_bytes())
  x=torch.from_numpy(np.load(folder/'input.npy')).permute(2,0,1)[None].cuda()
  with torch.inference_mode():ids,eos=model.generate(model.encode(x),limit=1000)
  tokens=[vocab[k] for k in ids];(folder/'prediction.lmx').write_text(' '.join(tokens)+'\n')
  meta=dict(id=r['id'],checkpoint=str(ck.relative_to(ROOT)),checkpoint_sha256=identity,source_image_sha256=sha(folder/'source.png'),eos=eos,status='Unverified teacher prediction; not book ground truth',recovery=not native)
  try:
   if not eos:raise ValueError('No EOS at 1000-token fixed cap')
   tree,warnings=decode(tokens,not native,recover_conflicts=not native);tree.write(folder/'prediction.musicxml',encoding='utf-8',xml_declaration=True)
   ev=reference_events(folder/'prediction.musicxml');meta.update(events=ev,decoder_warnings=warnings)
   if not ev:raise ValueError('No pitched notes in prediction')
   status['decoded']+=1
  except Exception as e:meta['parse_error']=str(e);status['error']+=1
  save(dest,meta)
  if native:save(folder/'native_attempt.json',meta)
  if i%25==0:print('inferred',i,dict(status),flush=True)
 save(OUT/('native_retry_summary.json' if native else 'inference_summary.json'),dict(counts=status,checkpoint_sha256=identity,checkpoint=str(ck),scope='Draft pitches only; newly authored synthetic labels are checked after rendering. No scan transcription accuracy claim.'))
 print('inferred ALL',dict(status),flush=True)

DURATIONS=[(F(4),'whole',0),(F(3),'half',1),(F(2),'half',0),(F(3,2),'quarter',1),(F(1),'quarter',0),(F(3,4),'eighth',1),(F(1,2),'eighth',0),(F(3,8),'16th',1),(F(1,4),'16th',0),(F(3,16),'32nd',1),(F(1,8),'32nd',0)]
SIGNS={F(-11,25):'slash-flat',F(1,2):'quarter-sharp',F(-1):'flat',F(0):'natural',F(1):'sharp'}

def addnote(measure,event,tuplet=None,rest=False):
 step,octave,alter,duration=event;n=child(measure,'note')
 if rest:child(n,'rest')
 else:
  p=child(n,'pitch');child(p,'step',step);child(p,'alter',float(alter));child(p,'octave',octave)
 child(n,'duration',int(duration*96));child(n,'voice',1)
 base=duration*F(3,2) if tuplet is not None else duration
 d,typ,dots=next(d for d in DURATIONS if d[0]==base);child(n,'type',typ)
 for _ in range(dots):child(n,'dot')
 if not rest:child(n,'accidental',SIGNS[alter],cautionary='yes',parentheses='no')
 if tuplet is not None:
  tm=child(n,'time-modification');child(tm,'actual-notes',3);child(tm,'normal-notes',2);child(tm,'normal-type',typ)
  if tuplet in (0,2):child(child(n,'notations'),'tuplet',type='start' if tuplet==0 else 'stop',number='1')
 return n

def authored(events,variant):
 # Retain pitch order/octaves where representable. Normalize unsupported source alterations/durations;
 # these deliberate edits are new exercises, not corrections of the book transcription.
 events=[(str(s),max(2,min(7,int(o))),F(a) if F(a) in (F(-1),F(0),F(1)) else F(0),F(d)) for s,o,a,d in events]
 if len(events)<8:events=(events*math.ceil(8/len(events)))[:8]
 normalized=[]
 for s,o,a,d in events:
  # Deliberate dyadic rhythm normalization; source tuplets not silently copied incorrectly.
  duration=min([F(1,8),F(1,4),F(1,2),F(3,4),F(1),F(3,2)],key=lambda x:abs(x-d))
  normalized.append([s,o,a,duration])
 # Fractional glyphs at independent, deterministic positions in EVERY exercise.
 n=len(normalized);positions=[(variant*3+1)%n,(variant*3+1+n//2)%n]
 if len(set(positions))!=2:positions=[0,n-1]
 for pos,alt in zip(positions,[F(-11,25),F(1,2)]):normalized[pos][2]=alt
 if n>=20:
  for pos,alt in zip([(positions[0]+3)%n,(positions[1]+3)%n],[F(1,2),F(-11,25)]):normalized[pos][2]=alt
 numerator,denominator=[(4,4),(3,4),(6,8),(10,16)][variant%4];capacity=F(numerator*4,denominator)
 root=ET.Element('score-partwise',version='4.0');defaults=child(root,'defaults');scaling=child(defaults,'scaling');child(scaling,'millimeters',7);child(scaling,'tenths',40)
 layout=child(defaults,'page-layout');child(layout,'page-height',900);child(layout,'page-width',max(1800,n*68+300));margins=child(layout,'page-margins',type='both')
 for tag in ('left-margin','right-margin','top-margin','bottom-margin'):child(margins,tag,30)
 pl=child(root,'part-list');sp=child(pl,'score-part',id='P1');child(sp,'part-name','',**{'print-object':'no'});part=child(root,'part',id='P1');measure=None;remaining=F(0);number=0;expected=[]
 def newmeasure():
  nonlocal measure,remaining,number
  number+=1;measure=child(part,'measure',number=number);remaining=capacity
  if number==1:
   attributes=child(measure,'attributes');child(attributes,'divisions',96);child(child(attributes,'key'),'fifths',0);t=child(attributes,'time');child(t,'beats',numerator);child(t,'beat-type',denominator);c=child(attributes,'clef');child(c,'sign','G');child(c,'line',2)
 def pad():
  nonlocal remaining
  while remaining:
   d=next(row[0] for row in DURATIONS if row[0]<=remaining);addnote(measure,('C',4,F(0),d),rest=True);remaining-=d
 newmeasure();i=0
 while i<n:
  if variant%4==3 and i==0:
   # Complete triplet group, including very short notes that earlier Zeus missed.
   d=[F(1,3),F(1,6),F(1,12)][(sum(ord(x[0]) for x in normalized))%3]
   total=d*3
   if remaining<total:pad();newmeasure()
   for k in range(3):
    e=tuple(normalized[i+k][:3])+ (d,);addnote(measure,e,tuplet=k);expected.append(e);remaining-=d
   i+=3;continue
  e=tuple(normalized[i]);duration=e[3]
  if remaining<duration:pad();newmeasure()
  addnote(measure,e);expected.append(e);remaining-=duration;i+=1
 pad();bar=child(measure,'barline',location='right');child(bar,'bar-style','light-heavy')
 return ET.ElementTree(root),expected,dict(planted_positions=positions,meter=f'{numerator}/{denominator}',normalizations='Fractional teacher alterations reset before controlled insertion; unsupported ordinary alterations reset; octaves clamped 2..7; grace/tuplet/dyadic durations normalized; short seeds repeated to 8 notes. Variant3 includes a complete triplet group. All pitched notes have explicit accidentals including natural cancellations.')

def author(limit=None):
 seeds=[];quarantine=[]
 for r in records():
  p=OUT/'source_drafts'/r['id']/'prediction.json'
  if not p.exists():quarantine.append(dict(id=r['id'],reason='prediction pending'));continue
  m=json.loads(p.read_text())
  if m.get('parse_error') or not m.get('events'):quarantine.append(dict(id=r['id'],reason=m.get('parse_error','no events')));continue
  seeds.append(dict(id=r['id'],split=r['split'],source_spread=r['source_spread'],source_page=r['source_page'],raw_sha256=r['raw_sha256'],events=m['events'],kind='new_scan_derived_authored',previous_staff_slot_used=r['previous_staff_slot_used'],seed_path=str(p.relative_to(ROOT)),seed_coverage=m.get('coverage',{'method':'unverified whole-staff teacher prediction','complete':False,'meaning':'EOS reached; musical correctness/completeness not certified'}),seed_checkpoint=m.get('checkpoint')))
 # Preserve ALL 188 previous examples as explicitly revised exercises, without changing legacy references.
 inv=json.loads((OUT/'inventory.json').read_text());raw_by_spread={r['spread']:r for r in inv['raw_files']}
 for release in ['arabic_expansion_v3','arabic_scan_holdout_v1']:
  base=ROOT/'datasets'/release/'paired_dataset';manifest=json.loads((base/'manifest.json').read_text())
  for r in manifest['records']:
   p=base/r['split']/r['id']/'reference.musicxml'
   if not p.exists():p=base/r['split']/(r['id']+'.musicxml')
   assert p.exists(),p
   spread=int(re.search(r'\d+',r.get('source_page',r['id']))[0]);raw=raw_by_spread[spread]
   seeds.append(dict(id='revised_'+r['id'],split=r['split'],source_spread=spread,source_page=r.get('source_page',r['id']),raw_sha256=raw['sha256'],events=reference_events(p),kind='prior_example_revision',seed_path=str(p.relative_to(ROOT)),seed_sha256=sha(p)))
 cases=[]
 for seed in seeds:
  ev=seed.pop('events');windows=[ev[j:j+24] for j in range(0,len(ev),24)]
  for j,window in enumerate(windows):
   # A tiny tail is joined to its preceding window rather than made into a repetition-heavy sample.
   if j and len(window)<8:continue
   if j+1<len(windows) and len(windows[j+1])<8:window=window+windows[j+1]
   for variant in (range(4) if seed['kind']=='new_scan_derived_authored' else [0]):
    ident=f'{seed["id"]}_w{j:02d}_v{variant}';folder=OUT/'authored'/ident;folder.mkdir(parents=True,exist_ok=True)
    tree,expected,edits=authored(window,variant);p=folder/'authored.musicxml'
    if not p.exists():tree.write(p,encoding='utf-8',xml_declaration=True)
    assert reference_events(p)==expected
    record={**seed, 'id':ident,'parent_seed':seed['id'],'window':j,'variant':variant,'edits':edits,'authored_sha256':sha(p),'expected_events':expected,'scope':'New authored synthetic score; not certified source-book transcription'}
    save(folder/'provenance.json',record);cases.append(record)
    if limit and len(cases)>=limit:save(OUT/'prototype_cases.json',dict(records=cases));print('prototype',len(cases));return
 save(OUT/'authored_manifest.json',dict(records=cases,counts=dict(Counter(r['split'] for r in cases)),seed_count=len(seeds),quarantine=quarantine));print('authored',len(cases),'seeds',len(seeds),'quarantine',len(quarantine),flush=True)

def render(prototype=False,workers=3):
 from concurrent.futures import ThreadPoolExecutor
 cases=json.loads((OUT/('prototype_cases.json' if prototype else 'authored_manifest.json')).read_text())['records'];app=ROOT/'smt/tools/musescore/squashfs-root/AppRun';jobs=[]
 for r in cases:
  f=OUT/'authored'/r['id']
  if not (f/'render-1.svg').exists():jobs.append(dict(infile=str(f/'authored.musicxml'),xml=str(f/'rendered.musicxml'),png=str(f/'render.png'),svg=str(f/'render.svg')))
 chunks=[jobs[i:i+80] for i in range(0,len(jobs),80)];jobdir=OUT/'render_jobs';jobdir.mkdir(exist_ok=True)
 def run(item):
  index,jj=item;path=jobdir/f'{"proto" if prototype else "full"}_{index:04d}.json';save(path,[{'in':j['infile'],'out':[j['xml'],j['png'],j['svg']]} for j in jj]);log=path.with_suffix('.log');env=dict(os.environ,QT_QPA_PLATFORM='offscreen',XDG_CONFIG_HOME=f'/tmp/omr-book-v4-render-{index%workers}')
  with log.open('w') as handle:result=subprocess.run([str(app),'-platform','offscreen','-r','150','-j',str(path)],env=env,stdout=handle,stderr=subprocess.STDOUT)
  print('rendered chunk',index,len(jj),'return',result.returncode,flush=True);return result.returncode
 with ThreadPoolExecutor(max_workers=workers) as pool:codes=list(pool.map(run,enumerate(chunks)))
 save(OUT/('prototype_render.json' if prototype else 'render_summary.json'),dict(jobs=len(jobs),chunks=len(chunks),return_codes=codes,renderer_sha256=sha(app)))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['recrop','preprocess','infer','infer-native','author','prototype','render','render-prototype']);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
 if a.phase=='recrop':recrop()
 elif a.phase=='preprocess':preprocess()
 elif a.phase in ('infer','infer-native'):infer(a.phase=='infer-native')
 elif a.phase=='author':author()
 elif a.phase=='prototype':author(12)
 else:render(a.phase=='render-prototype',a.workers)
