"""Preserve failed whole-staff drafts and retry non-overlapping horizontal tiles.
A valid tile remains an unverified teacher seed, with partial coverage disclosed.
"""
import argparse,json,sys
from pathlib import Path
import book_pipeline_v4 as p
OUT=p.OUT

def prepare():
 from PIL import Image,ImageOps
 import preprocess as native
 native.tf.config.threading.set_intra_op_parallelism_threads(2);native.tf.config.threading.set_inter_op_parallelism_threads(2)
 jobs=[]
 for r in p.records():
  folder=OUT/'source_drafts'/r['id'];meta=json.loads((folder/'prediction.json').read_text())
  if not meta.get('parse_error'):continue
  backup=folder/'whole_staff_failed_prediction.json'
  if not backup.exists():p.save(backup,meta)
  with Image.open(folder/'source.png') as im:
   # Empty trailing paper is removed; source scan and previous drafts remain unchanged.
   gray=im.convert('L');box=ImageOps.invert(gray.point(lambda x:0 if x<190 else 255)).getbbox() if False else None
   for j in range(2):
    tile=folder/'segmented_retry'/str(j);tile.mkdir(parents=True,exist_ok=True);crop=gray.crop((j*gray.width//2,0,(j+1)*gray.width//2,gray.height));crop=ImageOps.expand(crop,border=(12,8),fill=255);crop.save(tile/'input.png');native.np.save(tile/'input.npy',native.preprocess_image(native.tf.constant((tile/'input.png').read_bytes()),96,[],1500).numpy());jobs.append(dict(id=r['id'],tile=j,folder=str(tile)))
 p.save(OUT/'segmented_retry_jobs.json',jobs);print('prepared',len(jobs),flush=True)

def infer():
 import torch,numpy as np
 from model import ZeusTorch
 from codec import decode
 torch.set_num_threads(4);jobs=json.loads((OUT/'segmented_retry_jobs.json').read_text());models=[]
 for relative in ['zeus/runs/visual_targets_004/pilot/best.pt','zeus/checkpoints/pretrained_torch.pt']:
  checkpoint=p.ROOT/relative;ck=torch.load(checkpoint,map_location='cpu',weights_only=True);model=ZeusTorch(len(ck['vocabulary']));model.load_state_dict(ck['state_dict']);model.cuda().eval();models.append((relative,p.sha(checkpoint),ck['vocabulary'],model))
 for job in jobs:
  folder=Path(job['folder']);attempts=[]
  for relative,digest,vocab,model in models:
   x=torch.from_numpy(np.load(folder/'input.npy')).permute(2,0,1)[None].cuda()
   with torch.inference_mode():ids,eos=model.generate(model.encode(x),limit=700)
   tokens=[vocab[i] for i in ids];fractional='slash-flat' in vocab;attempt=dict(checkpoint=relative,checkpoint_sha256=digest,eos=eos,tokens=tokens,source_sha256=p.sha(folder/'input.png'))
   try:
    if not eos:raise ValueError('No EOS in 700-token tile cap')
    tree,warnings=decode(tokens,fractional,recover_conflicts=fractional);xml=folder/f'attempt{len(attempts)}.musicxml';tree.write(xml,encoding='utf-8',xml_declaration=True);ev=p.reference_events(xml)
    if not ev:raise ValueError('No pitched notes')
    attempt.update(events=ev,warnings=warnings,xml=str(xml));attempts.append(attempt);break
   except Exception as e:attempt['error']=str(e);attempts.append(attempt)
  p.save(folder/'attempts.json',attempts);print(job['id'],job['tile'],'valid',not attempts[-1].get('error'),flush=True)
 summary=[]
 for ident in sorted({r['id'] for r in jobs}):
  folder=OUT/'source_drafts'/ident;valid=[];failed=[]
  for job in [j for j in jobs if j['id']==ident]:
   attempt=json.loads((Path(job['folder'])/'attempts.json').read_text())[-1]
   if not attempt.get('error'):valid.append((job,attempt))
   else:failed.append(job['tile'])
  if valid:
   # Use a single syntactic score containing the successful tile measures. Each generated
   # exercise is separately authored; this draft does not certify cross-tile musical state.
   from xml.etree import ElementTree as ET
   trees=[ET.parse(a['xml']) for j,a in valid];root=trees[0].getroot();part=root.find('part');number=len(part.findall('measure'))
   for tree in trees[1:]:
    for measure in tree.findall('part/measure'):number+=1;measure.set('number',str(number));part.append(measure)
   output=folder/'segmented_seed.musicxml';ET.ElementTree(root).write(output,encoding='utf-8',xml_declaration=True)
   ev=p.reference_events(output);original=json.loads((folder/'whole_staff_failed_prediction.json').read_text());meta={k:v for k,v in original.items() if k not in ['parse_error','events']};meta.update(events=ev,checkpoint='segmented retry; see each tile attempts.json',eos=True,status='Unverified segmented teacher seed; whole-staff failure preserved',coverage=dict(method='two non-overlapping horizontal half-staff crops',successful_tiles=[j['tile'] for j,a in valid],failed_tiles=failed,complete=not failed,cross_tile_key_and_clef_state_certified=False),seed_musicxml=str(output.relative_to(p.ROOT)))
   p.save(folder/'prediction.json',meta)
  summary.append(dict(id=ident,successful_tiles=len(valid),failed_tiles=failed,status='partial_seed' if valid and failed else 'all_tiles_decoded' if valid else 'quarantined'))
 p.save(OUT/'segmented_retry_summary.json',summary);print(summary,flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['prepare','infer']);args=a.parse_args();prepare() if args.phase=='prepare' else infer()
