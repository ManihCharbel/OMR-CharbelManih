"""Export ready corpus targets with a vocabulary fitted ONLY on training labels.
Cache mode uses the exact native Zeus preprocessor; files remain outside model folders.
"""
import argparse,json,sys,hashlib
from pathlib import Path
from collections import Counter
import book_pipeline_v4 as p
OUT=p.OUT;EXPORT=OUT/'training_export'

def targets():
 from codec import encode
 manifest=json.loads((OUT/'paired_dataset/manifest.json').read_text());audit=json.loads((OUT/'strict_leakage_audit.json').read_text());assert audit['passed'] and audit['manifest_sha256']==p.sha(OUT/'paired_dataset/manifest.json')
 rows={s:[] for s in ['train','validation','test']};train_tokens=set()
 for r in manifest['records']:
  xml=OUT/r['reference'];png=OUT/r['image'];assert p.sha(xml)==r['reference_sha256'] and p.sha(png)==r['image_sha256'];tokens,warnings=encode(xml);tokens=[t for t in tokens if not t.startswith('alter:')]
  if r['split']=='train':train_tokens.update(tokens)
  rows[r['split']].append(dict(id=r['id'],split=r['split'],image=str(png.relative_to(OUT)),reference=str(xml.relative_to(OUT)),image_sha256=r['image_sha256'],reference_sha256=r['reference_sha256'],tokens=tokens,source_family=r['source_family'],source_spread=r['source_spread'],notes=r['notes'],microtones=r['microtones'],cache=str((EXPORT/'native_preprocessing'/r['split']/(r['id']+'.npy')).relative_to(OUT)),encoder_warnings=warnings))
 # No held-out label contributes even one token. Zero is a fixed EOS/BOS convention,
 # not learned from test; unknown held-out tokens are disclosed and use reserved id1.
 vocab=['<BOS_EOS>','<UNK>']+sorted(train_tokens);lookup={t:i for i,t in enumerate(vocab)};unknown={}
 for split,rr in rows.items():
  misses=Counter()
  for row in rr:
   misses.update(t for t in row['tokens'] if t not in lookup);row['ids']=[lookup.get(t,1) for t in row['tokens']]+[0]
  unknown[split]=dict(misses);path=EXPORT/(split+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(r)+'\n' for r in rr))
 p.save(EXPORT/'vocabulary.json',dict(tokens=vocab,bos_eos=0,unknown=1,fitted_on='train only',training_manifest_sha256=p.sha(EXPORT/'train.jsonl'),source_manifest_sha256=p.sha(OUT/'paired_dataset/manifest.json')))
 p.save(EXPORT/'export_summary.json',dict(counts={s:len(r) for s,r in rows.items()},vocabulary_size=len(vocab),heldout_unknown_tokens=unknown,source_manifest_sha256=p.sha(OUT/'paired_dataset/manifest.json'),vocabulary_sha256=p.sha(EXPORT/'vocabulary.json'),policy='Training vocabulary fit on train only. Validation and test use this frozen mapping. Test JSONL is for separate final evaluation only; never checkpoint selection.',target_format='Visual LMX with explicit accidentals and exact tuplets; numerical MusicXML reference retained. A newly configured output head is needed; token IDs differ from old checkpoints.'))
 print('TARGETS',len(vocab),{s:len(r) for s,r in rows.items()},'unknown',unknown,flush=True)

def cache():
 import preprocess as native
 native.tf.config.threading.set_intra_op_parallelism_threads(2);native.tf.config.threading.set_inter_op_parallelism_threads(2);results=[]
 for split in ['train','validation','test']:
  rows=[json.loads(l) for l in (EXPORT/(split+'.jsonl')).read_text().splitlines()]
  for i,r in enumerate(rows):
   path=OUT/r['cache'];path.parent.mkdir(parents=True,exist_ok=True)
   if not path.exists():native.np.save(path,native.preprocess_image(native.tf.constant((OUT/r['image']).read_bytes()),96,[],1500).numpy())
   x=native.np.load(path);assert x.shape[0]==96 and x.shape[2]==1 and x.shape[1]<=1500 and native.np.isfinite(x).all() and x.min()>=-1e-6 and x.max()<=1+1e-6
   results.append(dict(id=r['id'],split=split,source_image_sha256=r['image_sha256'],cache=str(path.relative_to(OUT)),cache_sha256=p.sha(path),shape=list(x.shape)))
   if i%200==0:print('cache',split,i,flush=True)
 p.save(EXPORT/'preprocessing_manifest.json',dict(records=results,count=len(results),source_manifest_sha256=p.sha(OUT/'paired_dataset/manifest.json'),transform='Exact native Zeus TF preprocessing, height96, width<=1500, antialias, white=1; no augmentation or fitted global statistics'))
 print('CACHED',len(results),flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['targets','cache']);args=a.parse_args();targets() if args.phase=='targets' else cache()
