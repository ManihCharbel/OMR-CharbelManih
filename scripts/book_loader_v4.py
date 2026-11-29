"""Minimal verified dataset loader; training cannot open test without explicit opt-in."""
import json,argparse
from pathlib import Path
import numpy as np
import book_pipeline_v4 as p

class BookDataset:
 def __init__(self,split='train',allow_test=False):
  if split not in ['train','validation','test']:raise ValueError('Unknown split')
  if split=='test' and not allow_test:raise ValueError('Test split is locked during training/selection; pass allow_test=True only for final evaluation.')
  base=p.OUT;manifest=base/'paired_dataset/manifest.json';audit=json.loads((base/'strict_leakage_audit.json').read_text());assert audit['passed'] and audit['manifest_sha256']==p.sha(manifest)
  self.vocabulary=json.loads((base/'training_export/vocabulary.json').read_text());assert self.vocabulary['source_manifest_sha256']==p.sha(manifest)
  summary=json.loads((base/'training_export/export_summary.json').read_text());assert summary['vocabulary_sha256']==p.sha(base/'training_export/vocabulary.json')
  self.records=[json.loads(l) for l in (base/'training_export'/(split+'.jsonl')).read_text().splitlines()];self.split=split
  assert all(r['split']==split for r in self.records)
 def __len__(self):return len(self.records)
 def __getitem__(self,index):
  r=self.records[index];array=np.load(p.OUT/r['cache']);assert array.ndim==3 and array.shape[0]==96 and array.shape[2]==1
  # White=1, tensor layout [1,96,width], unpadded variable width. Targets end with EOS=0.
  return dict(image=array.transpose(2,0,1).copy(),target=np.array(r['ids'],dtype=np.int64),id=r['id'],source_family=r['source_family'],reference=str(p.OUT/r['reference']))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--split',default='train',choices=['train','validation','test']);a.add_argument('--allow-test',action='store_true');args=a.parse_args();dataset=BookDataset(args.split,args.allow_test);item=dataset[0];print(json.dumps(dict(split=args.split,count=len(dataset),vocabulary_size=len(dataset.vocabulary['tokens']),example=item['id'],image_shape=list(item['image'].shape),target_tokens=len(item['target']))))
