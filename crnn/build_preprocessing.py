"""Build a versioned native-CRNN image view; this does not add labelled pairs."""
import argparse,json,hashlib
from pathlib import Path
import cv2
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);m=json.loads((a.dataset/'manifest.json').read_text());records=[];cv2.setNumThreads(2)
 for r in m['records']:
  path=a.dataset/r['split']/(r['id']+'.png');assert sha(path)==r['image_sha256']
  image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE);width=int(128*image.shape[1]/image.shape[0]);array=((255.-cv2.resize(image,(width,128)))/255.).astype(np.float32)
  dest=a.output/r['split'];dest.mkdir(exist_ok=True);out=dest/(r['id']+'.npy');np.save(out,array)
  records.append(dict(id=r['id'],split=r['split'],image=str(path),image_sha256=sha(path),preprocessed_sha256=sha(out),shape=list(array.shape)))
 (a.output/'manifest.json').write_text(json.dumps(dict(records=records,height=128,width_reduction=16,dataset_manifest_sha256=sha(a.dataset/'manifest.json'),preprocessing='native author OpenCV resize and inversion; derived image views, not new labels'),indent=2)+'\n')
 print('Preprocessed',len(records),'images')
