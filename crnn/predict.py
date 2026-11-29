"""Independent CRNN staff-image -> semantic tokens -> exact event MusicXML."""
import argparse,subprocess,time
from pathlib import Path
import numpy as np
import torch
from model import CRNN,greedy
from metrics import save,sha
from events import decode
from musicxml import export


def main():
 p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);began=time.monotonic();torch.set_num_threads(4)
 ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True);model=CRNN(ckpt['height'],len(ckpt['vocabulary']));model.load_state_dict(ckpt['state_dict'],strict=True);model.to(a.device).eval()
 base=Path(__file__).resolve().parent;runtime=base.parent/'.venv-crnn/bin/python'
 subprocess.run([str(runtime),str(base/'preprocess_image.py'),'--image',str(a.image),'--output',str(a.output/'input.npy'),'--height',str(ckpt['height'])],check=True)
 array=np.load(a.output/'input.npy')
 with torch.inference_mode():tokens=greedy(model(torch.from_numpy(array)[None,None].to(a.device)),ckpt['vocabulary'],ckpt['blank'])
 save(a.output/'tokens.json',tokens);(a.output/'prediction.semantic').write_text('\t'.join(tokens)+'\n')
 result=dict(input=str(a.image),input_sha256=sha(a.image),checkpoint=str(a.checkpoint),checkpoint_sha256=sha(a.checkpoint),device=a.device,events=decode(tokens),unverified=True)
 try:result['musicxml']=export(tokens,a.output/'prediction.musicxml')
 except Exception as exc:result['musicxml_export_error']=str(exc)
 result['elapsed_seconds']=time.monotonic()-began;save(a.output/'prediction.json',result);print(a.output/'prediction.json')

if __name__=='__main__':main()
