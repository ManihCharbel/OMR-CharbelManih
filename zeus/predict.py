"""Run saved Zeus on a single staff; preserve tokens and disclose partial decode."""
import argparse,subprocess
from pathlib import Path
import numpy as np
import torch
import paths
from model import ZeusTorch
from codec import decode
from metrics import save,sha
from evaluate_notes import reference_events


def main():
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);input_sha=sha(a.image)
    subprocess.run([str(paths.ROOT/'.venv-crnn/bin/python'),str(paths.BASE/'preprocess.py'),'--image',str(a.image.resolve()),'--output',str((a.output/'input.npy').resolve())],check=True)
    torch.set_num_threads(4);checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True);vocab=checkpoint['vocabulary']
    model=ZeusTorch(len(vocab));model.load_state_dict(checkpoint['state_dict'],strict=True);model.to(a.device).eval()
    x=torch.from_numpy(np.load(a.output/'input.npy')).permute(2,0,1)[None].to(a.device)
    with torch.inference_mode():ids,eos=model.generate(model.encode(x))
    tokens=[vocab[i] for i in ids];(a.output/'prediction.lmx').write_text(' '.join(tokens)+'\n')
    meta=dict(model='Zeus solo26',input=str(a.image),input_sha256=input_sha,checkpoint=str(a.checkpoint),checkpoint_sha256=sha(a.checkpoint),device=a.device,tokens=tokens,eos=eos,status='Unverified model prediction; not a new reference label',recovery=checkpoint.get('recover_conflicts',False))
    try:
        if not eos:raise ValueError('Fixed generation cap reached without EOS')
        tree,warnings=decode(tokens,'slash-flat' in vocab or any(t.startswith('alter:') for t in vocab),recover_conflicts=meta['recovery'])
        output=a.output/'prediction.musicxml';tree.write(output,encoding='utf-8',xml_declaration=True)
        meta['decoder_warnings']=warnings;meta['events']=reference_events(output)
        meta['scope']='Exact semantic pitch/duration output; notation, glyph consistency, measure timing and omissions are not certified.'
    except Exception as exc:meta['parse_error']=str(exc)
    assert sha(a.image)==input_sha
    save(a.output/'prediction.json',meta)
    print(str(a.output/'prediction.json'))


if __name__=='__main__':main()
