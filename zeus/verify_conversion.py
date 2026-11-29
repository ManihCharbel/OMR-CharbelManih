"""Require exact native decoded sequences and close features/logits before training."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import paths
from model import convert
from metrics import save,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    native=paths.BASE/'runs/native_baseline_001'
    vocab=json.loads((native/'vocabulary.json').read_text())
    model=convert(native/'native_variables.npz',json.loads((native/'native_layers.json').read_text()),len(vocab)).to(a.device)
    checked=[]
    for name,cohort,split in [('main_validation','main','validation'),('main_test','main','test'),('source_synthetic_test','source_synthetic','test')]:
        for p in sorted((native/name).glob('*.json')):
            if p.name=='summary.json':continue
            ref=json.loads(p.read_text());ident=p.stem
            array=np.load(paths.ROOT/'datasets/zeus_native_preprocessing_v1'/cohort/split/(ident+'.npy'))
            x=torch.from_numpy(array).permute(2,0,1)[None].to(a.device)
            with torch.inference_mode():
                encoded=model.encode(x);ids,eos=model.generate(encoded)
                assert eos and [vocab[i] for i in ids]==ref['tokens'],('Native token mismatch',ident)
                true=np.load(native/cohort/split/(ident+'.encoded.npy'))
                enc_err=float(np.max(np.abs(true-encoded.cpu().numpy())))
                truth=np.load(native/cohort/split/(ident+'.logits.npy'))
                inputs=torch.tensor([[0]+ids[:min(len(ids),12)-1]],device=a.device)
                logits=model.teacher(encoded,inputs).cpu().numpy()
                logit_err=float(np.max(np.abs(truth-logits)))
                assert enc_err<.002 and logit_err<.003,(ident,enc_err,logit_err)
            checked.append(dict(id=ident,cohort=cohort,split=split,exact_tokens=True,max_encoder_error=enc_err,max_logit_error=logit_err))
    destination=paths.BASE/'checkpoints/pretrained_torch.pt'
    torch.save(dict(state_dict=model.cpu().state_dict(),vocabulary=vocab,height=96,bos_eos=0),destination)
    save(paths.BASE/'runs/conversion_verification.json',dict(status='passed',cases=checked,checkpoint_sha256=sha(destination),device=a.device,torch=torch.__version__,native_metadata_sha256=sha(native/'metadata.json')))
    print('Verified exact native tokens for',len(checked),'cases; max logit error',max(x['max_logit_error'] for x in checked))


if __name__=='__main__':main()
