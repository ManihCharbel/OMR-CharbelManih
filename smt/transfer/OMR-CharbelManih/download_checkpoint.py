"""Download the exact released checkpoint, without changing model weights."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

MODEL='antoniorv6/smt-grandstaff'
REVISION='2eb5a45c29d63bdf063cd0427175f57675e7da9e'
WEIGHTS_SHA256='495b5831c5a92fc75b6bf607cbe65d8a8432508177e0f76055da750d132c7be0'

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='checkpoints/smt-grandstaff');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for name in ['config.json','model.safetensors']:
        target=out/name
        if name=='model.safetensors' and target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==WEIGHTS_SHA256:
            continue
        temporary=target.with_suffix(target.suffix+'.part')
        urllib.request.urlretrieve(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}',temporary)
        if name=='model.safetensors' and hashlib.sha256(temporary.read_bytes()).hexdigest()!=WEIGHTS_SHA256:
            raise ValueError('Checkpoint checksum failed')
        if name=='config.json':json.loads(temporary.read_text())
        temporary.replace(target)
    print(f'Verified checkpoint: {out}')

if __name__=='__main__':main()
