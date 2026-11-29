"""Single-image baseline. Saves raw native notation; never repairs predictions."""
import argparse
import json
import sys
import time
from pathlib import Path

_MODEL_CACHE = {}

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('image')
    p.add_argument('--model', default='antoniorv6/smt-grandstaff')
    p.add_argument('--revision', required=True, help='Pinned Hugging Face checkpoint commit')
    p.add_argument('--output', default='predictions')
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--staff-spacing',type=float,default=None,help='Optional inference-only normalization in pixels')
    p.add_argument('--staff-top',type=int,default=57)
    a = p.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).parent/'vendor'))
    import torch
    import numpy as np
    from PIL import Image
    from smt_model import SMTModelForCausalLM
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(model=a.model, revision=a.revision, image=str(Path(a.image).resolve()),
                  status='started', native_format='kern', evaluated=False)
    started = time.time()
    def progress(stage, **extra):
        (out/(Path(a.image).stem+'.progress.json')).write_text(json.dumps(dict(stage=stage,
            elapsed_seconds=time.time()-started,**extra),indent=2),encoding='utf-8')
    try:
        torch.manual_seed(0)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch.set_num_threads(4)
        progress('loading_model')
        key=(a.model,a.revision,device)
        if key not in _MODEL_CACHE:
            model,loading = SMTModelForCausalLM.from_pretrained(a.model, revision=a.revision,output_loading_info=True)
            _MODEL_CACHE[key]=(model,loading)
        model,loading=_MODEL_CACHE[key]
        report['checkpoint_loading']=loading
        if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise RuntimeError('Checkpoint/code mismatch: refusing to evaluate randomly initialized or unused weights')
        model=model.to(device).eval()
        progress('model_loaded')
        image = Image.open(a.image).convert('L')
        if a.staff_spacing:
            ink=(np.array(image)<128).mean(axis=1)
            groups=[]
            for y in np.where(ink>0.8)[0]:
                if not groups or y>groups[-1][-1]+1:groups.append([int(y)])
                else:groups[-1].append(int(y))
            centers=[float(np.mean(g)) for g in groups]
            candidates=[centers[i:i+5] for i in range(len(centers)-4)]
            candidates=[g for g in candidates if min(np.diff(g))>2 and max(np.diff(g))/min(np.diff(g))<1.2]
            if not candidates:raise ValueError('Cannot establish five equally spaced staff lines')
            lines=min(candidates,key=lambda g:np.std(np.diff(g)))
            scale=a.staff_spacing/float(np.median(np.diff(lines)))
            top=a.staff_top-round(lines[0]*scale)
            resized=image.resize((round(image.width*scale),round(image.height*scale)),Image.Resampling.BILINEAR)
            if top<0 or resized.height+top>model.config.maxh:
                raise ValueError('Normalization would crop the score')
            canvas=Image.new('L',(resized.width,model.config.maxh),255)
            canvas.paste(resized,(0,top));image=canvas
            report['preprocessing']=dict(target_staff_spacing=a.staff_spacing,target_staff_top=a.staff_top,
                scale=scale,top_padding=top,canvas_size=list(image.size),rule='match published Western control staff geometry')
        if image.height > model.config.maxh or image.width > model.config.maxw:
            raise ValueError('Image exceeds positional-encoding bounds; define and record resizing before running.')
        tensor = torch.from_numpy(np.array(image, dtype=np.float32)/255.).unsqueeze(0).unsqueeze(0).to(device)
        model.maxlen = min(model.config.maxlen, a.max_tokens+1)
        progress('decoding')
        with torch.inference_mode():
            tokens, _ = model.predict(tensor, convert_to_str=True)
        raw = ''.join(tokens).replace('<b>', '\n').replace('<s>', ' ').replace('<t>', '\t')
        (out/(Path(a.image).stem+'.krn')).write_text(raw, encoding='utf-8')
        (out/(Path(a.image).stem+'.tokens.json')).write_text(json.dumps(tokens), encoding='utf-8')
        report.update(status='prediction_saved', device=device, tokens=len(tokens),
                      possibly_truncated=len(tokens)>=model.maxlen-1,
                      vocabulary_size=len(model.i2w), torch_version=torch.__version__)
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_seconds'] = time.time()-started
        (out/(Path(a.image).stem+'.run.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__ == '__main__':
    main()
