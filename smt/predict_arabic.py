"""Recognize one staff with a trained checkpoint; save exact AR event JSON."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from arabic_encoding import VERSION, decode_tokens
from train_arabic import load_model, normalize_staff


def main():
    p = argparse.ArgumentParser()
    p.add_argument('image', type=Path)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--max-tokens', type=int, default=384)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model, loading = load_model(a.checkpoint, a.device)
    model.eval()
    image, preprocessing = normalize_staff(Image.open(a.image).convert('L'), model.config.maxh)
    if image.width > model.config.maxw:
        raise ValueError('Image exceeds model positional width')
    tensor = torch.from_numpy(np.array(image, dtype=np.float32)/255)[None, None].to(a.device)
    model.maxlen = min(model.config.maxlen, a.max_tokens+1)
    with torch.inference_mode():
        tokens, _ = model.predict(tensor, convert_to_str=True)
    raw = ''.join(tokens).replace('<b>', '\n').replace('<s>', ' ').replace('<t>', '\t')
    (a.output/'prediction.arkrn').write_text(raw)
    (a.output/'tokens.json').write_text(json.dumps(tokens, indent=2)+'\n')
    if len(tokens) >= model.maxlen-1:
        raise ValueError('Decoding limit reached; raw output preserved, no event result accepted')
    events = decode_tokens(tokens, require_header=True)
    result = dict(encoding=VERSION, checkpoint=str(a.checkpoint), image=str(a.image),
                  device=a.device, loading=loading, preprocessing=preprocessing,
                  events=[dict(step=s, octave=o, alteration=str(al), quarter_duration=str(q))
                          for s, o, al, q in events])
    (a.output/'events.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(output=str(a.output), pitched_events=len(events),
                          fractional_events=sum(al.denominator != 1 for _, _, al, _ in events))))


if __name__ == '__main__':
    main()
