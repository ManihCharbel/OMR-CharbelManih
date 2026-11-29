"""Download only Oemer's two ONNX checkpoints; keep provenance and hashes."""
import hashlib
import json
from pathlib import Path
import urllib.request

import oemer


records = []
for prefix, folder in [('1st', 'unet_big'), ('2nd', 'seg_net')]:
    url = f'https://github.com/BreezeWhite/oemer/releases/download/checkpoints/{prefix}_model.onnx'
    target = Path(oemer.MODULE_PATH) / 'checkpoints' / folder / 'model.onnx'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix('.download')
        print(f'Downloading {url}', flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        temporary.replace(target)
    with target.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    records.append(dict(url=url, path=str(target), bytes=target.stat().st_size, sha256=digest))
    print(f'{folder}: {target.stat().st_size} bytes', flush=True)
destination = Path('artifacts/pilot/checkpoints.json')
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(records, indent=2) + '\n')
