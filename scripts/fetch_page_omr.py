"""Download the selected public checkpoint with a pinned revision and hashes."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'tobiashornbogen/page-omr-a1-kern'


def main():
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{MODEL}', timeout=120) as response:
        revision = json.load(response)['sha']
    destination = ROOT / '.model-cache/page-omr' / revision
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ['config.yaml', 'tokenizer_kern_bpe_a1.json', 'omr_model.pt']:
        target = destination / name
        endpoint = 'resolve' if name.endswith('.pt') else 'raw'
        url = f'https://huggingface.co/{MODEL}/{endpoint}/{revision}/{name}'
        if not target.exists():
            temporary = target.with_suffix(target.suffix + '.download')
            print(f'Downloading {name} at revision {revision}', flush=True)
            for attempt in range(5):
                result = subprocess.run(['curl', '--http1.1', '--fail', '--location', '--silent', '--show-error',
                                         '--continue-at', '-', '--connect-timeout', '30',
                                         '--max-time', '1800', '--output', str(temporary), url])
                if result.returncode == 0:
                    break
                if attempt == 4:
                    result.check_returncode()
                print(f'Resuming {name} after connection error (attempt {attempt + 2})', flush=True)
                time.sleep(2)
            temporary.replace(target)
        with target.open('rb') as source:
            checksum = hashlib.file_digest(source, 'sha256').hexdigest()
        records.append(dict(file=name, sha256=checksum, bytes=target.stat().st_size, url=url))
        print(f'{name}: {target.stat().st_size:,} bytes', flush=True)
    (destination / 'download_manifest.json').write_text(json.dumps(dict(
        model_id=MODEL, revision=revision, files=records), indent=2) + '\n')
    (ROOT / '.model-cache/page-omr/selected_checkpoint.txt').write_text(str(destination) + '\n')
    print(destination, flush=True)


if __name__ == '__main__':
    main()
