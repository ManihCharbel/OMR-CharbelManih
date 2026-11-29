"""Prepare a traceable crop and record one Oemer inference attempt (not accuracy)."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.dataset.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    inventory = []
    for path in files:
        with Image.open(path) as image:
            inventory.append(dict(path=str(path.resolve()), width=image.width,
                                  height=image.height, bytes=path.stat().st_size))
    save(args.output / 'inventory.json', inventory)
    source = args.dataset / 'the-collection-of-classical-music-in-the-arab-world-00012.png'
    with Image.open(source) as image:
        # A fixed left-hand page crop; do not infer piece identity from filenames.
        box = (0, 0, image.width // 2, image.height)
        crop = ImageOps.exif_transpose(image).convert('RGB').crop(box)
        crop.thumbnail((1800, 2600), Image.Resampling.LANCZOS)
        target = args.output / 'pilot_left_page.png'
        crop.save(target)
    with source.open('rb') as stream:
        source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    save(args.output / 'manifest.json', [{
        'example_id': 'pilot_00012_left', 'source_image': str(source.resolve()),
        'source_sha256': source_hash,
        'crop_box_pixels': box, 'image_path': str(target.resolve()),
        'source_score_id': None, 'split': 'unassigned', 'condition': 'scan_crop',
        'reference_xml_path': None, 'annotation_status': 'unverified',
        'note': 'Pilot only: piece boundaries, crop and accidentals require review.'
    }])
    print(target)


def run(args):
    manifest = json.loads((args.output / 'manifest.json').read_text())
    record = manifest[0]
    # Unique directory prevents a stale prediction being mistaken for this run.
    directory = args.output / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(parents=True)
    command = [str(Path(sys.executable).parent / 'oemer'), record['image_path'], '-o', str(directory.resolve())]
    result = dict(example_id=record['example_id'], command=command,
                  started_at=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), source_commit=args.source_commit,
                  packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
                  status='running', accuracy=None, reference_xml_path=None)
    save(directory / 'run_metadata.json', result)
    started = time.monotonic()
    with (directory / 'inference.log').open('w') as log:
        try:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            result['exit_code'] = completed.returncode
            result['status'] = 'inference_failed' if completed.returncode else 'no_output'
        except subprocess.TimeoutExpired:
            result['status'] = 'timeout'
        except OSError as error:
            result['status'] = 'launch_failed'
            result['error'] = str(error)
    result['elapsed_seconds'] = time.monotonic() - started
    result['outputs'] = []
    for path in sorted(directory.glob('*.musicxml')):
        try:
            root = ET.parse(path).getroot()
            notes = [n for n in root.findall('.//note') if n.find('pitch') is not None]
            result['outputs'].append(dict(path=str(path.resolve()), pitched_notes=len(notes),
                alterations=sorted({n.findtext('pitch/alter', '0') for n in notes})))
            if result.get('exit_code') == 0:
                result['status'] = 'predicted_unverified' if notes else 'empty_prediction'
        except ET.ParseError as error:
            result['status'] = 'invalid_prediction'
            result['error'] = str(error)
    save(directory / 'run_metadata.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'packages'}, indent=2))
    return 0 if result['status'] == 'predicted_unverified' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--dataset', type=Path, default=Path(__file__).resolve().parents[1] / 'data' / 'original')
    parser.add_argument('--output', type=Path, default=Path('artifacts/pilot'))
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--source-commit', default='dbe2a933d630d0f74805d717960eb259473f5978')
    args = parser.parse_args()
    return prepare(args) if args.action == 'prepare' else run(args)


if __name__ == '__main__':
    sys.exit(main())
