"""Read-only source inventory and byte-for-byte transfer verification."""
import hashlib
import json
import zipfile
from pathlib import Path
from PIL import Image


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(__file__).parent
    with zipfile.ZipFile(root/'OMR_Lab_Transfer_Package.zip') as archive:
        mismatches = [n for n in archive.namelist()
                      if hashlib.sha256(archive.read(n)).hexdigest() != sha(root/'transfer'/n)]
    if mismatches:
        raise ValueError(mismatches)
    raw = Path('/home/charbelmanih/Documents/Dataset')
    rows = []
    for path in sorted(raw.rglob('*')):
        if not path.is_file():
            continue
        row = dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path),
                   annotation_state='unreviewed raw source; not a training label',
                   piece_identity=None, split=None)
        if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'):
            with Image.open(path) as im:
                row.update(width=im.width, height=im.height, mode=im.mode)
        rows.append(row)
    result = dict(archive_sha256=sha(root/'OMR_Lab_Transfer_Package.zip'),
                  transfer_files_verified=len(archive.namelist()), transfer_mismatches=mismatches,
                  raw_source_root=str(raw), raw_file_count=len(rows), raw_files=rows)
    (root/'runs').mkdir(exist_ok=True)
    (root/'runs/source_inventory.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'raw_files'}))


if __name__ == '__main__':
    main()
