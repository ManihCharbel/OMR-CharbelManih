"""Recover the checksum-pinned handoff without overwriting existing projects."""
import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

EXPECTED = '79ab07965c00d99c8c78f717d92aa956a88b9936941184a9ece272bdd1505abb'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pdf', type=Path)
    a = p.parse_args()
    root = Path(__file__).parent
    archive = root/'OMR_Lab_Transfer_Package.zip'
    destination = root/'transfer'
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    if not archive.exists():
        subprocess.run(['pdfdetach', '-save', '1', '-o', str(archive), str(a.pdf)], check=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError('Embedded archive checksum mismatch')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (destination/name).resolve().is_relative_to(destination.resolve()):
                raise ValueError(f'Unsafe member: {name}')
        z.extractall(destination)
    print(f'Verified and extracted {len(z.namelist())} files to {destination}')


if __name__ == '__main__':
    main()
