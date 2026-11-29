"""Read-only ZIP audit; no assumptions that XML labels are verified."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


def audit(archive):
    rows = []
    pages = defaultdict(set)
    hashes = defaultdict(set)
    with ZipFile(archive) as z:
        metadata = {r['id']: r for r in csv.DictReader(io.StringIO(z.read('staff_dataset/staffs.csv').decode('utf-8-sig')))}
        for name in sorted(z.namelist()):
            if not name.endswith('.musicxml'):
                continue
            path = Path(name)
            split, identifier = path.parent.name, path.stem
            info = metadata.get(identifier, {})
            root = ET.fromstring(z.read(name))
            for el in root.iter():
                el.tag = el.tag.split('}')[-1]
            alterations = Counter()
            symbols = Counter()
            notes = 0
            for note in root.findall('.//note'):
                pitch = note.find('pitch')
                if pitch is not None:
                    notes += 1
                    alterations[str(Fraction(pitch.findtext('alter', '0')))] += 1
                    if note.find('accidental') is not None:
                        symbols[note.findtext('accidental')] += 1
            image = str(path.with_suffix('.png')).replace('\\', '/')
            present = image in z.namelist()
            if present:
                hashes[hashlib.sha256(z.read(image)).hexdigest()].add(split)
            page = info.get('page', identifier.rsplit('_s', 1)[0])
            pages[page].add(split)
            rows.append(dict(id=identifier, split=split, page=page, reference_xml=name,
                image=image, image_present=present, token_present=str(path.with_suffix('.tokens')).replace('\\','/') in z.namelist(),
                notes=notes, alterations=dict(alterations), accidental_symbols=dict(symbols),
                microtonal_notes=sum(v for k,v in alterations.items() if Fraction(k).denominator != 1),
                synthetic_half_sharps=info.get('synthetic_half_sharps'), reference_status='unverified'))
    summary = dict(archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
        examples=len(rows), split_counts=dict(Counter(r['split'] for r in rows)),
        pitched_notes=sum(r['notes'] for r in rows),
        alterations=dict(sum((Counter(r['alterations']) for r in rows), Counter())),
        microtonal_notes=sum(r['microtonal_notes'] for r in rows),
        cross_split_pages={k:sorted(v) for k,v in pages.items() if len(v)>1},
        cross_split_identical_images={k:sorted(v) for k,v in hashes.items() if len(v)>1},
        missing_images=[r['id'] for r in rows if not r['image_present']],
        limitations=['Labels are not visually certified.', 'Page separation does not establish piece separation.',
            'Synthetic rendered scores do not measure original-scan transcription accuracy.',
            'A fractional alteration is a pitch label, not evidence that its glyph was correctly rendered.'])
    return summary, rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive')
    p.add_argument('--output', default='audit')
    args = p.parse_args()
    summary, rows = audit(args.archive)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out/'dataset_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
