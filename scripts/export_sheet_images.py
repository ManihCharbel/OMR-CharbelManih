"""Render a browsable export from source-derived XMLs that passed supported checks."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw
from build_synthetic_dataset import ROOT, build_example, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/rebuilt_from_scans/v1')
    parser.add_argument('--output', type=Path, default=ROOT/'data/generated_sheets/v1')
    args = parser.parse_args()
    rows = json.loads((args.dataset/'examples_index.json').read_text())
    eligible = [r for r in rows if r.get('pair_status')=='supported_checks_passed'
                and r['validation_status']=='passed' and r['subset']=='scan_derived']
    if not eligible:
        parser.error('No source-derived examples passed the supported checks')
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for row in eligible:
        source = args.dataset/row['reference_xml_path']
        if sha(source) != row['reference_xml_sha256']:
            raise ValueError(f'XML changed since source validation: {source}')
        provenance = dict(row['provenance'], parent_dataset=str(args.dataset.relative_to(ROOT)),
                          parent_example_id=row['example_id'], parent_reference_xml_sha256=sha(source))
        record = build_example(args.output, row['example_id'], ET.parse(source).getroot(), provenance, 'scan_derived')
        if record['validation_status'] != 'passed':
            raise ValueError(f"Export did not pass supported checks: {row['example_id']}")
        record.update(source_page_id=row['source_page_id'],
                      reference_xml_byte_identical_to_parent=sha(source)==record['reference_xml_sha256'],
                      original_scan_transcription_status='unverified',
                      optical_fidelity_status='supported_checks_passed_not_100_percent_certified')
        save(args.output/'examples'/record['example_id']/'example.json', record)
        records.append(record)
        print(record['example_id'], 'rendered and checked', flush=True)
    save(args.output/'examples_index.json', records)
    with (args.output/'manifest.jsonl').open('w') as f:
        for record in records:
            for page, path in enumerate(record['image_paths'],1):
                f.write(json.dumps(dict(record, page_number=page, image_path=path,
                                       page_group_id=record['example_id'], page_group_size=record['page_count']))+'\n')
    save(args.output/'export_metadata.json', dict(created_at=datetime.now(timezone.utc).isoformat(),
         renderer='verovio', rasterizer='cairosvg', source_dataset=str(args.dataset.relative_to(ROOT)),
         examples=len(records), images=sum(r['page_count'] for r in records),
         pitched_notes=sum(r['pitched_notes'] for r in records),
         fractional_notes=sum(r['fractional_notes'] for r in records),
         source_examples_omitted=len(rows)-len(records), authored_examples=0,
         reference_scope='The XML defines each generated sheet; transcription of original scan remains unverified.',
         status='Supported checks passed; pending full notation review and Arabic-microtone coverage.'))
    board = Image.new('RGB', (450*len(records), 650), 'white')
    draw = ImageDraw.Draw(board)
    for i, row in enumerate(records):
        draw.text((i*450+10, 5), row['example_id'], fill='black')
        with Image.open(args.output/row['image_paths'][0]) as source:
            image=source.convert('RGB')
            image.thumbnail((430,610))
            board.paste(image,(i*450+10,30))
    board.save(args.output/'contact_sheet.jpg')
    print(f'Exported {len(records)} checked examples to {args.output}', flush=True)


if __name__ == '__main__':
    main()
