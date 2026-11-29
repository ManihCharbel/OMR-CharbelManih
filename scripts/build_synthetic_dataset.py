"""Build linked MusicXML/PNG examples from model-defined seed scores."""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cairosvg
import verovio
from PIL import Image, ImageChops
from score_integrity import xml_events, check_render
from microtonal_references import exercises

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def excerpts(root, size):
    measures = root.find('part').findall('measure')
    start = 0
    while start < len(measures):
        end = min(start + size, len(measures))
        # Extend across tied notes instead of cutting a tie at an excerpt edge.
        while True:
            balance = sum(1 if t.get('type') == 'start' else -1 for m in measures[start:end] for t in m.findall('note/tie'))
            if balance == 0:
                break
            if end == len(measures):
                raise ValueError('Unbalanced ties in seed score')
            end += 1
        excerpt = copy.deepcopy(root)
        part = excerpt.find('part')
        for measure in list(part):
            part.remove(measure)
        for measure in measures[start:end]:
            part.append(copy.deepcopy(measure))
        # Carry current musical context into the first excerpt measure.
        context = {}
        for measure in measures[:start]:
            attributes = measure.find('attributes')
            if attributes is not None:
                for child in attributes:
                    context[(child.tag, child.get('number'))] = copy.deepcopy(child)
        first = part.find('measure')
        attributes = first.find('attributes')
        if attributes is None:
            attributes = ET.Element('attributes')
            first.insert(0, attributes)
        present = {(x.tag, x.get('number')) for x in attributes}
        for key, child in context.items():
            if key not in present:
                attributes.append(child)
        # MusicXML attribute child order is significant.
        order = ['divisions', 'key', 'time', 'staves', 'part-symbol', 'instruments', 'clef', 'staff-details', 'transpose', 'directive', 'measure-style']
        attributes[:] = sorted(attributes, key=lambda x: order.index(x.tag) if x.tag in order else 99)
        yield f'm{start:03}_{end-1:03}', excerpt, [start, end - 1]
        start = end


def build_example(output, ident, root, provenance, subset, measure_range=None):
    directory = output / 'examples' / ident
    directory.mkdir(parents=True)
    xml = directory / 'reference.musicxml'
    ET.indent(root)
    ET.ElementTree(root).write(xml, encoding='utf-8', xml_declaration=True)
    before = sha(xml)
    tk = verovio.toolkit()
    options = dict(pageWidth=2100, pageHeight=2970, scale=40, xmlIdSeed=1,
                   header='none', footer='none', adjustPageHeight=True)
    tk.setOptions(options)
    if not tk.loadFile(str(xml.resolve())) or not tk.getPageCount():
        raise ValueError('Renderer rejected reference MusicXML')
    mei = tk.getMEI()
    (directory / 'renderer_import.mei').write_text(mei)
    svgs = []
    images = []
    image_crops = []
    for page in range(1, tk.getPageCount() + 1):
        svg = tk.renderToSVG(page)
        svgs.append(svg)
        stem = directory / f'page_{page:03}'
        stem.with_suffix('.svg').write_text(svg)
        png = stem.with_suffix('.png')
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(png), scale=3, background_color='white')
        # Remove empty paper without changing aspect ratio or cutting notation.
        with Image.open(png) as source:
            source = source.convert('RGB')
            bbox = ImageChops.difference(source, Image.new('RGB', source.size, 'white')).getbbox()
            if bbox is None:
                raise ValueError('Renderer produced a blank page')
            padded = (max(0, bbox[0]-32), max(0, bbox[1]-32),
                      min(source.width, bbox[2]+32), min(source.height, bbox[3]+32))
            image_crops.append(dict(full_size=list(source.size), crop_box=list(padded), margin_pixels=32))
            source.crop(padded).save(png)
        images.append(png)
    validation, notes = check_render(root, mei, svgs)
    validation['reference_unchanged_during_render'] = sha(xml) == before
    counts = Counter(e['alteration'] for e in notes)
    if subset == 'synthetic_microtonal':
        coverage = validation['fractional_notes'] / len(notes)
        validation['coverage_gate'] = dict(minimum_fraction=0.25, actual_fraction=coverage,
                                         half_flat_notes=counts['-1/2'], half_sharp_notes=counts['1/2'])
        if coverage < 0.25 or not counts['-1/2'] or not counts['1/2']:
            validation['status'] = 'failed'
    save(directory / 'validation.json', validation)
    save(directory / 'reference_notes.json', notes)
    record = dict(example_id=ident, subset=subset, derivation_group=provenance['derivation_group'],
                  source_score_id=None, split='unassigned', condition='clean',
                  reference_xml_path=str(xml.relative_to(output)), reference_xml_sha256=before,
                  reference_kind='generated_score_definition', scan_transcription_status='unverified' if subset == 'scan_derived' else 'not_applicable_authored',
                  evaluation_unit='complete_score_page_group', page_count=len(images),
                  image_paths=[str(p.relative_to(output)) for p in images],
                  renderer='verovio', renderer_version=tk.getVersion(), renderer_options=options,
                  rasterizer='cairosvg', rasterizer_version=importlib.metadata.version('cairosvg'), raster_scale=3,
                  image_crops=image_crops, alteration_counts=dict(counts),
                  pitched_notes=len(notes), fractional_notes=validation['fractional_notes'],
                  validation_status=validation['status'], visual_review_status='pending',
                  validation_path=str((directory/'validation.json').relative_to(output)),
                  provenance=provenance, source_measure_index_range=measure_range)
    save(directory / 'example.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/synthetic_dataset/v1')
    parser.add_argument('--seed-runs', nargs='+', type=Path, default=[ROOT/'data/page_omr/run_001', ROOT/'data/page_omr/seed_063_left', ROOT/'data/page_omr/seed_078_right'])
    parser.add_argument('--measures-per-excerpt', type=int, default=4)
    args = parser.parse_args()
    if args.measures_per_excerpt < 1:
        parser.error('--measures-per-excerpt must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    records, failures = [], []
    for run in args.seed_runs:
        try:
            meta = json.loads((run/'run_metadata.json').read_text())
            if meta['status'] != 'predicted_unverified' or meta.get('generation_limit_reached'):
                raise ValueError('Seed prediction failed, empty or truncated')
            source = run/'prediction_repaired.musicxml'
            root = ET.parse(source).getroot()
            xml_events(root)  # Reject unsupported seed structures explicitly.
            group = 'seed_' + run.name
            provenance = dict(derivation_group=group, seed_xml_path=str(source.relative_to(ROOT)),
                              seed_xml_sha256=sha(source), seed_model=meta['model'],
                              seed_checkpoint=meta['checkpoint_snapshot'], source_image=meta['input_path'],
                              crop_provenance=meta.get('crop_provenance'),
                              note='Predicted score defines new synthetic music; original scan transcription is unverified. This does not measure accuracy on the scan.')
            variants = [('full', root, None), *excerpts(root, args.measures_per_excerpt)]
            for suffix, score, span in variants:
                ident = f'{group}_{suffix}'
                try:
                    record = build_example(args.output, ident, score, provenance, 'scan_derived', span)
                    records.append(record)
                    print(ident, record['validation_status'], record['pitched_notes'], flush=True)
                except Exception as error:
                    failures.append(dict(example_id=ident, error=str(error)))
        except Exception as error:
            failures.append(dict(seed_run=str(run), error=str(error)))
    try:
        source = ROOT/'examples/accidental_probe.musicxml'
        records.append(build_example(args.output, 'control_accidentals', ET.parse(source).getroot(),
            dict(derivation_group='authored_accidental_probe', source_xml=str(source.relative_to(ROOT)), source_sha256=sha(source),
                 note='Authored diagnostic control, not an Arabic scan transcription. Equal quarter-tone convention: -0.5 and +0.5.'), 'authored_control'))
    except Exception as error:
        failures.append(dict(example_id='control_accidentals', error=str(error)))
    for ident, score in exercises():
        try:
            records.append(build_example(args.output, ident, score,
                dict(derivation_group='authored_microtonal_exercises',
                     source_generator='scripts/microtonal_references.py',
                     generator_sha256=sha(ROOT/'scripts/microtonal_references.py'),
                     tuning='Equal quarter-tone test convention; -0.5/+0.5 semitones.',
                     note='Authored notation stress test, not a scan transcription or verified maqam composition. '
                          'Explicit quarter-flat/quarter-sharp glyphs; collection-specific slash-flat symbols require a separate verified set.'),
                'synthetic_microtonal'))
        except Exception as error:
            failures.append(dict(example_id=ident, error=str(error)))
    save(args.output/'examples_index.json', records)
    with (args.output/'manifest.jsonl').open('w') as f:
        for record in records:
            for page, path in enumerate(record['image_paths'], 1):
                row = dict(record, page_number=page, image_path=path,
                           page_group_id=record['example_id'], page_group_size=record['page_count'])
                f.write(json.dumps(row, ensure_ascii=False)+'\n')
    save(args.output/'failures.json', failures)
    summary = dict(dataset_id='synthetic_omr_' + args.output.name, created_at=datetime.now(timezone.utc).isoformat(),
                   examples=len(records), images=sum(r['page_count'] for r in records),
                   by_subset=dict(Counter(r['subset'] for r in records)),
                   validation=dict(Counter(r['validation_status'] for r in records)),
                   seed_groups=len({r['derivation_group'] for r in records if r['subset']=='scan_derived'}),
                   failures=len(failures), splits='unassigned_pending_piece_review',
                   microtonal_examples=sum(r['subset']=='synthetic_microtonal' for r in records),
                   microtonal_subset_pitched_notes=sum(r['pitched_notes'] for r in records if r['subset']=='synthetic_microtonal'),
                   microtonal_subset_fractional_notes=sum(r['fractional_notes'] for r in records if r['subset']=='synthetic_microtonal'),
                   microtonal_subset_half_flat_notes=sum(r['alteration_counts'].get('-1/2', 0) for r in records if r['subset']=='synthetic_microtonal'),
                   microtonal_subset_half_sharp_notes=sum(r['alteration_counts'].get('1/2', 0) for r in records if r['subset']=='synthetic_microtonal'),
                   scope='Rendered model-defined scores plus separate authored microtonal controls. Same-model seed-selection bias; not an independent Arabic-scan benchmark.',
                   note='Full scores and their excerpts overlap; never count them as independent pieces or split them across train/test.')
    save(args.output/'dataset_metadata.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
