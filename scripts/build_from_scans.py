"""Create a source-only draft dataset and audit retained microtonal notation.

No authored exercises or injected accidentals enter this dataset. Cached source
predictions are reused explicitly; new selections are recognized offline.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from PIL import Image
from build_synthetic_dataset import ROOT, build_example, save, sha

DEFAULT_PAGES = ['004_left', '006_left', '012_left', '020_left', '031_left',
                 '042_left', '052_left', '063_left', '078_right', '088_left']
CACHED = {'012_left': ROOT/'data/page_omr/run_001',
          '063_left': ROOT/'data/page_omr/seed_063_left',
          '078_right': ROOT/'data/page_omr/seed_078_right'}


def audit_xml(root):
    notes = [n for n in root.findall('.//note') if n.find('pitch') is not None]
    if not notes:
        raise ValueError('Export contains no pitched notes')
    counts = Counter(str(Fraction(n.findtext('pitch/alter', '0'))) for n in notes)
    glyphs = Counter(n.findtext('accidental') for n in notes if n.find('accidental') is not None)
    key_alters = [str(Fraction(n.text)) for n in root.findall('.//key-alter')]
    fractional = sum(n for value, n in counts.items() if Fraction(value).denominator != 1)
    details = []
    inconsistencies = []
    for measure in root.findall('.//measure'):
        for index, note in enumerate(measure.findall('note')):
            pitch = note.find('pitch')
            if pitch is None:
                continue
            alteration = Fraction(pitch.findtext('alter', '0'))
            sign = note.findtext('accidental')
            event = dict(measure_number=measure.get('number'), note_index_in_measure=index,
                         step=pitch.findtext('step'), octave=pitch.findtext('octave'),
                         alteration=str(alteration), explicit_symbol=sign)
            if alteration.denominator != 1:
                details.append(event)
            if sign in {'quarter-flat', 'quarter-sharp'} and alteration != Fraction('-0.5' if sign=='quarter-flat' else '0.5'):
                inconsistencies.append(event)
    return dict(pitched_note_events=len(notes), grace_note_events=sum(n.find('grace') is not None for n in notes),
                alteration_counts=dict(counts), fractional_pitch_events=fractional,
                half_flat_events=counts['-1/2'], half_sharp_events=counts['1/2'],
                explicit_accidental_symbols=dict(glyphs), key_alterations=key_alters,
                fractional_key_alterations=sum(Fraction(x).denominator != 1 for x in key_alters),
                fractional_note_details=details, quarter_tone_symbol_pitch_mismatches=inconsistencies,
                conclusion='fractional_pitches_present' if fractional else 'no_fractional_pitches_in_export',
                interpretation='This audits microtonal evidence in the exported XML, not whether the source composition is Arabic. '
                               'Zero fractional notes does not prove that all ordinary notes were recognized correctly or identify where microtones were lost.')


def recognize(page, row, output):
    cached = CACHED.get(page)
    if cached is not None:
        return page, cached, True
    run = output/'recognition'/page
    image = ROOT/row['image_path']
    save(image.with_suffix('.provenance.json'), row)
    run.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with (run.parent/f'{page}.log').open('w') as log:
        result = subprocess.run([sys.executable, str(ROOT/'scripts/run_page_omr.py'),
                                 '--image', str(image), '--output', str(run), '--device', 'cpu'],
                                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    print(f'Recognition {page}: exit {result.returncode}', flush=True)
    return page, run, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data/rebuilt_from_scans/v1')
    parser.add_argument('--pages', nargs='+', default=DEFAULT_PAGES)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    inventory = {r['page_id']: r for r in json.loads((ROOT/'data/curation/manifest.json').read_text())}
    for page in args.pages:
        if page not in inventory or inventory[page]['category'] != 'score_candidate':
            parser.error(f'{page} is not a screened score candidate')
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/'selection.json', dict(page_ids=args.pages, available_score_candidates=170,
         selection='First source-only pilot, spaced across the collection; not a random or representative sample.',
         authored_material_included=False))
    records, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {page: executor.submit(recognize, page, inventory[page], args.output) for page in args.pages}
        runs = []
        for page, future in futures.items():
            try:
                runs.append(future.result())
            except Exception as error:
                failures.append(dict(page_id=page, stage='recognition', error=str(error)))
    for page, run, reused in runs:
        try:
            metadata = json.loads((run/'run_metadata.json').read_text())
            if metadata['status'] != 'predicted_unverified' or metadata.get('generation_limit_reached'):
                raise ValueError('Failed or truncated model prediction')
            if metadata.get('musicxml_export', {}).get('status') != 'exported_unverified':
                raise ValueError('MusicXML export failed: ' + str(metadata.get('musicxml_export', {}).get('error', 'No export result')))
            xml = run/'prediction_repaired.musicxml'
            root = ET.parse(xml).getroot()
            audit = audit_xml(root)
            ident = 'scan_' + page
            provenance = dict(derivation_group=ident, source_page_id=page,
                source_image=inventory[page]['source_image'], source_sha256=inventory[page]['source_sha256'],
                crop_provenance=metadata.get('crop_provenance') or inventory[page],
                model=metadata['model'], checkpoint=metadata['checkpoint_snapshot'],
                model_run=str(run.relative_to(ROOT)), reused_existing_prediction=reused,
                predicted_xml_sha256=sha(xml),
                note='Only original-scan model output; no authored notes or injected accidentals. '
                     'The exported XML defines the newly rendered score, not verified transcription of the original scan.')
            directory = args.output/'examples'/ident
            try:
                record = build_example(args.output, ident, root, provenance, 'scan_derived')
            except ValueError as error:
                # The renderer may succeed on notation the conservative checker
                # cannot assess. Preserve those outputs, but quarantine the pair.
                images = sorted(directory.glob('page_*.png'))
                if not images or not (directory/'reference.musicxml').exists():
                    raise
                validation = dict(status='unsupported', error=str(error),
                    reference_unchanged_during_render=None, scope='Not admitted: integrity checker could not assess this structure.')
                save(directory/'validation.json', validation)
                record = dict(example_id=ident, subset='scan_derived', derivation_group=ident,
                    condition='clean', split='unassigned', source_score_id=None,
                    reference_xml_path=str((directory/'reference.musicxml').relative_to(args.output)),
                    reference_xml_sha256=sha(directory/'reference.musicxml'),
                    image_paths=[str(p.relative_to(args.output)) for p in images], page_count=len(images),
                    evaluation_unit='complete_score_page_group', validation_status='unsupported', provenance=provenance)
            save(directory/'microtonal_audit.json', audit)
            for name in ['prediction_raw.krn', 'prediction_postprocessed.krn', 'prediction_repaired.krn', 'run_metadata.json', 'model_input_preview.png']:
                if (run/name).exists():
                    shutil.copy2(run/name, directory/name)
            with Image.open(run/'input.png') as original:
                preview = original.convert('RGB')
                preview.thumbnail((900, 1200))
                preview.save(directory/'source_preview.jpg')
            record.update(source_page_id=page, microtonal_audit=audit,
                pair_status='supported_checks_passed' if record['validation_status']=='passed' else 'quarantined',
                original_scan_transcription_status='unverified',
                arabic_microtonal_coverage_status='present_needs_verification' if audit['fractional_pitch_events'] else 'absent_in_export',
                optical_fidelity_status='not_certified_100_percent')
            save(directory/'example.json', record)
            records.append(record)
            print(f"Built {page}: {audit['pitched_note_events']} notes, {audit['fractional_pitch_events']} fractional; {record['pair_status']}", flush=True)
        except Exception as error:
            failures.append(dict(page_id=page, stage='export_render_audit', error=str(error)))
    save(args.output/'examples_index.json', records)
    with (args.output/'microtonal_audit.csv').open('w', newline='') as f:
        fields = ['source_page_id', 'status', 'pitched_note_events', 'fractional_pitch_events',
                  'half_flat_events', 'half_sharp_events', 'reference_xml_path', 'error']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(dict(source_page_id=record['source_page_id'], status=record['pair_status'],
                reference_xml_path=record['reference_xml_path'],
                **{k: record['microtonal_audit'][k] for k in fields[2:6]}))
        for failure in failures:
            writer.writerow(dict(source_page_id=failure['page_id'], status='failed', error=failure['error']))
    with (args.output/'manifest.jsonl').open('w') as f:
        for record in records:
            for page_number, image_path in enumerate(record['image_paths'], 1):
                f.write(json.dumps(dict(record, page_number=page_number, image_path=image_path,
                    page_group_id=record['example_id'], page_group_size=record['page_count']))+'\n')
    save(args.output/'failures.json', failures)
    summary = dict(dataset_id='rebuilt_from_original_scans_'+args.output.name,
        created_at=datetime.now(timezone.utc).isoformat(), stage='source_only_pilot',
        selected_source_pages=len(args.pages), xml_examples=len(records),
        rendered_images=sum(r['page_count'] for r in records),
        supported_pairs=sum(r['pair_status']=='supported_checks_passed' for r in records),
        quarantined_pairs=sum(r['pair_status']=='quarantined' for r in records), failures=len(failures),
        pitched_note_events=sum(r['microtonal_audit']['pitched_note_events'] for r in records),
        fractional_pitch_events=sum(r['microtonal_audit']['fractional_pitch_events'] for r in records),
        half_flat_events=sum(r['microtonal_audit']['half_flat_events'] for r in records),
        half_sharp_events=sum(r['microtonal_audit']['half_sharp_events'] for r in records),
        xml_files_with_fractional_pitches=sum(r['microtonal_audit']['fractional_pitch_events']>0 for r in records),
        authored_examples=0, source_scans_deleted=0,
        reference_scope='Generated XML is the reference for its new rendered images; correspondence to original scans remains unverified.',
        rendering_scope='Supported pitch/alteration/duration/SVG checks; no blanket 100% optical fidelity guarantee.',
        release_status='draft_pending_musical_review_and_microtonal_coverage',
        scope=f"Source-only pilot of {len(args.pages)} selected pages, not the entire 170-candidate collection. No distortion variants or piece-level splits yet.")
    save(args.output/'dataset_metadata.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
