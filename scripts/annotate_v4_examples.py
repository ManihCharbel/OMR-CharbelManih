"""Render and annotate saved V4 predictions for a small held-out gallery."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from fractions import Fraction
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from PIL import Image, ImageChops, ImageDraw, ImageFont

from book_pipeline_v4 import OUT, ROOT, SIGNS, addnote, child
from evaluate_notes import compare, reference_events

sys.path.insert(0, str(ROOT / 'nota'))
from data import glyphs, path_box

SAMPLES = ('078_left_staff06_w00_v1', '052_left_staff07_w00_v2', '078_right_staff06_w00_v0')
RUNS = {
    'SMT': ('smt', 'smt/runs/book_v4_002'),
    'CRNN': ('crnn', 'crnn/runs/book_v4_002'),
    'Zeus': ('zeus', 'zeus/runs/book_v4_002'),
    'page-omr': ('page-omr', 'artifacts/page_omr/runs/book_v4_002'),
    'NotA': ('nota', 'nota/runs/book_v4_001'),
}
COLORS = {'right': '#06715c', 'wrong': '#a22141', 'extra': '#70429d', 'missing': '#165ca0'}
ALTERATIONS = {'-1': 'flat', '0': 'natural', '1': 'sharp', '-11/25': 'slash-flat', '1/2': 'quarter-sharp'}
RHYTHMS = {'1/8': '32nd', '1/4': '16th', '1/2': 'eighth', '3/4': 'dotted eighth',
           '1': 'quarter', '3/2': 'dotted quarter', '2': 'half', '3': 'dotted half',
           '4': 'whole', '3/8': 'dotted 16th', '3/16': 'dotted 32nd'}
FONT = Path('/usr/share/fonts/truetype/dejavu')
WIDTH = 1536


def font(size, bold=False):
    file = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(FONT / file), size)


def load(path):
    return json.loads(path.read_text())


def event(raw):
    return raw[0], raw[1], Fraction(raw[2]), Fraction(raw[3])


def write_visual_xml(path, events):
    root = ET.Element('score-partwise', version='4.0')
    defaults = child(root, 'defaults')
    scaling = child(defaults, 'scaling')
    child(scaling, 'millimeters', 7)
    child(scaling, 'tenths', 40)
    layout = child(defaults, 'page-layout')
    child(layout, 'page-height', 620)
    child(layout, 'page-width', 2050)
    margins = child(layout, 'page-margins', type='both')
    for side in ('left', 'right', 'top', 'bottom'):
        child(margins, side + '-margin', 30)
    part_info = child(child(root, 'part-list'), 'score-part', id='P1')
    child(part_info, 'part-name', '')
    part = child(root, 'part', id='P1')
    measure = child(part, 'measure', number='1', implicit='yes')
    attrs = child(measure, 'attributes')
    child(attrs, 'divisions', 96)
    child(child(attrs, 'time', **{'print-object': 'no'}), 'senza-misura')
    clef = child(attrs, 'clef')
    child(clef, 'sign', 'G')
    child(clef, 'line', 2)
    for note in events:
        assert note[2] in SIGNS and (note[3] * 96).denominator == 1
        addnote(measure, note)
    child(child(measure, 'barline', location='right'), 'bar-style', 'none')
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    assert reference_events(path) == events


def open_on_white(path):
    rgba = Image.open(path).convert('RGBA')
    image = Image.new('RGBA', rgba.size, 'white')
    image.alpha_composite(rgba)
    return image.convert('RGB')


def union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def rendered_notes(path, image):
    svg = ET.parse(path).getroot()
    _, _, width, height = map(float, svg.get('viewBox').split())
    scale = [image.width/width, image.height/height] * 2
    notes, signs = [
        sorted((path_box(el) * scale for el in svg.iter() if el.get('class') == kind),
               key=lambda box: box[0])
        for kind in ('Note', 'Accidental')
    ]
    assert len(notes) == len(signs)
    return [union(a, b) for a, b in zip(notes, signs)]


def strip(image, boxes):
    ink = ImageChops.difference(image, Image.new('RGB', image.size, 'white')).convert('L')
    left, top, right, bottom = ink.point(lambda p: 255 if p > 22 else 0).getbbox()
    left, top = max(0, left-10), max(0, top-10)
    right, bottom = min(image.width, right+10), min(image.height, bottom+10)
    factor = min(1.7, (WIDTH-104)/(right-left), 115/(bottom-top))
    crop = image.crop((left, top, right, bottom))
    view = crop.resize((round(crop.width*factor), round(crop.height*factor)), Image.Resampling.LANCZOS)
    projected = [tuple((value - (left, top)[i%2])*factor for i, value in enumerate(box)) for box in boxes]
    return view, projected


def describe(note):
    return f'{note[0]}{note[1]} {ALTERATIONS[note[2]]}'


def annotation(aligned, extra_index):
    ref, pred = aligned['reference'], aligned['prediction']
    if ref is None:
        return 'extra', f'+{extra_index}', f'Extra {describe(pred)} · {RHYTHMS[pred[3]]}'
    number = f"#{aligned['reference_index']+1}"
    if pred is None:
        return 'missing', number, f'Missing {describe(ref)} · {RHYTHMS[ref[3]]}'
    if ref[:3] == pred[:3]:
        return 'wrong', number, f'Rhythm: {RHYTHMS[ref[3]]} → {RHYTHMS[pred[3]]}'
    if ref[3] != pred[3]:
        return 'wrong', number, f'{describe(ref)}, {RHYTHMS[ref[3]]} → {describe(pred)}, {RHYTHMS[pred[3]]}'
    return 'wrong', number, f'{describe(ref)} → {describe(pred)}'


def draw_comparison(output, name, ident, ref, ref_boxes, pred, pred_boxes, record):
    alignment, counts = record['alignment'], record['counts']
    marks = {'input': [], 'prediction': []}
    descriptions = []
    exact = [a for a in alignment if a['operation'] == 'C']
    # Show an exact Arabic note and an exact ordinary note without boxing the entire staff.
    for fractional in (True, False):
        a = next((a for a in exact if (Fraction(a['reference'][2]).denominator != 1) == fractional), None)
        if a:
            label = f"#{a['reference_index']+1}"
            marks['input'].append((a['reference_index'], label, 'right'))
            marks['prediction'].append((a['prediction_index'], label, 'right'))
            descriptions.append(('right', label, f"Correct {describe(a['reference'])} · {RHYTHMS[a['reference'][3]]}"))
    extras = 0
    for a in alignment:
        if a['operation'] == 'C':
            continue
        extras += a['operation'] == 'I'
        category, label, description = annotation(a, extras)
        if a['reference_index'] is not None:
            marks['input'].append((a['reference_index'], label, category))
        if a['prediction_index'] is not None:
            marks['prediction'].append((a['prediction_index'], label, category))
        descriptions.append((category, label, description))

    details = (len(descriptions)+1)//2
    board = Image.new('RGB', (WIDTH, 563 + 43*details), '#f0f4f8')
    draw = ImageDraw.Draw(board)
    draw.text((42, 28), f'{name} · input and prediction', font=font(41, True), fill='#152a40')
    draw.text((44, 82), f'V4 test staff {ident}', font=font(18), fill='#445b72')
    draw.text((1493, 38), f"{counts['C']}/{counts['N']} exact notes   ·   "
              f"{counts['microtonal_pitch_correct']}/{counts['microtonal_reference']} Arabic pitches",
              anchor='rt', font=font(21, True), fill='#152a40')
    draw.text((1493, 80), f"{counts['S']} changed   ·   {counts['D']} missing   ·   {counts['I']} extra",
              anchor='rt', font=font(18), fill='#445b72')
    for y, lane, label, im, boxes in [
        (122, 'input', 'BEFORE  /  Input and reference', ref, ref_boxes),
        (330, 'prediction', 'AFTER  /  V4 prediction rendered from saved notes', pred, pred_boxes),
    ]:
        view, projected = strip(im, boxes)
        draw.rounded_rectangle((25,y,WIDTH-25,y+190),radius=12,fill='white',outline='#d8e1eb',width=2)
        draw.text((47,y+13),label,font=font(20,True),fill='#20364c')
        ox, oy = 51, y+46
        board.paste(view,(ox,oy))
        last_tag = -100
        for i, tag, status in sorted(marks[lane]):
            x1,y1,x2,y2 = projected[i]
            color = COLORS[status]
            draw.rounded_rectangle((ox+x1-4,oy+y1-4,ox+x2+4,oy+y2+4),radius=4,outline=color,width=3)
            center = ox+(x1+x2)/2
            # Stagger very close labels while keeping boxes on the exact notes.
            extra_y = 17 if center-last_tag < 31 else 0
            draw.text((center,oy+view.height+4+extra_y),tag,anchor='mt',font=font(15,True),fill=color)
            last_tag = center if not extra_y else -100

    for index, (kind, label, message) in enumerate(descriptions):
        x, y = 48 + (index%2)*746, 539 + (index//2)*43
        color = COLORS[kind]
        draw.rounded_rectangle((x,y,x+56,y+28),radius=4,outline=color,width=2)
        draw.text((x+28,y+6),label,anchor='mt',font=font(15,True),fill=color)
        draw.text((x+67,y+3),message,font=font(17),fill='#20364c')
    board.save(output, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/v4_model_gallery')
    parser.add_argument('--musescore', type=Path, default=ROOT/'smt/tools/musescore/squashfs-root/AppRun')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = {r['id']: r for r in load(OUT/'paired_dataset/manifest.json')['records'] if r['id'] in SAMPLES}
    assert set(rows) == set(SAMPLES) and all(r['split'] == 'test' for r in rows.values())
    reference = {}
    for ident, row in rows.items():
        image = open_on_white(OUT/row['image'])
        labeled = glyphs(row,(image.height,image.width))
        boxes = [union(a[1],b[1]) for a,b in zip(labeled[::2],labeled[1::2])]
        reference[ident] = image, boxes, reference_events(OUT/row['reference'])

    with TemporaryDirectory(prefix='omr-v4-gallery-') as temp:
        work = Path(temp)
        jobs, rendered = [], []
        for name, (slug, run) in RUNS.items():
            records = {r['id']:r for r in load(ROOT/run/'test_selected.json')['examples'] if r['id'] in rows}
            for index, ident in enumerate(SAMPLES,1):
                result = records[ident]
                assert result['error'] is None
                predicted = [event(a['prediction']) for a in result['alignment'] if a['prediction']]
                counts, alignment = compare(reference[ident][2],predicted)
                assert json.loads(json.dumps(alignment,default=str)) == result['alignment']
                assert all(counts[k] == result['counts'][k] for k in ('C','S','D','I','microtonal_pitch_correct'))
                stem = work/f'{slug}-{index}'
                write_visual_xml(stem.with_suffix('.musicxml'),predicted)
                jobs.append({'in':str(stem.with_suffix('.musicxml')),
                             'out':[str(stem.with_suffix(f'.{ext}')) for ext in ('png','svg','reimported.musicxml')]})
                rendered.append((name, ident, stem, result, predicted))
        plan = work/'jobs.json'
        plan.write_text(json.dumps(jobs))
        env = {key:value for key,value in os.environ.items() if key not in ('DISPLAY','WAYLAND_DISPLAY')}
        env.update(QT_QPA_PLATFORM='offscreen',QT_QPA_PLATFORMTHEME='generic',
                   XDG_CONFIG_HOME=str(work/'config'), XDG_DATA_HOME=str(work/'data'))
        subprocess.run([str(args.musescore.resolve()),'-platform','offscreen','-platformtheme','generic',
                        '-r','150','-j',str(plan)],env=env,check=True)
        for name, ident, stem, result, predicted in rendered:
            assert reference_events(stem.with_suffix('.reimported.musicxml')) == predicted
            image = open_on_white(stem.with_name(stem.name+'-1.png'))
            boxes = rendered_notes(stem.with_name(stem.name+'-1.svg'),image)
            assert len(boxes) == len(predicted)
            ref, ref_boxes, _ = reference[ident]
            draw_comparison(args.output/f'{stem.name}.png',name,ident,ref,ref_boxes,image,boxes,result)
    print(f'Rendered {len(rendered)} verified before/after comparisons to {args.output}')


if __name__ == '__main__':
    main()
