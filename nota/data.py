"""Project MuseScore SVG glyph locations onto the unchanged V4 staff raster."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / 'datasets/arabic_book_v4'
VIEW = V4 / 'nota_detection_v1'
MANIFEST = V4 / 'paired_dataset/manifest.json'
TILE_WIDTH = 640
TILE_HEIGHT = 192
STRIDE = 512
SIGNS = {'-1': 'accidentalFlat', '0': 'accidentalNatural', '1': 'accidentalSharp',
         '-11/25': 'accidentalSlashFlat', '1/2': 'accidentalQuarterSharp'}
DURATIONS = ('1/12', '1/8', '1/6', '1/4', '1/3', '1/2', '3/4', '1', '3/2')
CLASSES = [*SIGNS.values(), *('duration_' + duration for duration in DURATIONS)]
NUM = re.compile(r'-?\d+(?:\.\d+)?')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def manifest():
    identity = digest(MANIFEST)
    for name in ('release_verification', 'strict_leakage_audit', 'near_overlap_audit'):
        report = json.loads((V4/f'{name}.json').read_text())
        assert report['manifest_sha256'] == identity
    audit = json.loads((V4/'strict_leakage_audit.json').read_text())
    assert audit['passed'] and all(value == 0 for value in audit['overlap_counts'].values())
    assert audit['split_plan_sha256'] == digest(V4/'source_family_split.json')
    return json.loads(MANIFEST.read_text())['records']


def read_image(row):
    data = V4/row['image']
    assert digest(data) == row['image_sha256']
    with Image.open(data) as image:
        return np.asarray(image.convert('L'))


def path_box(element):
    points = np.array([float(n) for n in NUM.findall(element.attrib['d'])]).reshape(-1, 2)
    return np.concatenate((points.min(axis=0), points.max(axis=0)))


def glyphs(row, image_shape):
    folder = V4/'authored'/row['id']
    svg = ElementTree.parse(folder/'render-1.svg').getroot()
    _, _, width, height = map(float, svg.get('viewBox').split())
    with Image.open(folder/'render-1.png') as full:
        sx, sy = full.width/width, full.height/height
    x, y, right, bottom = row['crop_box']
    assert (bottom-y, right-x) == image_shape
    notes, signs, lines = [], [], []
    for el in svg.iter():
        kind = el.get('class')
        if kind in ('Note', 'Accidental'):
            box = path_box(el)*[sx,sy,sx,sy]-[x,y,x,y]
            (notes if kind == 'Note' else signs).append(box)
        elif kind == 'StaffLines':
            coords = [float(n) for n in NUM.findall(el.attrib['points'])]
            lines.append(coords[1]*sy-y)
    assert len(notes) == len(signs) == len(row['expected_events'])
    assert len(lines) == 5
    notes.sort(key=lambda box: box[0])
    signs.sort(key=lambda box: box[0])
    lines.sort()
    spacing = float(np.median(np.diff(lines)))
    results = []
    for box, sign, event in zip(notes, signs, row['expected_events']):
        name, octave, alter, duration = event
        staff_steps = (int(octave)-4)*7+'CDEFGAB'.index(name)-2
        expected_y = lines[-1]-staff_steps*spacing/2
        assert abs((box[1]+box[3])/2 - expected_y) < spacing*.23, (row['id'], event, box, expected_y)
        assert 0 < box[0]-sign[2] < 2*spacing, (row['id'], box, sign)
        results.extend([(CLASSES.index('duration_'+str(Fraction(duration))), box),
                        (CLASSES.index(SIGNS[alter]), sign)])
    return results


def tiles(image):
    height, width = image.shape
    ypad = (TILE_HEIGHT-height)//2
    if ypad < 0:
        raise ValueError(f'Staff crop taller than tile: {height}')
    # Constant stride with overlap avoids forcing otherwise identical edge tiles.
    starts = list(range(0, max(1, width-(TILE_WIDTH-STRIDE)), STRIDE))
    for index, start in enumerate(starts):
        end = min(width, start+TILE_WIDTH)
        tile = np.full((TILE_HEIGHT,TILE_WIDTH), 255, dtype=np.uint8)
        tile[ypad:ypad+height,:end-start] = image[:,start:end]
        left = start if index == 0 else start+(TILE_WIDTH-STRIDE)/2
        right = end if index == len(starts)-1 else start+STRIDE+(TILE_WIDTH-STRIDE)/2
        yield index, start, end, ypad, left, right, tile


def export():
    rows = manifest()
    VIEW.mkdir(exist_ok=True)
    counts = Counter()
    histogram = Counter()
    for row in rows:
        split = row['split']
        if split == 'test':
            continue
        image = read_image(row)
        objects = glyphs(row, image.shape)
        counts[split+'_staffs'] += 1
        histogram.update(CLASSES[cls] for cls, _ in objects if split == 'train')
        image_dir, label_dir = (VIEW/category/split for category in ('images','labels'))
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index, start, end, pad, left, right, tile in tiles(image):
            ident = f"{row['id']}_tile{index:02d}"
            annotations = []
            for cls, box in objects:
                x1,y1,x2,y2 = box
                if x1 < start or x2 > end:
                    continue
                coords = [(x1+x2-2*start)/(2*TILE_WIDTH),(y1+y2+2*pad)/(2*TILE_HEIGHT),
                          (x2-x1)/TILE_WIDTH,(y2-y1)/TILE_HEIGHT]
                assert all(0 < value < 1 for value in coords)
                annotations.append(str(cls)+' '+' '.join(f'{v:.8f}' for v in coords))
            Image.fromarray(tile).save(image_dir/(ident+'.png'))
            (label_dir/(ident+'.txt')).write_text('\n'.join(annotations)+'\n' if annotations else '')
            counts[split+'_tiles'] += 1
        if (counts['train_staffs']+counts['validation_staffs'])%500 == 0:
            print(dict(counts),flush=True)
    assert set(histogram) == set(CLASSES)
    assert counts['train_staffs'] == 3559 and counts['validation_staffs'] == 1065
    (VIEW/'data.yaml').write_text(f'path: {VIEW}\ntrain: images/train\nval: images/validation\nnames: '+json.dumps(CLASSES)+'\n')
    write(VIEW/'provenance.json', dict(source_manifest_sha256=digest(MANIFEST), counts=counts,
        training_glyphs=histogram, classes=CLASSES, tile_width=TILE_WIDTH, tile_height=TILE_HEIGHT,
        tile_stride=STRIDE, annotation='SVG Note/Accidental boxes paired left to right with exact MusicXML events. Notehead centers checked against treble staff geometry. Test annotations excluded.'))
    print(dict(counts),flush=True)


if __name__ == '__main__':
    export()
