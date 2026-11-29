"""Materialize conservatively cropped score pages after contact-sheet screening."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {'004_right', '019_left', '060_left', '089_left', '092_left',
           '093_left', '093_right', '094_whole', '095_left', '095_right'}
THEORY = {'020_right', '061_right', '092_right'}
# Lower margins screened from contact sheets. Keep all music on short pages.
BOTTOM = {
    '006_left': .79, '006_right': .77, '007_right': .75, '010_right': .33,
    '011_right': .82, '013_right': .77, '014_left': .85, '015_right': .68,
    '016_right': .80, '018_right': .74, '022_right': .80, '024_right': .66,
    '025_right': .58, '027_right': .81, '028_right': .67, '029_right': .76,
    '031_right': .42, '032_right': .78, '033_right': .47, '037_right': .42,
    '038_right': .85, '040_right': .44, '043_left': .89, '044_right': .49,
    '045_right': .70, '046_right': .86, '048_right': .48, '049_right': .77,
    '050_right': .67, '052_right': .51, '053_right': .41, '055_right': .39,
    '057_right': .83, '058_right': .88, '059_right': .90, '062_right': .66,
    '063_right': .77, '064_right': .86, '066_left': .86, '066_right': .90,
    '067_right': .54, '069_left': .76, '071_right': .88, '072_right': .63,
    '074_left': .84, '076_right': .46, '077_left': .86, '078_right': .69,
    '081_right': .85, '083_right': .87, '084_right': .84, '088_right': .33,
}
BOUNDARY_REVIEW = {f'{n:03}_{s}' for n in [53, 54, 58, 59, 65, 77] for s in ['left', 'right']}
MULTIPLE_WORKS = {'034_right', '047_right', '064_right'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'data/original')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/curation')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    tiles = []
    for source in sorted(args.dataset.iterdir()):
        if source.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
            continue
        number = int(re.search(r'(\d+)$', source.stem).group(1))
        with source.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        with Image.open(source) as original:
            original = original.convert('RGB')
            width, height = original.size
            sides = ['left', 'right'] if width > height * 1.15 else ['whole']
            for side in sides:
                ident = f'{number:03}_{side}'
                page_box = (0, 0, width // 2, height) if side == 'left' else (width // 2, 0, width, height) if side == 'right' else (0, 0, width, height)
                category = 'excluded_non_score' if ident in EXCLUDE else 'theory_excerpt' if ident in THEORY else 'score_candidate'
                row = dict(page_id=ident, source_image=str(source.relative_to(ROOT)), source_sha256=checksum,
                           source_size=[width, height], page_box=list(page_box), category=category,
                           screening='contact_sheet_visual_content_review', source_score_id=None, split='unassigned')
                page = original.crop(page_box)
                preview = page.copy()
                preview.thumbnail((290, 420))
                tile = Image.new('RGB', (310, 450), 'white')
                draw = ImageDraw.Draw(tile)
                draw.text((5, 3), ident, font=font, fill='black')
                tile.paste(preview, (5, 25))
                tiles.append(tile)
                if category == 'excluded_non_score':
                    row['reason'] = 'Cover, prose, index, diagram, photograph or blank; no usable score seen.'
                elif category == 'theory_excerpt':
                    row['reason'] = 'Scale/maqam illustration embedded in explanatory material; separate from piece scores.'
                    row['crop_review_status'] = 'theory_regions_pending_review'
                else:
                    # Full horizontal page width avoids cutting clefs/key signatures.
                    # Coordinates remain in original source pixels; no resizing.
                    box = (page_box[0], round(height * .06), page_box[2], round(height * BOTTOM.get(ident, .92)))
                    target = args.output / 'score_candidates' / f'{ident}.png'
                    target.parent.mkdir(exist_ok=True)
                    original.crop(box).save(target, compress_level=1)
                    row.update(crop_box=list(box), image_path=str(target.relative_to(ROOT)),
                               crop_review_status='boundaries_pending_full_resolution_review',
                               pixel_resizing=False, gutter_review_required=ident in BOUNDARY_REVIEW,
                               multiple_works_visible=ident in MULTIPLE_WORKS)
                rows.append(row)
        print(f'Screened/cropped scan {number:03}', flush=True)
    for start in range(0, len(tiles), 20):
        board = Image.new('RGB', (1240, 2250), '#cccccc')
        for i, tile in enumerate(tiles[start:start + 20]):
            board.paste(tile, ((i % 4) * 310, (i // 4) * 450))
        board.save(args.output / f'contact_{start // 20 + 1:02}.jpg')
    (args.output / 'manifest.json').write_text(json.dumps(rows, indent=2) + '\n')
    summary = dict(source_images=len({r['source_image'] for r in rows}), page_regions=len(rows),
                   categories=dict(Counter(r['category'] for r in rows)),
                   shortened_music_regions=sum(r['page_id'] in BOTTOM for r in rows),
                   originals_deleted=0, note='Page screening is not transcription verification. Crop boundaries and piece identities require review before benchmark admission.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
