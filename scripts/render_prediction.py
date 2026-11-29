"""Render draft MusicXML without promoting a prediction to verified ground truth."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import cairosvg
import verovio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('musicxml', type=Path)
    parser.add_argument('output', type=Path, help='New output directory')
    args = parser.parse_args()
    toolkit = verovio.toolkit()
    options = dict(pageWidth=2100, pageHeight=2970, scale=40, xmlIdSeed=1)
    toolkit.setOptions(options)
    if not toolkit.loadFile(str(args.musicxml.resolve())):
        raise ValueError(f'Cannot load MusicXML: {toolkit.getLog()}')
    if toolkit.getPageCount() < 1:
        raise ValueError('Renderer produced no pages')
    args.output.mkdir(parents=True, exist_ok=False)
    with args.musicxml.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    pages = []
    for page in range(1, toolkit.getPageCount() + 1):
        svg = toolkit.renderToSVG(page)
        svg_path = args.output / f'page_{page:03}.svg'
        png_path = svg_path.with_suffix('.png')
        svg_path.write_text(svg)
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(png_path),
                        scale=3, background_color='white')
        pages.append(dict(page_number=page, image_path=str(png_path.resolve()),
                          svg_path=str(svg_path.resolve())))
    manifest = dict(source_xml_path=str(args.musicxml.resolve()), source_xml_sha256=digest,
                    annotation_status='pseudo_label_unverified', reference_xml_path=None,
                    evaluation_unit='complete_score_page_group', pages=pages,
                    renderer='verovio', version=toolkit.getVersion(), options=options,
                    rasterizer='cairosvg', rasterizer_version=importlib.metadata.version('cairosvg'),
                    raster_scale=3, renderer_log=toolkit.getLog(),
                    note='All rendered pages form one score. Do not compare one page against the full XML. Rendering fidelity requires review.')
    (args.output / 'render_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Rendered {len(pages)} page(s) into {args.output}; transcription is unverified.')


if __name__ == '__main__':
    main()
