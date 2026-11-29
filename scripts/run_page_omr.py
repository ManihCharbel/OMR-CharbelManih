"""Run the selected pretrained page-omr model and preserve an auditable pilot."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'third_party/page-omr'
sys.path.insert(0, str(REPO / 'src'))
os.environ.setdefault('HF_HOME', str(ROOT / '.model-cache/huggingface'))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/page-omr-matplotlib')


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def render(kern, destination):
    import verovio
    import cairosvg

    toolkit = verovio.toolkit()
    options = dict(pageWidth=2100, pageHeight=2970, scale=40, xmlIdSeed=1)
    toolkit.setOptions(options)
    if not toolkit.loadData(kern) or toolkit.getPageCount() < 1:
        raise ValueError('Verovio could not render the predicted kern')
    pages = []
    for i in range(1, toolkit.getPageCount() + 1):
        svg = toolkit.renderToSVG(i)
        stem = destination / f'page_{i:03}'
        stem.with_suffix('.svg').write_text(svg)
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(stem.with_suffix('.png')),
                        background_color='white', scale=3)
        pages.append(stem.with_suffix('.png').name)
    return dict(status='rendered_unverified', renderer='verovio', version=toolkit.getVersion(),
                options=options, raster_scale=3, pages=pages, log=toolkit.getLog(),
                evaluation_unit='complete_score_page_group')


def export_musicxml(kern, destination):
    from omr.evaluation.converters import kern_to_musicxml
    xml, error = kern_to_musicxml(kern)
    if xml is None:
        raise ValueError(error)
    (destination / 'prediction_repaired.musicxml').write_text(xml)
    root = ET.fromstring(xml)
    notes = [n for n in root.findall('.//note') if n.find('pitch') is not None]
    return dict(status='exported_unverified', source='prediction_repaired.krn',
                pitched_note_events=len(notes), alterations=sorted({n.findtext('pitch/alter', '0') for n in notes}),
                measures=len(root.findall('.//measure')),
                software_versions={p: importlib.metadata.version(p) for p in ['music21', 'converter21', 'zss']})


def run(args, output, metadata):
    import torch
    from PIL import Image
    from omr.utils.hub import resolve_checkpoint, load_from_hub
    from omr.inference.postprocess import postprocess_output
    from omr.inference.repair import repair_kern_prediction

    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run with GPU access or explicitly select --device cpu.')
    torch.manual_seed(0)
    torch.set_num_threads(8)
    metadata['device'] = args.device
    metadata['torch_cuda_version'] = torch.version.cuda
    if args.device == 'cuda':
        metadata['gpu'] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()

    print('Resolving pretrained checkpoint', flush=True)
    checkpoint = resolve_checkpoint(args.checkpoint)
    metadata['checkpoint_snapshot'] = checkpoint.name
    metadata['checkpoint_files'] = {
        p.name: dict(bytes=p.stat().st_size, sha256=digest(p))
        for p in checkpoint.iterdir() if p.is_file()
    }
    save(output / 'run_metadata.json', metadata)
    print('Loading model', flush=True)
    model, tokenizer, processor, config = load_from_hub(str(checkpoint), device=args.device)
    # Upstream uses non-strict loading. Require every released key to match here.
    state = torch.load(checkpoint / 'omr_model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    metadata['checkpoint_load'] = 'strict_all_keys_matched'
    metadata['parameter_count'] = sum(p.numel() for p in model.parameters())
    save(output / 'model_config.json', config)
    if args.device == 'cuda':
        model.half()
    model.eval()
    with Image.open(output / 'input.png') as image:
        metadata['input_size'] = list(image.size)
        processor._resize_with_padding(image.convert('RGB')).save(output / 'model_input_preview.png')
        pixels = processor(image.convert('RGB'), return_tensors='pt')['pixel_values'].to(args.device)
    if args.device == 'cuda':
        pixels = pixels.half()
    metadata['processed_tensor_shape'] = list(pixels.shape)
    metadata['settings'] = dict(max_length=args.max_length, num_beams=1,
                                repetition_penalty=1.0, precision='fp16' if args.device == 'cuda' else 'fp32', seed=0)
    save(output / 'run_metadata.json', metadata)
    print('Generating transcription', flush=True)
    started = time.monotonic()
    with torch.inference_mode():
        if args.device == 'cuda':
            with torch.autocast('cuda', dtype=torch.float16):
                ids = model.generate(pixels, max_length=args.max_length, num_beams=1, repetition_penalty=1.0)
            torch.cuda.synchronize()
        else:
            ids = model.generate(pixels, max_length=args.max_length, num_beams=1, repetition_penalty=1.0)
    metadata['inference_seconds'] = time.monotonic() - started
    tokens = ids[0].tolist()
    save(output / 'prediction_token_ids.json', tokens)
    metadata['token_count_including_special'] = len(tokens)
    metadata['ended_with_eos'] = bool(tokens and tokens[-1] == tokenizer.eos_token_id)
    metadata['generation_limit_reached'] = len(tokens) >= args.max_length and not metadata['ended_with_eos']
    if args.device == 'cuda':
        metadata['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
    raw = tokenizer.decode(tokens, skip_special_tokens=True)
    (output / 'prediction_raw.krn').write_text(raw)
    formatted = postprocess_output(raw)
    (output / 'prediction_postprocessed.krn').write_text(formatted)
    repaired = repair_kern_prediction(formatted)
    (output / 'prediction_repaired.krn').write_text(repaired)
    metadata['postprocessing_changed_output'] = formatted != raw
    metadata['repair_changed_output'] = repaired != formatted
    metadata['status'] = 'predicted_unverified' if raw.strip() else 'empty_prediction'
    save(output / 'run_metadata.json', metadata)
    for name, kern in [('raw', raw), ('repaired', repaired)]:
        folder = output / f'rendered_{name}'
        folder.mkdir()
        try:
            metadata[f'render_{name}'] = render(kern, folder)
        except Exception as error:
            metadata[f'render_{name}'] = dict(status='failed', error=str(error))
    try:
        metadata['musicxml_export'] = export_musicxml(repaired, output)
    except Exception as error:
        metadata['musicxml_export'] = dict(status='failed', error=str(error))
    print(f'Prediction saved in {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=ROOT / 'data/pilot/pilot_left_page.png')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', default='tobiashornbogen/page-omr-a1-kern')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--max-length', type=int, default=3072)
    args = parser.parse_args()
    model_id = args.checkpoint
    selected = ROOT / '.model-cache/page-omr/selected_checkpoint.txt'
    if args.checkpoint == 'tobiashornbogen/page-omr-a1-kern' and selected.exists():
        args.checkpoint = selected.read_text().strip()
    output = args.output or ROOT / 'data/page_omr' / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.image, output / 'input.png')
    metadata = dict(status='running', model=model_id, python=platform.python_version(),
                    started_at=datetime.now(timezone.utc).isoformat(), input_path=str(args.image.resolve()),
                    input_sha256=digest(output / 'input.png'), accuracy=None, reference_xml_path=None,
                    annotation_status='unverified',
                    source_commit=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                    packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()})
    if args.image.resolve() == (ROOT / 'data/pilot/pilot_left_page.png').resolve():
        metadata['crop_provenance'] = json.loads((ROOT / 'data/pilot/manifest.json').read_text())[0]
    elif args.image.with_suffix('.provenance.json').exists():
        metadata['crop_provenance'] = json.loads(args.image.with_suffix('.provenance.json').read_text())
    save(output / 'run_metadata.json', metadata)
    started = time.monotonic()
    try:
        run(args, output, metadata)
    except Exception as error:
        metadata['status'] = 'failed'
        metadata['error'] = str(error)
        traceback.print_exc()
    finally:
        metadata['elapsed_seconds'] = time.monotonic() - started
        save(output / 'run_metadata.json', metadata)
        print(json.dumps({k: v for k, v in metadata.items() if k not in {'packages', 'crop_provenance', 'checkpoint_files'}}, indent=2), flush=True)
    return 0 if metadata['status'] == 'predicted_unverified' else 1


if __name__ == '__main__':
    sys.exit(main())
