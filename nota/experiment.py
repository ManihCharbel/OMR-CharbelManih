"""Evaluate NotA and adapt a geometry-based staff reader to Book V4."""
import argparse
from collections import Counter
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from data import CLASSES, MANIFEST, ROOT, SIGNS, V4, VIEW, digest, glyphs, manifest, read_image, tiles, write

CACHE = ROOT/'.model-cache/nota'
sys.path.append(str(ROOT/'.venv-page-omr/lib/python3.12/site-packages'))
sys.path.insert(0, str(CACHE/'runtime'))
sys.path.insert(0, str(ROOT/'common'))
os.environ['YOLO_CONFIG_DIR'] = str(CACHE/'config')
os.environ['MPLCONFIGDIR'] = str(CACHE/'matplotlib')
os.environ['YOLO_OFFLINE'] = 'true'

NATIVE = CACHE/'native.pt'
RUN = ROOT/'nota/runs/book_v4_001'
ALTER = {name: Fraction(alter) for alter, name in SIGNS.items()}
NATIVE_DURATION_DEFAULT = {'noteheadFull': Fraction(1), 'noteheadHalf': Fraction(2)}
RELEASE = 'https://github.com/v-dvorak/omr-layout-analysis/releases/tag/nota-v3.0'

from evaluate_notes import compare, reference_events


def staff_geometry(image):
    """Extract the five equally spaced, long horizontal rows from image pixels."""
    horizontal = (image < 200).mean(axis=1)
    runs = np.split(np.flatnonzero(horizontal > .53),
                    np.flatnonzero(np.diff(np.flatnonzero(horizontal > .53)) > 1)+1)
    centers = [float(np.average(run, weights=horizontal[run])) for run in runs if len(run)]
    best = None
    for index in range(len(centers)-4):
        lines = centers[index:index+5]
        steps = np.diff(lines)
        spacing = float(np.median(steps))
        if not 5 <= spacing <= 30:
            continue
        irregularity = float(np.max(np.abs(steps-spacing))/spacing)
        if irregularity < .24 and (best is None or irregularity < best[0]):
            best = irregularity, lines, spacing
    if best is None:
        raise ValueError('Could not locate one five-line staff')
    return best[1][-1], best[2]


def read_boxes(objects, bottom, spacing, threshold):
    ordered = sorted((r for r in objects if r['confidence'] >= threshold), key=lambda r:r['x'])
    signs = [o for o in ordered if o['class'] in ALTER]
    events = []
    for obj in ordered:
        name = obj['class']
        if name.startswith('duration_'):
            rhythm = Fraction(name.removeprefix('duration_'))
        elif name in NATIVE_DURATION_DEFAULT:
            rhythm = NATIVE_DURATION_DEFAULT[name]
        else:
            continue
        x, y = obj['x'], obj['y']
        diatonic = round(2*(bottom-y)/spacing) + 4*7 + 2
        octave, degree = divmod(diatonic, 7)
        if not 1 <= octave <= 8:
            continue
        candidates = [o for o in signs if 0 < x-o['x'] < 2.6*spacing and -.65*spacing < y-o['y'] < 1.25*spacing]
        sign = min(candidates, key=lambda o:(x-o['x'])+.45*abs(y-o['y']), default=None)
        if sign is not None:
            signs.remove(sign)
        events.append(('CDEFGAB'[degree], octave, ALTER[sign['class']] if sign else Fraction(0), rhythm))
    return events


def detections(model, rows, image_loader=read_image, device=0):
    batch, holders = [], []
    frames = {}
    def infer_batch():
        for result, (ident, start, pad, left, right, height) in zip(
            model.predict(batch, imgsz=640, conf=.08, iou=.5, agnostic_nms=True, max_det=160,
                          rect=True, device=device, half=device != 'cpu', verbose=False), holders, strict=True):
            for x1,y1,x2,y2,confidence,cls in result.boxes.data.cpu().tolist():
                x, y = (x1+x2)/2+start, (y1+y2)/2-pad
                if left <= x < right and 0 <= y < height:
                    frames[ident]['boxes'].append(dict(x=x,y=y,confidence=confidence,
                        box=[x1+start,y1-pad,x2+start,y2-pad], **{'class':result.names[int(cls)]}))
        batch.clear()
        holders.clear()
    for row in rows:
        image = image_loader(row)
        try:
            geometry = staff_geometry(image)
            error = None
        except ValueError as exc:
            geometry, error = None, str(exc)
        frames[row['id']] = dict(geometry=geometry, error=error, boxes=[])
        for _,start,end,pad,left,right,tile in tiles(image):
            batch.append(np.repeat(tile[:,:,None], 3, axis=2))
            holders.append((row['id'],start,pad,left,right,image.shape[0]))
            if len(batch) == 32:
                infer_batch()
    if batch:
        infer_batch()
    return frames


def totals(scores):
    count = Counter()
    for s in scores:
        count.update({k:v for k,v in s['counts'].items() if isinstance(v,int)})
    n, m, c = count['N'], count['M'], count['C']
    arabic = count['microtonal_reference']
    predicted = count['predicted_fractional']
    return dict(count, examples=len(scores), overall=c/n, f1=2*c/(n+m),
                arabic_pitch=count['microtonal_pitch_correct']/arabic,
                arabic_complete=count['microtonal_complete_correct']/arabic,
                arabic_precision=count['microtonal_pitch_correct']/predicted if predicted else None,
                pitch_recall=(count['ordinary_pitch_correct']+count['microtonal_pitch_correct'])/n,
                parse_failures=sum(bool(row['error']) for row in scores))


def evaluate(checkpoint, rows, out, thresholds, diagnosis=False):
    from ultralytics import YOLO
    model = YOLO(str(checkpoint), task='detect')
    boxes = detections(model, rows)
    references = {}
    for row in rows:
        path = V4/row['reference']
        assert digest(path) == row['reference_sha256']
        references[row['id']] = reference_events(path)
    variants = {}
    for threshold in thresholds:
        scores = []
        for row in rows:
            ident = row['id']
            frame = boxes[ident]
            events = read_boxes(frame['boxes'], *frame['geometry'], threshold) if frame['geometry'] else []
            counts, alignment = compare(references[ident],events)
            counts['predicted_fractional'] = sum(event[2].denominator != 1 for event in events)
            scores.append(dict(id=ident, spread=row['source_spread'], counts=counts, alignment=alignment,
                               events=events, error=frame['error']))
        variants[threshold] = scores
    def rank(scores):
        summary = totals(scores)
        return summary['f1'],summary['arabic_complete'],summary['arabic_pitch']
    threshold = max(thresholds, key=lambda t:rank(variants[t]))
    scores = variants[threshold]
    summary = {'all': totals(scores)}
    if rows[0]['split'] == 'test':
        summary['spreads_52_78'] = totals([r for r in scores if r['spread'] in (52,78)])
        by_alter = {}
        for alter in ('-11/25','1/2'):
            stats = Counter(reference=0, exact_pitch=0, exact_pitch_duration=0, predicted=0)
            for row in scores:
                for match in row['alignment']:
                    ref, pred = match['reference'], match['prediction']
                    if pred and str(pred[2]) == alter:
                        stats['predicted']+=1
                    if ref and str(ref[2]) == alter:
                        stats['reference']+=1
                        stats['exact_pitch']+=int(pred is not None and ref[:3] == pred[:3])
                        stats['exact_pitch_duration']+=int(ref == pred)
            by_alter[alter] = stats
        summary['by_alteration'] = by_alter
        if diagnosis:
            summary['diagnostics'] = diagnostic(rows, boxes, threshold)
    write(out, dict(checkpoint=str(checkpoint),threshold=threshold, summary=summary,
                    threshold_summaries={t:totals(v) for t,v in variants.items()},
                    examples=scores, detections=boxes))
    print(out.name, threshold, summary, flush=True)
    return threshold, summary


def diagnostic(rows, frames, threshold):
    """Compare detections to renderer geometry after final test, without altering scores."""
    results = Counter()
    for row in rows:
        objects = glyphs(row, read_image(row).shape)
        detected = [o for o in frames[row['id']]['boxes'] if o['confidence'] >= threshold]
        for cls, box in objects:
            name = CLASSES[cls]
            is_note = name.startswith('duration_')
            group = 'head' if is_note else 'arabic_sign' if name in ('accidentalSlashFlat','accidentalQuarterSharp') else 'ordinary_sign'
            results[group+'_total']+=1
            cx,cy = (box[:2]+box[2:])/2
            options = [o for o in detected if o['class'].startswith(('notehead','duration_')) == is_note
                       and abs(o['x']-cx)<5 and abs(o['y']-cy)<7]
            if options:
                results[group+'_localized']+=1
                best = min(options,key=lambda o:(o['x']-cx)**2+(o['y']-cy)**2)
                results[group+'_class_correct']+=int(best['class']==name)
    return dict(results)


def execute(phase, epochs):
    from ultralytics import YOLO, __version__, settings
    import torch
    torch.set_num_threads(4)
    settings.update({'sync':False})
    rows = manifest()
    val = [r for r in rows if r['split'] == 'validation']
    native = YOLO(str(NATIVE))
    assert set(native.names.values()) == {'noteheadFull','noteheadHalf','accidentalFlat','accidentalNatural','accidentalSharp'}
    RUN.mkdir(parents=True, exist_ok=True)
    info = RUN/'metadata.json'
    if phase == 'baseline':
        assert not info.exists()
        state = dict(status='native_validation', native_release=RELEASE, native_sha256=digest(NATIVE),
            native_classes=native.names, source_manifest_sha256=digest(MANIFEST), torch=str(torch.__version__),
            ultralytics=__version__,gpu=torch.cuda.get_device_name(), adapted_classes=CLASSES,
            native_rhythm_scope='Quarter and half defaults by native notehead type. Native detector emits no rhythm, pitch or MusicXML directly.',
            selection='Full validation complete note F1, then Arabic exact note recall, then Arabic pitch recall. Thresholds .18, .25, .35 for adapted epochs.',
            evaluation='Shared pitched-event alignment; test not loaded until selection is frozen.')
        write(info,state)
        evaluate(NATIVE,val,RUN/'validation_native.json',[.25])
        state.update(status='native_validation_complete')
        write(info,state)
        return
    state = json.loads(info.read_text())
    assert state['native_sha256']==digest(NATIVE) and state['source_manifest_sha256']==digest(MANIFEST)
    if phase == 'train':
        assert state['status']=='native_validation_complete'
        view = json.loads((VIEW/'provenance.json').read_text())
        assert view['source_manifest_sha256']==digest(MANIFEST)
        state.update(status='training', training_view=view, epochs_attempted=epochs)
        write(info,state)
        start = time.monotonic()
        updates = 0
        def count_step(optimizer, args, kwargs):
            nonlocal updates
            updates += 1
        def on_train_start(trainer):
            trainer.optimizer.register_step_post_hook(count_step)
        def on_epoch_end(trainer):
            write(RUN/'updates.json', {**(json.loads((RUN/'updates.json').read_text()) if (RUN/'updates.json').exists() else {}),
                                       str(trainer.epoch+1): updates})
        native.add_callback('on_train_start', on_train_start)
        native.add_callback('on_train_epoch_end', on_epoch_end)
        native.train(data=str(VIEW/'data.yaml'), epochs=epochs, imgsz=640, rect=True,
            batch=48, device=0, workers=8, cache='ram', amp=False, save_period=1, val=True,
            plots=False, patience=0, seed=53, optimizer='AdamW', lr0=.001, mosaic=0,
            fliplr=0, flipud=0, degrees=0, translate=.04, scale=.12, hsv_h=0,hsv_s=0,hsv_v=.1,
            project=str(RUN),name='training')
        state.update(status='trained',training_seconds=time.monotonic()-start,
                     updates_attempted_completed_run=updates, batches_per_epoch=len(native.trainer.train_loader),
                     final_gradient_accumulation=native.trainer.accumulate)
        write(info,state)
        return
    if phase == 'select':
        assert state['status']=='trained'
        candidates=[]
        for path in sorted((RUN/'training/weights').glob('epoch*.pt')):
            epoch=int(path.stem.removeprefix('epoch'))+1
            threshold, metric = evaluate(path,val,RUN/f'validation_epoch_{epoch}.json',[.18,.25,.35])
            candidates.append(dict(epoch=epoch, checkpoint=str(path),threshold=threshold,metrics=metric['all']))
        assert len(candidates)==state['epochs_attempted']
        best=max(candidates,key=lambda c:(c['metrics']['f1'],c['metrics']['arabic_complete'],c['metrics']['arabic_pitch']))
        all_updates = json.loads((RUN/'updates.json').read_text())
        state.update(status='selection_frozen',selected=best,validation_candidates=candidates,
                     selected_updates=all_updates[str(best['epoch'])],
                     selected_sha256=digest(Path(best['checkpoint'])))
        write(info,state)
        return
    assert state['status']=='selection_frozen'
    test=[r for r in rows if r['split']=='test']
    assert len(test)==702
    selected=Path(state['selected']['checkpoint'])
    assert digest(selected)==state['selected_sha256']
    results={}
    for name,path,threshold in [('native',NATIVE,.25),('selected',selected,state['selected']['threshold'])]:
        file=RUN/f'test_{name}.json'
        if file.exists():
            results[name]=json.loads(file.read_text())['summary']
        else:
            _,results[name]=evaluate(path,test,file,[threshold],diagnosis=True)
    assert all(d['all']['N']==15748 and d['all']['microtonal_reference']==2520 for d in results.values())
    state.update(status='complete',test_results=results)
    write(info,state)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('baseline','train','select','test'))
    parser.add_argument('--epochs',type=int,default=5)
    args=parser.parse_args()
    execute(args.phase,args.epochs)
