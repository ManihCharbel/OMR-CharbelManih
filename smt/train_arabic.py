"""Bounded, batch-one SMT decoder fine-tuning with exact AR-KERN event labels."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import torch
import transformers
import safetensors
import PIL
from PIL import Image
from arabic_encoding import BASE, VERSION, decode_ar, decode_tokens, expanded_vocabulary, note_token, target_tokens
from evaluate_notes import compare, reference_events

sys.path.insert(0, str(BASE / 'vendor'))
from smt_model import SMTModelForCausalLM


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + '\n')


def load_model(path, device):
    model, loading = SMTModelForCausalLM.from_pretrained(str(path), output_loading_info=True)
    if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(loading)
    # Nonpersistent buffers preserve the released state-dict format and move with .to().
    for module in (model.positional_2D, model.decoder.positional_1D):
        pe = module.pe
        del module.pe
        module.register_buffer('pe', pe, persistent=False)
    return model.to(device), loading


def resize(model, vocabulary, initialization='related'):
    emb, head = model.decoder.embedding, model.decoder.out_layer
    old_size, dim = emb.weight.shape
    size = len(vocabulary)
    new_emb = torch.nn.Embedding(size, dim, device=emb.weight.device, dtype=emb.weight.dtype)
    new_head = torch.nn.Conv1d(dim, size, 1, device=head.weight.device, dtype=head.weight.dtype)
    with torch.no_grad():
        # Mean initialization is a recorded starting heuristic, never a pitch label.
        new_emb.weight.copy_(emb.weight.mean(0).expand(size, -1))
        new_head.weight.copy_(head.weight.mean(0).expand(size, -1, -1))
        new_head.bias.copy_(head.bias.mean().expand(size))
        new_emb.weight[:old_size].copy_(emb.weight)
        new_head.weight[:old_size].copy_(head.weight)
        new_head.bias[:old_size].copy_(head.bias)
        if initialization == 'related':
            for token, index in vocabulary.items():
                if index < old_size:
                    continue
                related = None
                if token.startswith('AR_N_'):
                    step, octave, _, duration = decode_ar(token)
                    related = note_token((step, octave, F(0), duration))
                elif token.startswith('*M'):
                    related = '*M4/4'
                elif token.startswith('*clef'):
                    related = '*clefG2'
                old_index = vocabulary.get(related)
                if old_index is not None and old_index < old_size:
                    new_emb.weight[index].copy_(emb.weight[old_index])
                    new_head.weight[index].copy_(head.weight[old_index])
                    new_head.bias[index].copy_(head.bias[old_index])
    assert torch.equal(emb.weight, new_emb.weight[:old_size])
    assert torch.equal(head.weight, new_head.weight[:old_size])
    assert torch.equal(head.bias, new_head.bias[:old_size])
    model.decoder.embedding, model.decoder.out_layer = new_emb, new_head
    model.config.out_categories = size
    model.config.w2i = model.w2i = vocabulary
    model.config.i2w = model.i2w = {str(i): t for t, i in vocabulary.items()}
    return old_size


def normalize_staff(image, maxh):
    """Identical geometry rule to the historical evaluate_dataset.py baseline."""
    ink = (np.array(image) < 128).mean(axis=1)
    groups = []
    for y in np.where(ink > .8)[0]:
        if not groups or y > groups[-1][-1]+1:
            groups.append([int(y)])
        else:
            groups[-1].append(int(y))
    centers = [float(np.mean(g)) for g in groups]
    candidates = [centers[i:i+5] for i in range(len(centers)-4)]
    candidates = [g for g in candidates if min(np.diff(g)) > 2 and max(np.diff(g))/min(np.diff(g)) < 1.2]
    if not candidates:
        raise ValueError('Cannot establish five staff lines')
    lines = min(candidates, key=lambda g: np.std(np.diff(g)))
    scale = 9 / float(np.median(np.diff(lines)))
    top = 57-round(lines[0]*scale)
    resized = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.BILINEAR)
    if top < 0 or resized.height+top > maxh:
        raise ValueError('Normalization would crop the score')
    canvas = Image.new('L', (resized.width, maxh), 255)
    canvas.paste(resized, (0, top))
    return canvas, dict(target_staff_spacing=9, target_staff_top=57, scale=scale,
                       top_padding=top, canvas_size=list(canvas.size))


def examples(dataset, split, vocabulary, model, device):
    result = []
    for xml in sorted((dataset / split).glob('*.musicxml')):
        tokens = ['<bos>'] + target_tokens(xml) + ['<eos>']
        unknown = set(tokens) - vocabulary.keys()
        if unknown:
            raise ValueError(f'{xml}: OOV {unknown}')
        if len(tokens) > model.config.maxlen:
            raise ValueError(f'{xml}: target too long')
        image = Image.open(xml.with_suffix('.png')).convert('L')
        image, preprocessing = normalize_staff(image, model.config.maxh)
        if image.width > model.config.maxw or image.height > model.config.maxh:
            raise ValueError(f'{xml}: positional bounds exceeded')
        tensor = torch.from_numpy(np.array(image, dtype=np.float32) / 255)[None, None].to(device)
        model.eval()
        with torch.no_grad():
            features = model.forward_encoder(tensor).detach()
        result.append(dict(id=xml.stem, split=split, xml=xml,
                           preprocessing=preprocessing,
                           fingerprint=hashlib.sha256(xml.read_bytes()+xml.with_suffix('.png').read_bytes()).hexdigest(),
                           tokens=tokens, ids=torch.tensor([[vocabulary[t] for t in tokens]], device=device),
                           features=features, reference=reference_events(xml)))
    if not result:
        raise ValueError(f'Empty split: {split}')
    return result


@torch.no_grad()
def evaluate(model, rows, out, max_tokens=384):
    out.mkdir(parents=True, exist_ok=False)
    model.eval()
    total = {k: 0 for k in ('N', 'M', 'C', 'S', 'D', 'I', 'microtonal_reference',
                            'microtonal_pitch_correct', 'microtonal_complete_correct',
                            'ordinary_reference', 'ordinary_pitch_correct')}
    results = []
    for row in rows:
        ids = torch.tensor([[model.w2i['<bos>']]], device=row['features'].device)
        predicted = []
        ended = False
        for _ in range(min(max_tokens, model.config.maxlen-1)):
            logits = model.forward_decoder(row['features'], ids).logits
            idx = int(logits[0, :, -1].argmax())
            token = model.i2w[str(idx)]
            if token == '<eos>':
                ended = True
                break
            predicted.append(token)
            ids = torch.cat((ids, torch.tensor([[idx]], device=ids.device)), 1)
        save_json(out / (row['id'] + '.tokens.json'), predicted)
        (out / (row['id'] + '.arkrn')).write_text(''.join(predicted).replace('<b>', '\n').replace('<s>', ' ').replace('<t>', '\t'))
        error = None
        try:
            if not ended:
                raise ValueError('Decoding limit reached; scoring as empty prediction')
            events = decode_tokens(predicted, require_header=True)
        except ValueError as exc:
            events = []
            error = str(exc)
        counts, alignment = compare(row['reference'], events)
        for k in total:
            total[k] += counts[k]
        result = dict(id=row['id'], split=row['split'], fingerprint=row['fingerprint'],
                      eos=ended, parse_error=error, metrics=counts, alignment=alignment)
        save_json(out / (row['id'] + '.evaluation.json'), result)
        results.append(result)
    total.update(complete_note_recall=total['C']/total['N'],
                 complete_note_precision=total['C']/total['M'] if total['M'] else 0,
                 complete_note_f1=2*total['C']/(total['N']+total['M']),
                 note_error_rate=(total['S']+total['D']+total['I'])/total['N'],
                 microtonal_pitch_recall=total['microtonal_pitch_correct']/total['microtonal_reference'] if total['microtonal_reference'] else None,
                 ordinary_pitch_recall=total['ordinary_pitch_correct']/total['ordinary_reference'] if total['ordinary_reference'] else None,
                 parse_failures=sum(r['parse_error'] is not None for r in results),
                 truncated=sum(not r['eos'] for r in results))
    save_json(out / 'summary.json', total)
    with (out/'results.csv').open('w', newline='') as f:
        flat = [dict(id=r['id'], split=r['split'], eos=r['eos'], parse_error=r['parse_error'], **r['metrics']) for r in results]
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    with (out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(total))
        writer.writeheader(); writer.writerow(total)
    print(json.dumps(dict(evaluation=str(out), **total)), flush=True)
    return total


def teacher_loss(model, row, ar_weight=1.):
    ids = row['ids']
    logits = model.forward_decoder(row['features'], ids[:, :-1]).logits
    if logits.shape[2] != ids.shape[1]-1:
        raise ValueError('Teacher forcing alignment failed')
    if ar_weight == 1.:
        return torch.nn.functional.cross_entropy(logits, ids[:, 1:], ignore_index=model.padding_token)
    losses = torch.nn.functional.cross_entropy(logits, ids[:, 1:], reduction='none')
    weights = torch.tensor([[ar_weight if t.startswith('AR_N_') else 1.
                             for t in row['tokens'][1:]]], device=ids.device)
    return (losses*weights).sum()/weights.sum()


@torch.no_grad()
def teacher_metrics(model, rows):
    model.eval()
    losses = []
    correct = total = ar_correct = ar_total = 0
    for row in rows:
        logits = model.forward_decoder(row['features'], row['ids'][:, :-1]).logits
        predicted = logits.argmax(1)
        labels = row['ids'][:, 1:]
        losses.append(float(torch.nn.functional.cross_entropy(logits, labels)))
        correct += int((predicted == labels).sum())
        total += labels.numel()
        for index, token in enumerate(row['tokens'][1:]):
            if token.startswith('AR_N_'):
                ar_total += 1
                ar_correct += int(predicted[0, index] == labels[0, index])
    return dict(mean_example_loss=sum(losses)/len(losses), token_correct=correct,
                token_total=total, ar_token_correct=ar_correct, ar_token_total=ar_total)


def updates(model, rows, steps, lr, out, old_size, deadline, ar_weight=1., callback=None, validation_every=300):
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    history = []
    began = time.monotonic()
    new_grad = None
    for step in range(1, steps+1):
        if time.monotonic() >= deadline:
            break
        model.decoder.train()
        row = rows[(step-1) % len(rows)]
        optimizer.zero_grad(set_to_none=True)
        loss = teacher_loss(model, row, ar_weight)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        if step == 1:
            new_grad = float(model.decoder.out_layer.weight.grad[old_size:].norm())
            embedding_grad = float(model.decoder.embedding.weight.grad[old_size:].norm())
            if new_grad == 0 or embedding_grad == 0:
                raise ValueError('New vocabulary has zero gradient')
        norm = torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise ValueError('Nonfinite gradient')
        optimizer.step()
        item = dict(step=step, example=row['id'], loss=float(loss.detach()), elapsed_seconds=time.monotonic()-began)
        history.append(item)
        if step == 1 or step % 20 == 0:
            print(json.dumps(item), flush=True)
        if callback and step % validation_every == 0:
            callback(step)
    if callback and history and len(history) % validation_every:
        callback(len(history))
    model.eval()
    model.save_pretrained(out / 'last')
    torch.save(dict(optimizer=optimizer.state_dict(), step=len(history), seed=7,
                    python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []), out/'optimizer.pt')
    save_json(out/'history.json', history)
    return dict(updates=len(history), elapsed_seconds=time.monotonic()-began,
                new_head_gradient_norm=new_grad,
                new_embedding_gradient_norm=embedding_grad if history else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, default=Path(__file__).parent/'checkpoints/original')
    p.add_argument('--dataset', type=Path, default=BASE/'data/staff_dataset')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--overfit-steps', type=int, default=300)
    p.add_argument('--pilot-steps', type=int, default=300)
    p.add_argument('--minutes', type=float, default=30)
    p.add_argument('--initialization', choices=['related', 'mean'], default='related')
    p.add_argument('--pilot-lr', type=float, default=5e-5)
    p.add_argument('--ar-weight', type=float, default=1.)
    p.add_argument('--validation-every', type=int, default=300)
    a = p.parse_args()
    if a.ar_weight <= 0 or a.validation_every <= 0 or a.pilot_lr <= 0:
        p.error('Weights, learning rate and validation interval must be positive')
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'source').mkdir()
    source_hashes = {}
    for name in ('train_arabic.py', 'arabic_encoding.py'):
        data = (Path(__file__).parent/name).read_bytes()
        (a.output/'source'/name).write_bytes(data)
        source_hashes[name] = hashlib.sha256(data).hexdigest()
    torch.manual_seed(7); random.seed(7); np.random.seed(7); torch.set_num_threads(4)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu explicitly')
    start = time.monotonic(); deadline = start + a.minutes*60
    identity = json.loads((BASE/'checkpoint_identity.json').read_text())
    weight_hash = hashlib.sha256((a.checkpoint/'model.safetensors').read_bytes()).hexdigest()
    if weight_hash != identity['weights_sha256']:
        raise ValueError('Original checkpoint checksum mismatch')
    model, loading = load_model(a.checkpoint, a.device)
    old = dict(model.w2i)
    targets = [target_tokens(f) for f in sorted((a.dataset/'train').glob('*.musicxml'))]
    new = expanded_vocabulary(old, targets)
    old_size = resize(model, new, a.initialization)
    for param in model.encoder.parameters():
        param.requires_grad_(False)
    metadata = dict(encoding=VERSION, seed=7, torch=torch.__version__, device=a.device,
                    versions=dict(python=sys.version, torch=torch.__version__,
                                  transformers=transformers.__version__, numpy=np.__version__,
                                  pillow=PIL.__version__, safetensors=safetensors.__version__),
                    gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None,
                    checkpoint=str(a.checkpoint), loading=loading, old_size=old_size, new_size=len(new),
                    original_checkpoint_identity=identity, verified_weight_sha256=weight_hash,
                    source_sha256=source_hashes,
                    new_tokens=[t for t in new if t not in old], initialization=a.initialization,
                    old_ids_and_rows_preserved=True, batch_size=1, encoder='frozen, cached features',
                    preprocessing='historical staff_spacing_9_top_57, bilinear resize, grayscale /255',
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    args=vars(a), scope='legacy rendered staff crops, AI-reviewed tiny subset; exploratory page splits, not verified piece splits')
    save_json(a.output/'metadata.json', metadata)
    model.save_pretrained(a.output/'expanded_untrained')
    reloaded, _ = load_model(a.output/'expanded_untrained', a.device)
    for k, v in model.state_dict().items():
        if not torch.equal(v, reloaded.state_dict()[k]):
            raise ValueError(f'Reload mismatch: {k}')
    del reloaded
    train = examples(a.dataset, 'train', new, model, a.device)
    validation = examples(a.dataset, 'validation', new, model, a.device)
    save_json(a.output/'dataset_manifest.json', [{k:v for k,v in r.items() if k in ('id','split','xml','fingerprint','tokens','preprocessing')} for r in train+validation])
    tiny = [r for r in train if r['id'] in ('00011_L_s07', '00014_L_s04')]
    if len(tiny) != 2:
        raise ValueError('Missing reviewed tiny subset')
    original, _ = load_model(a.checkpoint, a.device)
    evaluate(original, tiny, a.output/'original_train')
    if a.pilot_steps:
        evaluate(original, validation, a.output/'original_validation')
    del original
    evaluate(model, tiny, a.output/'expanded_untrained_train')
    overfit = a.output/'overfit'; overfit.mkdir()
    metadata['overfit'] = updates(model, tiny, a.overfit_steps, 3e-4, overfit, old_size, deadline)
    metadata['overfit']['teacher_forced'] = teacher_metrics(model, tiny)
    metrics = evaluate(model, tiny, overfit/'train_predictions')
    metadata['overfit']['metrics'] = metrics
    passed = metrics['complete_note_recall'] >= .95 and metrics['microtonal_pitch_recall'] >= .95 and not metrics['parse_failures'] and not metrics['truncated']
    metadata['overfit']['passed'] = passed
    metadata['elapsed_seconds'] = time.monotonic()-start
    metadata['peak_gpu_bytes'] = torch.cuda.max_memory_allocated() if a.device=='cuda' else None
    save_json(a.output/'metadata.json', metadata)
    if not passed or not a.pilot_steps or time.monotonic() >= deadline:
        print('Overfit gate or time cap stopped progression; evidence and checkpoint saved.', flush=True)
        return
    # A fresh expanded initialization prevents carrying tiny-subset overfit into pilot.
    del model
    model, _ = load_model(a.output/'expanded_untrained', a.device)
    for param in model.encoder.parameters():
        param.requires_grad_(False)
    evaluate(model, validation, a.output/'expanded_validation')
    pilot = a.output/'pilot'; pilot.mkdir()
    selection = dict(criterion='maximum validation complete-note F1; then microtonal pitch recall; then minimum NER',
                     best_step=None, best_score=None, checkpoints=[])
    def select_checkpoint(step):
        metrics = evaluate(model, validation, pilot/f'validation_step_{step:05d}')
        score = (metrics['complete_note_f1'], metrics['microtonal_pitch_recall'] or 0, -metrics['note_error_rate'])
        selection['checkpoints'].append(dict(step=step, metrics=metrics))
        if selection['best_score'] is None or score > tuple(selection['best_score']):
            selection.update(best_score=score, best_step=step)
            model.save_pretrained(pilot/'best')
        save_json(pilot/'selection.json', selection)
    metadata['pilot'] = updates(model, train, a.pilot_steps, a.pilot_lr, pilot, old_size, deadline,
                                ar_weight=a.ar_weight, callback=select_checkpoint,
                                validation_every=a.validation_every)
    if selection['best_step'] is None:
        metadata['pilot']['status'] = 'No updates before time cap; no test performed'
        save_json(a.output/'metadata.json', metadata)
        return
    metadata['pilot']['selection'] = selection
    del model
    model, _ = load_model(pilot/'best', a.device)
    metadata['pilot']['validation'] = evaluate(model, validation, pilot/'validation_predictions')
    # The test is evaluated only after validation selects a trained checkpoint.
    test = examples(a.dataset, 'test', new, model, a.device)
    original, _ = load_model(a.checkpoint, a.device)
    metadata['original_test'] = evaluate(original, test, a.output/'original_test')
    del original
    metadata['pilot']['test'] = evaluate(model, test, pilot/'test_predictions')
    metadata['elapsed_seconds'] = time.monotonic()-start
    metadata['peak_gpu_bytes'] = torch.cuda.max_memory_allocated() if a.device=='cuda' else None
    save_json(a.output/'metadata.json', metadata)


if __name__ == '__main__':
    main()
