"""Continue a selected Arabic checkpoint with validation-only model selection."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from arabic_encoding import BASE
from train_arabic import evaluate, examples, load_model, save_json, teacher_metrics, updates


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--validation-every', type=int, default=500)
    p.add_argument('--minutes', type=float, default=15)
    a = p.parse_args()
    if a.steps <= 0 or a.lr <= 0 or a.validation_every <= 0:
        p.error('Steps, learning rate and validation interval must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this continuation')
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'source').mkdir()
    for name in ('train_more.py', 'train_arabic.py', 'arabic_encoding.py'):
        (a.output/'source'/name).write_bytes((Path(__file__).parent/name).read_bytes())
    torch.manual_seed(17); random.seed(17); np.random.seed(17); torch.set_num_threads(4)
    began = time.monotonic()
    parent = json.loads((a.parent/'metadata.json').read_text())
    checkpoint = a.parent/'pilot/best'
    model, loading = load_model(checkpoint, 'cuda')
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    dataset = BASE/'data/staff_dataset'
    train = examples(dataset, 'train', model.w2i, model, 'cuda')
    validation = examples(dataset, 'validation', model.w2i, model, 'cuda')
    inherited = {r['id']:r['fingerprint'] for r in json.loads((a.parent/'dataset_manifest.json').read_text())}
    for row in train+validation:
        if inherited[row['id']] != row['fingerprint']:
            raise ValueError('Dataset changed since the parent run')
    save_json(a.output/'dataset_manifest.json', [{k:v for k,v in row.items() if k in
              ('id','split','xml','fingerprint','tokens','preprocessing')} for row in train+validation])
    metadata = dict(encoding=parent['encoding'], device='cuda', gpu=torch.cuda.get_device_name(0),
                    versions=parent['versions'], initialization='continue selected weights; fresh AdamW',
                    parent=str(a.parent), parent_step=parent['pilot']['selection']['best_step'],
                    parent_weight_sha256=hashlib.sha256((checkpoint/'model.safetensors').read_bytes()).hexdigest(),
                    original_checkpoint_identity=parent['original_checkpoint_identity'],
                    old_size=parent['old_size'], new_size=len(model.w2i), seed=17,
                    loading=loading, args=vars(a), encoder='frozen, cached features',
                    optimizer_restart_reason='Parent optimizer belongs to last update 1500, not selected update 1200',
                    ar_weight=4, scope=parent['scope'])
    save_json(a.output/'metadata.json', metadata)
    pilot = a.output/'pilot'; pilot.mkdir()
    def score(metrics):
        return (metrics['complete_note_f1'], metrics['microtonal_pitch_recall'] or 0, -metrics['note_error_rate'])
    initial = evaluate(model, validation, a.output/'starting_validation')
    if initial != parent['pilot']['validation']:
        raise ValueError('Starting checkpoint does not reproduce parent validation')
    model.save_pretrained(pilot/'best')
    selection = dict(criterion='maximum validation complete-note F1; then microtonal pitch recall; then minimum NER',
                     best_step=0, best_score=score(initial), checkpoints=[dict(step=0, metrics=initial)])
    def select(step):
        metrics = evaluate(model, validation, pilot/f'validation_step_{step:05d}')
        selection['checkpoints'].append(dict(step=step, metrics=metrics))
        if score(metrics) > tuple(selection['best_score']):
            selection.update(best_step=step, best_score=score(metrics))
            model.save_pretrained(pilot/'best')
        save_json(pilot/'selection.json', selection)
    metadata['pilot'] = updates(model, train, a.steps, a.lr, pilot, parent['old_size'],
                                began+a.minutes*60, ar_weight=4, callback=select,
                                validation_every=a.validation_every)
    metadata['pilot']['selection'] = selection
    del model
    model, _ = load_model(pilot/'best', 'cuda')
    metadata['pilot']['train_teacher_forced'] = teacher_metrics(model, train)
    metadata['pilot']['validation'] = evaluate(model, validation, pilot/'validation_predictions')
    # Test labels are loaded only after validation locks the selected checkpoint.
    test = examples(dataset, 'test', model.w2i, model, 'cuda')
    metadata['pilot']['test'] = evaluate(model, test, pilot/'test_predictions')
    metadata['elapsed_seconds'] = time.monotonic()-began
    metadata['peak_gpu_bytes'] = torch.cuda.max_memory_allocated()
    metadata['source_sha256'] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.output/'source').iterdir()}
    save_json(a.output/'metadata.json', metadata)
    save_json(pilot/'best/checkpoint_identity.json', dict(
        parent_weight_sha256=metadata['parent_weight_sha256'],
        additional_selected_updates=selection['best_step'],
        cumulative_selected_updates=metadata['parent_step']+selection['best_step'],
        model_sha256=hashlib.sha256((pilot/'best/model.safetensors').read_bytes()).hexdigest(),
        encoding=metadata['encoding']))


if __name__ == '__main__':
    main()
