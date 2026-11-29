"""Train reviewed synthetic Arabic pairs with unchanged legacy held-out splits."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from train_arabic import evaluate, examples, load_model, save_json, teacher_metrics, updates
from audit_dataset import audit


def main():
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=5000);p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--validation-every',type=int,default=500);p.add_argument('--minutes',type=float,default=15)
    p.add_argument('--minimum-validation-f1',type=float)
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'source').mkdir()
    for name in ('train_expansion.py','train_arabic.py','arabic_encoding.py','expand_arabic_data.py','admit_expansion.py','audit_dataset.py','merge_expansions.py'):
        (a.output/'source'/name).write_bytes((Path(__file__).parent/name).read_bytes())
    torch.manual_seed(29);np.random.seed(29);random.seed(29);torch.set_num_threads(4)
    began=time.monotonic();deadline=began+a.minutes*60
    parent=json.loads((a.parent/'metadata.json').read_text());checkpoint=a.parent/'pilot/best'
    model,loading=load_model(checkpoint,'cuda')
    for parameter in model.encoder.parameters():parameter.requires_grad_(False)
    manifest=json.loads((a.dataset/'manifest.json').read_text());byid={r['id']:r for r in manifest['records']}
    leakage=audit(a.dataset);save_json(a.output/'leakage_audit.json',leakage)
    if leakage['status']!='passed_checkable_guards':raise ValueError('Dataset leakage audit requires review')
    train=examples(a.dataset,'train',model.w2i,model,'cuda')
    validation=examples(a.dataset,'validation',model.w2i,model,'cuda')
    inherited={r['id']:r['fingerprint'] for r in json.loads((a.parent/'dataset_manifest.json').read_text())}
    new=[];legacy=[]
    for row in train+validation:
        r=byid[row['id']]
        if row['id'] in inherited and inherited[row['id']]!=row['fingerprint']:raise ValueError('Inherited pair changed')
        if r['kind']=='legacy_unchanged':
            if inherited[row['id']]!=row['fingerprint']:raise ValueError('Legacy data changed')
            if row['split']=='train':legacy.append(row)
        else:
            if row['split']!='train' or r['visual_review']['decision']!='accepted':raise ValueError('Unreviewed or held-out synthetic pair')
            if r['reference_sha256']!=hashlib.sha256(row['xml'].read_bytes()).hexdigest():raise ValueError('Reference changed after admission')
            if r['image_sha256']!=hashlib.sha256(row['xml'].with_suffix('.png').read_bytes()).hexdigest():raise ValueError('Image changed after admission')
            new.append(row)
    if not new:raise ValueError('No reviewed synthetic pairs')
    # Interleave legacy replay with the new cohort rather than a block of each.
    interleaved=[]
    for i in range(max(len(legacy),len(new))):
        if i<len(legacy):interleaved.append(legacy[i])
        if i<len(new):interleaved.append(new[i])
    metadata=dict(encoding=parent['encoding'],device='cuda',gpu=torch.cuda.get_device_name(0),versions=parent['versions'],
                  initialization='selected parent weights; fresh AdamW, no vocabulary changes',
                  parent=str(a.parent),parent_weight_sha256=hashlib.sha256((checkpoint/'model.safetensors').read_bytes()).hexdigest(),
                  original_checkpoint_identity=parent['original_checkpoint_identity'],old_size=parent['old_size'],
                  new_size=len(model.w2i),seed=29,loading=loading,args=vars(a),ar_weight=4,
                  dataset_counts=manifest['counts'],encoder='frozen, cached features',
                  scope='AI-reviewed synthetic exercises derived from raw-scan SMT drafts; exploratory legacy validation/test unchanged')
    save_json(a.output/'metadata.json',metadata)
    save_json(a.output/'dataset_manifest.json',[{k:v for k,v in r.items() if k in ('id','split','xml','fingerprint','tokens','preprocessing')} for r in train+validation])
    initial=evaluate(model,validation,a.output/'starting_validation')
    if initial!=parent['pilot']['validation']:raise ValueError('Parent validation mismatch')
    # Engineering gate on the new rendering/encoding cohort, discarded before full training.
    tiny=[r for r in new if r['id'] in ('006_right_staff01_v0','008_left_staff02_v0')]
    if len(tiny)!=2:raise ValueError('Missing new-pair overfit examples')
    overfit=a.output/'overfit';overfit.mkdir()
    metadata['overfit']=updates(model,tiny,800,3e-4,overfit,parent['old_size'],deadline,ar_weight=4)
    gate=evaluate(model,tiny,overfit/'train_predictions');metadata['overfit']['metrics']=gate
    metadata['overfit']['passed']=gate['complete_note_recall']>=.95 and gate['microtonal_pitch_recall']>=.95 and not gate['parse_failures'] and not gate['truncated']
    save_json(a.output/'metadata.json',metadata)
    if not metadata['overfit']['passed']:
        print('New-pair overfit gate failed; no full-data training',flush=True);return
    del model
    model,_=load_model(checkpoint,'cuda')
    for parameter in model.encoder.parameters():parameter.requires_grad_(False)
    pilot=a.output/'pilot';pilot.mkdir();model.save_pretrained(pilot/'best')
    floor=a.minimum_validation_f1 if a.minimum_validation_f1 is not None else initial['complete_note_f1']-.05
    if not 0<=floor<=initial['complete_note_f1']:raise ValueError('Invalid validation F1 floor')
    def score(m):return (m['microtonal_pitch_recall'] or 0,m['complete_note_f1'],-m['note_error_rate'])
    selection=dict(criterion='maximize validation exact microtonal recall, then complete-note F1, then lower NER, subject to the recorded minimum validation F1',
                   minimum_validation_f1=floor,best_step=0,best_score=score(initial),checkpoints=[dict(step=0,eligible=True,metrics=initial)])
    def select(step):
        metrics=evaluate(model,validation,pilot/f'validation_step_{step:05d}')
        eligible=metrics['complete_note_f1']>=floor and not metrics['parse_failures'] and not metrics['truncated']
        selection['checkpoints'].append(dict(step=step,eligible=eligible,metrics=metrics))
        if eligible and score(metrics)>tuple(selection['best_score']):
            selection.update(best_step=step,best_score=score(metrics));model.save_pretrained(pilot/'best')
        save_json(pilot/'selection.json',selection)
    metadata['pilot']=updates(model,interleaved,a.steps,a.lr,pilot,parent['old_size'],deadline,
                              ar_weight=4,callback=select,validation_every=a.validation_every)
    metadata['pilot']['selection']=selection
    del model
    model,_=load_model(pilot/'best','cuda')
    metadata['pilot']['validation']=evaluate(model,validation,pilot/'validation_predictions')
    selected=next(r for r in selection['checkpoints'] if r['step']==selection['best_step'])
    if metadata['pilot']['validation']!=selected['metrics']:raise ValueError('Selected validation did not reproduce after reload')
    metadata['pilot']['synthetic_train']=evaluate(model,new,pilot/'synthetic_train_predictions')
    test=examples(a.dataset,'test',model.w2i,model,'cuda')
    # Confirm test image/XML fingerprints are exactly those of the fixed parent experiment.
    for row in test:
        previous=json.loads((a.parent/'pilot/test_predictions'/f'{row["id"]}.evaluation.json').read_text())
        if previous['fingerprint']!=row['fingerprint']:raise ValueError('Test set changed')
    metadata['pilot']['test']=evaluate(model,test,pilot/'test_predictions')
    metadata['elapsed_seconds']=time.monotonic()-began;metadata['peak_gpu_bytes']=torch.cuda.max_memory_allocated()
    metadata['source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.output/'source').iterdir()}
    save_json(a.output/'metadata.json',metadata)
    save_json(pilot/'best/checkpoint_identity.json',dict(parent_weight_sha256=metadata['parent_weight_sha256'],
              selected_additional_updates=selection['best_step'],dataset_manifest_sha256=hashlib.sha256((a.dataset/'manifest.json').read_bytes()).hexdigest(),
              model_sha256=hashlib.sha256((pilot/'best/model.safetensors').read_bytes()).hexdigest(),encoding=metadata['encoding']))


if __name__=='__main__':main()
