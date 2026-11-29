"""Adapt verified Zeus with exact decomposed alteration targets and validation selection."""
import argparse,copy,json,random,time,shutil
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import torch
from torch import nn
import paths
from codec import encode,decode
from model import ZeusTorch
from metrics import score,save,sha

DATA=paths.ROOT/'datasets/arabic_expansion_v3/paired_dataset'
CACHE=paths.ROOT/'datasets/zeus_native_preprocessing_v1'
VISUAL_TARGETS=False
EXCLUDED_TRAINING_IDS=set()


def labels(xml):
    tokens,warnings=encode(xml)
    if VISUAL_TARGETS:tokens=[t for t in tokens if not t.startswith('alter:')]
    return tokens,warnings


def load(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    m=ZeusTorch(len(checkpoint['vocabulary']));m.load_state_dict(checkpoint['state_dict'],strict=True)
    m.recover_conflicts=checkpoint.get('recover_conflicts',False)
    return m.cuda(),checkpoint['vocabulary']


def store(model,vocab,path):
    torch.save(dict(state_dict=model.state_dict(),vocabulary=vocab,height=96,bos_eos=0,recover_conflicts=getattr(model,'recover_conflicts',False),codec='exact-lmx-v1'),path)


def extend(model,vocab,tokens):
    old=len(vocab);new=vocab+sorted(set(tokens)-set(vocab))
    embedding=nn.Embedding(len(new),192,device='cuda');head=nn.Linear(192,len(new),device='cuda')
    with torch.no_grad():
        embedding.weight[:old].copy_(model.embedding.weight)
        head.weight[:old].copy_(model.output.weight);head.bias[:old].copy_(model.output.bias)
        for i,t in enumerate(new[old:],old):
            related='flat' if ('-11of25' in t or t=='slash-flat' or t=='alter:-1of1') else 'sharp' if ('1of2' in t or t in ('quarter-sharp','alter:1of1')) else 'natural' if t.startswith('alter:') else 'beats:4'
            j=vocab.index(related)
            embedding.weight[i].copy_(model.embedding.weight[j]);head.weight[i].copy_(model.output.weight[j]);head.bias[i].copy_(model.output.bias[j]-3)
            embedding.weight[i].add_(torch.randn_like(embedding.weight[i])*.001)
        assert torch.equal(embedding.weight[:old],model.embedding.weight)
        assert torch.equal(head.weight[:old],model.output.weight)
    model.embedding=embedding;model.output=head
    return new


def examples(model,cohort,split,vocab):
    dataset=DATA if cohort=='main' else paths.ROOT/'datasets/arabic_scan_holdout_v1/paired_dataset'
    lookup={t:i for i,t in enumerate(vocab)};result=[];model.eval()
    manifest=json.loads((CACHE/'manifest.json').read_text())
    byid={(r['cohort'],r['split'],r['id']):r for r in manifest['records']}
    for xml in sorted((dataset/split).glob('*.musicxml')):
        if split=='train' and xml.stem in EXCLUDED_TRAINING_IDS:continue
        record=byid[(cohort,split,xml.stem)]
        p=CACHE/cohort/split/(xml.stem+'.npy')
        assert sha(xml)==record['reference_sha256'] and sha(xml.with_suffix('.png'))==record['image_sha256'] and sha(p)==record['preprocessed_sha256']
        array=np.load(p);x=torch.from_numpy(array).permute(2,0,1)[None].cuda()
        with torch.inference_mode():features=model.encode(x)
        tokens,warnings=labels(xml) if split in ('train','validation') else ([],None)
        if warnings:raise ValueError(warnings)
        ids=[lookup[t] for t in tokens]+[0] if split=='train' else []
        result.append(dict(id=xml.stem,split=split,cohort=cohort,reference_path=str(xml),image_sha256=sha(xml.with_suffix('.png')),reference_sha256=sha(xml),preprocessed_sha256=sha(p),input=x,features=features.clone().detach(),tokens=tokens,ids=ids))
    return result


def evaluate(model,items,vocab,output,full_encoder=False):
    model.eval();rows=[];exports=output.parent/(output.name+'_xml');exports.mkdir(parents=True,exist_ok=False)
    with torch.inference_mode():
        for row in items:
            features=model.encode(row['input']) if full_encoder else row['features']
            ids,eos=model.generate(features);tokens=[vocab[i] for i in ids];err=None;warnings='';path=exports/(row['id']+'.musicxml')
            try:
                if not eos:raise ValueError('Generation reached fixed 700-token cap without EOS')
                tree,warnings=decode(tokens,True,recover_conflicts=getattr(model,'recover_conflicts',False));tree.write(path,encoding='utf-8',xml_declaration=True)
            except Exception as exc:err=str(exc)
            rows.append({k:row[k] for k in ('id','split','reference_path','image_sha256')}|dict(tokens=tokens,prediction_path=str(path),error=err,decoder_warnings=warnings))
    return score(rows,output)


def update(model,row,optimizer,vocab,full_encoder=False,micro_weight=4.):
    model.train()
    # Preserve pretrained BN running moments; learned affine parameters can adapt.
    for b in model.bns.values():b.eval()
    optimizer.zero_grad(set_to_none=True)
    memory=model.encode(row['input']) if full_encoder else row['features']
    targets=torch.tensor([row['ids']],device='cuda');inputs=torch.cat([targets.new_zeros(1,1),targets[:,:-1]],1)
    logits=model.teacher(memory,inputs)
    losses=nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten(),reduction='none')
    weights=losses.new_tensor([micro_weight if vocab[i] in ('slash-flat','quarter-sharp','alter:-11of25','alter:1of2') else 1. for i in row['ids']])
    loss=(losses*weights).sum()/weights.sum()
    assert torch.isfinite(loss)
    loss.backward();grad=nn.utils.clip_grad_norm_(model.parameters(),5);assert torch.isfinite(grad)
    optimizer.step();return float(loss.detach())


def main():
    global VISUAL_TARGETS,EXCLUDED_TRAINING_IDS
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=8000);p.add_argument('--gate-steps',type=int,default=500)
    p.add_argument('--lr',type=float,default=.0001);p.add_argument('--parent',type=Path,default=paths.BASE/'checkpoints/pretrained_torch.pt');p.add_argument('--train-encoder',action='store_true');p.add_argument('--continue-vocabulary',action='store_true')
    p.add_argument('--recover-conflicts',action='store_true');p.add_argument('--candidate',type=Path);p.add_argument('--minimum-validation-f1',type=float)
    p.add_argument('--visual-targets',action='store_true');p.add_argument('--training-quarantine',type=Path)
    a=p.parse_args();assert torch.cuda.is_available();torch.set_num_threads(4);torch.manual_seed(53);random.seed(53);np.random.seed(53)
    VISUAL_TARGETS=a.visual_targets
    if a.training_quarantine:
        quarantine=json.loads(a.training_quarantine.read_text())
        assert quarantine['policy']=='training-only visual/semantic roundtrip'
        EXCLUDED_TRAINING_IDS={r['id'] for r in quarantine['records']}
        assert all(r['split']=='train' for r in quarantine['records'])
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'source').mkdir()
    for f in paths.BASE.glob('*.py'):shutil.copy2(f,a.output/'source'/f.name)
    assert json.loads((paths.BASE/'runs/conversion_verification.json').read_text())['status']=='passed'
    audit=json.loads((DATA.parent/'leakage_audit.json').read_text());assert audit['status']=='passed_checkable_guards' and audit['manifest_sha256']==sha(DATA/'manifest.json')
    model,vocab=load(a.parent)
    model.recover_conflicts=a.recover_conflicts
    if not a.continue_vocabulary:vocab=extend(model,vocab,[t for xml in (DATA/'train').glob('*.musicxml') if xml.stem not in EXCLUDED_TRAINING_IDS for t in labels(xml)[0]])
    for n,param in model.named_parameters():param.requires_grad_(a.train_encoder or not n.startswith(('convs.','bns.','encoder_rnns.')))
    train=examples(model,'main','train',vocab);validation=examples(model,'main','validation',vocab)
    data=[{k:v for k,v in row.items() if k not in ('features','input','ids')} for row in train+validation]
    save(a.output/'data_manifest.json',data);save(a.output/'vocabulary.json',vocab)
    initial=evaluate(model,validation,vocab,a.output/'starting_validation',a.train_encoder)
    baseline=initial
    use_candidate=False
    if a.candidate:
        candidate,cvocab=load(a.candidate);assert cvocab==vocab
        candidate.recover_conflicts=a.recover_conflicts
        candidate_metrics=evaluate(candidate,validation,vocab,a.output/'candidate_validation',True)
        floor=a.minimum_validation_f1 if a.minimum_validation_f1 is not None else initial['complete_note_f1']-.03
        def candidate_score(metric):return (metric['microtonal_pitch_recall'] or 0,metric['complete_note_f1'],-metric['note_error_rate'])
        initial_ok=not initial['parse_failures'] and initial['complete_note_f1']>=floor
        use_candidate=not initial_ok or candidate_score(candidate_metrics)>candidate_score(initial)
        if use_candidate:baseline=candidate_metrics
        del candidate
    meta=dict(args=vars(a),seed=53,model='Zeus solo26 residual CNN + BiLSTM encoder + Bahdanau LSTM decoder',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,parent=str(a.parent),parent_sha256=sha(a.parent),native_metadata_sha256=sha(paths.BASE/'runs/native_baseline_001/metadata.json'),dataset_manifest_sha256=sha(DATA/'manifest.json'),preprocessing_manifest_sha256=sha(CACHE/'manifest.json'),initial_validation=initial,vocabulary_size=len(vocab),selection_policy='Validation Arabic pitch recall, then complete-note F1, then lower NER; parent candidate zero and F1 floor parent minus .03',minimum_validation_f1=initial['complete_note_f1']-.03,micro_token_loss_weight=4,source_sha256={f.name:sha(f) for f in (a.output/'source').iterdir()})
    save(a.output/'metadata.json',meta);store(model,vocab,a.output/'starting.pt')
    meta['selection_baseline']=baseline
    if a.minimum_validation_f1 is not None:meta['minimum_validation_f1']=a.minimum_validation_f1
    assert not baseline['parse_failures'] and baseline['complete_note_f1']>=meta['minimum_validation_f1']
    meta['candidate_sha256']=sha(a.candidate) if a.candidate else None
    meta['candidate_selected_as_baseline']=use_candidate
    tiny=[r for r in train if r['id'] in ('006_right_staff01_v0','008_left_staff02_v0')];assert len(tiny)==2
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003,weight_decay=.0001)
    start=time.monotonic()
    for step in range(a.gate_steps):
        loss=update(model,tiny[step%2],opt,vocab,a.train_encoder)
        if step%50==0:print('gate',step,loss,flush=True)
    gate=evaluate(model,tiny,vocab,a.output/'overfit',a.train_encoder)
    meta['overfit']=dict(updates=a.gate_steps,metrics=gate,elapsed_seconds=time.monotonic()-start,discarded=True,passed=gate['complete_note_recall']>=.95 and gate['microtonal_pitch_recall']>=.95)
    save(a.output/'metadata.json',meta)
    if not meta['overfit']['passed']:store(model,vocab,a.output/'failed_gate.pt');raise RuntimeError('Tiny training gate failed; full training withheld')
    del model,opt;model,vocab=load(a.output/'starting.pt')
    model.recover_conflicts=a.recover_conflicts
    for n,param in model.named_parameters():param.requires_grad_(a.train_encoder or not n.startswith(('convs.','bns.','encoder_rnns.')))
    groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith(('convs.','bns.','encoder_rnns.'))],lr=a.lr)]
    if a.train_encoder:groups.append(dict(params=[p for n,p in model.named_parameters() if n.startswith(('convs.','bns.','encoder_rnns.'))],lr=a.lr*.1))
    opt=torch.optim.AdamW(groups,weight_decay=.0001)
    legacy_micro=[r for r in train if '_staff' not in r['id'] and any(t in ('slash-flat','quarter-sharp','alter:-11of25','alter:1of2') for t in r['tokens'])]
    schedule=train+legacy_micro*2
    def key(m):return (m['microtonal_pitch_recall'] or 0,m['complete_note_f1'],-m['note_error_rate'])
    selection=dict(best_step=0,best_score=key(baseline),checkpoints=[dict(step=0,metrics=baseline)])
    pilot=a.output/'pilot';pilot.mkdir();store(model,vocab,pilot/'best.pt')
    if use_candidate:shutil.copy2(a.candidate,pilot/'best.pt')
    history=[];queue=[];start=time.monotonic()
    for step in range(1,a.steps+1):
        if not queue:queue=random.sample(schedule,len(schedule))
        row=queue.pop();loss=update(model,row,opt,vocab,a.train_encoder)
        if step==1 or step%25==0:
            record=dict(step=step,loss=loss,id=row['id'],elapsed_seconds=time.monotonic()-start);history.append(record);print(json.dumps(record),flush=True)
        if step%250==0:
            metric=evaluate(model,validation,vocab,pilot/f'validation_{step:05d}',a.train_encoder)
            eligible=not metric['parse_failures'] and metric['complete_note_f1']>=meta['minimum_validation_f1']
            selection['checkpoints'].append(dict(step=step,metrics=metric,eligible=eligible))
            if eligible and key(metric)>tuple(selection['best_score']):selection.update(best_step=step,best_score=key(metric));store(model,vocab,pilot/'best.pt')
            save(pilot/'selection.json',selection)
    store(model,vocab,pilot/'last.pt');torch.save(dict(optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),step=a.steps),pilot/'last_optimizer.pt');save(pilot/'history.json',history)
    meta['training']=dict(updates=a.steps,elapsed_seconds=time.monotonic()-start,last_loss=loss)
    del model,opt;model,vocab=load(pilot/'best.pt')
    model.recover_conflicts=a.recover_conflicts
    meta['selection']=selection;meta['validation']=evaluate(model,validation,vocab,pilot/'validation',a.train_encoder)
    assert meta['validation']==next(r['metrics'] for r in selection['checkpoints'] if r['step']==selection['best_step'])
    meta['synthetic_train']=evaluate(model,[r for r in train if '_staff' in r['id']],vocab,pilot/'synthetic_train',a.train_encoder)
    test=examples(model,'main','test',vocab);other=examples(model,'source_synthetic','test',vocab)
    meta['test']=evaluate(model,test,vocab,pilot/'test',a.train_encoder);meta['source_synthetic_test']=evaluate(model,other,vocab,pilot/'source_synthetic_test',a.train_encoder)
    meta['checkpoint_sha256']=sha(pilot/'best.pt');meta['parent_unchanged']=sha(a.parent)==meta['parent_sha256']
    save(a.output/'metadata.json',meta)


if __name__=='__main__':main()
