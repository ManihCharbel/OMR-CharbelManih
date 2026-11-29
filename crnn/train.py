"""Adapt the verified independent CRNN; select using validation before final test."""
import argparse,copy,json,random,time,sys
from collections import Counter
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import torch
from torch import nn
from model import CRNN,greedy
from events import targets,exact,note_token,duration_name,decode
from metrics import save,sha,score

BASE=Path(__file__).resolve().parent;ROOT=BASE.parent
DATA=ROOT/'datasets/arabic_expansion_v2/paired_dataset'
PREP=ROOT/'datasets/crnn_native_preprocessing_v1'


def load(path):
 ckpt=torch.load(path,map_location='cpu',weights_only=True);model=CRNN(ckpt['height'],len(ckpt['vocabulary']),dropout=.1)
 model.load_state_dict(ckpt['state_dict'],strict=True);return model.cuda(),ckpt


def expand(model,original,training_tokens):
 vocab=list(original['vocabulary']);blank=original['blank'];old=len(vocab)
 durations=[F(1,16),F(1,8),F(1,4),F(1,2),F(1),F(2),F(4),F(3,4),F(3,2),F(1,3),F(1,6),F(1,12),F(2,3)]
 reserve=[exact((s,o,a,q)) for s in 'ABCDEFG' for o in range(2,7) for a in (F(-11,25),F(1,2)) for q in durations]
 reserve += [f'timeSignature-{n}/{d}' for n in range(1,33) for d in (1,2,4,8,16,32)]
 additions=sorted((set(reserve)|set(training_tokens))-set(vocab));vocab+=additions
 head=nn.Linear(1024,len(vocab),device='cuda');w2i={t:i for i,t in enumerate(vocab)}
 with torch.no_grad():
  head.weight[:old].copy_(model.head.weight);head.bias[:old].copy_(model.head.bias)
  for index,t in enumerate(additions,old):
   related=None
   if t.startswith('exact-'):
    from events import decode
    s,o,a,q=decode([t])[0];duration=duration_name(q) or 'quarter';related=f'note-{s}{"b" if a<0 else "#" if a>0 else ""}{o}_{duration}'
   j=w2i.get(related,w2i.get('note-C4_quarter',0));head.weight[index].copy_(model.head.weight[j]);head.bias[index].copy_(model.head.bias[j]-3)
   head.weight[index].add_(torch.randn_like(head.weight[index])*.001)
  assert torch.equal(head.weight[:old],model.head.weight) and torch.equal(head.bias[:old],model.head.bias)
 model.head=head
 return vocab,blank,old


def rows(model,split,w2i,dataset=None,preprocessed=None):
 dataset=Path(dataset) if dataset else DATA;preprocessed=Path(preprocessed) if preprocessed else PREP
 result=[];model.eval()
 for xml in sorted((dataset/split).glob('*.musicxml')):
  p=preprocessed/split/(xml.stem+'.npy');a=np.load(p);image=xml.with_suffix('.png')
  inp=torch.from_numpy(a)[None,None].cuda()
  with torch.inference_mode():features=model.features(inp)
  # Cache a normal detached tensor: inference tensors cannot be saved for autograd.
  features=features.clone().detach()
  labels=targets(xml);ids=[w2i[t] for t in labels] if split=='train' else []
  required=len(ids)+sum(a==b for a,b in zip(ids,ids[1:]))
  if features.shape[0]<required:raise ValueError('CTC alignment impossible for '+xml.stem)
  result.append(dict(id=xml.stem,split=split,reference_path=str(xml),reference_sha256=sha(xml),image_sha256=sha(image),features=features,input=inp,labels=labels,ids=ids,
    preprocessed_sha256=sha(p),time_steps=int(features.shape[0]),unrepresentable_tokens=sorted(set(labels)-w2i.keys())))
 return result


def evaluate(model,items,vocab,blank,output):
 model.eval();decoded=[]
 with torch.inference_mode():
  for row in items:
   tokens=greedy(model(row['input']) if getattr(model,'train_cnn',False) else model.recurrent(row['features']),vocab,blank)
   decoded.append({k:v for k,v in row.items() if k in ('id','split','reference_path','image_sha256')}|dict(tokens=tokens))
 return score(decoded,output)


def checkpoint(model,vocab,blank,path):
 torch.save(dict(state_dict=model.state_dict(),height=model.height,vocabulary=vocab,blank=blank,dropout=.1),path)


def augment_input(image, minimum_steps):
 """Train-only scale, padding and mild scanner noise; retain all image content."""
 height,width=image.shape[-2:]
 new_height=round(height*random.uniform(.9,1.))
 new_width=max(16*minimum_steps,round(width*random.uniform(.9,1.1)))
 scaled=nn.functional.interpolate(image,size=(new_height,new_width),mode='bilinear',align_corners=False)
 top=random.randint(0,height-new_height);left=random.randint(2,10);right=random.randint(2,10)
 result=nn.functional.pad(scaled,(left,right,top,height-new_height-top),value=0)
 if random.random()<.25:
  result=.85*result+.15*nn.functional.avg_pool2d(result,3,stride=1,padding=1)
 return (result+torch.randn_like(result)*random.uniform(0,.012)).clamp(0,1)


def micro_class_weights(items):
 """Blend uniform replay with inverse-frequency fractional-label coverage.

 Use training labels only. Keep half the probability on the original schedule
 so ordinary-note examples cannot lose all exposure.
 """
 if any(row['split']!='train' for row in items):raise ValueError('Sampling weights require training rows only')
 fractional={t for row in items for t in row['labels'] if t.startswith('exact-') and any(e[2].denominator!=1 for e in decode([t]))}
 counts=Counter(t for row in items for t in row['labels'] if t in fractional)
 coverage=[sum(1/counts[t] for t in row['labels'] if t in fractional) for row in items]
 total=sum(coverage)
 if not total:raise ValueError('No fractional training labels to balance')
 return [.5/len(items)+.5*c/total for c in coverage]


def train_updates(model,items,steps,lr,blank,output,callback=None,every=250,sampling_weights=None):
 groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('cnn.')],lr=lr)]
 cnn=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('cnn.')]
 if cnn:groups.append(dict(params=cnn,lr=lr*.2))
 optimizer=torch.optim.AdamW(groups,weight_decay=.0001)
 lossfn=nn.CTCLoss(blank=blank,zero_infinity=False);history=[];start=time.monotonic();schedule=[]
 for step in range(1,steps+1):
  if not schedule:schedule=random.choices(items,weights=sampling_weights,k=len(items)) if sampling_weights is not None else random.sample(items,len(items))
  row=schedule.pop();model.train();optimizer.zero_grad(set_to_none=True)
  # Native TF batch normalization used running statistics, even during training.
  for block in model.cnn:block[1].eval()
  if getattr(model,'augment',False):
   required=len(row['ids'])+sum(a==b for a,b in zip(row['ids'],row['ids'][1:]))
   logits=model(augment_input(row['input'],required))
  else:logits=model(row['input']) if getattr(model,'train_cnn',False) else model.recurrent(row['features'])
  labels=torch.tensor(row['ids'],device='cuda',dtype=torch.long)
  loss=lossfn(logits.log_softmax(-1),labels,[logits.shape[0]],[len(labels)])
  if not torch.isfinite(loss):raise ValueError('Nonfinite CTC loss')
  loss.backward();grad=nn.utils.clip_grad_norm_(model.parameters(),5)
  if not torch.isfinite(grad):raise ValueError('Nonfinite gradient')
  optimizer.step()
  if step==1 or step%25==0:
   record=dict(step=step,loss=float(loss.detach()),example=row['id'],elapsed_seconds=time.monotonic()-start);history.append(record);print(json.dumps(record),flush=True)
  if callback and step%every==0:callback(step)
 save(output/'history.json',history);torch.save(dict(optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),step=steps),output/'last_optimizer.pt')
 return dict(updates=steps,elapsed_seconds=time.monotonic()-start,last_loss=history[-1]['loss'])


def main():
 global DATA,PREP
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=4000);p.add_argument('--parent',type=Path);p.add_argument('--lr',type=float,default=.0001);p.add_argument('--gate-steps',type=int,default=600)
 p.add_argument('--legacy-micro-replay',type=int,default=1);p.add_argument('--arabic-first',action='store_true');p.add_argument('--train-cnn',action='store_true');p.add_argument('--augment',action='store_true')
 p.add_argument('--balance-micro-classes',action='store_true')
 p.add_argument('--dataset',type=Path,default=DATA);p.add_argument('--preprocessed',type=Path,default=PREP)
 p.add_argument('--audit',type=Path,default=BASE/'runs/pretraining_leakage_audit.json');p.add_argument('--extend-vocabulary',action='store_true')
 p.add_argument('--fresh-test',type=Path);p.add_argument('--fresh-preprocessed',type=Path);p.add_argument('--fresh-audit',type=Path)
 a=p.parse_args();DATA=a.dataset;PREP=a.preprocessed
 if a.augment and not a.train_cnn:raise ValueError('Image augmentation requires uncached CNN execution')
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 torch.set_num_threads(4);torch.manual_seed(41);np.random.seed(41);random.seed(41)
 torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 a.output.mkdir(parents=True,exist_ok=False);(a.output/'source').mkdir()
 for f in BASE.glob('*.py'):(a.output/'source'/f.name).write_bytes(f.read_bytes())
 audit=json.loads(a.audit.read_text());assert audit['status']=='passed_checkable_guards';assert audit['manifest_sha256']==sha(DATA/'manifest.json')
 for ident,r in audit['records'].items():
  xml=DATA/r['split']/(ident+'.musicxml');assert sha(xml)==r['reference_sha256'] and sha(xml.with_suffix('.png'))==r['image_sha256']
 native=BASE/'checkpoints/pretrained_torch.pt';model,original=load(a.parent if a.parent else native)
 if a.parent and not a.extend_vocabulary:vocab=original['vocabulary'];blank=original['blank'];old=blank+1
 else:
  tt=[t for xml in (DATA/'train').glob('*.musicxml') for t in targets(xml)]
  vocab,blank,old=expand(model,original,tt)
 w2i={t:i for i,t in enumerate(vocab)}
 model.train_cnn=a.train_cnn
 model.augment=a.augment
 for param in model.cnn.parameters():param.requires_grad_(a.train_cnn)
 train=rows(model,'train',w2i);validation=rows(model,'validation',w2i)
 micro_legacy=[r for r in train if '_staff' not in r['id'] and any(e[2].denominator!=1 for e in decode(r['labels']))]
 if a.legacy_micro_replay<1:raise ValueError('Replay must be positive')
 training_schedule=train+micro_legacy*(a.legacy_micro_replay-1)
 sampling_weights=micro_class_weights(training_schedule) if a.balance_micro_classes else None
 if sampling_weights is not None:
  save(a.output/'sampling_distribution.json',[dict(id=r['id'],probability=w) for r,w in zip(training_schedule,sampling_weights)])
 save(a.output/'data_manifest.json',[{k:v for k,v in r.items() if k not in ('features','input','ids')} for r in train+validation])
 save(a.output/'vocabulary.json',vocab);save(a.output/'leakage_audit.json',audit)
 initial=evaluate(model,validation,vocab,blank,a.output/'starting_validation')
 fresh_rows=None;fresh_baseline=None
 if a.fresh_test:
  if not a.fresh_preprocessed or not a.fresh_audit:raise ValueError('Fresh test requires preprocessing and source isolation audit')
  fresh_audit=json.loads(a.fresh_audit.read_text())
  assert fresh_audit['status']=='passed' and fresh_audit['training_manifest_sha256']==sha(DATA/'manifest.json') and fresh_audit['fresh_manifest_sha256']==sha(a.fresh_test/'manifest.json')
  for r in fresh_audit['fresh_records']:
   xml=a.fresh_test/'test'/(r['id']+'.musicxml')
   assert sha(xml)==r['reference_sha256'] and sha(xml.with_suffix('.png'))==r['image_sha256']
  fresh_rows=rows(model,'test',w2i,a.fresh_test,a.fresh_preprocessed)
  fresh_baseline=evaluate(model,fresh_rows,vocab,blank,a.output/'fresh_before_training')
 meta=dict(model='PrIMuS CNN-BiLSTM-CTC',args=vars(a),seed=41,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,old_classes=old,new_classes=len(vocab),blank_id=blank,
  parent=str(a.parent or native),parent_sha256=sha(a.parent or native),native_baseline_metadata_sha256=sha(BASE/'runs/native_baseline_001/metadata.json'),
  dataset_manifest_sha256=sha(DATA/'manifest.json'),preprocessing_manifest_sha256=sha(PREP/'manifest.json'),initial_validation=initial,
  criterion='maximize validation microtonal pitch recall, then complete-note F1, then lower NER; F1 floor parent minus 0.03' if a.arabic_first else 'maximize validation complete-note F1, then exact microtonal pitch recall, then lower NER; parent included',
  minimum_validation_f1=initial['complete_note_f1']-.03 if a.arabic_first else None,legacy_micro_replay_ids=[r['id'] for r in micro_legacy],
  fresh_test_before=fresh_baseline,source_sha256={f.name:sha(f) for f in (a.output/'source').iterdir()})
 save(a.output/'metadata.json',meta);checkpoint(model,vocab,blank,a.output/'starting.pt')
 tiny=[r for r in train if r['id'] in ('006_right_staff01_v0','008_left_staff02_v0')];assert len(tiny)==2
 gate=a.output/'overfit';gate.mkdir();meta['overfit']=train_updates(model,tiny,a.gate_steps,.0003,blank,gate)
 gate_metrics=evaluate(model,tiny,vocab,blank,gate/'predictions');meta['overfit']['metrics']=gate_metrics
 meta['overfit']['passed']=gate_metrics['complete_note_recall']>=.95 and gate_metrics['microtonal_pitch_recall']>=.95 and not gate_metrics['parse_failures']
 save(a.output/'metadata.json',meta)
 if not meta['overfit']['passed']:
  checkpoint(model,vocab,blank,gate/'last.pt');print('Overfit gate failed; full-data training withheld',flush=True);return
 del model;model,_=load(a.output/'starting.pt')
 model.train_cnn=a.train_cnn
 model.augment=a.augment
 for param in model.cnn.parameters():param.requires_grad_(a.train_cnn)
 pilot=a.output/'pilot';pilot.mkdir();checkpoint(model,vocab,blank,pilot/'best.pt')
 def metric_score(m):
  return (m['microtonal_pitch_recall'] or 0,m['complete_note_f1'],-m['note_error_rate']) if a.arabic_first else (m['complete_note_f1'],m['microtonal_pitch_recall'] or 0,-m['note_error_rate'])
 selection=dict(best_step=0,best_score=metric_score(initial),checkpoints=[dict(step=0,metrics=initial)])
 def select(step):
  metrics=evaluate(model,validation,vocab,blank,pilot/f'validation_{step:05d}');selection['checkpoints'].append(dict(step=step,metrics=metrics))
  eligible=not metrics['parse_failures'] and (not a.arabic_first or metrics['complete_note_f1']>=meta['minimum_validation_f1'])
  selection['checkpoints'][-1]['eligible']=eligible
  if eligible and metric_score(metrics)>tuple(selection['best_score']):selection.update(best_step=step,best_score=metric_score(metrics));checkpoint(model,vocab,blank,pilot/'best.pt')
  save(pilot/'selection.json',selection)
 meta['training']=train_updates(model,training_schedule,a.steps,a.lr,blank,pilot,select,sampling_weights=sampling_weights);checkpoint(model,vocab,blank,pilot/'last.pt');del model
 model,_=load(pilot/'best.pt');model.train_cnn=a.train_cnn
 meta['selection']=selection;meta['validation']=evaluate(model,validation,vocab,blank,pilot/'validation')
 assert meta['validation']==next(r['metrics'] for r in selection['checkpoints'] if r['step']==selection['best_step'])
 meta['synthetic_train']=evaluate(model,[r for r in train if '_staff' in r['id']],vocab,blank,pilot/'synthetic_train')
 test=rows(model,'test',w2i)
 for row in test:
  native_result=json.loads((BASE/'runs/native_baseline_001/test'/(row['id']+'.json')).read_text());assert native_result['image_sha256']==row['image_sha256'] and native_result['reference_sha256']==row['reference_sha256']
 meta['test']=evaluate(model,test,vocab,blank,pilot/'test');meta['checkpoint_sha256']=sha(pilot/'best.pt');meta['parent_unchanged']=sha(a.parent or native)==meta['parent_sha256']
 if fresh_rows is not None:
  # Recompute features after CNN changes; raw inputs and references remain fixed.
  fresh_rows=rows(model,'test',w2i,a.fresh_test,a.fresh_preprocessed)
  meta['fresh_test_after']=evaluate(model,fresh_rows,vocab,blank,pilot/'fresh_test')
 save(a.output/'metadata.json',meta)

if __name__=='__main__':main()
