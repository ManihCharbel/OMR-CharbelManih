import json,time
from pathlib import Path
import numpy as np
import torch
from model import from_native,greedy
from metrics import save,sha,score


def main():
 torch.set_num_threads(4);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 base=Path(__file__).resolve().parent;native=base/'runs/native_baseline_001';meta=json.loads((native/'metadata.json').read_text());vocab=json.loads((native/'vocabulary.json').read_text())
 out=base/'runs/conversion_verification_001';out.mkdir(exist_ok=False)
 model=from_native(base/'checkpoints/native_variables.npz',meta['height'],len(vocab)+1).cuda().eval()
 results=[];decoded={s:[] for s in ('validation','test')}
 root=base.parent
 with torch.inference_mode():
  for path in sorted(native.glob('*.logits.npy')):
   ident=path.name.removesuffix('.logits.npy');expected=np.load(path);a=np.load(native/(ident+'.input.npy'))
   actual=model(torch.from_numpy(a)[None,None].cuda()).cpu().numpy();error=np.abs(actual-expected)
   tokens=greedy(torch.from_numpy(actual),vocab,len(vocab));expected_ids=expected[:,0].argmax(-1);native_tokens=[vocab[int(v)] for i,v in enumerate(expected_ids) if v!=len(vocab) and (i==0 or v!=expected_ids[i-1])]
   record=dict(id=ident,max_absolute_logit_error=float(error.max()),mean_absolute_logit_error=float(error.mean()),tokens_equal=tokens==native_tokens);results.append(record)
   if not record['tokens_equal'] or not np.allclose(actual,expected,atol=.004,rtol=.002):raise ValueError(record)
   if ident=='000051652-1_2_1':continue
   split='validation' if (root/'datasets/arabic_expansion_v2/paired_dataset/validation'/f'{ident}.musicxml').exists() else 'test'
   xml=root/'datasets/arabic_expansion_v2/paired_dataset'/split/f'{ident}.musicxml'
   decoded[split].append(dict(id=ident,split=split,reference_path=str(xml),image_sha256=sha(xml.with_suffix('.png')),tokens=tokens))
 metrics={s:score(rows,out/s) for s,rows in decoded.items()}
 assert metrics==meta['results'],'Converted scoring differs from native baseline'
 torch.save(dict(state_dict=model.cpu().state_dict(),height=meta['height'],vocabulary=vocab+['<ctc_blank>'],blank=len(vocab)),base/'checkpoints/pretrained_torch.pt')
 save(out/'verification.json',dict(all_native_predictions_equal=True,all_baseline_metrics_equal=True,logits_tolerances=dict(atol=.004,rtol=.002),cases=results,
    native_archive_sha256=meta['archive_sha256'],converted_checkpoint_sha256=sha(base/'checkpoints/pretrained_torch.pt'),architecture='4 CNN blocks; two independent two-layer LSTM stacks, reverse backward sequence; CTC with original last-class blank'))
 print('Verified native equivalence on',len(results),'images')

if __name__=='__main__':main()
