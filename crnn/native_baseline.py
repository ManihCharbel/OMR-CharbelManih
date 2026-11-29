"""Run the untouched author checkpoint through its native TensorFlow graph."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,zipfile,subprocess,time
from pathlib import Path
import numpy as np
import cv2
import tensorflow.compat.v1 as tf
from metrics import save,sha,score

def main():
 tf.disable_eager_execution();cv2.setNumThreads(2)
 root=Path(__file__).resolve().parents[1];base=root/'crnn';upstream=base/'upstream/tf-end-to-end';start=time.monotonic()
 out=base/'runs/native_baseline_001';out.mkdir(parents=True,exist_ok=False)
 ckpt=base/'checkpoints/native'
 if not ckpt.exists():
  ckpt.mkdir();z=zipfile.ZipFile(base/'checkpoints/Semantic-Model.zip')
  for info in z.infolist():
   if info.is_dir():continue
   destination=ckpt/Path(info.filename).name
   destination.write_bytes(z.read(info))
 metas=list(ckpt.glob('*.meta'));assert len(metas)==1
 prefix=str(metas[0])[:-5];vocab=(upstream/'Data/vocabulary_semantic.txt').read_text().splitlines()
 save(out/'vocabulary.json',vocab)
 conf=tf.ConfigProto(intra_op_parallelism_threads=2,inter_op_parallelism_threads=2,device_count={'GPU':0})
 with tf.Session(config=conf) as sess:
  saver=tf.train.import_meta_graph(str(metas[0]),clear_devices=True);saver.restore(sess,prefix);g=tf.get_default_graph()
  inp=g.get_tensor_by_name('model_input:0');length=g.get_tensor_by_name('seq_lengths:0');keep=g.get_tensor_by_name('keep_prob:0');logits=tf.get_collection('logits')[0]
  height,reduction=sess.run([g.get_tensor_by_name('input_height:0'),g.get_tensor_by_name('width_reduction:0')]);height=int(height);reduction=int(reduction)
  reader=tf.train.load_checkpoint(prefix);variables={n:reader.get_tensor(n) for n in reader.get_variable_to_shape_map() if '/Adam' not in n and n not in ('beta1_power','beta2_power')}
  np.savez_compressed(base/'checkpoints/native_variables.npz',**variables)
  save(out/'variable_shapes.json',{k:list(v.shape) for k,v in variables.items()})
  prep=root/'datasets/crnn_native_preprocessing_v1';prep.mkdir(exist_ok=False);input_records=[]
  paths=sorted((root/'datasets/arabic_expansion_v2/paired_dataset').glob('*/*.png'))
  paths.append(upstream/'Data/Example/000051652-1_2_1.png')
  decoded={s:[] for s in ('validation','test')};sanity=None
  for path in paths:
   split=path.parent.name if path.parent.name in ('train','validation','test') else 'upstream_sanity'
   image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE);width=int(height*image.shape[1]/image.shape[0])
   a=(255.-cv2.resize(image,(width,height)))/255.;a=a.astype(np.float32)
   d=prep/split;d.mkdir(exist_ok=True);np.save(d/(path.stem+'.npy'),a)
   input_records.append(dict(id=path.stem,split=split,image=str(path),image_sha256=sha(path),preprocessed_sha256=sha(d/(path.stem+'.npy')),shape=list(a.shape)))
   if split=='train':continue
   values=sess.run(logits,{inp:a[None,:,:,None],length:[width//reduction],keep:1.})
   ids=values[:,0].argmax(-1);collapsed=[int(v) for i,v in enumerate(ids) if v!=len(vocab) and (i==0 or v!=ids[i-1])];tokens=[vocab[i] for i in collapsed]
   np.save(out/(path.stem+'.logits.npy'),values);np.save(out/(path.stem+'.input.npy'),a)
   if split=='upstream_sanity':
    expected=(path.with_suffix('.semantic')).read_text().split()
    from events import decode
    sanity=dict(tokens=tokens,expected=expected,exact=tokens==expected,pitched_events_exact=decode(tokens)==decode(expected),
                sole_missing_final_barline=expected[-1]=='barline' and tokens==expected[:-1])
    save(out/'upstream_sanity.json',sanity)
    if not (sanity['exact'] or sanity['sole_missing_final_barline']):raise ValueError('Native checkpoint failed official example')
   else:decoded[split].append(dict(id=path.stem,split=split,reference_path=str(path.with_suffix('.musicxml')),image_sha256=sha(path),tokens=tokens))
  results={s:score(rows,out/s) for s,rows in decoded.items()}
  save(prep/'manifest.json',dict(height=height,width_reduction=reduction,preprocessing='author OpenCV aspect resize, 1-image/255, float32; no staff geometry tuning',records=input_records))
  identity=dict(model='OMR-Research/tf-end-to-end semantic PrIMuS CNN-BiLSTM-CTC',upstream='https://github.com/OMR-Research/tf-end-to-end',source_commit=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip(),checkpoint_url='https://grfia.dlsi.ua.es/primus/models/PrIMuS/Semantic-Model.zip',archive_sha256=sha(base/'checkpoints/Semantic-Model.zip'),checkpoint_files={p.name:sha(p) for p in ckpt.iterdir()},vocabulary_sha256=sha(upstream/'Data/vocabulary_semantic.txt'),height=height,width_reduction=reduction,vocabulary_size=len(vocab),tensorflow=tf.__version__,native_sanity_exact=sanity['exact'],results=results,elapsed_seconds=time.monotonic()-start,trained=False)
  save(out/'metadata.json',identity)

if __name__=='__main__':main()
