"""Save native Zeus predictions before adaptation and export conversion evidence."""
import os
os.environ['TF_USE_LEGACY_KERAS']='1'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'tools/native-runtime'))
import paths
import argparse,json,time
import numpy as np
import tensorflow as tf
from zeus import Zeus
from zeus.model.preprocess_image import preprocess_image
from codec import decode
from metrics import score,save,sha


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
 a.output.mkdir(parents=True,exist_ok=False)
 checkpoint=BASE/'checkpoints/ayce-2026-08-03.model';zeus=Zeus.load(checkpoint);m=zeus.model
 vocab=zeus.token_map.tokens;height=zeus.architecture_options.height
 cache=paths.ROOT/'datasets/zeus_native_preprocessing_v1';cache.mkdir(exist_ok=False)
 datasets=[('main',paths.ROOT/'datasets/arabic_expansion_v3/paired_dataset'),('source_synthetic',paths.ROOT/'datasets/arabic_scan_holdout_v1/paired_dataset')]
 records=[];metrics={};start=time.monotonic()
 for cohort,dataset in datasets:
  for split in ('train','validation','test'):
   rows=[]
   for xml in sorted((dataset/split).glob('*.musicxml')):
    image=xml.with_suffix('.png');tensor=preprocess_image(tf.constant(image.read_bytes()),height,[],1500)
    dst=cache/cohort/split;dst.mkdir(parents=True,exist_ok=True);np.save(dst/(xml.stem+'.npy'),tensor.numpy())
    record=dict(id=xml.stem,cohort=cohort,split=split,reference_path=str(xml),image_sha256=sha(image),reference_sha256=sha(xml),preprocessed_sha256=sha(dst/(xml.stem+'.npy')),shape=list(tensor.shape))
    records.append(record)
    if split=='train':continue
    inp=tf.RaggedTensor.from_tensor(tensor[None],ragged_rank=2)
    encoded=m.encoder(inp,training=False)
    pred=m.decoder_inference(encoded,tf.constant(700)).to_list()[0]
    tokens=[vocab[i] for i in pred];out=a.output/cohort/split;out.mkdir(parents=True,exist_ok=True)
    err=None;warnings='';path=out/(xml.stem+'.musicxml')
    try:
     tree,warnings=decode(tokens);tree.write(path,encoding='utf-8',xml_declaration=True)
    except Exception as e:err=str(e)
    np.save(out/(xml.stem+'.encoded.npy'),encoded.numpy())
    # The first 12 teacher-forced logits provide independent numeric evidence.
    target=tf.constant([[int(i) for i in pred[:12]]],tf.int32)
    if pred:
     logits=m.decoder_training(encoded,target)
     np.save(out/(xml.stem+'.logits.npy'),logits.numpy())
    rows.append(record|dict(tokens=tokens,prediction_path=str(path),error=err,decoder_warnings=warnings))
    print(cohort,split,xml.stem,len(tokens),flush=True)
   if rows:metrics[cohort+'_'+split]=score(rows,a.output/(cohort+'_'+split))
 arrays={};layers=[]
 for i,layer in enumerate(m.encoder.layers):
  if not layer.weights:continue
  keys=[]
  for j,weight in enumerate(layer.get_weights()):
   key=f'encoder_{i}_{j}';arrays[key]=weight;keys.append(key)
  layers.append(dict(index=i,name=layer.name,type=layer.__class__.__name__,keys=keys))
 for name,layer in [ ('embedding',m._target_embedding),('decoder_cell',m._target_rnn.cell._cells[0]),('attention_encoder',m._target_rnn.cell._project_encoder_layer),('attention_decoder',m._target_rnn.cell._project_decoder_layer),('attention_score',m._target_rnn.cell._output_layer),('output',m._target_output_layer)]:
  keys=[]
  for j,weight in enumerate(layer.get_weights()):
   key=f'{name}_{j}';arrays[key]=weight;keys.append(key)
  layers.append(dict(name=name,type=layer.__class__.__name__,keys=keys))
 np.savez(a.output/'native_variables.npz',**arrays)
 save(a.output/'native_layers.json',layers);save(a.output/'vocabulary.json',vocab)
 save(cache/'manifest.json',dict(records=records,height=height,max_width=1500,resize='official TensorFlow antialiased resize; white=1',datasets={name:sha(d/'manifest.json') for name,d in datasets}))
 save(a.output/'metadata.json',dict(status='completed',native_tf_version=tf.__version__,legacy_keras='2.18.0',checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint/'weights.h5'),archive_sha256=sha(BASE/'checkpoints/ayce-2026-08-03.model.tar.gz'),architecture=vars(zeus.architecture_options),results=metrics,elapsed_seconds=time.monotonic()-start,preprocessing_manifest_sha256=sha(cache/'manifest.json'),limits='Native graph via TensorFlow 2.18 + legacy Keras 2.18 compatibility, upstream targets 2.12. Reused exploratory tests. Fractional glyphs absent from native vocabulary.'))


if __name__=='__main__':main()
