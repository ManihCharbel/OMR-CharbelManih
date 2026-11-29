"""CLI delegation to the exact native TensorFlow Zeus image preprocessor."""
import os,sys,argparse
from pathlib import Path
os.environ['TF_USE_LEGACY_KERAS']='1';os.environ['TF_ENABLE_ONEDNN_OPTS']='0';os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0,str(Path(__file__).resolve().parent/'tools/native-runtime'))
import paths
import tensorflow as tf
import numpy as np
from zeus.model.preprocess_image import preprocess_image


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    x=preprocess_image(tf.constant(a.image.read_bytes()),96,[],1500)
    np.save(a.output,x.numpy())
