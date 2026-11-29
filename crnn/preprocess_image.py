"""The authors' OpenCV preprocessing, reusable without importing TensorFlow."""
import argparse
import cv2
import numpy as np

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--output',required=True);p.add_argument('--height',type=int,default=128);a=p.parse_args()
 image=cv2.imread(a.image,cv2.IMREAD_GRAYSCALE)
 if image is None:raise ValueError('Cannot read input image')
 width=int(a.height*image.shape[1]/image.shape[0]);sample=((255.-cv2.resize(image,(width,a.height)))/255.).astype(np.float32)
 np.save(a.output,sample)
