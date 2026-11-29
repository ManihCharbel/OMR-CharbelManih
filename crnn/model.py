"""Faithful PyTorch execution of the authors' CNN + independent stacked BiLSTM.

Forward and backward stacks do NOT concatenate between layers, unlike a stock
multi-layer bidirectional PyTorch LSTM. Check against native TF before training.
"""
import torch
from torch import nn
import numpy as np


class CRNN(nn.Module):
 def __init__(self,height,classes,dropout=0.):
  super().__init__();self.height=height;self.dropout=dropout
  channels=[1,32,64,128,256]
  self.cnn=nn.ModuleList([nn.Sequential(nn.Conv2d(channels[i],channels[i+1],3,padding=1),nn.BatchNorm2d(channels[i+1],eps=.001),nn.LeakyReLU(.2),nn.MaxPool2d(2)) for i in range(4)])
  self.forward_stack=nn.LSTM(256*(height//16),512,num_layers=2,dropout=dropout)
  self.backward_stack=nn.LSTM(256*(height//16),512,num_layers=2,dropout=dropout)
  self.head=nn.Linear(1024,classes)

 def features(self,x):
  for layer in self.cnn:x=layer(x)
  return x.permute(3,0,1,2).flatten(2)

 def recurrent(self,x):
  x=nn.functional.dropout(x,p=self.dropout,training=self.training)
  fw,_=self.forward_stack(x);bw,_=self.backward_stack(torch.flip(x,[0]));bw=torch.flip(bw,[0])
  return self.head(torch.cat([fw,bw],dim=2))

 def forward(self,x):return self.recurrent(self.features(x))


def from_native(variables,height,classes):
 model=CRNN(height,classes);weights=model.state_dict();z=np.load(variables)
 def put(key,value):
  t=torch.from_numpy(np.asarray(value).copy());assert t.shape==weights[key].shape,(key,t.shape,weights[key].shape)
  weights[key]=t
 for i in range(4):
  suffix='' if i==0 else f'_{i}';conv='conv2d'+suffix;bn='batch_normalization'+suffix
  put(f'cnn.{i}.0.weight',z[conv+'/kernel'].transpose(3,2,0,1));put(f'cnn.{i}.0.bias',z[conv+'/bias'])
  for native,pt in [('gamma','weight'),('beta','bias'),('moving_mean','running_mean'),('moving_variance','running_var')]:put(f'cnn.{i}.1.{pt}',z[bn+'/'+native])
 for direction,name in [('fw','forward_stack'),('bw','backward_stack')]:
  for layer in range(2):
   prefix=f'bidirectional_rnn/{direction}/multi_rnn_cell/cell_{layer}/basic_lstm_cell'
   kernel=z[prefix+'/kernel'];bias=z[prefix+'/bias'];hidden=512;inputs=kernel.shape[0]-hidden
   # TF i,j,f,o -> PyTorch i,f,g,o; TF's implicit +1 forget bias is explicit here.
   order=np.concatenate([np.arange(i*hidden,(i+1)*hidden) for i in (0,2,1,3)])
   put(f'{name}.weight_ih_l{layer}',kernel[:inputs,order].T);put(f'{name}.weight_hh_l{layer}',kernel[inputs:,order].T)
   b=bias[order].copy();b[hidden:2*hidden]+=1
   put(f'{name}.bias_ih_l{layer}',b);put(f'{name}.bias_hh_l{layer}',np.zeros_like(b))
 put('head.weight',z['fully_connected/weights'].T);put('head.bias',z['fully_connected/biases'])
 model.load_state_dict(weights,strict=True);return model


def greedy(logits,vocabulary,blank):
 ids=logits[:,0].argmax(-1).tolist()
 return [vocabulary[v] for i,v in enumerate(ids) if v!=blank and (i==0 or v!=ids[i-1])]
