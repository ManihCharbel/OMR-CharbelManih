"""PyTorch execution of the pinned Zeus solo26 graph, verified against native TF."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn


class SameConv(nn.Conv2d):
    def forward(self,x):
        if self.stride[0]==2:
            h,w=x.shape[-2:]
            ph=(math.ceil(h/2)-1)*2+3-h;pw=(math.ceil(w/2)-1)*2+3-w
            x=fn.pad(x,(pw//2,pw-pw//2,ph//2,ph-ph//2))
        return super().forward(x)


class ZeusTorch(nn.Module):
    def __init__(self,classes):
        super().__init__();self.height=96;self.dim=192;self.dropout=.2
        self.convs=nn.ModuleDict({'0':SameConv(1,32,3,padding=1,bias=False)})
        self.bns=nn.ModuleDict();previous=32
        for stage in range(3):
            out=32*(2**stage);base=1+stage*5;bn=stage*5
            for j,inc,stride in [(0,previous,2),(1,previous,2),(2,out,1),(3,out,1),(4,out,1)]:
                self.convs[str(base+j)]=SameConv(inc,out,3,stride=stride,padding=1 if stride==1 else 0,bias=False)
                self.bns[str(bn+j)]=nn.BatchNorm2d(out,eps=.001,momentum=.01)
            previous=out
        self.encoder_rnns=nn.ModuleList([nn.LSTM(3072,192,batch_first=True,bidirectional=True),nn.LSTM(192,192,batch_first=True,bidirectional=True)])
        self.embedding=nn.Embedding(classes,192)
        self.decoder=nn.LSTMCell(384,192)
        self.attention_encoder=nn.Linear(192,192)
        self.attention_decoder=nn.Linear(384,192)
        self.attention_score=nn.Linear(192,1)
        self.output=nn.Linear(192,classes)

    def encode(self,x):
        x=self.convs['0'](x)
        for stage in range(3):
            c=1+stage*5;b=stage*5
            residual=self.bns[str(b)](self.convs[str(c)](x))
            x=fn.relu(self.bns[str(b+1)](self.convs[str(c+1)](x)))
            x=self.bns[str(b+2)](self.convs[str(c+2)](x))
            x=fn.relu(x+residual)
            residual=x
            x=fn.relu(self.bns[str(b+3)](self.convs[str(c+3)](x)))
            x=self.bns[str(b+4)](self.convs[str(c+4)](x))
            x=fn.relu(x+residual)
        x=x.permute(0,3,2,1).flatten(2)
        if x.shape[1]%2:x=fn.pad(x,(0,0,0,1))
        x=x.reshape(x.shape[0],x.shape[1]//2,-1)
        x=fn.dropout(x,self.dropout,self.training)
        for i,rnn in enumerate(self.encoder_rnns):
            residual=x;x,_=rnn(x);x=x[:,:,:192]+x[:,:,192:]
            x=fn.dropout(x,self.dropout,self.training)
            if i:x=x+residual
        return x

    def step(self,token,h,c,memory,projected):
        query=self.attention_decoder(torch.cat([h,c],-1)).unsqueeze(1)
        weights=self.attention_score(torch.tanh(projected+query)).softmax(1)
        context=(memory*weights).sum(1)
        h,c=self.decoder(torch.cat([self.embedding(token),context],-1),(h,c))
        return self.output(h),h,c

    def teacher(self,memory,targets):
        h=memory.new_zeros(memory.shape[0],192);c=h.clone()
        projected=self.attention_encoder(memory);outputs=[]
        for token in targets.unbind(1):
            logits,h,c=self.step(token,h,c,memory,projected);outputs.append(logits)
        return torch.stack(outputs,1)

    def generate(self,memory,limit=700):
        assert memory.shape[0]==1
        h=memory.new_zeros(1,192);c=h.clone();token=torch.zeros(1,dtype=torch.long,device=memory.device)
        projected=self.attention_encoder(memory);out=[]
        for _ in range(limit):
            logits,h,c=self.step(token,h,c,memory,projected);token=logits.argmax(-1)
            ident=int(token)
            if ident==0:return out,True
            out.append(ident)
        return out,False


def convert(archive,layers,classes):
    arrays=np.load(archive);lookup={layer['name']:layer['keys'] for layer in layers}
    model=ZeusTorch(classes);state=model.state_dict()
    def weights(name):return [arrays[k] for k in lookup[name]]
    def put(key,value):
        t=torch.from_numpy(np.asarray(value).copy());assert t.shape==state[key].shape,(key,t.shape,state[key].shape)
        state[key]=t
    for i in range(16):
        name='conv2d'+('_'+str(i) if i else '')
        put(f'convs.{i}.weight',weights(name)[0].transpose(3,2,0,1))
    for i in range(15):
        name='batch_normalization'+('_'+str(i) if i else '')
        for j,suffix in enumerate(('weight','bias','running_mean','running_var')):put(f'bns.{i}.{suffix}',weights(name)[j])
    for i in range(2):
        name='bidirectional'+('_'+str(i) if i else '');w=weights(name)
        for direction,suffix in enumerate(('','_reverse')):
            kernel,recurrent,bias=w[direction*3:direction*3+3]
            put(f'encoder_rnns.{i}.weight_ih_l0{suffix}',kernel.T)
            put(f'encoder_rnns.{i}.weight_hh_l0{suffix}',recurrent.T)
            put(f'encoder_rnns.{i}.bias_ih_l0{suffix}',bias)
            put(f'encoder_rnns.{i}.bias_hh_l0{suffix}',np.zeros_like(bias))
    put('embedding.weight',weights('embedding')[0])
    kernel,recurrent,bias=weights('decoder_cell')
    put('decoder.weight_ih',kernel.T);put('decoder.weight_hh',recurrent.T)
    put('decoder.bias_ih',bias);put('decoder.bias_hh',np.zeros_like(bias))
    for name in ('attention_encoder','attention_decoder','attention_score','output'):
        kernel,bias=weights(name);put(name+'.weight',kernel.T);put(name+'.bias',bias)
    model.load_state_dict(state,strict=True);model.eval();return model
