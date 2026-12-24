"""Compact CTC reader for dot-matrix lines, trained without batch annotations."""
import os
os.environ['FLAGS_use_mkldnn']='0'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from pathlib import Path
import time
import json
import cv2
import numpy as np
import pandas as pd
import paddle
from paddle import nn
import mmk_cnn as base
from ural_cells import OUT,ALPHABET,segment
from batch_ural import dataset
import ural_lines
from mmk_locator import read_gray

DEST=Path('data/sequence')
ABC='_'+ALPHABET
WIDTH=256


class Reader(nn.Layer):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(
            nn.Conv2D(1,12,3,stride=2,padding=1),nn.BatchNorm2D(12),nn.ReLU(),
            nn.Conv2D(12,24,3,padding=1),nn.BatchNorm2D(24),nn.ReLU(),nn.MaxPool2D(2),
            nn.Conv2D(24,40,3,padding=1),nn.BatchNorm2D(40),nn.ReLU(),nn.MaxPool2D((2,1)),
            nn.Conv2D(40,48,(3,1)),nn.BatchNorm2D(48),nn.ReLU())
        self.gru=nn.GRU(48,32,direction='bidirectional')
        self.out=nn.Linear(64,len(ABC))

    def forward(self,x):
        x=self.conv(x).squeeze(2).transpose([0,2,1])
        seq,_=self.gru(x)
        return self.out(seq).transpose([1,0,2])


def sources():
    data=np.load(OUT/'clean/cells.npz')
    x,y=data['x'],data['y']
    fit=pd.read_csv(OUT/'clean/fit.csv')
    assert set(fit.truth.str[:6]).isdisjoint(dataset().heat)
    net=base.network(12)
    net.set_state_dict(paddle.load(str(OUT/'clean/ural.pdparams')))
    net.eval()
    with paddle.no_grad():
        prob=np.vstack([nn.functional.softmax(net(base.tensor(chunk)),axis=1).numpy()
                        for chunk in np.array_split(x,20)])
    return [x[(y==i)&(prob[:,i]>.8)] for i in range(len(ALPHABET))]


def synth(samples,rng):
    # Random strings, no lexicon, no rules learned from evaluation numbers.
    length=int(rng.integers(11,13))
    labels=rng.integers(0,10,length)
    labels[0]=rng.integers(10,12)
    img=np.zeros((24,WIDTH),np.float32)
    pos=int(rng.integers(1,11))
    for j,k in enumerate(labels):
        if j in (6,10):
            pos+=int(rng.integers(12,31))
        cell=samples[k][rng.integers(len(samples[k]))]
        w=int(rng.integers(13,17))
        img[:,pos:pos+w]=cv2.resize(cell,(w,24))*rng.uniform(.65,1.15)
        pos+=w
    mat=np.float32([[1,rng.uniform(-.17,.17),rng.uniform(-1,2)],
                    [rng.uniform(-.007,.007),rng.uniform(.88,1.1),rng.uniform(-1,2)]])
    img=cv2.warpAffine(img,mat,(WIDTH,24))
    img+=rng.normal(0,.035,img.shape).astype('float32')
    return np.clip(img,0,1),labels+1


def decode(logits):
    result=[]
    for p in nn.functional.softmax(logits,axis=2).numpy().transpose(1,0,2):
        text=''
        scores=[]
        prev=0
        for row in p:
            k=int(row.argmax())
            if k:
                if prev!=k:
                    text+=ABC[k]
                    scores.append(float(row[k]))
                else:
                    scores[-1]=max(scores[-1],float(row[k]))
            prev=k
        result.append((text,min(scores,default=0.)))
    return result


def train(steps):
    DEST.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(314)
    paddle.seed(314)
    samples=sources()
    print('source counts',list(map(len,samples)),flush=True)
    model=Reader()
    optimizer=paddle.optimizer.Adam(learning_rate=.003,parameters=model.parameters(),
                                    grad_clip=nn.ClipGradByGlobalNorm(5.))
    lossfn=nn.CTCLoss(blank=0,reduction='mean')
    start=time.perf_counter()
    history=[]
    for step in range(1,steps+1):
        if step==int(.8*steps):
            optimizer.set_lr(.0008)
        x,y=zip(*(synth(samples,rng) for _ in range(32)))
        if step==1:
            cv2.imwrite(str(DEST/'examples.png'),np.uint8(np.vstack(x[:12])*255))
        z=model(base.tensor(np.stack(x)))
        target=np.zeros((len(y),12),dtype='int32')
        for i,s in enumerate(y):
            target[i,:len(s)]=s
        loss=lossfn(z,paddle.to_tensor(target),paddle.full([len(y)],z.shape[0],'int64'),
                    paddle.to_tensor(list(map(len,y)),dtype='int64'))
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        if step%100==0 or step in (1,steps):
            acc=np.mean([t==''.join(ABC[k] for k in s) for (t,_),s in zip(decode(z),y)])
            history.append([step,loss.item(),acc,time.perf_counter()-start])
            print(history[-1],flush=True)
            paddle.save(model.state_dict(),str(DEST/'line.pdparams'))
            pd.DataFrame(history,columns=['step','loss','training_batch_match','seconds']).to_csv(
                DEST/'history.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=900)
    args=parser.parse_args()
    paddle.set_device('cpu')
    train(args.steps)
