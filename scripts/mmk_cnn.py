"""Train, evaluate or run a compact CPU character CNN for MMK."""
import os
os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import cv2
import paddle
from paddle import nn
import joblib
from mmk_locator import OUT, SPLIT, Locator, read_gray, split, tc

ALPHABET = '-0123456789'
WEIGHTS = OUT/'digits.pdparams'


def network(classes=len(ALPHABET)):
    return nn.Sequential(
        nn.Conv2D(1,12,3,padding=1),nn.BatchNorm2D(12),nn.ReLU(),nn.MaxPool2D(2),
        nn.Conv2D(12,24,3,padding=1),nn.BatchNorm2D(24),nn.ReLU(),nn.MaxPool2D(2),
        nn.Conv2D(24,32,3,padding=1),nn.BatchNorm2D(32),nn.ReLU(),nn.MaxPool2D(2),
        nn.Flatten(),nn.Linear(32*3*2,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,classes))


def patches(crop):
    return np.stack([cv2.resize(cell,(16,24),interpolation=cv2.INTER_AREA)
                     for cell in tc.cells(crop)]).astype('float32')


def augment(x,rng):
    out = np.empty_like(x)
    for i,cell in enumerate(x):
        mat = cv2.getRotationMatrix2D((7.5,11.5),rng.uniform(-5,5),rng.uniform(.92,1.08))
        mat[:,2] += rng.uniform(-1.3,1.3,2)
        out[i] = cv2.warpAffine(cell,mat,(16,24))*rng.uniform(.75,1.25)
    return np.clip(out+rng.normal(0,.035,out.shape).astype('float32'),0,1)


def tensor(x):
    return paddle.to_tensor((x[:,None]-.35)*3,dtype='float32')


def train(folder=OUT, expected=None):
    rng = np.random.default_rng(42)
    paddle.seed(42)
    df = pd.read_csv(folder/'locations.csv')
    expected = split() if expected is None else expected
    if not df[['file','part','number']].equals(expected[['file','part','number']]):
        raise ValueError('Split mismatch')
    crops = np.load(folder/'crops.npy')
    ids = df[(df.part=='fit') & (df.new_score>=.48)].index
    x = np.concatenate([patches(crops[i]) for i in ids])
    y = np.array([ALPHABET.index(ch) for i in ids for ch in df.number[i]],dtype='int64')
    print('Training rows, class counts:',len(ids),np.bincount(y),flush=True)
    model = network()
    optim = paddle.optimizer.Adam(learning_rate=.002,parameters=model.parameters())
    criterion = nn.CrossEntropyLoss()
    history = []
    start = time.perf_counter()
    for epoch in range(24):
        if epoch in (14,20):
            optim.set_lr(optim.get_lr()*.3)
        idx = list(range(len(y)))
        for k in range(len(ALPHABET)):
            pool = np.flatnonzero(y==k)
            idx.extend(rng.choice(pool,max(0,120-len(pool))))
        rng.shuffle(idx)
        losses = []
        for j in range(0,len(idx),96):
            sub = idx[j:j+96]
            loss = criterion(model(tensor(augment(x[sub],rng))),paddle.to_tensor(y[sub]))
            loss.backward()
            optim.step()
            optim.clear_grad()
            losses.append(loss.item())
        history.append(dict(epoch=epoch+1,loss=np.mean(losses),seconds=time.perf_counter()-start))
        if epoch%4==3:
            print(history[-1],flush=True)
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    paddle.save(model.state_dict(),str(folder/'digits.pdparams'))


def load(weights=WEIGHTS):
    model = network()
    model.set_state_dict(paddle.load(str(weights)))
    model.eval()
    return model


@paddle.no_grad()
def classify(model,crop,score):
    prob = nn.functional.softmax(model(tensor(patches(crop))),axis=1).numpy()
    raw = ''.join(ALPHABET[k] for k in prob.argmax(axis=1))
    conf = float(prob.max(axis=1).min())
    ok = score>=.48 and conf>=.6 and raw.startswith('19') and raw.count('-')==1 and raw[5]=='-'
    return raw,conf,raw if ok else ''


def report(rows,name):
    res = pd.DataFrame(rows)
    res.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(name,'N, located, raw correct, accepted correct, wrong, rejected, mean s, max s, CER',
          len(res),sum(res.score>=.48),sum(res.raw==res.truth),sum(res.pred==res.truth),
          sum((res.pred!='')&(res.pred!=res.truth)),sum(res.pred==''),res.seconds.mean(),res.seconds.max(),
          sum(tc.c._lev(t,p) for t,p in zip(res.truth,res.pred))/(10*len(res)),flush=True)


def evaluate(images,live):
    df = split()
    model = load()
    if live:
        locator = Locator()
    else:
        mlp = joblib.load(SPLIT.parent/'aligned/mlp.joblib')
        old = np.load(SPLIT.parent/'crops.npy')
        ref = tc.reference()
        crops = np.load(OUT/'crops.npy')
        loc = pd.read_csv(OUT/'locations.csv')
        assert loc.file.equals(df.file)
    results = {}
    for i in df[df.part=='val'].index:
        if live:
            start = time.perf_counter()
            score,crop = locator.locate(read_gray(images/df.file[i]))
            methods = [('live',classify,model,crop,score,time.perf_counter()-start)]
        else:
            start = time.perf_counter()
            base_score,base = tc.refine(old[i],ref)
            base_sec = df.loc_s[i]+time.perf_counter()-start
            methods = [('cnn_old',classify,model,base,base_score,base_sec),
                       ('mlp_new',tc.classify,mlp,crops[i],loc.new_score[i],loc.seconds[i]),
                       ('cnn_new',classify,model,crops[i],loc.new_score[i],loc.seconds[i])]
        for name,fn,net,patch,score,loc_sec in methods:
            start = time.perf_counter()
            raw,conf,pred = fn(net,patch,score)
            seconds = loc_sec+time.perf_counter()-start
            results.setdefault(name,[]).append(dict(file=df.file[i],truth=df.number[i],raw=raw,
                pred=pred,conf=conf,score=score,seconds=seconds,correct=int(pred==df.number[i])))
    for name,rows in results.items():
        report(rows,name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','compare','live','read'])
    parser.add_argument('--images',type=Path)
    args = parser.parse_args()
    paddle.set_device('cpu')
    if args.action in ('live','read') and not args.images:
        parser.error('Provide --images (directory for live, JPEG for read)')
    if args.action=='train':
        train()
    elif args.action=='read':
        score,crop = Locator().locate(read_gray(args.images))
        print(classify(load(),crop,score)[2] or tc.c.NOT_RECOGNIZED)
    else:
        evaluate(args.images,args.action=='live')


if __name__=='__main__':
    main()
