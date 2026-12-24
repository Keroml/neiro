"""Experimental MMK character recognition, train.csv only."""
import argparse
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as c

cv2.setNumThreads(2)
ROOT = Path('data')
# Geometry in a manual training preview, row 3 has ten fixed-width cells.
def enhance(gray):
    hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    return cv2.GaussianBlur(hat, (5,5), 1.3)


def reference():
    ref = cv2.imdecode(np.frombuffer((ROOT/'roi_repeat/30735_gray.png').read_bytes(), np.uint8), 0)
    base = enhance(cv2.resize(ref,None,fx=2/3,fy=2/3))[96:208,96:322]
    return base


def templates():
    base = reference()
    return [(s,cv2.resize(base,None,fx=s/3,fy=s/3,interpolation=cv2.INTER_AREA))
            for s in (.88,.94,1.,1.06,1.12)]


def locate(gray, bank):
    gray = c.mask_overlay(gray)
    a = c.estimate_text_angle(gray) or 0
    im = enhance(gray)
    h,w = im.shape
    best = (-1.,None)
    for angle in (a, a+90):
        m = cv2.getRotationMatrix2D((w/2,h/2),angle,1/3)
        m[:,2] += [250-w/2,250-h/2]
        small = cv2.warpAffine(im,m,(500,500))
        for flip in (False,True):
            work = cv2.flip(small,-1) if flip else small
            for scale, tpl in bank:
                match = cv2.matchTemplate(work,tpl,cv2.TM_CCOEFF_NORMED)
                _,v,_,(x,y) = cv2.minMaxLoc(match)
                if v > best[0]:
                    mat = m.copy()
                    if flip:
                        mat = -mat
                        mat[:,2] += 499
                    mat[:,2] -= [x,y]
                    mat *= 3/scale
                    best = (v,mat)
    score,mat = best
    crop = cv2.warpAffine(im,mat,(226,112))
    return score,crop


def refine(crop, ref):
    warp = np.eye(2,3,dtype=np.float32)
    try:
        score,warp = cv2.findTransformECC(ref,crop,warp,cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,20,1e-4),None,7)
    except cv2.error:
        return 0.,crop
    if np.max(abs(warp[:,:2]-np.eye(2)))>.12 or np.max(abs(warp[:,2]))>15:
        return 0.,crop
    return score, cv2.warpAffine(crop,warp,(226,112),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)


def cells(crop):
    # Cell centres at x=14 + 21.8*i, y=56 in reference coordinates.
    row = crop[37:75]
    norm = np.clip(row / max(10,np.percentile(row,98)),0,1).astype('float32')
    return np.stack([cv2.getRectSubPix(norm,(22,34),(14+21.8*i,19)) for i in range(10)])


def features(patches):
    return np.stack([cv2.resize(x,(11,16),interpolation=cv2.INTER_AREA).ravel() for x in patches])


def split():
    df = pd.read_csv(ROOT/'train.csv')
    df = df[df.vendor=='ММК']
    seen = set(pd.concat([pd.read_csv(ROOT/f) for f in ('train_six.csv','train_probe12.csv')]).number)
    rng = np.random.default_rng(907)
    keys = sorted(set(df.number)-seen)
    val = set(rng.choice(keys, size=35, replace=False))
    df = df.sample(frac=1,random_state=907)
    return pd.concat([df[~df.number.isin(val)].head(400).assign(part='fit'),
                      df[df.number.isin(val)].head(100).assign(part='val')],ignore_index=True)


def extract(images,out):
    bank = templates()
    df = split()
    crops,seconds,scores = [],[],[]
    for i,f in enumerate(df.file):
        start = time.perf_counter()
        gray = cv2.imdecode(np.frombuffer((images/f).read_bytes(),np.uint8),0)
        score,crop = locate(gray,bank)
        seconds.append(time.perf_counter()-start)
        crops.append(crop)
        scores.append(score)
        if i%100==0:
            print(i,flush=True)
    df['score'],df['loc_s'] = scores,seconds
    df.to_csv(out/'split.csv',index=False,encoding='utf-8-sig')
    np.save(out/'crops.npy',crops)
    return df,np.array(crops)


def classify(model, crop, score):
    prob = model.predict_proba(features(cells(crop)))
    raw = ''.join(model.classes_[prob.argmax(axis=1)])
    conf = float(prob.max(axis=1).min())
    valid = (score >= .48 and conf >= .6 and raw[5] == '-' and
             raw.startswith('19') and raw.count('-') == 1)
    return raw, conf, raw if valid else ''


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=ROOT/'chars_v1')
    ap.add_argument('--reuse',action='store_true')
    ap.add_argument('--refine',action='store_true')
    args = ap.parse_args()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    if args.reuse:
        df = pd.read_csv(out/'split.csv')
        crops = np.load(out/'crops.npy')
    else:
        df,crops = extract(args.images,out)
    assert not set(df.number[df.part=='fit']) & set(df.number[df.part=='val'])
    if args.refine:
        out = out/'aligned'
        out.mkdir(exist_ok=True)
        ref = reference()
        for i,crop in enumerate(crops):
            start = time.perf_counter()
            score, crops[i] = refine(crop,ref)
            df.at[i,'loc_s'] += time.perf_counter()-start
            df.at[i,'score'] = score
    print(df.groupby('part').score.describe(),flush=True)
    idx = df[(df.part=='fit') & (df.score>=.48)].index
    samples = np.stack([cells(crops[i]) for i in idx])
    montage = np.vstack([np.hstack([np.hstack(s) for s in samples[i:i+4]]) for i in range(0, min(len(idx)//4*4,48),4)])
    cv2.imwrite(str(out/'sample.png'),np.uint8(255*montage))
    labels = np.array(list(''.join(df.number[idx])))
    print('fit',len(idx),np.unique(labels,return_counts=True),flush=True)
    x = samples.reshape(-1,34,22)
    rng = np.random.default_rng(42)
    aug = [features(x)]
    target = [labels]
    for _ in range(3):
        target.append(labels)
        aug.append(features([cv2.warpAffine(p,np.float32([[1,0,dx],[0,1,dy]]),(22,34))
                             for p,(dx,dy) in zip(x,rng.integers(-2,3,(len(x),2)))]))
    model = MLPClassifier(hidden_layer_sizes=(96,48),max_iter=100,random_state=42,early_stopping=True)
    start = time.perf_counter()
    if args.refine:
        for label in np.unique(labels):
            ids = np.flatnonzero(labels==label)
            ids = rng.choice(ids,max(0,240-4*len(ids)))
            if len(ids):
                aug.append(features([cv2.warpAffine(p,np.float32([[1,0,dx],[0,1,dy]]),(22,34))
                                     for p,(dx,dy) in zip(x[ids],rng.uniform(-1.5,1.5,(len(ids),2)))]))
                target.append(labels[ids])
    model.fit(np.vstack(aug),np.concatenate(target))
    print('training seconds',time.perf_counter()-start,'iterations',model.n_iter_)
    joblib.dump(model,out/'mlp.joblib')
    rows = []
    for i in df[df.part=='val'].index:
        start = time.perf_counter()
        raw, conf, pred = classify(model,crops[i],df.score[i])
        rows.append(dict(file=df.file[i],truth=df.number[i],raw=raw,conf=conf,score=df.score[i],
                         pred=pred,correct=int(pred==df.number[i]),seconds=df.loc_s[i]+time.perf_counter()-start))
    res = pd.DataFrame(rows)
    res.to_csv(out/'results.csv',index=False,encoding='utf-8-sig')
    print(res.head(12).drop(columns='file').to_string(index=False))
    print('N, located, raw correct, accepted correct, wrong, rejected, mean s, max s, CER',
          len(res),sum(res.score>=.48),sum(res.raw==res.truth),res.correct.sum(),
          sum((res.pred!='')&(res.correct==0)),sum(res.pred==''),res.seconds.mean(),res.seconds.max(),
          sum(c._lev(t,p) for t,p in zip(res.truth,res.pred))/(10*len(res)))


if __name__=='__main__':
    run()
