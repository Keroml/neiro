"""Train-only Ural diagnostic: detect two rows of dot-matrix lettering."""
from pathlib import Path
import argparse
import time
import re
import os
import json
from collections import Counter
import cv2
import numpy as np
import pandas as pd
from mmk_locator import tc, read_gray

OUT = Path('data/ural_probe')


def locate(gray, *, angles=range(45,86), lower=18, quantile=99.25, trim=1):
    g = tc.c.mask_overlay(gray)
    im = tc.enhance(g)
    mask = (im > max(lower,np.percentile(im,quantile))).astype('uint8')
    _,_,st,xy = cv2.connectedComponentsWithStats(mask)
    w,h,area = st[:,2:].T
    dots = xy[(area>=5)&(area<=140)&(w<=18)&(h<=18)]
    if len(dots)<55:
        return None
    x,y = dots.T
    best = (-1,None)
    for angle in angles:
        rad = np.deg2rad(angle)
        v = (y*np.cos(rad)-x*np.sin(rad)+1500).astype(int)
        hist = np.bincount(v,minlength=2400).astype('float32')
        band = np.convolve(hist,np.ones(45),'same')
        gap = np.convolve(hist,np.ones(15),'same')
        score = band[:-59]+.65*band[59:] - gap[29:-30]
        k = score.argmax()
        if score[k]>best[0]:
            best = (score[k],(angle,k-1500))
    angle,cy = best[1]
    rad = np.deg2rad(angle)
    u,v = x*np.cos(rad)+y*np.sin(rad), y*np.cos(rad)-x*np.sin(rad)
    xs = u[np.abs(v-cy)<26]
    if len(xs)<30:
        return None
    lo,hi = np.percentile(xs,[trim,100-trim])
    mat = cv2.getRotationMatrix2D((0,0),angle,1)
    mat[:,2] = [25-lo,38-cy]
    crop = cv2.warpAffine(im,mat,(int(hi-lo)+50,135))
    norm = np.uint8(np.clip(crop* (255./max(10,float(np.percentile(crop,99.5)))),0,255))
    return norm,angle


def parse(text):
    match = re.search(r'([ZV][0-9]{5})[ -]*([0-9]{4})[ -]*([0-9]{1,2})$',
                      text.upper().strip())
    return '-'.join(match.groups()) if match else ''


def variants(crop):
    row = crop[:68]
    for shear in (0,.25):
        mat = np.float32([[1,shear,-34*shear+10],[0,1,0]])
        line = cv2.warpAffine(row,mat,(row.shape[1]+20,68))
        yield f'raw_{shear}',line
        yield f'joined_{shear}',cv2.GaussianBlur(tc.c.dilate_dots(line,5),(5,5),1)


def consensus(reads):
    votes = Counter(num for _,_,score,num in reads if num and score>=.8)
    winners = [num for num,n in votes.items() if n>=2]
    return winners[0] if len(winners)==1 else ''


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path,required=True)
    ap.add_argument('--ocr',action='store_true')
    ap.add_argument('--fresh',action='store_true')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    df = pd.read_csv('data/train.csv')
    pool = df[df.number.str.match('^[ZV]')].sample(frac=1,random_state=2026).drop_duplicates('number')
    df = pool.head(24)
    folder = OUT
    if args.fresh:
        heat = pool.number.str.split('-').str[0]
        df = pool[~heat.isin(heat.head(24)) & ~heat.duplicated()].head(48)
        folder = OUT/'fresh'
        folder.mkdir(exist_ok=True)
    grid = []
    rows = []
    if args.ocr:
        os.environ['FLAGS_use_mkldnn']='0'
        os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK']='True'
        from paddleocr import TextRecognition
        model = TextRecognition(model_name='en_PP-OCRv5_mobile_rec',device='cpu',
                                enable_mkldnn=False,cpu_threads=2)
    for i,r in enumerate(df.itertuples()):
        start = time.perf_counter()
        item = locate(read_gray(args.images/r.file))
        panel = np.zeros((90,470),np.uint8)
        if item:
            crop,angle = item
            cv2.imwrite(str(folder/f'row{i}.png'),crop)
            panel[:,30:] = cv2.resize(crop,(440,90))
        if args.ocr:
            reads = []
            if item:
                for variant,line in variants(crop):
                    rec = list(model.predict(cv2.cvtColor(line,cv2.COLOR_GRAY2BGR)))[0]
                    text = rec['rec_text']
                    reads.append([variant,text,float(rec['rec_score']),parse(text)])
            hits = {num for _,_,score,num in reads if num and score>=.8}
            pred = next(iter(hits)) if len(hits)==1 else ''
            rows.append(dict(file=r.file,truth=r.number,pred=pred,vote=consensus(reads),angle=item[1] if item else None,
                             seconds=time.perf_counter()-start,partial=int(tc.c.is_correct(r.number,pred)),
                             reads=json.dumps(reads,ensure_ascii=False)))
            print(i,pred,[s[1] for s in reads],flush=True)
        cv2.putText(panel,str(i),(0,25),0,.55,255)
        grid.append(panel)
    while len(grid)%3:
        grid.append(np.zeros_like(grid[0]))
    cv2.imwrite(str(folder/'rows.png'),np.vstack([np.hstack(grid[j:j+3]) for j in range(0,len(grid),3)]))
    if rows:
        res = pd.DataFrame(rows)
        res.to_csv(folder/'votes.csv',index=False,encoding='utf-8-sig')
        print('consensus partial hits',sum(tc.c.is_correct(t,p) for t,p in zip(res.truth,res.vote)),(res.vote!='').sum())
        print('N located partial hits seconds mean max',len(res),res.angle.count(),res.partial.sum(),
              (res.pred!='').sum(),res.seconds.mean(),res.seconds.max())


if __name__=='__main__':
    run()
