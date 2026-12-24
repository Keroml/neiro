"""Paired MMK CNN, shifted cells and direct line recognition."""
import argparse
import time
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import mmk_cnn as cnn
from mmk_locator import Locator, read_gray
import ural_suffix

DEST=Path('data/batch_ocr')


def dataset():
    df=pd.read_csv('data/mmk_extended/locations.csv')
    data=df[df.part!='fit'].copy()
    keys=sorted(data.number.unique())
    rng=np.random.default_rng(692)
    held=set(rng.choice(keys,len(keys)//2,replace=False))
    data['fold']=np.where(data.number.isin(held),'control','dev')
    assert set(df[df.part=='fit'].number).isdisjoint(keys)
    return data


@cnn.paddle.no_grad()
def shifted(model,crop):
    patches=[]
    for dx,dy in [(0,0),(-2,0),(2,0),(0,2),(0,-2)]:
        patches.append(cnn.patches(np.roll(crop,(dy,dx),axis=(0,1))))
    prob=cnn.nn.functional.softmax(model(cnn.tensor(np.concatenate(patches))),axis=1).numpy()
    result=[]
    for p in prob.reshape(5,10,-1):
        text=''.join(cnn.ALPHABET[i] for i in p.argmax(axis=1))
        result.append((text,float(p.max(axis=1).min())))
    return result


def line_reads(reader,crop):
    row=crop[37:76]
    row=np.uint8(np.clip(row* (255./max(10.,float(np.percentile(row,99)))),0,255))
    smooth=cv2.GaussianBlur(cv2.dilate(row,np.ones((2,2),np.uint8)),(3,3),.8)
    results=[]
    for img in (row,255-row,smooth,255-smooth):
        img=cv2.copyMakeBorder(img,0,0,5,5,cv2.BORDER_REPLICATE)
        rec=list(reader.predict(cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)))[0]
        text=rec['rec_text']
        score=float(rec['rec_score'])
        hits=cnn.tc.c.extract_numbers([(text,score)])
        results.append((hits[0][0] if hits and hits[0][1]=='ММК' else '',score,text))
    return results


def run(images):
    model=cnn.load(Path('data/mmk_extended/digits.pdparams'))
    reader=ural_suffix.load()
    loc=Locator()
    rows=[]
    for i,r in enumerate(dataset().itertuples(),1):
        start=time.perf_counter()
        score,crop=loc.locate(read_gray(images/r.file))
        _,_,base=cnn.classify(model,crop,score)
        sec=time.perf_counter()-start
        shifts=shifted(model,crop) if not base and score>=.3 else []
        reads=line_reads(reader,crop) if shifts else []
        rows.append(dict(file=r.file,truth=r.number,fold=r.fold,base=base,score=score,
                         seconds=sec,total=time.perf_counter()-start,shifts=json.dumps(shifts),
                         reads=json.dumps(reads)))
        if i%50==0:
            print(i,flush=True)
            pd.DataFrame(rows).to_csv(DEST/'mmk.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rows).to_csv(DEST/'mmk.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path,required=True)
    run(ap.parse_args().images)
