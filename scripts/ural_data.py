"""Ural: hold out entire heats, cache rectified lines and run paired OCR baseline."""
import argparse
import time
import json
import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import ural_lines as u

OUT=Path('data/ural_cnn')


def manifest():
    df=pd.read_csv('data/train.csv')
    df=df[df.number.str.fullmatch(r'[ZV]\d{5}-\?-\d{1,2}')].copy()
    df['heat']=df.number.str[:6]
    seen=set()
    for path in ('data/ural_probe/lines.csv','data/ural_probe/fresh/votes.csv'):
        seen.update(pd.read_csv(path).truth.str[:6])
    reserved=set()
    rng=np.random.default_rng(692)
    for letter in 'ZV':
        pool=sorted(set(df[df.heat.str.startswith(letter)].heat)-seen)
        reserved.update(rng.choice(pool,min(12,len(pool)),replace=False))
    df['part']=np.where(df.heat.isin(reserved),'val','fit')
    return df.sample(frac=1,random_state=692).reset_index(drop=True)


def prepare(images):
    (OUT/'rows').mkdir(exist_ok=True,parents=True)
    df=manifest()
    times=[]
    for i,r in df.iterrows():
        start=time.perf_counter()
        item=u.locate(u.read_gray(images/r.file))
        times.append(time.perf_counter()-start)
        if item:
            cv2.imwrite(str(OUT/'rows'/f'{i}.png'),item[0])
    df['seconds']=times
    df['located']=[(OUT/'rows'/f'{i}.png').exists() for i in df.index]
    df.to_csv(OUT/'split.csv',index=False,encoding='utf-8-sig')
    print(df.groupby(['part',df.heat.str[0]]).agg({'heat':'nunique','file':'size','located':'sum'}),flush=True)
    strips=[]
    for i,r in df[(df.part=='fit') & df.located].head(18).iterrows():
        img=cv2.imread(str(OUT/'rows'/f'{i}.png'),0)[:70]
        panel=np.zeros((70,1060),np.uint8)
        cv2.putText(panel,f'{i} {r.number}',(0,40),0,.55,255)
        panel[:,160:160+min(900,img.shape[1])]=img[:,:900]
        strips.append(panel)
    cv2.imwrite(str(OUT/'sample.png'),np.vstack(strips))


def baseline(images):
    os.environ['FLAGS_use_mkldnn']='0'
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK']='True'
    from paddleocr import TextRecognition
    model=TextRecognition(model_name='en_PP-OCRv5_mobile_rec',device='cpu',enable_mkldnn=False,cpu_threads=2)
    df=manifest()
    results=[]
    for i,r in df[df.part=='val'].iterrows():
        start=time.perf_counter()
        item=u.locate(u.read_gray(images/r.file))
        reads=[]
        if item:
            for name,line in u.variants(item[0]):
                rec=list(model.predict(cv2.cvtColor(line,cv2.COLOR_GRAY2BGR)))[0]
                text=rec['rec_text']
                reads.append([name,text,float(rec['rec_score']),u.parse(text)])
        hits={num for _,_,score,num in reads if num and score>=.8}
        pred=next(iter(hits)) if len(hits)==1 else ''
        results.append(dict(file=r.file,truth=r.number,pred=pred,vote=u.consensus(reads),
                            seconds=time.perf_counter()-start,reads=json.dumps(reads,ensure_ascii=False)))
        if len(results)%25==0:
            print(len(results),flush=True)
    pd.DataFrame(results).to_csv(OUT/'paddle.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.images)
    baseline(args.images)
