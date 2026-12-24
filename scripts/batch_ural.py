"""Paired Ural experiments. Cache model outputs, then sweep policies offline."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
import evaluate_groups as eg
from ural_cells import OUT,manifest,segment

DEST=Path('data/batch_ocr')


def dataset():
    df=manifest()
    trained=set(pd.read_csv(OUT/'clean/fit.csv').truth.str[:6])
    df=df[~df.heat.isin(trained)].copy()
    df['fold']=np.where(df.part=='val','control','dev')
    assert set(df[df.fold=='dev'].heat).isdisjoint(df[df.fold=='control'].heat)
    return df.sort_values('fold',ascending=False)


def more(crop):
    # Vertical joining of dot rows, polarity change and aspect correction.
    row=crop[:68]
    for shear in (0.,.24):
        mat=np.float32([[1,shear,10-34*shear],[0,1,0]])
        im=cv2.warpAffine(row,mat,(row.shape[1]+20,68))
        smooth=cv2.GaussianBlur(cv2.dilate(im,np.ones((4,2),np.uint8)),(5,5),1)
        yield 'stretch'+str(shear),cv2.resize(smooth,None,fx=1.25,fy=1)
        yield 'inverse'+str(shear),255-smooth


def run(images):
    DEST.mkdir(exist_ok=True)
    u=eg.u
    model=u.base.network(12)
    model.set_state_dict(u.paddle.load(str(OUT/'clean'/'ural.pdparams')))
    model.eval()
    reader=eg.suffix.load()
    rows=[]
    data=dataset()
    for i,r in enumerate(data.itertuples(),1):
        start=time.perf_counter()
        gray=eg.lines.read_gray(images/r.file)
        cnn=u.recognize(model,gray)
        item=eg.lines.locate(gray)
        base=cnn['pred']
        reads=[]
        short=None
        if not base and item:
            crop=item[0]
            reads=eg.suffix.read(reader,crop)
            short=segment(crop,suffix=True)
            if short is not None and not eg.suffix.unique(reads):
                extra=eg.suffix.read(reader,short)
                base=eg.decision(cnn,reads,extra)[0]
                reads+=extra
            else:
                base=eg.suffix.unique(reads)
            base=base or eg.confirmed(eg.alternatives(model,crop),reads)[0]
        sec=time.perf_counter()-start
        extra=[]
        if item and not base:
            for name,line in more(short if short is not None else item[0]):
                result=list(reader.predict(cv2.cvtColor(line,cv2.COLOR_GRAY2BGR)))[0]
                text=result['rec_text']
                extra.append([name,text,float(result['rec_score']),eg.lines.parse(text)])
        rows.append(dict(file=r.file,truth=r.number,fold=r.fold,base=base,seconds=sec,
                         total=time.perf_counter()-start,located=bool(item),raw=cnn['raw'],
                         reads=json.dumps(reads),extra=json.dumps(extra)))
        if i%20==0 or i==len(data):
            print(i,flush=True)
            pd.DataFrame(rows).to_csv(DEST/'ural_ocr.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path,required=True)
    run(ap.parse_args().images)
