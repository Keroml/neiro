"""Additional angle ranges, intensity thresholds, row extraction and geometry."""
import time
import json
import argparse
import cv2
import numpy as np
import pandas as pd
from batch_ural import dataset,DEST,eg
from ural_cells import OUT,segment,ALPHABET
from ural_groups import groups

SEARCH=[{},dict(angles=range(25,106),lower=10,quantile=98.8,trim=.2),
        dict(angles=range(25,106),lower=25,quantile=99.55,trim=2),
        dict(angles=range(215,286),lower=12,quantile=99.,trim=.5)]


@eg.u.paddle.no_grad()
def grids(model,gray):
    blobs=[]
    keys=[]
    for i,kw in enumerate(SEARCH):
        item=eg.lines.locate(gray,**kw)
        if not item:
            continue
        crop=item[0]
        for j,view in enumerate((crop,cv2.normalize(cv2.subtract(crop,55),None,0,255,cv2.NORM_MINMAX),
                                 cv2.GaussianBlur(crop,(5,5),1.2))):
            for shear in (0.,.10,.20,.30,.40):
                for gap in (16,24,12,30):
                    arr=groups(view,shear,gap)
                    if arr is not None:
                        keys.append([i,j,shear,'group'])
                        blobs.append(arr)
                        break
                if j==0:
                    g=segment(view,shear)
                    if g:
                        keys.append([i,j,shear,'grid'])
                        blobs.append(g[0])
    if not blobs:
        return []
    x=eg.u.base.tensor(np.concatenate(blobs))
    prob=eg.u.nn.functional.softmax(model(x),axis=1).numpy()
    result=[]
    for key,blob in zip(keys,blobs):
        p,prob=prob[:len(blob)],prob[len(blob):]
        raw=''.join(ALPHABET[k] for k in p.argmax(axis=1))
        conf=p.max(axis=1)
        result.append(key+[raw,round(float(conf.min()),4),round(float(conf[:6].min()),4),
                           round(float(conf[10:].min()),4)])
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=__import__('pathlib').Path,required=True)
    args=ap.parse_args()
    model=eg.u.base.network(12)
    model.set_state_dict(eg.u.paddle.load(str(OUT/'clean'/'ural.pdparams')))
    model.eval()
    rows=[]
    for i,r in enumerate(dataset().itertuples(),1):
        start=time.perf_counter()
        values=grids(model,eg.lines.read_gray(args.images/r.file))
        rows.append(dict(file=r.file,grids=json.dumps(values),grid_s=time.perf_counter()-start))
        if i%50==0:
            print(i,flush=True)
    pd.DataFrame(rows).to_csv(DEST/'grids.csv',index=False,encoding='utf-8-sig')
