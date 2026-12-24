"""Ural: average cell probabilities over compatible grids, never replace digits."""
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import ural_cnn as u
import ural_lines as lines
from ural_cells import segment, ALPHABET

OUT=u.DATA/'fusion'


@u.paddle.no_grad()
def ensemble(models,crop):
    if crop is None:
        return '',0.
    grids=[g for s in (.19,.05,.30,-.10,.40) if (g:=segment(crop,s)) is not None]
    if not grids:
        return '',0.
    best=max(grids,key=lambda g:g[1])
    good=[(x,s) for x,s in grids if len(x)==len(best[0]) and s>=best[1]-.035]
    batch=u.base.tensor(np.concatenate([x for x,_ in good]))
    votes=[u.nn.functional.softmax(m(batch),axis=1).numpy().reshape(len(good),len(best[0]),-1)
           for m in models]
    p=np.average(np.mean(votes,axis=0),axis=0,weights=[s*s for _,s in good])
    text=''.join(ALPHABET[i] for i in p.argmax(axis=1))
    conf=float(p.max(axis=1).min())
    if text[0] not in 'ZV' or not text[1:].isdigit() or conf<.60:
        return '',conf
    return text[:6]+'-'+text[6:10]+'-'+text[10:],conf


def check():
    OUT.mkdir(exist_ok=True)
    data=pd.read_csv(u.DATA/'clean'/'paired.csv',keep_default_na=False).set_index('file')
    ocr=pd.read_csv(u.DATA/'paddle.csv',keep_default_na=False).set_index('file')
    clean=u.base.network(12)
    clean.set_state_dict(u.paddle.load(str(u.DATA/'clean'/'ural.pdparams')))
    clean.eval()
    other=u.load()
    rows=[]
    for i,r in u.manifest().query("part=='val'").iterrows():
        path=u.DATA/'rows'/f'{i}.png'
        crop=lines.read_gray(path) if path.exists() else None
        a,sa=ensemble([clean],crop)
        b,sb=ensemble([clean,other],crop)
        old=data.loc[r.file]
        reads=json.loads(ocr.loc[r.file].reads)
        rows.append(dict(file=r.file,truth=r.number,old=old.pred,a=a,b=b,sa=sa,sb=sb,
                         paddle=old.paddle,vote=lines.consensus(reads)))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'probe.csv',index=False,encoding='utf-8-sig')
    for key in ['old','a','b']:
        for second in ['','paddle','vote']:
            preds=df[key] if not second else df[key].where(df[key]!='',df[second])
            print(key,second,sum(lines.tc.c.is_correct(t,p) for t,p in zip(df.truth,preds)),sum(preds!=''))


if __name__=='__main__':
    check()
