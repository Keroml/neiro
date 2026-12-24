import ural_cnn as u
from ural_cells import ALPHABET,manifest,OUT
from ural_groups import groups
import pandas as pd
import numpy as np
import cv2
import json


@u.paddle.no_grad()
def alternatives(model,crop):
    if crop is None:
        return []
    grids=[]
    for t in (.1,.22,.33,0.,.45):
        for gap in (16,24,12,30):
            g=groups(crop,t,gap)
            if g is not None:
                grids.append(g)
                break
    if not grids:
        return []
    probs=u.nn.functional.softmax(model(u.base.tensor(np.concatenate(grids))),axis=1).numpy()
    readings=[]
    for grid in grids:
        p,probs=probs[:len(grid)],probs[len(grid):]
        raw=''.join(ALPHABET[k] for k in p.argmax(axis=1))
        readings.append((raw,round(float(p[:6].max(axis=1).min()),3),round(float(p.max(axis=1).min()),3)))
    return readings


if __name__=='__main__':
    model=u.base.network(12)
    model.set_state_dict(u.paddle.load(str(OUT/'clean'/'ural.pdparams')))
    model.eval()
    prev=pd.read_csv(OUT/'review/live_rescue.csv',keep_default_na=False).set_index('file')
    rows=[]
    for i,r in manifest().query("part=='val'").iterrows():
        path=OUT/'rows'/f'{i}.png'
        reads=alternatives(model,cv2.imread(str(path),0) if path.exists() else None)
        if reads and not prev.at[r.file,'new']:
            print(i,r.number,reads)
        rows.append(dict(file=r.file,truth=r.number,reads=json.dumps(reads)))
    pd.DataFrame(rows).to_csv(OUT/'review/groups.csv',index=False,encoding='utf-8-sig')
