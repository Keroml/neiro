"""Paired Ural comparison on original JPEGs. Use images only for prediction."""
import argparse
from pathlib import Path
import time
import pandas as pd
import ural_cnn as u
import ural_lines as lines
from ural_cells import OUT,manifest,segment
from ural_review import decision
from ural_groups import confirmed
from check_groups import alternatives
import ural_suffix as suffix


def evaluate(images):
    model=u.base.network(12)
    model.set_state_dict(u.paddle.load(str(OUT/'clean'/'ural.pdparams')))
    model.eval()
    reader=suffix.load()
    rows=[]
    for i,r in enumerate(manifest().query("part=='val'").itertuples()):
        start=time.perf_counter()
        gray=lines.read_gray(images/r.file)
        cnn=u.recognize(model,gray)
        item=lines.locate(gray)
        old=cnn['pred']
        new=old
        if not old and item:
            crop=item[0]
            reads=suffix.read(reader,crop)
            short=segment(crop,suffix=True)
            if short is not None and not suffix.unique(reads):
                extra=suffix.read(reader,short)
                old=decision(cnn,reads,extra)[0]
                reads+=extra
            else:
                old=suffix.unique(reads)
            new=old or confirmed(alternatives(model,crop),reads)[0]
        rows.append(dict(file=r.file,truth=r.number,old=old,new=new,seconds=time.perf_counter()-start))
        if (i+1)%24==0:
            print(i+1,flush=True)
    data=pd.DataFrame(rows)
    for col in ('old','new'):
        data[col+'_ok']=[lines.tc.c.is_correct(t,p) for t,p in zip(data.truth,data[col])]
        data[col+'_wrong']=(data[col]!='') & ~data[col+'_ok']
        print(col,data[col+'_ok'].sum(),data[col+'_wrong'].sum(),sum(data[col]==''))
    print(data[data.new!=data.old][['truth','new']])
    print('seconds',data.seconds.mean(),data.seconds.max())
    print(data.groupby(data.truth.str[0])[['old_ok','new_ok','new_wrong']].sum())
    data.to_csv(OUT/'review/groups_live.csv',index=False,encoding='utf-8-sig')
    neg=[]
    for r in pd.read_csv('data/cnn_mmk/val.csv').itertuples():
        item=lines.locate(lines.read_gray(images/r.file))
        n=confirmed(alternatives(model,item[0]),[])[0] if item else ''
        neg.append(dict(file=r.file,pred=n))
    pd.DataFrame(neg).to_csv(OUT/'review/groups_mmk.csv',index=False,encoding='utf-8-sig')
    print('cross vendor hits',sum(bool(r['pred']) for r in neg))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',required=True,type=Path)
    evaluate(p.parse_args().images)
