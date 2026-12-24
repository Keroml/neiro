"""Freeze the highest-yield no-new-errors dev policy before scoring control."""
import json
from itertools import product
from pathlib import Path
import pandas as pd
from batch_rules import select_ural,select_mmk
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ocr_core import is_correct

ROOT=Path('data/batch_ocr')


def load_data(vendor):
    ural=vendor=='ural'
    data=pd.read_csv(ROOT/('ural_ocr.csv' if ural else 'mmk.csv'),keep_default_na=False)
    assert len(data)==(183 if ural else 271) and data.file.is_unique
    if ural:
        data=data.merge(pd.read_csv(ROOT/'grids.csv'),on='file',validate='one_to_one',how='left')
        assert not data.grids.isna().any()
    for col in (['grids','reads','extra'] if ural else ['shifts','reads']):
        data[col]=data[col].map(json.loads)
    return data


def apply(vendor,row,params):
    if row.base or not params:
        return row.base
    if vendor=='ural':
        return select_ural(row.grids,row.reads,row.extra,*params)
    return select_mmk(row.score,row.shifts,row.reads,*params)


def score(vendor,data,params):
    predictions=[apply(vendor,r,params) for r in data.itertuples()]
    right=[is_correct(t,p) for t,p in zip(data.truth,predictions)]
    wrong=sum(bool(p) and not ok for p,ok in zip(predictions,right))
    return dict(params=json.dumps(params),n=len(data),correct=sum(right),wrong=wrong,
                rejected=predictions.count('')),predictions


def run(vendor):
    data=load_data(vendor)
    dev=data[data.fold=='dev']
    control=data[data.fold=='control']
    configs=(product(['basic','groups','all'],[.60,.70,.80,.90],[1,2,3,4],['grid','both','fields','line','repeat','combined'])
             if vendor=='ural' else product([.30,.4,.48,.55],[.8,.9,.95,.98],[1,2,3],['both','line','shifts','agree']))
    baseline=score(vendor,dev,[])[0]
    table=pd.DataFrame([baseline]+[score(vendor,dev,p)[0] for p in configs])
    table.to_csv(ROOT/f'{vendor}_search.csv',index=False)
    safe=table[table.wrong==baseline['wrong']]
    best=safe.correct.max()
    # Among ties prefer more votes, then the higher confidence threshold.
    choices=[json.loads(p) for p in safe[safe.correct==best].params]
    params=max(choices,key=lambda p:(p[2],p[1]) if p else (0,0)) if best>baseline['correct'] else []
    print(vendor,len(table)-1,'eligible',len(safe)-1,'dev',baseline,score(vendor,dev,params)[0])
    path=ROOT/f'{vendor}_selected.json'
    if path.exists() and json.loads(path.read_text())!=params:
        raise ValueError('Frozen policy changed')
    path.write_text(json.dumps(params))
    print('control',score(vendor,control,[])[0],score(vendor,control,params)[0])
    data['pred']=score(vendor,data,params)[1]
    data['added']=data.pred!=data.base
    data['correct']=[is_correct(t,p) for t,p in zip(data.truth,data.pred)]
    data[['file','truth','fold','base','pred','correct','added','seconds','total']].to_csv(
        ROOT/f'{vendor}_paired.csv',index=False,encoding='utf-8-sig')
    print(data.groupby('fold')[['seconds','total']].mean())


if __name__=='__main__':
    for name in ['ural','mmk']:
        run(name)
