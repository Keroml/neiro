"""Second, exploratory pass. Control results from round one were already seen."""
import json
from collections import Counter
import pandas as pd
from batch_score import ROOT,load_data,apply,is_correct


def winners(name):
    df=pd.read_csv(ROOT/f'{name}_search.csv')
    df['family']=df.params.map(lambda s:json.loads(s)[-1] if s!='[]' else '')
    params=[]
    for family,g in df.groupby('family'):
        safe=g[(g.wrong==df.wrong[0]) & (g.correct>df.correct[0])]
        if safe.empty:
            continue
        best=safe[safe.correct==safe.correct.max()]
        p=max(map(json.loads,best.params),key=lambda p:(p[2],p[1]))
        params.append(p)
    return params


def combine(name,r,params):
    if r.base:
        return r.base
    options={apply(name,r,p) for p in params}-{''}
    return next(iter(options)) if len(options)==1 else ''


if __name__=='__main__':
    for name in ('ural','mmk'):
        data=load_data(name)
        params=winners(name)
        print(name,params)
        data['pred']=[combine(name,r,params) for r in data.itertuples()]
        data['correct']=[is_correct(t,p) for t,p in zip(data.truth,data.pred)]
        data['wrong']=(data.pred!='') & ~data.correct
        data['added']=data.pred!=data.base
        print(data.groupby('fold')[['correct','wrong','added']].sum())
        print(data[data.added][['truth','pred','fold']])
        data[['file','truth','base','pred','fold','correct','wrong','added']].to_csv(
            ROOT/f'{name}_ensemble.csv',index=False,encoding='utf-8-sig')
        (ROOT/f'{name}_ensemble.json').write_text(json.dumps(params))
