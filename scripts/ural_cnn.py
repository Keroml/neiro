"""Ural-only character CNN, split by heat. No batch labels."""
import argparse
from pathlib import Path
import time
import mmk_cnn as base
from mmk_cnn import paddle,nn,np,pd
from ural_cells import segment,ALPHABET,OUT,manifest
from ural_data import OUT as DATA
import ural_lines as u


def train():
    data=np.load(OUT/'cells.npz')
    x,y=data['x'],data['y']
    if set(y)!=set(range(len(ALPHABET))):
        raise ValueError('Missing classes')
    rng=np.random.default_rng(692)
    paddle.seed(692)
    model=base.network(len(ALPHABET))
    optim=paddle.optimizer.Adam(learning_rate=.002,parameters=model.parameters())
    criterion=nn.CrossEntropyLoss()
    history=[]
    start=time.perf_counter()
    for epoch in range(24):
        if epoch in (14,20):
            optim.set_lr(.3*optim.get_lr())
        ids=list(range(len(y)))
        for k in range(len(ALPHABET)):
            pool=np.flatnonzero(y==k)
            ids.extend(rng.choice(pool,max(0,350-len(pool))))
        rng.shuffle(ids)
        losses=[]
        for j in range(0,len(ids),96):
            sub=ids[j:j+96]
            loss=criterion(model(base.tensor(base.augment(x[sub],rng))),paddle.to_tensor(y[sub]))
            loss.backward()
            optim.step()
            optim.clear_grad()
            losses.append(loss.item())
        history.append([epoch+1,np.mean(losses),time.perf_counter()-start])
        if epoch%6==5:
            print(history[-1],flush=True)
    pd.DataFrame(history,columns=['epoch','loss','seconds']).to_csv(OUT/'history.csv',index=False)
    paddle.save(model.state_dict(),str(OUT/'ural.pdparams'))


def load():
    model=base.network(len(ALPHABET))
    model.set_state_dict(paddle.load(str(OUT/'ural.pdparams')))
    model.eval()
    return model


@paddle.no_grad()
def recognize(model,gray):
    return recognize_line(model,u.locate(gray))


def recognize_line(model,item):
    result=segment(item[0]) if item else None
    if not result:
        return dict(raw='',pred='',score=0,conf=0,partial_pred='')
    cells,score=result
    p=nn.functional.softmax(model(base.tensor(cells)),axis=1).numpy()
    raw=''.join(ALPHABET[k] for k in p.argmax(axis=1))
    conf=p.max(axis=1)
    known=min(conf[:6].min(),conf[10:].min())
    valid=(raw[0] in 'ZV' and raw[1:6].isdigit() and raw[10:].isdigit() and known>=.60)
    part=raw[:6]+'-?-'+raw[10:] if valid else ''
    pred=raw[:6]+'-'+raw[6:10]+'-'+raw[10:] if valid and raw[6:10].isdigit() and conf.min()>=.60 else ''
    return dict(raw=raw,pred=pred,score=score,conf=float(conf.min()),partial_pred=part)


def evaluate(images):
    model=load()
    df=manifest()
    fit=pd.read_csv(OUT/'fit.csv')
    val=df[df.part=='val']
    assert not set(fit.truth.str[:6]) & set(val.heat)
    baseline=pd.read_csv(DATA/'paddle.csv',keep_default_na=False).set_index('file')
    assert set(val.file)==set(baseline.index) and baseline.index.is_unique
    rows=[]
    for r in val.itertuples():
        start=time.perf_counter()
        ans=recognize(model,u.read_gray(images/r.file))
        seconds=time.perf_counter()-start
        row=baseline.loc[r.file]
        assert row.truth==r.number
        rows.append(dict(file=r.file,truth=r.number,seconds=seconds,**ans,paddle=row.pred,
                         paddle_seconds=row.seconds))
    res=pd.DataFrame(rows)
    res.to_csv(OUT/'paired.csv',index=False,encoding='utf-8-sig')
    metrics=[]
    for letter,group in [('all',res),*res.groupby(res.truth.str[0])]:
        print(letter,'segments, raw letter, raw heat, raw sheet',sum(group.raw!=''),
              sum(group.raw.str[:1]==group.truth.str[:1]),sum(group.raw.str[:6]==group.truth.str[:6]),
              sum(group.raw.str[10:]==group.truth.str[9:]))
        for method in ('pred','partial_pred','paddle'):
            ok=sum(u.tc.c.is_correct(t,p) for t,p in zip(group.truth,group[method]))
            empty=sum(group[method]=='')
            sec=group['paddle_seconds' if method=='paddle' else 'seconds']
            metrics.append([letter,method,len(group),ok,len(group)-empty-ok,empty,sec.mean(),sec.max()])
    summary=pd.DataFrame(metrics,columns=['group','method','N','partial','wrong','refused','mean_s','max_s'])
    print(summary.to_string(index=False))
    summary.to_csv(OUT/'summary.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','evaluate','read'])
    parser.add_argument('--images',type=Path)
    parser.add_argument('--clean',action='store_true')
    args=parser.parse_args()
    if args.clean:
        OUT=DATA/'clean'
    paddle.set_device('cpu')
    if args.action=='train':
        train()
    elif not args.images:
        parser.error('Supply --images')
    elif args.action=='evaluate':
        evaluate(args.images)
    else:
        ans=recognize(load(),u.read_gray(args.images))
        print(ans['pred'] or u.tc.c.NOT_RECOGNIZED)
