"""Specialized letter CNN and multi-shear evaluation on fixed validation folds."""
import argparse
import time
from pathlib import Path
import ural_cnn as u
from ural_cnn import base, paddle, nn, np, pd, manifest, segment, ALPHABET, DATA

DEST=DATA/'letters'


def train():
    DEST.mkdir(exist_ok=True)
    data=np.load(DATA/'clean'/'cells.npz')
    labels=np.maximum(0,data['y']-9)
    rng=np.random.default_rng(692)
    paddle.seed(692)
    model=base.network(3)
    opt=paddle.optimizer.Adam(learning_rate=.002,parameters=model.parameters())
    criterion=nn.CrossEntropyLoss()
    start=time.perf_counter()
    for epoch in range(24):
        if epoch==16:
            opt.set_lr(.0005)
        ids=np.concatenate([rng.choice(np.flatnonzero(labels==k),n) for k,n in enumerate([512,320,320])])
        rng.shuffle(ids)
        for sub in np.split(ids,12):
            x=base.tensor(base.augment(data['x'][sub],rng))
            loss=criterion(model(x),paddle.to_tensor(labels[sub]))
            loss.backward()
            opt.step()
            opt.clear_grad()
    print('classes',np.bincount(labels),'training s',time.perf_counter()-start,flush=True)
    paddle.save(model.state_dict(),str(DEST/'letter.pdparams'))


class Reader:
    def __init__(self):
        self.letter=base.network(3)
        self.letter.set_state_dict(paddle.load(str(DEST/'letter.pdparams')))
        self.letter.eval()
        self.digits=base.network(12)
        self.digits.set_state_dict(paddle.load(str(DATA/'clean'/'ural.pdparams')))
        self.digits.eval()

    @paddle.no_grad()
    def predict(self,gray):
        item=u.u.locate(gray)
        empty=dict(letter='',single='',multi='',score=0.,full='',conf=0.)
        if not item:
            return empty
        choices=[]
        for shear in (.19,0.,.35,-.12):
            result=segment(item[0],shear)
            if result is None:
                choices.append(None)
                continue
            cells,score=result
            x=base.tensor(cells)
            letter=nn.functional.softmax(self.letter(x[:1]),axis=1).numpy()[0]
            probs=nn.functional.softmax(self.digits(x[1:]),axis=1).numpy()
            raw=''.join(ALPHABET[k] for k in probs.argmax(axis=1))
            ch=['','Z','V'][letter.argmax()]
            conf=min(float(letter.max()),float(probs.max(axis=1).min()))
            pred=ch+raw[:5]+'-'+raw[5:9]+'-'+raw[9:] if ch and raw.isdigit() and conf>=.60 else ''
            choices.append((ch,pred,score,conf))
        if choices[0]:
            empty.update(letter=choices[0][0],single=choices[0][1])
        valid=[x for x in choices if x and x[1]]
        if valid:
            best=max(valid,key=lambda x:x[2]*x[3])
            empty.update(multi=best[1],score=best[2],conf=best[3])
            if len({x[1] for x in valid})==1:
                empty['full']=best[1]
        return empty


def evaluate(images):
    reader=Reader()
    df=manifest()
    val=df[df.part=='val']
    fit=pd.read_csv(DATA/'clean'/'fit.csv')
    assert set(fit.truth.str[:6]).isdisjoint(val.heat)
    mmk=pd.read_csv('data/cnn_mmk/val.csv')
    rows=[]
    for group,frames in [('ural',val),('mmk',mmk)]:
        for r in frames.itertuples():
            start=time.perf_counter()
            result=reader.predict(u.u.read_gray(images/r.file))
            rows.append(dict(group=group,file=r.file,truth=r.number,seconds=time.perf_counter()-start,**result))
    d=pd.DataFrame(rows)
    d.to_csv(DEST/'results.csv',index=False,encoding='utf-8-sig')
    a=d[d.group=='ural']
    print('seconds',a.seconds.mean(),a.seconds.max())
    for name,g in a.groupby(a.truth.str[0]):
        print(name,len(g),'letter',sum(g.letter==name))
    for col in ['single','multi','full']:
        print(col,'partial, issued, MMK false',sum(u.u.tc.c.is_correct(t,p) for t,p in zip(a.truth,a[col])),
              sum(a[col]!=''),sum(d[d.group=='mmk'][col]!=''))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--reuse',action='store_true')
    args=parser.parse_args()
    paddle.set_device('cpu')
    if not args.reuse:
        train()
    evaluate(args.images)
