"""Paired validation from cached runs and live MMK checks on additional train frames."""
import argparse
import os
os.environ['FLAGS_use_mkldnn']='0'
import time
from pathlib import Path
import pandas as pd
import numpy as np
from expand_mmk import DEST, manifest
from mmk_locator import OUT, Locator, tc

c = tc.c


def decide(a,sa,b,sb):
    if a and b:
        return (a,'agreement') if a==b else ('','conflict')
    if a and sa>=.90:
        return a,'cnn'
    if b and sb>=.95 and b.startswith('19') and len(b)==10:
        return b,'paddle'
    return '','uncertain'


class Reader:
    def __init__(self):
        import mmk_cnn as cnn
        self.locator = Locator()
        self.model = cnn.load(DEST/'digits.pdparams')
        self.classify = cnn.classify
        self.reader = c.load_reader('paddle')

    def read(self,img):
        score,crop = self.locator.locate(c.to_gray(img))
        _,sa,a = self.classify(self.model,crop,score)
        r = c.recognize(img,self.reader)
        b,sb = r.number or '',r.confidence
        pred,reason = decide(a,sa,b,sb)
        return dict(cnn=a,sa=sa,paddle=b,sb=sb,pred=pred,reason=reason)


def save(rows,name):
    df = pd.DataFrame(rows)
    df['fallback'] = df.cnn.where(df.cnn!='',df.paddle)
    df.to_csv(DEST/f'{name}.csv',index=False,encoding='utf-8-sig')
    for col in ['cnn','paddle','fallback','pred']:
        ok = df[col]==df.truth
        empty = df[col]==''
        cer = sum(c._lev(t,p) for t,p in zip(df.truth,df[col]))/df.truth.str.len().sum()
        print(name,col,'correct wrong refused CER',ok.sum(),(~ok&~empty).sum(),empty.sum(),cer)
    print(df.reason.value_counts())
    if 'seconds' in df:
        print('seconds mean max',df.seconds.mean(),df.seconds.max())


def replay():
    import mmk_cnn as cnn
    model = cnn.load(DEST/'digits.pdparams')
    loc = pd.read_csv(DEST/'locations.csv')
    crops = np.load(DEST/'crops.npy',mmap_mode='r')
    assert manifest().file.equals(loc.file)
    baseline = pd.read_csv(OUT/'paddle.csv',keep_default_na=False).set_index('file')
    if not baseline.index.is_unique:
        raise ValueError('Duplicate baseline files')
    rows = []
    for i in loc[loc.part=='val'].index:
        r = baseline.loc[loc.file[i]]
        assert r.truth==loc.number[i]
        _,sa,a = cnn.classify(model,crops[i],loc.new_score[i])
        pred,reason = decide(a,sa,r.pred,r.conf)
        rows.append(dict(file=loc.file[i],truth=r.truth,cnn=a,sa=sa,paddle=r.pred,sb=r.conf,
                         pred=pred,reason=reason))
    save(rows,'paired')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['replay','live','read'])
    parser.add_argument('--images',type=Path)
    args = parser.parse_args()
    import mmk_cnn as cnn
    cnn.paddle.set_device('cpu')
    if args.action=='replay':
        replay()
        return
    if not args.images:
        parser.error('Supply --images')
    reader = Reader()
    if args.action=='read':
        result = reader.read(c.decode_image(args.images.read_bytes()))
        print(result['pred'] or c.NOT_RECOGNIZED)
        return
    df = manifest()
    sample = df[df.part=='holdout'].sample(frac=1,random_state=2026).head(24)
    rows = []
    for i,r in enumerate(sample.itertuples(),1):
        start = time.perf_counter()
        result = reader.read(c.decode_image((args.images/r.file).read_bytes()))
        rows.append(dict(file=r.file,truth=r.number,seconds=time.perf_counter()-start,**result))
        print(i,result['reason'],result['pred'],flush=True)
    save(rows,'live24')


if __name__=='__main__':
    main()
