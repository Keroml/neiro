"""Extend the earlier fit set without touching any of its 35 reserved groups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from mmk_locator import OUT, Locator, read_gray, split

DEST = Path('data/mmk_extended')


def manifest():
    base = split()
    df = pd.read_csv('data/train.csv')
    df = df[df.vendor=='ММК']
    seen = set(pd.concat([pd.read_csv('data/'+f) for f in ('train_six.csv','train_probe12.csv')]).number)
    keys = sorted(set(df.number)-seen)
    reserved = set(np.random.default_rng(907).choice(keys,35,replace=False))
    extra = df[~df.file.isin(base.file)].copy()
    extra['part'] = np.where(extra.number.isin(reserved),'holdout','fit')
    all_rows = pd.concat([base,extra],ignore_index=True)[['file','vendor','number','part']]
    assert set(base[base.part=='val'].number)<=reserved
    assert not set(all_rows[all_rows.part=='fit'].number)&reserved
    assert all_rows.file.is_unique
    return all_rows


def extract(images):
    DEST.mkdir(exist_ok=True,parents=True)
    df = manifest()
    old = pd.read_csv(OUT/'locations.csv')
    assert old.file.equals(df.file.head(len(old)))
    loc = Locator()
    arr = list(np.load(OUT/'crops.npy'))
    scores = list(old.new_score)
    def worker(file):
        return loc.locate(read_gray(images/file))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for score,crop in pool.map(worker,df.file.iloc[len(old):]):
            arr.append(crop)
            scores.append(score)
            if len(arr)%100==0:
                print(len(arr),flush=True)
    df['new_score'] = scores
    print(df.groupby('part').new_score.agg(['size',lambda s:sum(s>=.48)]),flush=True)
    df.to_csv(DEST/'locations.csv',index=False,encoding='utf-8-sig')
    np.save(DEST/'crops.npy',arr)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True)
    parser.add_argument('--reuse',action='store_true')
    args=parser.parse_args()
    if not args.reuse:
        extract(args.images)
    import mmk_cnn as cnn
    cnn.paddle.set_device('cpu')
    cnn.train(DEST,manifest())
