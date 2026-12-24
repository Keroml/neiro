"""Verify proposed additions against the complete deployed reader and other vendor."""
import argparse
from pathlib import Path
import pandas as pd
import site_hybrid as site
import batch_mmk as m
import batch_ural as u
from batch_rules import select_mmk,select_ural

ROOT=u.DEST


def mmk_retry(reader,gray):
    score,crop=reader.dual.locator.locate(gray)
    if score<.30:
        return ''
    if reader.line is None:
        reader.line=site.ural_suffix.load()
    shifts=m.shifted(reader.dual.mmk,crop)
    reads=m.line_reads(reader.line,crop)
    choices={select_mmk(score,shifts,reads,.30,.98,n,rule)
             for n,rule in [(3,'agree'),(3,'line'),(2,'shifts')]}-{''}
    return next(iter(choices)) if len(choices)==1 else ''


def ural_retry(reader,gray):
    item=site.ural_lines.locate(gray)
    if not item:
        return ''
    if reader.line is None:
        reader.line=site.ural_suffix.load()
    crop=item[0]
    short=site.segment(crop,suffix=True)
    reads=site.ural_suffix.read(reader.line,crop)
    if short is not None and not site.ural_suffix.unique(reads):
        reads+=site.ural_suffix.read(reader.line,short)
    extra=[]
    for name,line in u.more(short if short is not None else crop):
        result=list(reader.line.predict(u.cv2.cvtColor(line,u.cv2.COLOR_GRAY2BGR)))[0]
        text=result['rec_text']
        extra.append([name,text,float(result['rec_score']),site.ural_lines.parse(text)])
    return select_ural([],reads,extra,'basic',.90,2,'line')


def retry(reader,gray,previous):
    """Run only on refusal, never override a result or a vendor conflict."""
    import time
    if previous.found or previous.variant=='conflict':
        return previous
    start=time.perf_counter()
    with reader.lock,reader.dual.lock:
        if not m.cnn.paddle.in_dynamic_mode():
            m.cnn.paddle.disable_static()
        a=mmk_retry(reader,gray)
        b=ural_retry(reader,gray)
    elapsed=previous.seconds+time.perf_counter()-start
    if a and b:
        return site.core.Result(variant='conflict',seconds=elapsed)
    if a or b:
        return site.core.Result(number=a or b,vendor='ММК' if a else 'Уральская Сталь',
                                variant='retry',seconds=elapsed)
    previous.seconds=elapsed
    return previous


def cross(images):
    reader=site.Hybrid(site.dual_cnn.DualReader())
    rows=[]
    for vendor,fn in [('mmk',ural_retry),('ural',mmk_retry)]:
        df=pd.read_csv(ROOT/f'{vendor}_paired.csv',keep_default_na=False)
        for r in df[df.base==''].itertuples():
            pred=fn(reader,m.read_gray(images/r.file))
            rows.append(dict(file=r.file,vendor=vendor,pred=pred))
        print(vendor,len(rows),sum(bool(r['pred']) for r in rows),flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'cross.csv',index=False,encoding='utf-8-sig')


def run(images):
    reader=site.Hybrid(site.dual_cnn.DualReader())
    rows=[]
    for vendor,source,fn in [('mmk','ensemble',mmk_retry),('ural','paired',ural_retry)]:
        df=pd.read_csv(ROOT/f'{vendor}_{source}.csv',keep_default_na=False)
        for r in df[df.added].itertuples():
            gray=m.read_gray(images/r.file)
            old=reader.recognize(gray)
            alt=fn(reader,gray)
            print(r.truth,old.number,alt,flush=True)
            rows.append(dict(file=r.file,truth=r.truth,prior=old.number or '',retry=alt,seconds=old.seconds))
    pd.DataFrame(rows).to_csv(ROOT/'live_changes.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path,required=True)
    ap.add_argument('--cross',action='store_true')
    args=ap.parse_args()
    (cross if args.cross else run)(args.images)
