"""Paired Ural branch evaluation from real images or prior cached predictions."""
import argparse
from pathlib import Path
import time
import json
import pandas as pd
import ural_review
import ural_suffix as suffix
from ural_cells import segment, manifest, OUT
import ural_lines as lines


def audit(images,veto=False):
    dest=OUT/'review'
    dest.mkdir(exist_ok=True)
    if images:
        import ural_cnn as u
        model=u.base.network(12)
        model.set_state_dict(u.paddle.load(str(OUT/'clean'/'ural.pdparams')))
        model.eval()
        reader=suffix.load()
    else:
        a,b,c=[pd.read_csv(OUT/f,keep_default_na=False).set_index('file')
               for f in ('clean/paired.csv','paddle.csv','fusion/suffix.csv')]
    rows=[]
    for i,r in enumerate(manifest().query("part=='val'").itertuples()):
        start=time.perf_counter()
        if images:
            gray=lines.read_gray(images/r.file)
            cnn=u.recognize(model,gray)
            item=lines.locate(gray)
            reads=suffix.read(reader,item[0]) if item else []
            short=segment(item[0],suffix=True) if item else None
            extra=suffix.read(reader,short) if short is not None and not cnn['pred'] and not suffix.unique(reads) else []
        else:
            cnn=a.loc[r.file]
            reads=json.loads(b.at[r.file,'reads'])
            extra=json.loads(c.at[r.file,'reads'])
        old=cnn['pred'] or suffix.unique(reads)
        new,method=ural_review.decision(cnn,reads,extra,veto=veto)
        elapsed=time.perf_counter()-start
        reason='accepted' if old else 'no_row' if not reads else 'conflict' if any(
            p and s>=.8 for _,_,s,p in reads) else 'low' if any(x[3] for x in reads) else 'no_format'
        rows.append(dict(file=r.file,truth=r.number,old=old,new=new,method=method,reason=reason,
                         raw=cnn['raw'],seconds=elapsed if images else None,
                         reads=json.dumps(reads+extra,ensure_ascii=False)))
        if (i+1)%24==0:
            print(i+1,flush=True)
    d=pd.DataFrame(rows)
    for col in ['old','new']:
        d[col+'_ok']=[lines.tc.c.is_correct(t,p) for t,p in zip(d.truth,d[col])]
        d[col+'_wrong']=(d[col]!='') & ~d[col+'_ok']
        print(col,d[col+'_ok'].sum(),d[col+'_wrong'].sum(),sum(d[col]==''))
    print('new errors',sum(d.new_wrong & ~d.old_wrong), 'lost',sum(d.old_ok & ~d.new_ok))
    print(d.reason.value_counts(),d[d.old!=d.new][['truth','old','new','method']].to_string(index=False))
    if images:
        print(d.seconds.mean(),d.seconds.max())
    d.to_csv(dest/(('live' if images else 'cached')+('' if veto else '_rescue')+'.csv'),index=False,encoding='utf-8-sig')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',type=Path)
    ap.add_argument('--veto',action='store_true')
    args=ap.parse_args()
    audit(args.images,args.veto)
