"""Sequential CNN then PaddleOCR. No metadata is passed to the reader."""
import time
from threading import Lock
import dual_cnn
import ural_lines  # Также используется в batch_verify через site_hybrid.
import cv2
import numpy as np
import ural_suffix
from ural_review import decision
from ural_groups import confirmed
from check_groups import alternatives
from ural_cells import segment
from mmk_locator import tc

core=tc.c


class Hybrid:
    def __init__(self,dual):
        self.dual=dual
        self.lock=Lock()
        self.line=None
        self.page=None

    def recognize_bytes(self,data):
        gray=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE) if data else None
        if gray is None:
            raise ValueError(core.OPEN_ERROR)
        return self.recognize(gray)

    def recognize(self,gray,extended=False):
        start=time.perf_counter()
        with self.lock:
            result,item,cnn=self.dual.inspect_frame(gray)
            if not result.found and result.variant!='conflict':
                result=self.fallback(gray,extended,item,cnn,start+8.0)
            result.seconds=time.perf_counter()-start
            return result

    def fallback(self,gray,extended,item,cnn,deadline):
        if item:
            crop,angle=item
            if self.line is None:
                self.line=ural_suffix.load()
            reads=ural_suffix.read(self.line,crop)
            number=ural_suffix.unique(reads)
            method='line'
            short=segment(crop,suffix=True)
            extra=[]
            if not number and short is not None:
                extra=ural_suffix.read(self.line,short) if cnn['raw'] or extended else []
                number,method=decision(cnn,reads,extra)
            if not number:
                with self.dual.lock:
                    candidate,confidence=confirmed(alternatives(self.dual.ural,crop),reads+extra)
                if candidate:
                    return core.Result(candidate,'Уральская Сталь',confidence,angle,'groups',preview=crop)
                if extended and extra:
                    number=ural_suffix.confirmed_suffix(reads,extra)
                    method='suffix'
            reads+=extra
            if number:
                return core.Result(number,'Уральская Сталь',max(s for _,_,s,p in reads if p==number),
                                   angle,method,preview=crop)
            if short is not None or any(p for _,_,_,p in reads):
                return core.Result(variant='uncertain',preview=crop)
        # Оставляем время на последний проход OCR и отображение.
        # Уже начавшийся вызов Paddle может выйти за пределы бюджета.
        if time.perf_counter() >= deadline:
            return core.Result(variant='uncertain',preview=item[0] if item else None)
        if self.page is None:
            self.page=core.load_reader(cpu_threads=2)
        result=core.recognize(gray,self.page,deadline=deadline)
        if result.vendor in ('ММК','Северсталь') and result.confidence>=.95:
            result.variant='page'
            return result
        return core.Result(variant='uncertain',preview=item[0] if item else None)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    import pandas as pd
    from mmk_locator import read_gray
    from ural_data import manifest,OUT
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images',required=True,type=Path)
    args=ap.parse_args()
    model=Hybrid(dual_cnn.DualReader())
    df=manifest()
    rows=[]
    for group in [df[df.part=='val'],pd.read_csv('data/cnn_mmk/val.csv')]:
        for r in group.sample(12,random_state=51).itertuples():
            start=time.perf_counter()
            res=model.recognize(read_gray(args.images/r.file))
            rows.append(dict(file=r.file,truth=r.number,pred=res.number or '',vendor=r.vendor,
                            method=res.variant,seconds=time.perf_counter()-start,
                            correct=int(core.is_correct(r.number,res.number))))
            print(len(rows),res.variant,res.number,flush=True)
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'fusion'/'hybrid_live.csv',index=False,encoding='utf-8-sig')
    for vendor,part in data.groupby('vendor'):
        print(vendor,part.correct.sum(),sum(part.pred!=''),part.seconds.mean(),part.seconds.max())
