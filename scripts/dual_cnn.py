"""Experimental two-vendor inference. Run from the project root."""
import time
from pathlib import Path
from threading import Lock
import mmk_cnn as mmk
import ural_cnn as ural
from mmk_locator import Locator, read_gray, tc
from ural_cells import ALPHABET

import pandas as pd


def choose(mmk_number,ural_number):
    if bool(mmk_number)==bool(ural_number):
        return None,None
    if mmk_number:
        return mmk_number,'ММК'
    return ural_number,'Уральская Сталь'


class DualReader:
    def __init__(self):
        self.lock=Lock()
        self.locator=Locator()
        self.mmk=mmk.load(Path('data/mmk_extended/digits.pdparams'))
        self.ural=mmk.network(len(ALPHABET))
        self.ural.set_state_dict(mmk.paddle.load(str(ural.DATA/'clean'/'ural.pdparams')))
        self.ural.eval()

    def recognize(self,gray):
        return self.inspect_frame(gray)[0]

    def inspect_frame(self,gray):
        start=time.perf_counter()
        with self.lock:
            # Streamlit reuses the weights across different script threads.
            if not mmk.paddle.in_dynamic_mode():
                mmk.paddle.disable_static()
            score,patch=self.locator.locate(gray)
            _,confidence,a=mmk.classify(self.mmk,patch,score)
            item=ural.u.locate(gray)
            b=ural.recognize_line(self.ural,item)
        number,vendor=choose(a,b['pred'])
        return tc.c.Result(number=number,vendor=vendor,seconds=time.perf_counter()-start,
                           confidence=(confidence if a else b['conf']) if number else 0.,
                           variant='conflict' if a and b['pred'] else 'cnn'),item,b


def evaluate(images):
    reader=DualReader()
    rows=[]
    df=ural.manifest()
    for data in [pd.read_csv('data/cnn_mmk/val.csv'),df[df.part=='val']]:
        for row in data.itertuples():
            start=time.perf_counter()
            result=reader.recognize(read_gray(images/row.file))
            pred=result.number or ''
            rows.append(dict(file=row.file,vendor=row.vendor,truth=row.number,pred=pred,
                             correct=int(tc.c.is_correct(row.number,pred)),
                             wrong_vendor=int(bool(pred) and row.vendor!=result.vendor),
                             conflict=int(result.variant=='conflict'),seconds=time.perf_counter()-start))
        print(len(rows),flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(ural.DATA/'letters'/'dual.csv',index=False,encoding='utf-8-sig')
    for vendor,part in table.groupby('vendor'):
        print(vendor,len(part),part.correct.sum(),sum(part.pred!=''),part.wrong_vendor.sum(),
              part.conflict.sum(),part.seconds.mean(),part.seconds.max())
    import numpy as np
    assert not reader.recognize(np.zeros((720,1280),np.uint8)).found


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True)
    evaluate(parser.parse_args().images)
