"""Paired Ural line OCR with and without removing the leading production codes."""
import os
import json
import cv2
import pandas as pd
from ural_cells import segment, manifest, OUT
import ural_lines as lines


def load():
    os.environ['FLAGS_use_mkldnn']='0'
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK']='True'
    from paddleocr import TextRecognition
    return TextRecognition(model_name='en_PP-OCRv5_mobile_rec',device='cpu',enable_mkldnn=False,cpu_threads=2)


def read(model,crop):
    reads=[]
    for name,line in lines.variants(crop):
        rec=list(model.predict(cv2.cvtColor(line,cv2.COLOR_GRAY2BGR)))[0]
        text=rec['rec_text']
        reads.append([name,text,float(rec['rec_score']),lines.parse(text)])
    return reads


def unique(reads):
    hits={p for _,_,s,p in reads if p and s>=.8}
    return next(iter(hits)) if len(hits)==1 else ''


def confirmed_suffix(reads, extra):
    candidate=lines.consensus(extra)
    if candidate and sum(p==candidate and s>=.8 for _,_,s,p in reads+extra)>=3:
        return candidate
    return ''


def check():
    model=load()
    df=pd.read_csv(OUT/'fusion'/'probe.csv',keep_default_na=False).set_index('file')
    rows=[]
    for i,r in manifest().query("part=='val'").iterrows():
        path=OUT/'rows'/f'{i}.png'
        short=segment(lines.read_gray(path),suffix=True) if path.exists() else None
        reads=read(model,short) if short is not None else []
        prev=df.loc[r.file]
        rows.append(dict(file=r.file,truth=r.number,cnn=prev.old,paddle=prev.paddle,
                         short=unique(reads),vote=lines.consensus(reads),reads=json.dumps(reads,ensure_ascii=False)))
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'fusion'/'suffix.csv',index=False,encoding='utf-8-sig')
    for key in ['short','vote']:
        for pred in [data[key],data.cnn.where(data.cnn!='',data.paddle).where((data.cnn!='')|(data.paddle!=''),data[key])]:
            print(key,sum(lines.tc.c.is_correct(t,p) for t,p in zip(data.truth,pred)),sum(pred!=''))


if __name__=='__main__':
    check()
