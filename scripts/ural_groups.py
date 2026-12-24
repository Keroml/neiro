"""Locate heat and batch from whitespace, independently of the sheet edge."""
import numpy as np
import cv2
import re
from collections import defaultdict


def confirmed(candidates,reads):
    support=defaultdict(list)
    for raw,_,score in candidates:
        if score>=.70 and re.fullmatch(r'[ZV][0-9]{10,11}',raw):
            number=f'{raw[:6]}-{raw[6:10]}-{raw[10:]}'
            support[number].append(score)
    winners=[n for n,s in support.items() if len(s)>=2 and max(s)>=.80]
    if len(winners)!=1:
        return '',0.
    number=winners[0]
    for _,_,score,other in reads:
        if other and score>=.8 and other!=number and other.split('-')[::2]==number.split('-')[::2]:
            return '',0.
    return number,min(support[number])


def groups(crop,shear=.22,gap=16):
    row=crop[:69]
    h,w=row.shape
    row=cv2.warpAffine(row,np.float32([[1,shear,-shear*36],[0,1,0]]),(w,h))
    band=np.maximum(row.astype(float)-65,0)
    y=int(np.argmax(np.convolve(band.sum(axis=1),np.ones(42),'valid')))+21
    profile=band[y-21:y+21].sum(axis=0)
    points=np.flatnonzero(profile>max(90,.13*np.percentile(profile,97)))
    if len(points)<60:
        return
    spans=np.split(points,np.flatnonzero(np.diff(points)>gap)+1)
    spans=[(s[0],s[-1]+1) for s in spans if len(s)>=6]
    if len(spans)<3:
        return
    (a,b),(c,d),(e,f)=spans[-3:]
    pitch=(b-a)/5.8
    if not (15<pitch<49 and 2.85<(d-c)/pitch<4.7 and
            1.15<(c-b)/pitch<3.6 and 1.2<(e-d)/pitch<5 and .28<(f-e)/pitch<2.6):
        return
    n=2 if f-e>pitch*1.25 else 1
    cells=[]
    for lo,hi,count in [(a,b,6),(c,d,4),(e,f,n)]:
        step=(hi-lo+.2*pitch)/count
        for x in (lo+hi-1)/2+(np.arange(count)-(count-1)/2)*step:
            cell=cv2.getRectSubPix(row,(round(pitch),round(pitch*1.95)),(float(x),float(y)))
            resized=cv2.resize(cell,(16,24),interpolation=cv2.INTER_AREA).astype('float32')
            cells.append(np.clip(resized/max(60,np.percentile(resized,98)),0,1))
    return np.array(cells,dtype='float32')
