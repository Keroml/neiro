"""Automatic Ural cell extraction without filenames, truth or sheet length."""
import numpy as np
import cv2
import pandas as pd
from ural_data import OUT, manifest

ALPHABET='0123456789ZV'
PITCH,END=np.meshgrid(np.arange(16.,38.,.25),np.arange(5,66,2))
PITCH,END=PITCH.ravel(),END.ravel()


def segment(crop, shear=.19, *, suffix=False):
    if crop is None or crop.shape[1]<255:
        return None
    h,w=crop.shape
    # Counteract slant of the printed dot columns.
    row=cv2.warpAffine(crop,np.float32([[1,shear,-7-37*(shear-.19)],[0,1,0]]),(w,69))
    y=np.convolve(np.maximum(row.astype(float)-65,0).sum(axis=1),np.ones(42),'valid').argmax()+21
    signal=np.maximum(row[max(0,y-23):y+24].astype('float32')-55,0).sum(axis=0)
    signal=np.minimum(signal/max(100,np.percentile(signal,95)),1.)
    integral=np.r_[0,np.cumsum(signal)]
    centers=w-END[:,None]+PITCH[:,None]*(np.arange(-1,16)-15)
    def energy(left,right):
        a,b=[np.clip(np.rint(centers+v*PITCH[:,None]),0,w).astype(int) for v in (left,right)]
        return (integral[b]-integral[a])/((right-left)*PITCH[:,None])
    ink=energy(-.42,.42)
    edge=energy(.42,.58)
    printed=[1,2,3,4,5,6,9,10,11,12,16]
    space=[0,7,8,13,14]
    score=(np.minimum(ink[:,printed],.26).mean(axis=1)
           -.85*ink[:,space].mean(axis=1)-.24*edge[:,:16].mean(axis=1))
    # Penalize aligning to the tens digit while another glyph remains to its right.
    right=np.minimum(w,np.rint(centers[:,-1]+.55*PITCH).astype(int))
    score-=.45*np.maximum(0,(integral[-1]-integral[right])/PITCH-.04)
    score[centers[:,1]<0]=-1
    k=int(score.argmax())
    if score[k]<.075:
        return None
    pitch=PITCH[k]
    if suffix:
        start=max(0,round(centers[k,1]-.7*pitch))
        return crop[:68,start:]
    # Sheet is right aligned. Detect the tens cell by ink relative to the row.
    two=ink[k,15] > max(.055,.32*np.median(ink[k,printed]))
    ids=printed[:-1]+([15,16] if two else [16])
    cells=[]
    for col in ids:
        cell=cv2.getRectSubPix(row,(round(pitch),round(pitch*1.95)),(float(centers[k,col]),float(y)))
        resized=cv2.resize(cell,(16,24),interpolation=cv2.INTER_AREA).astype('float32')
        cells.append(np.clip(resized/max(60,np.percentile(resized,98)),0,1))
    return np.array(cells,dtype='float32'),score[k]


def dataset(clean=False):
    df=manifest()
    dest=OUT/'clean' if clean else OUT
    dest.mkdir(exist_ok=True,parents=True)
    x,labels,records=[],[],[]
    for i,r in df[df.part=='fit'].iterrows():
        path=OUT/'rows'/f'{i}.png'
        if not path.exists():
            continue
        result=segment(cv2.imread(str(path),0))
        if result is None:
            continue
        cells,score=result
        if score<.105:
            continue
        heat,_,sheet=r.number.split('-')
        # Batch positions 6:10 always excluded. Sheet supervised only if length agrees.
        matched=len(cells)==10+len(sheet)
        if clean and (not matched or score<.16):
            continue
        x.extend(cells[:6])
        labels.extend(heat)
        if matched:
            x.extend(cells[10:])
            labels.extend(sheet)
        records.append(dict(file=r.file,truth=r.number,score=score,sheet_used=matched))
    a=np.stack(x)
    y=np.array([ALPHABET.index(ch) for ch in labels])
    print('rows, sheets, counts',len(records),sum(r['sheet_used'] for r in records),np.bincount(y))
    pd.DataFrame(records).to_csv(dest/'fit.csv',index=False,encoding='utf-8-sig')
    np.savez(dest/'cells.npz',x=a,y=y)
    panel=np.zeros((12*36,30+32*24),np.uint8)
    for k,ch in enumerate(ALPHABET):
        cv2.putText(panel,ch,(0,36*k+24),0,.8,255)
        for j,cell in enumerate(a[y==k][:32]):
            panel[k*36:k*36+36,30+j*24:54+j*24]=cv2.resize(np.uint8(cell*255),(24,36))
    cv2.imwrite(str(dest/'classes.png'),panel)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean',action='store_true')
    dataset(parser.parse_args().clean)
