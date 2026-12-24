"""Multi-template rotation search followed by affine registration."""
import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
import train_chars as tc

OUT = Path('data/cnn_mmk')
SPLIT = Path('data/chars_v1/split.csv')


def read_gray(path):
    gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
    if gray is None:
        raise ValueError(f'Cannot decode {path}')
    return gray


def split():
    df = pd.read_csv(SPLIT)
    fit, val = (df[df.part == p] for p in ('fit', 'val'))
    if len(val) != 100 or set(fit.number) & set(val.number) or not df.file.is_unique:
        raise ValueError('Unexpected group split')
    if '19230-1002' in set(val.number):
        raise ValueError('Template belongs to validation')
    return df


def references():
    refs = [(tc.reference(), 226, 112)]
    for i in (0, 6, 10, 12, 16):
        src = tc.enhance(read_gray(OUT / f's{i}.png'))
        refs.append((cv2.resize(src, (226, 112)), 226, 112))
    return refs


class Locator:
    def __init__(self):
        self.refs = references()
        self.original = tc.templates()
        self.bank = [(ref,cv2.resize(ref,(round(w/5),round(h/5)),interpolation=cv2.INTER_AREA))
                     for ref,w,h in self.refs]

    def locate(self, gray):
        gray = tc.c.mask_overlay(gray)
        angle = tc.c.estimate_text_angle(gray) or 0
        im = tc.enhance(gray)
        small = cv2.resize(im,None,fx=.2,fy=.2,interpolation=cv2.INTER_AREA)
        h,w = small.shape
        best = (0., np.zeros_like(self.refs[0][0]))
        for stage,offsets in enumerate(([0,90],[-4,4,86,94],range(8,178,6))):
            candidates = []
            for offset in offsets:
                m = cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle+offset,1)
                m[:,2] += [(300-w)/2,(300-h)/2]
                view = cv2.warpAffine(small,m,(300,300))
                for flip in (False,True):
                    work = cv2.flip(view,-1) if flip else view
                    for k,(_,tpl) in enumerate(self.bank):
                        corr = cv2.matchTemplate(work,tpl,cv2.TM_CCOEFF_NORMED)
                        _,v,_,(x,y) = cv2.minMaxLoc(corr)
                        if v < .27:
                            continue
                        mat = m.copy()
                        if flip:
                            mat = -mat
                            mat[:,2] += 299
                        mat[:,2] -= [x,y]
                        mat[:,2] += .5 - mat[:,:2] @ np.array([.4,.4])
                        mat[:,:2] /= 5
                        mat *= np.array([[226/tpl.shape[1]],[112/tpl.shape[0]]])
                        mat[:,2] -= .5
                        candidates.append((v,k,mat))
            for _,k,mat in sorted(candidates,key=lambda x:-x[0])[:6]:
                patch = cv2.warpAffine(im,mat,(226,112))
                score,crop = tc.refine(patch,self.refs[k][0])
                if score > best[0]:
                    best = (score,crop)
                if score >= .70:
                    break
            if stage == 0 and best[0] < .60:
                _, legacy = tc.locate(gray,self.original)
                alt = tc.refine(legacy,self.refs[0][0])
                if alt[0] > best[0]:
                    best = alt
            if best[0] >= .48:
                break
        return best

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',required=True,type=Path)
    parser.add_argument('--preview',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    loc = Locator()
    df = split()
    if args.preview:
        df = df[df.part=='fit'].head(40)
    patches, times, scores = [], [], []
    for i,f in enumerate(df.file):
        start = time.perf_counter()
        score,patch = loc.locate(read_gray(args.images/f))
        times.append(time.perf_counter()-start)
        scores.append(score)
        patches.append(patch)
        if (i+1)%50 == 0:
            print(i+1, np.mean(np.array(scores)>=.48), np.mean(times),flush=True)
    df = df.assign(new_score=scores,seconds=times)
    print(df.groupby('part').new_score.describe(), np.mean(times))
    old = np.load(SPLIT.parent/'crops.npy',mmap_mode='r')
    ref = tc.reference()
    before = np.array([tc.refine(x,ref)[0] for x in old[:len(df)]])
    print(pd.crosstab(before>=.48,df.new_score>=.48))
    strips = []
    for i in range(40):
        line = np.hstack(tc.cells(patches[i]))
        strip = np.pad(np.uint8(255*line),((2,2),(50,4)))
        cv2.putText(strip,f'{scores[i]:.2f}',(1,24),0,.5,255)
        strips.append(strip)
    cv2.imwrite(str(OUT/'preview.png'),np.vstack([np.hstack(strips[i:i+4]) for i in range(0,40,4)]))
    if not args.preview:
        df.assign(old_score=before).to_csv(OUT/'locations.csv',index=False,encoding='utf-8-sig')
        np.save(OUT/'crops.npy',patches)


if __name__ == '__main__':
    main()
