"""Recreate manual font references exclusively from the saved training partition."""
import argparse
from pathlib import Path
import cv2
from mmk_locator import OUT, read_gray, split, tc

# Centres of a 500 x 240 window on the training frame after rotation.
BOXES = [(0,726,662,False),(10,762,670,False),(12,950,603,True),
         (16,631,655,False),(6,367,504,False)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    df = split()
    for i,x,y,flip in BOXES:
        if df.part[i] != 'fit':
            raise ValueError('Template must come from fit')
        gray = tc.c.mask_overlay(read_gray(args.images/df.file[i]))
        rotated = tc.c.rotate_any(gray,tc.c.estimate_text_angle(gray) or 0)
        crop = cv2.getRectSubPix(rotated,(500,240),(x+(-175 if flip else 175),y))
        if flip:
            crop = cv2.flip(crop,-1)
        path = OUT/f's{i}.png'
        if path.exists() and not (read_gray(path)==crop).all():
            raise ValueError(f'Template changed: {path}')
        if not path.exists():
            cv2.imencode('.png',crop)[1].tofile(str(path))
    df[df.part=='val'].to_csv(OUT/'validation.csv',index=False,encoding='utf-8-sig')


if __name__ == '__main__':
    main()
