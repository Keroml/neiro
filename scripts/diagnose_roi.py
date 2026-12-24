"""Manual ROI experiment on the same six training images; not an automatic OCR benchmark."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as c

# Hand-selected geometry from the six supplied 1280x720 photos.
# Tube identifiers locate these diagnostic samples only; no digits from the
# filename or reference are fed to OCR or to the candidate parser.
ROIS = {
    '31797': (638, 286, -43, 560, 265),
    '19108': (995, 320, -97, 570, 285),
    '30735': (500, 285, -38, 490, 260),
    '35895': (440, 220, 63, 660, 230),
    '41857': (560, 345, 65, 600, 230),
    '41389': (738, 145, 66, 510, 205),
}


def crop_roi(gray, spec):
    if gray.shape != (720, 1280):
        raise ValueError(f'Expected 1280x720 for manual ROI, got {gray.shape[::-1]}')
    x, y, angle, w, h = spec
    m = cv2.getRotationMatrix2D((x, y), angle, 1.0)
    m[0, 2] += w / 2 - x
    m[1, 2] += h / 2 - y
    crop = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderValue=int(np.median(gray)))
    valid = cv2.warpAffine(np.full(gray.shape, 255, np.uint8), m, (w, h),
                           flags=cv2.INTER_NEAREST)
    return crop, valid


def variants(crop, valid):
    yield 'gray', crop
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    yield 'clahe', clahe.apply(crop)
    t = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    safe = cv2.erode(valid, np.ones((17, 17), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    t[safe == 0] = 0
    values = t[safe > 0]
    scale = max(20.0, float(np.percentile(values, 99.5))) if values.size else 255.0
    t = np.clip(t.astype(np.float32) * 255 / scale, 0, 255).astype(np.uint8)
    yield 'tophat', t
    yield 'tophat_dilate', cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))


def tube_id(filename):
    m = re.search(r'№\s*(\d+)', Path(filename).name)
    return m.group(1) if m else ''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', required=True, type=Path)
    p.add_argument('--csv', default='data/train.csv', type=Path)
    p.add_argument('--out', default='data/diagnostics_roi.csv', type=Path)
    p.add_argument('--previews', default='data/roi_previews', type=Path)
    p.add_argument('--engine', choices=['paddle','easyocr'], default=c.ENGINE)
    a = p.parse_args()
    df = pd.read_csv(a.csv, dtype=str, encoding='utf-8-sig').fillna('')
    df.columns = [x.strip().lstrip('\ufeff') for x in df.columns]
    if not {'file','vendor','number'} <= set(df.columns):
        p.error('CSV requires file, vendor, number')
    df['tube_id'] = df.file.map(tube_id)
    df = df[df.tube_id.isin(ROIS)]
    if set(df.tube_id) != set(ROIS) or df.tube_id.duplicated().any():
        p.error('Expected exactly one row for each of the six tube IDs in the training CSV')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.previews.mkdir(parents=True, exist_ok=True)
    reader = c.load_reader(a.engine)
    rows = []
    for r in df.to_dict('records'):
        ident = r['tube_id']
        path = a.images / r['file']
        t0 = time.perf_counter()
        try:
            img = c.decode_image(path.read_bytes())
            if img is None:
                raise ValueError('image decode failed')
            crop, valid = crop_roi(c.mask_overlay(c.to_gray(img)), ROIS[ident])
        except Exception as exc:
            rows.append(dict(file=r['file'], vendor=r['vendor'], truth=r['number'],status='image_error',error=str(exc)))
            print(f'{ident}: {exc}', flush=True)
            continue
        roi_seconds = time.perf_counter()-t0
        it = iter(variants(crop, valid))
        while True:
            t0 = time.perf_counter()
            try:
                name, var = next(it)
            except StopIteration:
                break
            # Enlarge only the cropped area and provide a small neutral margin.
            var = cv2.resize(var, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            var = cv2.copyMakeBorder(var, 12, 12, 12, 12, cv2.BORDER_CONSTANT,
                                     value=int(np.median(var)))
            items, hits, error = [], [], ''
            try:
                items = c.read_items(reader, var)
                hits = c.extract_numbers(items)
                status = 'candidate' if hits else ('no_candidate' if items else 'no_ocr_text')
            except Exception as exc:
                status, error = 'ocr_error', str(exc)
            seconds = time.perf_counter()-t0+roi_seconds
            pred = hits[0][0] if hits else ''
            rows.append(dict(file=r['file'],vendor=r['vendor'],truth=r['number'],angle=ROIS[ident][2],
                variant=name,pred=pred,correct=int(c.is_correct(r['number'],pred)),status=status,
                seconds=round(seconds,3),raw_ocr=json.dumps(items,ensure_ascii=False),
                candidates=json.dumps(hits,ensure_ascii=False),error=error))
            cv2.imencode('.png',var)[1].tofile(str(a.previews / f'{ident}_{name}.png'))
            print(f'{ident} {name}: {pred or "-"} | {status} | {seconds:.2f}s | {items}',flush=True)
        pd.DataFrame(rows).to_csv(a.out,index=False,encoding='utf-8-sig')
    out = pd.DataFrame(rows)
    out.to_csv(a.out,index=False,encoding='utf-8-sig')
    if 'correct' in out:
        print('\nManual ROI experiment (not end-to-end accuracy):')
        print(out.groupby(['vendor','variant']).agg(N=('correct','size'),accuracy=('correct','mean'),seconds=('seconds','mean')).to_string())
    print(f'CSV: {a.out}; previews: {a.previews}')


if __name__ == '__main__':
    main()
