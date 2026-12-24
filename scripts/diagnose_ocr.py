"""Run from the project root: python scripts/diagnose_ocr.py --images PATH.
Compare individual OCR passes on TRAIN; never pass truth/vendor to recognition.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', required=True, type=Path)
    p.add_argument('--csv', default='data/train.csv', type=Path)
    p.add_argument('--per-vendor', type=int, default=3)
    p.add_argument('--out', default='data/diagnostics.csv', type=Path)
    p.add_argument('--variants', nargs='+', choices=['A','B','D'], default=['A','D','B'])
    p.add_argument('--angles', nargs='+', type=int, default=[0,180])
    p.add_argument('--engine', choices=['paddle','easyocr'], default=c.ENGINE)
    a = p.parse_args()
    if a.per_vendor < 1:
        p.error('--per-vendor must be positive')
    df = pd.read_csv(a.csv, dtype=str, encoding='utf-8-sig').fillna('')
    df.columns = [x.strip().lstrip('\ufeff') for x in df.columns]
    if not {'file','vendor','number'} <= set(df.columns):
        p.error('CSV requires file, vendor, number')
    df = df[(df.file != '') & (df.vendor != '') & (df.number != '')]
    parts = [g.sample(min(a.per_vendor,len(g)),random_state=42) for _,g in df.groupby('vendor',sort=False)]
    if not parts:
        p.error('No rows to evaluate')
    df = pd.concat(parts,ignore_index=True)
    reader = c.load_reader(a.engine)
    rows = []
    a.out.parent.mkdir(parents=True,exist_ok=True)
    for i, r in enumerate(df.to_dict('records'),1):
        path = a.images / r['file']
        try:
            img = c.decode_image(path.read_bytes())
            if img is None:
                raise ValueError('image decode failed')
        except Exception as e:
            print(f'{i}/{len(df)} {path}: {e}', flush=True)
            rows.append(dict(file=r['file'],vendor=r['vendor'],truth=r['number'],status='image_error',error=str(e)))
            continue
        # Camera overlay belongs to the original frame, not the rotated frame.
        t0 = time.perf_counter()
        base = c.mask_overlay(c.to_gray(img))
        mask_seconds = time.perf_counter()-t0
        for angle in a.angles:
            for variant in a.variants:
                t0 = time.perf_counter()
                items, hits = [], []
                error = ''
                try:
                    rotated = c.rotate_any(base, float(angle))
                    var = c.make_variants(rotated, (variant,))[0][1]
                    items = c.read_items(reader,var)
                    hits = c.extract_numbers(items)
                    status = 'candidate' if hits else ('no_candidate' if items else 'no_ocr_text')
                except Exception as e:
                    status,error = 'ocr_error',str(e)
                pred = hits[0][0] if hits else ''
                sec = time.perf_counter()-t0+mask_seconds
                ok = bool(c.is_correct(r['number'],pred))
                rows.append(dict(file=r['file'],vendor=r['vendor'],truth=r['number'],angle=angle,
                    variant=variant,pred=pred,correct=int(ok),status=status,seconds=round(sec,3),
                    raw_ocr=json.dumps(items,ensure_ascii=False),candidates=json.dumps(hits,ensure_ascii=False),error=error))
                print(f'{i}/{len(df)} {r["vendor"]} {variant}/{angle}: {status}, {pred or "-"}, {sec:.2f}s',flush=True)
        pd.DataFrame(rows).to_csv(a.out,index=False,encoding='utf-8-sig')
    out = pd.DataFrame(rows)
    out.to_csv(a.out,index=False,encoding='utf-8-sig')
    valid = out[out.status.isin(['candidate','no_candidate','no_ocr_text'])]
    if len(valid):
        print('\nIndividual OCR passes (NOT end-to-end accuracy):')
        print(valid.groupby(['vendor','variant','angle']).agg(N=('correct','size'),accuracy=('correct','mean'),seconds=('seconds','mean')).to_string())
        print('\nStatus counts:')
        print(out.status.value_counts().to_string())
    else:
        print('No successful OCR passes. See error column.')
    print(f'CSV: {a.out}')


if __name__ == '__main__':
    main()
