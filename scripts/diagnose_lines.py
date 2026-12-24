"""Direct recognition on manually selected train lines. No automatic detection."""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as core
from scripts.diagnose_roi import tube_id

# Boxes measured on the 480 x 210 thumbnails of diagnose_roi previews.
BOXES = {
    '19108': (62, 115, 317, 151),
    '30735': (91, 101, 308, 131),
    '31797': (87, 111, 300, 142),
    '35895': (69, 42, 456, 102),
    '41389': (86, 47, 416, 106),
    '41857': (53, 78, 427, 124),
}


def treatments(gray):
    yield 'gray', gray
    hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    lo, hi = np.percentile(hat, [70, 99.5])
    norm = np.clip((hat.astype(np.float32) - lo) * 255 / max(hi - lo, 1), 0, 255).astype('uint8')
    yield 'hat', norm
    smooth = cv2.GaussianBlur(core.dilate_dots(norm), (5, 5), 1.2)
    yield 'smooth', smooth
    yield 'inverse', 255 - smooth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previews', type=Path, default=Path('data/roi_repeat'))
    parser.add_argument('--out', type=Path, default=Path('data/lines.csv'))
    args = parser.parse_args()
    train = pd.read_csv('data/train.csv')
    train['tube'] = train.file.map(tube_id)
    train = train[train.tube.isin(BOXES)].set_index('tube')
    if not train.index.is_unique or set(train.index) != set(BOXES):
        parser.error('Expected all six train images')
    os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
    os.environ['FLAGS_use_mkldnn'] = '0'
    from paddleocr import TextRecognition
    model = TextRecognition(model_name='en_PP-OCRv5_mobile_rec', device='cpu',
                            enable_mkldnn=False, cpu_threads=4)
    rows = []
    for tube, box in BOXES.items():
        path = args.previews / f'{tube}_gray.png'
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
        h, w = img.shape
        x, y, right, bottom = np.rint(
            np.array(box) * [w/480, h/210, w/480, h/210]).astype(int)
        for variant, line in treatments(img[y:bottom, x:right]):
            for stretch in (1., 1.4):
                sample = cv2.resize(line, None, fx=stretch, fy=1, interpolation=cv2.INTER_CUBIC)
                start = time.perf_counter()
                result = list(model.predict(cv2.cvtColor(sample, cv2.COLOR_GRAY2BGR)))[0]
                seconds = time.perf_counter() - start
                raw, score = result['rec_text'], float(result['rec_score'])
                hits = core.extract_numbers([(raw, score)])
                pred = hits[0][0] if hits else ''
                truth = train.loc[tube, 'number']
                rows.append(dict(tube=tube, variant=variant, stretch=stretch, raw=raw,
                                 score=score, seconds=seconds, pred=pred, truth=truth,
                                 correct=int(core.is_correct(truth, pred))))
                print(tube, variant, stretch, raw, round(score, 2), pred, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding='utf-8-sig')
    print(df.seconds.describe(), df.groupby('tube').correct.sum())


if __name__ == '__main__':
    main()
