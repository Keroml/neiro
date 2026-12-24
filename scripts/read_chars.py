"""Experimental MMK-only reader. Run from project root with one or more JPEG paths."""
import argparse
import time
from pathlib import Path
import train_chars as tc
import cv2
import numpy as np
import joblib


class CharacterReader:
    def __init__(self):
        self.model = joblib.load(tc.ROOT/'chars_v1/aligned/mlp.joblib')
        self.bank = tc.templates()
        self.ref = tc.reference()

    def recognize(self, data):
        if not data:
            return ''
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return ''
        _, crop = tc.locate(gray, self.bank)
        score, aligned = tc.refine(crop, self.ref)
        return tc.classify(self.model, aligned, score)[2]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path, nargs='+')
    args = parser.parse_args()
    reader = CharacterReader()
    for path in args.images:
        start = time.perf_counter()
        number = reader.recognize(path.read_bytes())
        print(number or tc.c.NOT_RECOGNIZED, round(time.perf_counter()-start, 3))
