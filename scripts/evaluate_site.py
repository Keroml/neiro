"""Evaluate the automatic site reader. Run from the project root."""
import argparse
import csv
from pathlib import Path
import time

from site_hybrid import Hybrid, dual_cnn, core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--csv', type=Path, default=Path('data/test.csv'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.csv.open(encoding='utf-8-sig') as source:
        rows = list(csv.DictReader(source))
    assert len({r['file'] for r in rows}) == len(rows)
    reader = Hybrid(dual_cnn.DualReader())
    with args.out.open('x', encoding='utf-8-sig', newline='') as dest:
        writer = csv.writer(dest)
        writer.writerow(['file','vendor','truth','pred','method','status','seconds'])
        for i, row in enumerate(rows, 1):
            start = time.perf_counter()
            result = reader.recognize_bytes((args.images / row['file']).read_bytes())
            elapsed = time.perf_counter() - start
            status = 'reject'
            if result.found:
                status = 'correct' if core.is_correct(row['number'], result.number) else 'wrong'
            writer.writerow([row['file'],row['vendor'],row['number'],result.number,
                             result.variant,status,round(elapsed,4)])
            dest.flush()
            if i % 25 == 0:
                print(i, '/', len(rows), flush=True)


if __name__ == '__main__':
    main()
