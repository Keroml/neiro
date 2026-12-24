"""Audit an entire site run against the reference CSV and a previous OCR run."""
import argparse
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as core


def read(path):
    rows = pd.read_csv(path, keep_default_na=False).set_index('file')
    if not rows.index.is_unique:
        raise ValueError(f'Duplicate filenames in {path}')
    return rows


def validate(result, ref):
    if not result.index.sort_values().equals(ref.index.sort_values()):
        raise ValueError('Missing or extra images')
    expected = ref.loc[result.index]
    if not result.truth.equals(expected.number) or not result.vendor.equals(expected.vendor):
        raise ValueError('Ground truth differs')
    result = result.copy()
    status = ['correct' if core.is_correct(t, p) else 'wrong' if p else 'reject'
              for t, p in zip(result.truth, result.pred)]
    if 'status' in result and result.status.tolist() != status:
        raise ValueError('Inconsistent status')
    result['status'] = status
    return result


def summarize(rows, label):
    n = len(rows)
    hits = (rows.status == 'correct').sum()
    wrong = (rows.status == 'wrong').sum()
    answers = hits + wrong
    times = rows.seconds
    stats = dict(group=label, n=n, correct=hits, wrong=wrong, rejected=n-answers,
                 correct_pct=100*hits/n, precision_pct=100*hits/answers if answers else None,
                 avg_s=times.mean(), p95_s=times.quantile(.95), max_s=times.max(),
                 over_10=(times > 10).sum())
    if not rows.truth.str.contains('?', regex=False).any():
        edits = sum(core._lev(t, p) for t, p in zip(rows.truth, rows.pred))
        stats['cer_pct'] = 100*edits/rows.truth.str.len().sum()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('--csv', default='data/test.csv')
    parser.add_argument('--baseline')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    ref = read(args.csv)
    run = validate(read(args.result), ref)
    train = read('data/train.csv')
    stats = [summarize(run, 'Все по доступным полям')]
    for vendor, rows in run.groupby('vendor'):
        stats.append(summarize(rows, vendor))
        known = train[train.vendor == vendor].number
        for seen, subset in rows.groupby(rows.truth.isin(known)):
            stats.append(summarize(subset, vendor + (' повтор' if seen else ' новый эталон')))
    for method, rows in run.groupby('method'):
        stats.append(summarize(rows, method))
    if args.baseline:
        old = read(args.baseline)
        old = validate(old, ref.loc[old.index])
        paired = run.loc[old.index]
        for tag, rows in [('Раньше', old), ('Сейчас', paired)]:
            stats.append(summarize(rows, tag))
            for vendor, sub in rows.groupby('vendor'):
                stats.append(summarize(sub, tag + ' ' + vendor))
        print(pd.crosstab(old.status, paired.status, rownames=['old'], colnames=['site']))
    report = pd.DataFrame(stats).round(3)
    print(report.to_string(index=False))
    if args.out:
        report.to_csv(args.out, index=False, mode='x', encoding='utf-8-sig')


if __name__ == '__main__':
    main()
