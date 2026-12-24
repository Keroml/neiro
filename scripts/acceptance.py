"""Strict evaluation after blind test annotation. No OCR-derived readability."""
import argparse
from pathlib import Path
import pandas as pd
from report_site import read, validate

SUPPLIERS = {'ММК', 'Уральская Сталь', 'Северсталь'}


def score(frame, review):
    if not review.index.is_unique or not review.index.difference(frame.index).empty:
        raise ValueError('Повторы или посторонние кадры в разметке')
    if not review.readability.isin(['readable', 'partial', 'unreadable']).all():
        raise ValueError('Некорректная оценка читаемости')
    reviewed = frame.join(review[['readability','batch']])
    if len(review) != len(frame):
        raise ValueError(f'Вручную проверено {len(review)} из {len(frame)} кадров')
    rated = reviewed[reviewed.readability == 'readable'].copy()
    if rated.empty:
        raise ValueError('Нет читаемых кадров')
    need = rated.truth.str.contains('?', regex=False)
    if not rated.loc[need,'batch'].str.fullmatch('[0-9]{4}').all():
        raise ValueError('На читаемых кадрах требуется четырёхзначная партия')
    rated.loc[need,'truth'] = [t.replace('?', b) for t,b in zip(rated.loc[need,'truth'], rated.loc[need,'batch'])]
    rated['exact'] = rated.truth == rated.pred
    return rated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, default=Path('data/test_review.csv'))
    parser.add_argument('--pred', default='data/site_test_new.csv')
    args = parser.parse_args()
    ref = read('data/test.csv')
    if not ref.index.intersection(read('data/train.csv').index).empty:
        raise ValueError('Пересечение тестовых и обучающих файлов')
    frame = validate(read(args.pred), ref)
    if not args.review.exists():
        raise ValueError('Сначала выполните независимую разметку в annotate.py')
    review = pd.read_csv(args.review, dtype=str, keep_default_na=False).set_index('filename')
    rated = score(frame, review)
    print(rated.groupby('vendor').exact.agg(['sum','size','mean']))
    missing = SUPPLIERS - set(rated.vendor)
    print(f'Exact Match на доступных читаемых кадрах {rated.exact.sum()}/{len(rated)} = {rated.exact.mean():.2%}')
    if missing:
        print('Приёмка не подтверждена. Нет читаемых кадров поставщиков', sorted(missing))
    else:
        print('Критерий точности выполнен' if rated.exact.mean() >= .80 else 'Цель по качеству не достигнута')


if __name__ == '__main__':
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc))
