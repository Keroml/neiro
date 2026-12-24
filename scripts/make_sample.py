"""Собирает выборку фото для просмотра: sample/ММК и sample/Остальные (12 + 20 файлов) + sample.zip.
python scripts/make_sample.py --images "C:\\Users\\username\\Desktop\\нейронки\\1"
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, type=Path)
ap.add_argument("--csv", default="data/labels.csv")
a = ap.parse_args()

df = pd.read_csv(a.csv, dtype=str)
out = Path("sample")
shutil.rmtree(out, ignore_errors=True)
for vendor, folder, n in (("ММК", "MMK", 12), ("Уральская Сталь", "Ostalnye", 20)):
    part = df[df.vendor == vendor].sample(n, random_state=7)
    (out / folder).mkdir(parents=True)
    for f in part.file:
        shutil.copy(a.images / f, out / folder / Path(f).name)
shutil.make_archive("sample", "zip", out)
print("Готово: sample.zip  (", sum(1 for _ in out.rglob('*.jpg')), "файлов )")
