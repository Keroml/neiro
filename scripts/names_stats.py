"""Статистика по именам файлов: ищем редкие группы (возможный третий поставщик).
python scripts/names_stats.py --images "C:\\Users\\username\\Desktop\\нейронки\\1"
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, type=Path)
a = ap.parse_args()

rx = re.compile(r"Труба\s*№\s*(\d+)\s+Плавка\s*№\s*(?:(\d{4})-)?(\S+)\s+Лист\s*№\s*(\d+)", re.I)
rows = []
for p in sorted(a.images.glob("*.jpg")):
    m = rx.search(p.stem)
    if m:
        t, y, pl, l = m.groups()
        rows.append(dict(file=p.name, truba=int(t), year=y or "-", plavka=pl,
                         pl_shape=re.sub(r"\d", "9", re.sub(r"[A-Za-zА-Яа-я]", "A", pl)), list_len=len(l), list_no=l))
df = pd.DataFrame(rows)
print("Файлов с разобранным именем:", len(df))
for col in ("year", "pl_shape", "list_len"):
    print(f"\n--- {col} ---")
    print(df[col].value_counts().to_string())
u = df[df.list_len <= 3].copy()
u["list_no"] = u.list_no.astype(int)
print("\n--- Уральская группа: номера листов (мин/макс) ---", u.list_no.min(), u.list_no.max())
print(u.list_no.value_counts().sort_index().to_string())
df.to_csv("data/names_stats.csv", index=False, encoding="utf-8-sig")
print("\nТаблица сохранена: data/names_stats.csv")
