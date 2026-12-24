"""Словарь допустимых значений ММК - СТРОГО по train.csv (тест не используется).
python scripts/build_lexicon.py   ->   data/lexicon.json
Голова = первая группа (19010, 19280 ...), хвост = вторая группа (1001, 2000 ...).
Значения, встретившиеся реже 2 раз, в словарь не попадают (защита от ошибок разметки)."""
import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
d = pd.read_csv(root / "data" / "train.csv", dtype=str)
m = d[(d.vendor == "ММК") & ~d.number.str.contains("?", regex=False)]
heads = m.number.str.split("-").str[0].value_counts()
tails = m.number.str.split("-").str[1].value_counts()
lex = {"mmk_heads": sorted(heads[heads >= 2].index), "mmk_tails": sorted(tails[tails >= 2].index),
       "built_from": "data/train.csv", "frames": int(len(m))}
(root / "data" / "lexicon.json").write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Кадров ММК в train: {len(m)}; голов: {len(lex['mmk_heads'])}; хвостов: {len(lex['mmk_tails'])}")
print("хвосты:", lex["mmk_tails"])
