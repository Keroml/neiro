"""Подбор параметров на TRAIN (не на test!): какие варианты изображения и повороты лучше.
python scripts/tune.py --images "C:\\...\\1" --per-vendor 20
~5-15 минут. Лучшую конфигурацию впишите в VARIANTS в ocr_core.py."""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as c

CONFIGS = {
    "D: расширение 3x3 (базовая)": {"variants": ("D",)},
    "A: просто серое": {"variants": ("A",)},
    "B: замыкание 3x3": {"variants": ("B",)},
    "D без выравнивания (0/90/180/270)": {"variants": ("D",), "angles": (0, 180, 90, 270)},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--csv", default="data/train.csv")
    ap.add_argument("--engine", default=c.ENGINE, choices=["paddle", "easyocr"])
    ap.add_argument("--per-vendor", type=int, default=20)
    a = ap.parse_args()
    df = pd.read_csv(a.csv, dtype={"number": str})
    df = df.groupby("vendor", group_keys=False).apply(lambda g: g.sample(min(a.per_vendor, len(g)), random_state=42))
    reader = c.load_reader(a.engine)
    imgs = [(r.vendor, r.number, c.decode_image((a.images / r.file).read_bytes())) for r in df.itertuples()]
    rows = []
    for name, kw in CONFIGS.items():
        hits = {"ММК": 0, "Уральская Сталь": 0}
        cnt = {"ММК": 0, "Уральская Сталь": 0}
        t0 = time.perf_counter()
        for vendor, truth, img in imgs:
            res = c.recognize(img, reader, **kw)
            hits[vendor] += c.is_correct(truth, res.number)
            cnt[vendor] += 1
        dt = (time.perf_counter() - t0) / len(imgs)
        rows.append({"настройка": name,
                     "ММК %": round(100 * hits["ММК"] / max(1, cnt["ММК"]), 1),
                     "Урал (плавка+лист) %": round(100 * hits["Уральская Сталь"] / max(1, cnt["Уральская Сталь"]), 1),
                     "сек/кадр": round(dt, 1)})
        print(rows[-1], flush=True)
    print("\n" + pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
