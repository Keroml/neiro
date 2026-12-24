"""Оценка: Exact Match по поставщикам, время, ошибки.

python scripts/evaluate.py --images "C:\\...\\1" --per-vendor 40
python scripts/evaluate.py --images "C:\\...\\1" --csv data/test.csv --out data/results_test.csv

ММК: сравнивается полный номер (19280-1002).
Уральская Сталь: в именах файлов нет партии, поэтому сверяются плавка и лист (Z30674-?-5).
Необязательно: --readable файл.csv (колонки filename, readability) и --only readable.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as c


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Снимает BOM, пробелы по краям; невалидные имена -> безопасные."""
    df = df.copy()
    df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--csv", default="data/test.csv")
    ap.add_argument("--out", default="data/results.csv")
    ap.add_argument("--engine", default=c.ENGINE, choices=["paddle", "easyocr"])
    ap.add_argument("--per-vendor", type=int, default=0, help="взять N кадров каждого поставщика (0 = все)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cpu-threads", type=int, help="PaddleOCR CPU threads")
    ap.add_argument("--readable", default="")
    ap.add_argument("--only", default="", help="readable | partial | unreadable")
    a = ap.parse_args()
    if a.cpu_threads is not None and (a.cpu_threads < 1 or a.engine != "paddle"):
        ap.error("--cpu-threads requires PaddleOCR and a positive integer")

    df = _clean_columns(pd.read_csv(a.csv, dtype={"number": str}))
    print(f"Колонки: {list(df.columns)}; строк: {len(df)}")

    # обязательные колонки
    for need in ("file", "vendor", "number"):
        if need not in df.columns:
            print(f"ОШИБКА: в {a.csv} нет колонки '{need}'. Есть: {list(df.columns)}")
            return

    if a.readable:
        r = _clean_columns(pd.read_csv(a.readable)).rename(columns={"filename": "file"})
        if not {"file", "readability"} <= set(r.columns):
            ap.error("Expected filename and readability")
        df = df.drop(columns=["readability"], errors="ignore").merge(
            r[["file", "readability"]], on="file", how="left", validate="many_to_one")
    if a.only:
        if "readability" not in df and "readable" in df:
            print("Внимание! readable мог быть заполнен автоматически.")
            df["readability"] = df.readable.map({1: "readable", 0: "unreadable"})
        if "readability" not in df:
            ap.error("Нет разметки читаемости")
        df = df[df.readability == a.only]
    if df.empty:
        ap.error("Нет кадров для оценки")

    if a.per_vendor:
        parts = []
        for _, g in df.groupby("vendor", sort=False):
            n = min(a.per_vendor, len(g))
            parts.append(g.sample(n=n, random_state=42))
        df = pd.concat(parts, ignore_index=True)
    if a.limit:
        df = df.head(a.limit)

    print(f"К оценке: {len(df)}")
    reader = c.load_reader(a.engine, cpu_threads=a.cpu_threads)

    rows = []
    # КЛЮЧЕВОЙ ФИКС: to_dict("records") вместо itertuples() —
    # не падает, если в именах колонок BOM/пробелы/нестандартные символы.
    for i, row in enumerate(df.to_dict("records"), 1):
        file = str(row.get("file", "")).strip()
        vendor = str(row.get("vendor", "")).strip()
        truth = str(row.get("number", "")).strip()

        path = a.images / file
        if not path.exists():
            print(f"{i}/{len(df)} ФАЙЛ НЕ НАЙДЕН: {file}", flush=True)
            rows.append({"file": file, "vendor": vendor, "truth": truth,
                         "pred": "", "correct": 0, "conf": 0.0,
                         "angle": 0.0, "variant": "", "seconds": 0.0})
            continue

        start = time.perf_counter()
        img = c.decode_image(path.read_bytes())
        if img is None:
            res = c.Result()
        else:
            try:
                res = c.recognize(img, reader)
            except Exception as e:
                print(f"{i}/{len(df)} ОШИБКА OCR: {e}", flush=True)
                res = c.Result()

        res.seconds = time.perf_counter() - start
        ok = c.is_correct(truth, res.number)
        rows.append({"file": file, "vendor": vendor, "truth": truth,
                     "pred": res.number or "", "correct": int(ok),
                     "conf": round(float(res.confidence), 3),
                     "angle": float(res.angle), "variant": res.variant,
                     "seconds": round(float(res.seconds), 2)})
        print(f"{i}/{len(df)} {'OK ' if ok else '-- '}{res.number} "
              f"(эталон {truth}) {res.seconds:.1f} с", flush=True)

    out = pd.DataFrame(rows)
    full = ~out.truth.str.contains("?", regex=False)
    out["criterion"] = full.map({True: "Exact Match", False: "плавка и лист"})
    out["edits"] = [c._lev(t, p) if "?" not in t else None for t, p in zip(out.truth, out.pred)]
    out.to_csv(a.out, index=False, encoding="utf-8-sig")

    print("\n=== РЕЗУЛЬТАТ ===")
    print(f"Движок: {a.engine}; кадров: {len(out)}")
    if len(out):
        g = out.groupby(["vendor", "criterion"]).agg(
            N=("correct", "size"),
            score=("correct", "mean"),
            пусто=("pred", lambda s: (s == "").mean()),
        )
        print(g.to_string(float_format=lambda x: f"{x:.3f}"))
        for vendor, group in out[full].groupby("vendor"):
            print(f"{vendor} CER (включая отказы): {group.edits.sum()/group.truth.str.len().sum():.2%}")
        print(f"Не распознано: {(out['pred'] == '').mean():.1%}; "
              f"ошибочно: {((out['pred'] != '') & (out['correct'] == 0)).mean():.1%}")
        print(f"Время: среднее {out['seconds'].mean():.2f} с, "
              f"максимум {out['seconds'].max():.2f} с (цель <= 10 с)")

        # первые ошибки для отладки
        wrong = out[out["correct"] == 0].head(10)
        if len(wrong):
            print("\n=== Первые ошибки (до 10) ===")
            for _, r in wrong.iterrows():
                print(f"  {r['file']}")
                print(f"    truth={r['truth']!r}  pred={r['pred']!r}  conf={r['conf']}")


if __name__ == "__main__":
    main()
