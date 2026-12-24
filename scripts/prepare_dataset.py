"""Таблица эталонов из имён файлов + стратифицированное разбиение (random_state=42).

Запуск:  python scripts/prepare_dataset.py --images D:\\photos --out data
Если имя файла не содержит полного номера (риск 4 из ТЗ), файл попадает в
data/manual_todo.csv; заполненные вручную эталоны кладутся в data/manual_labels.csv
(колонки: file,number[,readable]) и подхватываются при следующем запуске.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_core import PATTERNS  # те же шаблоны, что и в приложении

# ---- ОТРЕГУЛИРУЙТЕ ПОД ВАШИ ИМЕНА ФАЙЛОВ ---------------------------------
VENDOR_HINTS = {  # подстрока в имени/папке (в нижнем регистре) -> поставщик
    "ммк": "ММК", "mmk": "ММК", "mmc": "ММК",
    "север": "Северсталь", "sever": "Северсталь",
    "урал": "Уральская Сталь", "ural": "Уральская Сталь",
}
DASHES = str.maketrans({c: "-" for c in "‐‑‒–—―−"})
# ------------------------------------------------------------------------
LOOSE = re.compile(r"(?<![A-Za-z0-9-])[A-Za-z]?\d{3,6}(?:-\d{1,5}){1,2}(?![A-Za-z0-9-])")


# Формат имён: "Труба №00001 Плавка №2023-Z00001 Лист №01.jpg"
# Поставщик определяется по длине числа после "Лист №":
#   1-3 цифры -> Уральская Сталь (в имени есть плавка и лист, партии нет -> номер неполный)
#   9 цифр    -> ММК        191201002 -> 19120-1002
#   6 цифр    -> Северсталь 452225    -> 4522-25   (ПРЕДПОЛОЖЕНИЕ, проверьте)
NAME_RE = re.compile(r"ТРУБА\s*№\s*(\d+)\s+ПЛАВКА\s*№\s*(?:\d{4}-)?(\S+)\s+ЛИСТ\s*№\s*(\d+)")


def parse_name(path: Path):
    m = NAME_RE.search(path.stem.translate(DASHES).upper())
    if m:
        _, plavka, lst = m.groups()
        if len(lst) == 9:
            return "ММК", f"{lst[:5]}-{lst[5:]}"
        if len(lst) == 6:
            return "Северсталь", f"{lst[:4]}-{lst[4:]}"
        if 1 <= len(lst) <= 3:
            return "Уральская Сталь", f"{plavka}-?-{lst}"   # '?' = партию надо вписать вручную
    return parse_name_generic(path)


def parse_name_generic(path: Path):
    stem = path.stem.translate(DASHES).upper()
    hint = next((v for k, v in VENDOR_HINTS.items()
                 if k in (path.stem + str(path.parent)).lower()), None)
    for m in LOOSE.finditer(stem):
        for vendor, rx in PATTERNS:
            if rx.fullmatch(m.group(0)):
                return hint or vendor, m.group(0)
    return hint, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--out", default="data", type=Path)
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)

    files = sorted(p for p in a.images.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg"))
    rows = []
    for p in files:
        vendor, number = parse_name(p)
        rows.append({"file": str(p.relative_to(a.images)), "vendor": vendor or "", "number": number})
    df = pd.DataFrame(rows)

    manual = a.out / "manual_labels.csv"
    df["readable"] = ""
    if manual.exists():
        m = pd.read_csv(manual, dtype=str).fillna("")
        for _, r in m.iterrows():
            idx = df.index[df.file == r["file"]]
            if len(idx):
                if r.get("number") and "?" not in r["number"]:
                    df.loc[idx, "number"] = r["number"].strip().upper()
                if r.get("readable", "") != "":
                    df.loc[idx, "readable"] = int(r["readable"])
    # поставщик по эталону, если его не удалось взять из имени
    for i, r in df[df.vendor == ""].iterrows():
        for v, rx in PATTERNS:
            if r.number and rx.fullmatch(r.number):
                df.loc[i, "vendor"] = v
                break

    todo = df[(df.number == "") | (df.vendor == "")]
    n_partial = int(df.number.str.contains("?", regex=False).sum())
    todo.to_csv(a.out / "manual_todo.csv", index=False, encoding="utf-8-sig")
    ok = df[(df.number != "") & (df.vendor != "")]
    ok.to_csv(a.out / "labels.csv", index=False, encoding="utf-8-sig")

    train, test = train_test_split(ok, test_size=a.test_size, stratify=ok.vendor, random_state=42)
    train.to_csv(a.out / "train.csv", index=False, encoding="utf-8-sig")
    test.to_csv(a.out / "test.csv", index=False, encoding="utf-8-sig")

    t = test[test.number.str.contains("?", regex=False)]
    t[["file", "number"]].assign(readable="").to_csv(a.out / "manual_ural_template.csv", index=False, encoding="utf-8-sig")
    print(f"Файлов: {len(df)}; поставщик определён: {len(ok)}; без поставщика: {len(todo)}")
    if len(todo):
        print("Примеры файлов, имена которых не разобрались:")
        for f in todo.file.head(5):
            print("   ", repr(f))
    print(f"Неполных эталонов (нужна партия вручную): {n_partial}; из них в test: {len(t)}")
    print(ok.vendor.value_counts().to_string())
    print(f"train={len(train)}  test={len(test)}")


if __name__ == "__main__":
    main()
