"""Диагностика на одном фото: найденный угол, что видит OCR и какой номер получился.
python scripts/debug_one.py --image "C:\\...\\1\\Труба №00001 Плавка №2023-Z00001 Лист №01.jpg"
Картинки (что именно подаётся в OCR) сохраняются в папку debug/."""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--engine", default=c.ENGINE, choices=["paddle", "easyocr"])
    a = ap.parse_args()
    img = c.decode_image(Path(a.image).read_bytes())
    if img is None:
        sys.exit(c.OPEN_ERROR)
    out = Path("debug")
    out.mkdir(exist_ok=True)
    reader = c.load_reader(a.engine)
    rots = c.candidate_rotations(img)
    print("Углы для проверки:", [round(r, 1) for r in rots])
    for angle in rots[:3]:
        for name, var in c.make_variants(c.rotate_any(img, angle), c.VARIANTS[c.engine_name(reader)]):
            var = c.mask_overlay(var)
            ok, buf = cv2.imencode(".png", var)
            buf.tofile(str(out / f"{name}_{angle:.0f}.png"))
            items = c.read_items(reader, var)
            print(f"\n--- вариант {name}, угол {angle:.1f}° ---")
            for t, p in items:
                print(f"   {p:.2f}  {t!r}")
            print("   номер:", c.extract_numbers(items) or "не найден")
    print("\nКартинки сохранены в debug/")


if __name__ == "__main__":
    main()
