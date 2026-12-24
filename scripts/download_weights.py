"""Однократная загрузка весов EasyOCR в ./models (нужен интернет).
После этого система работает полностью офлайн."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import easyocr
from ocr_core import MODELS_DIR, REQUIRED_WEIGHTS

MODELS_DIR.mkdir(exist_ok=True)
easyocr.Reader(["en"], gpu=False, model_storage_directory=str(MODELS_DIR),
               download_enabled=True, verbose=True)
for w in REQUIRED_WEIGHTS:
    p = MODELS_DIR / w
    print(("OK   " if p.exists() else "НЕТ  ") + str(p))
