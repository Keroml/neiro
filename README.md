# Система автоматического считывания маркировки металлопроката (MVP)

Учебный проект на Python и Streamlit: по фото стального листа извлекается номер
(раскат + лист) и сверяется с эталоном из имени файла.

**Метод:** OpenCV (предобработка, детекция области маркировки) + CNN-классификатор
символов + PaddleOCR-fallback. Поставщики: ММК, Уральская Сталь, Северсталь.

**Python:** 3.11. **Порт:** 8521.

## Что в репозитории

- `app.py`, `interface.py`, `main.py`, `ocr_core.py` — веб-интерфейс и ядро.
- `scripts/` — оценка, диагностика, обучение/подготовка, пакетный прогон.
- `tests/` — тесты логики (без OCR-движков).
- `data/` — веса CNN (`mmk_extended/digits.pdparams`, `ural_cnn/clean/ural.pdparams`),
  шаблоны (`cnn_mmk/s0..s16.png`, `roi_repeat/30735_gray.png`), `train.csv`, `test.csv`,
  `lexicon.json`, результаты оценки (`site_test3.csv`, `site_train.csv`).
- `docs_DEPLOYMENT.md`, `docs_USER_GUIDE.md`, `EXPERIMENTS.md` — развёртывание,
  инструкция пользователя, проверка по ТЗ.

**Не входит** (в `.gitignore`): `data/photos/` (исходные фото), `paddle_models/`
(веса PaddleOCR ~90 МБ — скачиваются при первом запуске или копируются отдельно),
`artifacts/`, `sample/`, `upload_csv/`.

## Локальный запуск

1. Установите зависимости: