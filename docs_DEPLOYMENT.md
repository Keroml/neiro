# Руководство по развёртыванию (Windows, CPU)

## Требования
Windows 10/11, Python 3.10–3.12 (проверено на 3.11), ОЗУ от 4 ГБ (лучше 8), ~3 ГБ на диске.
Для локального запуска поместите веса PaddleOCR в paddle_models. Интернет нужен для установки пакетов. Если весов нет, он потребуется и при первом запуске (PaddleOCR скачивает модели ~90 МБ в `C:\Users\<вы>\.paddlex`); дальше система работает офлайн.

## Установка
В папке проекта, в терминале PyCharm (команды по одной):
```
py -3.11 -m venv .venv_paddle
.venv_paddle\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
В PyCharm подключите интерпретатор `.venv_paddle\Scripts\python.exe` (Settings → Python Interpreter → Add → Existing).

Проверка:
```
python -c "import paddleocr, cv2, streamlit; print('всё установлено')"
pytest -q
```

## Подготовка данных
```
python scripts/prepare_dataset.py --images "C:\путь\к\фото" --out data
python scripts/build_lexicon.py
```
`build_lexicon.py` строит словарь допустимых значений ММК **только по train**.

## Оценка сайта

Из корня проекта в активной среде выполните

```
python scripts/evaluate_site.py --images "C:\путь\к\фото" --out data/site_new.csv
```

По умолчанию используется data/test.csv. Укажите новое имя выходного файла для каждого прогона. Для Уральской Стали correct означает совпадение только плавки и листа.

## Отдельные эксперименты без CNN
```
python scripts/tune.py --images "C:\путь\к\фото" --per-vendor 20          # на train, выбор настройки
python scripts/evaluate.py --images "C:\путь\к\фото" --per-vendor 40      # быстрая оценка на test
python scripts/evaluate.py --images "C:\путь\к\фото" --csv data/test.csv --out data/results_test.csv   # итог
python scripts/debug_one.py --image "C:\путь\к\фото\файл.jpg"             # разбор одного кадра
```
Параметры подбираются на `train.csv`; итоговый прогон на `test.csv` делается один раз.

## Запуск приложения
```
streamlit run app.py --server.address=127.0.0.1 --server.port=8521
```
Откроется `http://127.0.0.1:8521`. Первая загрузка модели занимает до минуты.

## Воспроизводимость
Версии зафиксированы в `requirements.txt` (paddleocr 3.7.0, paddlepaddle 3.3.1). В исходном проекте модели PaddleOCR лежат в `.paddlex` домашнего каталога; для переноса на другой ПК скопируйте эту папку. Для работы сайта также нужны обе модели CNN `data/mmk_extended/digits.pdparams` и `data/ural_cnn/clean/ural.pdparams`, шаблон `data/roi_repeat/30735_gray.png` и шаблоны s0, s6, s10, s12, s16 в формате PNG из data/cnn_mmk. Запускайте из корня проекта. Бюджет времени OCR может влиять на число попыток.

## Отступление от ТЗ
В ТЗ выбран EasyOCR. На этих фото он читает номер плохо (см. отчёт), поэтому сайт использует CNN и PaddleOCR; EasyOCR оставлен как запасной (`--engine easyocr`, `pip install easyocr==1.7.2`, `python scripts/download_weights.py`). Отступление нужно согласовать с заказчиком.

## Типичные проблемы
| Проблема | Решение |
|---|---|
| Долго при первом запуске | Скачиваются модели; дальше быстро |
| `No module named paddle` | Не тот интерпретатор: активируйте `.venv_paddle` |
| Время > 10 с | Закрыть другие программы; уменьшить `MAX_SECONDS` или список `ANGLES` в `ocr_core.py` |
| Порт 8521 занят | `streamlit run app.py --server.address 127.0.0.1 --server.port 8504` |
