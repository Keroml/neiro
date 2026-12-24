"""Ядро системы: предобработка -> OCR (PaddleOCR или EasyOCR) -> нормализация -> номер листа.

Модуль не зависит от Streamlit: его используют и приложение (app.py), и скрипты оценки.
Идеи, проверенные в открытом учебном проекте VlasovaLisa/product-marking: движок PaddleOCR,
маска штампа камеры, расширение (dilation) светлых точек. Остальное - собственная реализация.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ----------------------------------------------------------------- параметры
ROOT = Path(__file__).resolve().parent
# В переносимой сборке веса моделей лежат рядом с кодом.
if (ROOT / "paddle_models" / "official_models").is_dir():
    model_cache = ROOT / "paddle_models"
    # На Windows нативный загрузчик Paddle не читает пути с кириллицей.
    if os.name == "nt" and not str(model_cache).isascii():
        import tempfile
        import shutil
        # Жизненный цикл копии совпадает с временем работы приложения.
        _cache_owner = tempfile.TemporaryDirectory(prefix="marking_ocr_")
        model_cache = Path(_cache_owner.name)
        if not str(model_cache).isascii():
            raise RuntimeError("Распакуйте проект в каталог без кириллицы, например C:/OCR.")
        shutil.copytree(ROOT / "paddle_models" / "official_models", model_cache / "official_models")
    os.environ["PADDLE_PDX_CACHE_HOME"] = str(model_cache)
ENGINE = "paddle"            # "paddle" (по умолчанию) или "easyocr"
MIN_CONF = 0.25              # минимальная уверенность OCR для кандидата
CLOSE_KERNEL = 3             # ядро Closing (вариант B)
DILATE_KERNEL = 3            # ядро расширения точек (вариант D)
TEXT_POLARITY = "light"      # светлый точечный текст на тёмном металле
ANGLES = (0, 180, 90, 270)   # запасные углы после выровненного по тексту кадра
MAX_SECONDS = 10.0           # после этого времени новые повороты не пробуем
MMK_PREFIX = "19"            # по train: 100% номеров ММК начинаются с 19; None = выключить
LEXICON_PATH = ROOT / "data" / "lexicon.json"   # словарь голов/хвостов ММК, строится на TRAIN
OCR_KW: dict = {}            # доп. параметры readtext (только EasyOCR)
VARIANTS = {"paddle": ("D",), "easyocr": ("A", "B")}   # какие варианты изображения читаем
EASY_ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
MODELS_DIR = ROOT / "models"                    # веса EasyOCR
REQUIRED_WEIGHTS = ("craft_mlt_25k.pth", "english_g2.pth")

# Шаблоны номеров (fullmatch). Длины групп подтверждены данными проекта:
# плавка Z/V + 5 цифр, партия 4 цифры, лист 1-2 цифры; раскат ММК 5 цифр, лист 4 цифры.
PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("Уральская Сталь", re.compile(r"[ZV]\d{5}-\d{4}-\d{1,2}")),   # Z31397-3402-4
    ("ММК",             re.compile(r"\d{5}-\d{4}")),               # 19080-1001
    ("Северсталь",      re.compile(r"\d{4}-\d{1,2}")),             # 4522-25
]

NOT_RECOGNIZED = "Маркировка не распознана"
OPEN_ERROR = "Не удалось открыть изображение"

# ------------------------------------------------------------------ символы
_DASH_TABLE = {ord(c): "-" for c in "‐‑‒–—―−﹘﹣－_~"}
# PaddleOCR (ru) выдаёт кириллицу: приводим похожие буквы к латинским
_TRANSLIT = str.maketrans({"А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
                           "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "У": "Y",
                           "З": "3", "Ч": "4", "Б": "6"})
# буквы, которые в цифровой позиции на самом деле цифры
_TO_DIGIT = str.maketrans("OQDILSBGZ", "000115862")
_URAL_HEAD = {"2": "Z", "U": "V", "Y": "V"}          # первая буква плавки Урала: Z или V
_DG = "0-9OQDILSBGZ"
_DATE_RE = re.compile(r"^\d{1,4}[-./]\d{1,2}[-./]\d{1,4}$")
_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")
_YEAR_TOKEN = re.compile(r"^20\d{2}-")
_LOOSE_TOKEN = re.compile(r"(?<![A-Z0-9-])[A-Z0-9]+(?:-[A-Z0-9]+){1,2}(?![A-Z0-9-])")
_NODASH_MMK = re.compile(r"(?<![A-Z0-9-])[0-9OI]{9}(?![A-Z0-9-])")   # "192801002" -> 19280-1002


def _digits(s: str) -> str:
    return s.translate(_TO_DIGIT)


# Номера, у которых группы разделены пробелом (точечная печать): шаблон -> сборка номера
_SPACED = [
    (re.compile(rf"(?<![A-Z0-9])([ZVU2Y][{_DG}]{{5}})[\s-]+([{_DG}]{{4}})[\s-]+([{_DG}]{{1,2}})(?![A-Z0-9])"),
     lambda g: f"{_URAL_HEAD.get(g[0][0], g[0][0])}{_digits(g[0][1:])}-{_digits(g[1])}-{_digits(g[2])}"),
    (re.compile(rf"(?<![A-Z0-9])([{_DG}]{{5}})[\s-]+([{_DG}]{{4}})(?![A-Z0-9])"),
     lambda g: f"{_digits(g[0])}-{_digits(g[1])}"),
]


@dataclass
class Result:
    number: Optional[str] = None
    vendor: Optional[str] = None
    confidence: float = 0.0
    angle: float = 0.0
    variant: str = ""
    seconds: float = 0.0
    preview: Optional[np.ndarray] = None     # кадр, на котором найден номер (для интерфейса)

    @property
    def found(self) -> bool:
        return self.number is not None


# ------------------------------------------------------------ предобработка
def to_gray(img_bgr: np.ndarray) -> np.ndarray:
    return img_bgr if img_bgr.ndim == 2 else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def mask_overlay(gray: np.ndarray) -> np.ndarray:
    """Гасит штамп камеры (имя и время) в левом верхнем углу, чтобы OCR не читал его."""
    s = gray.shape[1] / 1280.0
    out = gray.copy()
    out[: int(60 * s), : int(260 * s)] = 0
    return out


def close_dots(gray: np.ndarray, kernel: int = CLOSE_KERNEL, dilate_iter: int = 0,
               polarity: str = TEXT_POLARITY) -> np.ndarray:
    """Вариант B: морфологическое замыкание смыкает точечный шрифт в линии."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    work = gray if polarity == "light" else cv2.bitwise_not(gray)
    out = cv2.morphologyEx(work, cv2.MORPH_CLOSE, k)
    if dilate_iter > 0:
        out = cv2.dilate(out, k, iterations=dilate_iter)
    return out if polarity == "light" else cv2.bitwise_not(out)


def dilate_dots(gray: np.ndarray, kernel: int = DILATE_KERNEL) -> np.ndarray:
    """Вариант D: расширение светлых точек (Dilation) - соседние точки сливаются в штрихи."""
    return cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)))


def make_variants(img_bgr: np.ndarray, names=("A", "B"), **kw) -> List[Tuple[str, np.ndarray]]:
    gray = to_gray(img_bgr)
    makers = {"A": lambda: gray,
              "B": lambda: close_dots(gray, **kw),
              "D": lambda: dilate_dots(gray)}
    return [(n, makers[n]()) for n in names]


def rotate(img: np.ndarray, angle: int) -> np.ndarray:
    code = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_CLOCKWISE}.get(angle)
    return img if code is None else cv2.rotate(img, code)


def estimate_text_angle(gray: np.ndarray) -> Optional[float]:
    """Угол строк текста в градусах (0 = горизонтально). Светлая точечная надпись:
    top-hat выделяет мелкие светлые детали, dilation склеивает точки в строки,
    направление длинных вытянутых компонент даёт угол. None - надпись не найдена."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = (th > max(35, np.percentile(th, 99.0))).astype(np.uint8) * 255
    m[:60, :260] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):                              # крупные блики - не текст
        if st[i, cv2.CC_STAT_AREA] > 400:
            m[lab == i] = 0
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cand = []
    for c in cnts:
        if cv2.contourArea(c) < 150:
            continue
        _, (w, h), a = cv2.minAreaRect(c)
        if max(w, h) / max(1.0, min(w, h)) < 2.5:
            continue
        a = a if w >= h else a + 90
        cand.append((max(w, h), (a + 90) % 180 - 90))
    if not cand:
        return None
    cand = sorted(cand, reverse=True)[:6]
    sn = sum(L * np.sin(np.deg2rad(2 * a)) for L, a in cand)
    cs = sum(L * np.cos(np.deg2rad(2 * a)) for L, a in cand)
    return float(np.rad2deg(np.arctan2(sn, cs)) / 2)


def rotate_any(img: np.ndarray, deg: float) -> np.ndarray:
    """Поворот на произвольный угол (против часовой), холст расширяется."""
    if abs(deg % 90) < 1e-6:
        return rotate(img, int(round(deg)) % 360)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), deg, 1.0)
    cs, sn = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(np.ceil(h * sn + w * cs)), int(np.ceil(h * cs + w * sn))
    M[0, 2] += (nw - w) / 2
    M[1, 2] += (nh - h) / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=0)


def candidate_rotations(img_bgr: np.ndarray) -> List[float]:
    """Сначала выровненный по тексту кадр (и его переворот на 180), затем запасные углы."""
    a = estimate_text_angle(mask_overlay(to_gray(img_bgr)))
    rots = ([a, a + 180] if a is not None else []) + list(ANGLES)
    out: List[float] = []
    for r in rots:
        if all(abs(((r - o + 180) % 360) - 180) > 10 for o in out):
            out.append(r)
    return out


# ------------------------------------------------------------- постобработка
def clean(text: str) -> str:
    """Верхний регистр, любые тире -> '-', кириллица-двойники -> латиница."""
    return text.upper().translate(_DASH_TABLE).translate(_TRANSLIT)


def normalize(text: str) -> str:
    """Без пробелов, только цифры, заглавные латинские буквы и '-'."""
    t = re.sub(r"\s+", "", clean(text))
    t = "".join(c for c in t if c.isascii() and (c.isalnum() or c == "-"))
    return re.sub(r"-{2,}", "-", t).strip("-")


def is_datetime_like(text: str) -> bool:
    t = text.strip().translate(_DASH_TABLE)
    return bool(_DATE_RE.match(t) or _TIME_RE.match(t)
                or re.match(r"^\d{2}-\d{2}-\d{4}$|^\d{4}-\d{2}-\d{2}$", normalize(t)))


def fix_digits(token: str) -> str:
    """O->0, I->1, B->8, S->5 ... только в цифровых позициях. У номера Урала первая
    буква плавки - Z или V (2->Z, U/Y->V)."""
    parts = token.split("-")
    if not 2 <= len(parts) <= 3:
        return token
    fixed = []
    for i, p in enumerate(parts):
        if i == 0 and len(parts) == 3 and p:
            fixed.append(_URAL_HEAD.get(p[0], p[0]) + _digits(p[1:]))
        else:
            fixed.append(_digits(p))
    return "-".join(fixed)


def match_vendor(token: str) -> Optional[Tuple[str, str]]:
    for vendor, rx in PATTERNS:
        if rx.fullmatch(token):
            return vendor, token
    return None


# ---- словарь допустимых значений ММК (строится на train: scripts/build_lexicon.py)
_LEX = {"loaded": False, "heads": [], "tails": []}


def reload_lexicon(path: Optional[Path] = None) -> None:
    p = Path(path) if path else LEXICON_PATH
    _LEX.update(loaded=True, heads=[], tails=[])
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        _LEX.update(heads=d.get("mmk_heads", []), tails=d.get("mmk_tails", []))


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _snap(value: str, vocab: List[str]) -> str:
    """Если значение не из словаря - заменяем ближайшим при единственном кандидате на расстоянии 1."""
    if not vocab or value in vocab:
        return value
    near = [v for v in vocab if _lev(v, value) == 1]
    return near[0] if len(near) == 1 else value


def fix_mmk(num: str) -> str:
    if not _LEX["loaded"]:
        reload_lexicon()
    head, tail = num.split("-")
    if MMK_PREFIX and not head.startswith(MMK_PREFIX) and (head[0] == MMK_PREFIX[0] or head[1] == MMK_PREFIX[1]):
        head = MMK_PREFIX + head[2:]               # 9->7, 9->5 и т.п.
    return f"{_snap(head, _LEX['heads'])}-{_snap(tail, _LEX['tails'])}"


def _candidates(raw: str) -> List[str]:
    words = raw.split()
    cands = [normalize(raw)] + [normalize(w) for w in words]
    cands += [normalize(words[i] + words[i + 1]) for i in range(len(words) - 1)]
    return [c for c in dict.fromkeys(cands) if c]


# Conservative production parser. The MMK prefix is specific to this dataset.
_STRICT = (
    re.compile(r"([ZV][0-9]{5})[ -]?([0-9]{4})[ -]?([0-9]{1,2})"),
    re.compile(r"([0-9]{5})[ -]?([0-9]{4})"),
    re.compile(r"([0-9]{4})-([0-9]{1,2})"),
)


def extract_numbers(items: List[Tuple[str, float]]) -> List[Tuple[str, str, float, int]]:
    """One complete OCR line per candidate. Never change digits or join unrelated boxes."""
    found = {}
    for order, (raw, conf) in enumerate(items):
        if not MIN_CONF <= conf <= 1:
            continue
        line = re.sub(r"\s*-\s*", "-", raw.upper().translate(_DASH_TABLE).strip())
        line = " ".join(line.split())
        for pattern in _STRICT:
            m = pattern.fullmatch(line)
            if not m:
                continue
            number = "-".join(m.groups())
            vendor, _ = match_vendor(number)
            if _YEAR_TOKEN.match(number):
                continue
            if vendor == "ММК" and MMK_PREFIX and not number.startswith(MMK_PREFIX):
                continue
            if number not in found or conf > found[number][2]:
                found[number] = (number, vendor, conf, order)
    return sorted(found.values(), key=lambda row: (-row[2], row[3]))


def extract_numbers_legacy(items: List[Tuple[str, float]]) -> List[Tuple[str, str, float, int]]:
    """items: [(текст, уверенность)] в порядке OCR. Возвращает [(номер, поставщик, уверенность, порядок)]
    по убыванию уверенности (при равенстве - первый по порядку)."""
    pool: List[Tuple[str, float, int]] = []
    for i, (txt, conf) in enumerate(items):
        if is_datetime_like(txt):
            continue
        pool.append((txt, conf, i))
        if i + 1 < len(items) and not is_datetime_like(items[i + 1][0]):
            pool.append((txt + " " + items[i + 1][0], min(conf, items[i + 1][1]), i))
    for i in range(len(items) - 2):                  # три соседних блока (Z30674 | 1287 | 5)
        trio = items[i:i + 3]
        if not any(is_datetime_like(t) for t, _ in trio):
            pool.append((" ".join(t for t, _ in trio), min(cf for _, cf in trio), i))

    found = {}

    def add(tok: str, conf: float, order: int):
        if _YEAR_TOKEN.match(tok) or conf < MIN_CONF:
            return
        hit = match_vendor(tok)
        if not hit:
            return
        num = fix_mmk(hit[1]) if hit[0] == "ММК" else hit[1]
        if num not in found or conf > found[num][1]:
            found[num] = (hit[0], conf, order)

    for txt, conf, order in pool:
        up = re.sub(r"[^A-Z0-9\s-]", " ", clean(txt))
        for rx, build in _SPACED:
            for m in rx.finditer(up):
                add(build(m.groups()), conf, order)
        for cand in _candidates(txt):
            for m in _LOOSE_TOKEN.finditer(cand):
                add(fix_digits(m.group(0)), conf, order)
            for m in _NODASH_MMK.finditer(cand):
                d = m.group(0).translate(str.maketrans("OI", "01"))
                add(f"{d[:5]}-{d[5:]}", conf, order)
    out = [(n, v, c, o) for n, (v, c, o) in found.items()]
    out.sort(key=lambda r: (-r[2], r[3]))
    return out


# --------------------------------------------------------------------- OCR
class PaddleEngine:
    """Приводит PaddleOCR 3.x к формату readtext() -> [(полигон, текст, уверенность)]."""
    name = "paddle"

    def __init__(self, predictor):
        self.predictor = predictor

    def readtext(self, image: np.ndarray, **kwargs):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        results = self.predictor.predict(image)
        if not results:
            return []
        page = results[0]
        return [(np.asarray(p).tolist(), t, float(s))
                for p, t, s in zip(page["rec_polys"], page["rec_texts"], page["rec_scores"])]


def load_reader(engine: str = ENGINE, *, cpu_threads: Optional[int] = None):
    """Создаёт OCR-движок один раз. PaddleOCR при первом запуске скачивает модели (~90 МБ,
    папка ~/.paddlex), далее работает офлайн. EasyOCR берёт веса из ./models."""
    if engine == "paddle":
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        from paddleocr import PaddleOCR
        kw = dict(
            device="cpu",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        if cpu_threads is not None:
            if cpu_threads < 1:
                raise ValueError("cpu_threads must be positive")
            kw["cpu_threads"] = cpu_threads
        try:    # oneDNN (mkldnn) в PaddlePaddle 3.x на Windows падает с NotImplementedError - отключаем
            return PaddleEngine(PaddleOCR(enable_mkldnn=False, **kw))
        except TypeError:
            return PaddleEngine(PaddleOCR(**kw))
    import easyocr
    missing = [w for w in REQUIRED_WEIGHTS if not (MODELS_DIR / w).exists()]
    if missing:
        raise FileNotFoundError(f"В папке {MODELS_DIR} нет весов EasyOCR: {', '.join(missing)}. "
                                "Выполните: python scripts/download_weights.py")
    return easyocr.Reader(["en"], gpu=False, model_storage_directory=str(MODELS_DIR),
                          user_network_directory=str(MODELS_DIR / "user_network"),
                          download_enabled=False, verbose=False)


def engine_name(reader) -> str:
    return getattr(reader, "name", "easyocr")


def read_items(reader, img: np.ndarray, **kw) -> List[Tuple[str, float]]:
    if engine_name(reader) == "paddle":
        res = reader.readtext(img)
    else:
        res = reader.readtext(img, allowlist=EASY_ALLOWLIST, detail=1, paragraph=False,
                              decoder="greedy", **{**OCR_KW, **kw})
    return [(text, float(conf)) for _, text, conf in res]


def recognize(img_bgr: np.ndarray, reader, angles=None, ocr_kw=None, variants=None, *, deadline=None, **prep_kw) -> Result:
    """Полный цикл. Сначала кадр, выровненный по тексту; если номера нет - переворот 180° и 0/180/90/270."""
    t0 = time.perf_counter()
    limit = min(t0 + MAX_SECONDS, deadline) if deadline is not None else t0 + MAX_SECONDS
    names = variants or VARIANTS[engine_name(reader)]
    base = mask_overlay(to_gray(img_bgr))
    if angles is None:
        angles = candidate_rotations(img_bgr)
    for angle in angles:
        if time.perf_counter() >= limit:
            break
        best = None
        rotated = rotate_any(base, angle)
        for name, var in make_variants(rotated, names, **prep_kw):
            if time.perf_counter() >= limit:
                break
            for num, vendor, conf, _ in extract_numbers(read_items(reader, var, **(ocr_kw or {}))):
                if best is None or conf > best.confidence:
                    best = Result(num, vendor, conf, round(float(angle), 1), name, 0.0, var)
                break
        if best:
            best.seconds = time.perf_counter() - t0
            return best
    return Result(seconds=time.perf_counter() - t0)


def is_correct(reference: str, predicted: Optional[str]) -> bool:
    """Exact Match. Если у эталона партия не известна (Z32224-?-22), сверяются плавка и лист."""
    if not predicted:
        return False
    if "?" not in reference:
        return predicted == reference
    ref, pred = reference.split("-"), predicted.split("-")
    return len(pred) == 3 and pred[0] == ref[0] and pred[2] == ref[2]


def decode_image(data: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
