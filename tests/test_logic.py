"""Тесты логики без OCR-движков (поддельные reader/predictor). Запуск: pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as c

c.reload_lexicon(Path("nonexistent.json"))      # тесты не зависят от data/lexicon.json


def test_normalize():
    assert c.normalize(" 19080 – 1001 ") == "19080-1001"
    assert c.normalize("z31397—3402-4") == "Z31397-3402-4"
    assert c.normalize("45 22 -- 25.") == "4522-25"
    assert c.normalize("ВОВ") == "BOB"                      # кириллица -> латиница


def test_fix_digits():
    assert c.fix_digits("1908O-IOO1") == "19080-1001"
    assert c.fix_digits("Z3I397-34O2-4") == "Z31397-3402-4"
    assert c.fix_digits("230674-1287-5") == "Z30674-1287-5"   # Z прочитана как 2
    assert c.fix_digits("U30674-1287-5") == "V30674-1287-5"
    assert c.fix_digits("1S2B0-1OO2") == "15280-1002"


def test_vendors():
    assert c.match_vendor("19080-1001")[0] == "ММК"
    assert c.match_vendor("4522-25")[0] == "Северсталь"
    assert c.match_vendor("Z31397-3402-4")[0] == "Уральская Сталь"
    assert c.match_vendor("19080-100") is None            # обрезан - не угадываем
    assert c.match_vendor("Z31397-3402") is None


def test_legacy_extract_basic_and_noise():
    items = [("29-11-2026", 0.99), ("12:34:56", 0.9), ("19 O80-IOO1", 0.7), ("XYZ", 0.5)]
    assert [x[0] for x in c.extract_numbers_legacy(items)] == ["19080-1001"]


def test_pick_max_conf_then_first():
    items = [("4522-25", 0.5), ("19080-1001", 0.9), ("4523-26", 0.9)]
    assert c.extract_numbers(items)[0][0] == "19080-1001"


def test_legacy_split_boxes_joined():
    assert c.extract_numbers_legacy([("Z31397-3402", 0.8), ("-4", 0.7)])[0][0] == "Z31397-3402-4"


def test_truncated_not_recognized():
    assert c.extract_numbers([("19080-10", 0.9)]) == []


def test_legacy_mmk_without_dash_and_prefix():
    assert c.extract_numbers_legacy([("19280 1002", 0.8)])[0][0] == "19280-1002"
    assert c.extract_numbers_legacy([("19280", 0.8), ("1002", 0.7)])[0][0] == "19280-1002"
    assert c.extract_numbers_legacy([("17010-2000", 0.9)])[0][0] == "19010-2000"
    assert c.extract_numbers_legacy([("15230-2000", 0.9)])[0][0] == "19230-2000"


def test_legacy_ural_spaced():
    assert c.extract_numbers_legacy([("Z30674", 0.8), ("1287", 0.7), ("5", 0.9)])[0][0] == "Z30674-1287-5"
    assert c.extract_numbers_legacy([("52-M2 Z3O674 1287 27", 0.8)])[0][0] == "Z30674-1287-27"
    assert c.extract_numbers_legacy([("230674 1287 5", 0.8)])[0][0] == "Z30674-1287-5"


def test_sizes_and_plavka_ignored():
    items = [("MMK 10G2FBYU", 0.9), ("2023 B303506", 0.9), ("1200X3134X12040", 0.9),
             ("2023-B306000 100", 0.9), ("21:01:37", 0.9)]
    assert c.extract_numbers(items) == []


def test_lexicon_snap(tmp_path):
    p = tmp_path / "lex.json"
    p.write_text('{"mmk_heads": ["19010", "19020"], "mmk_tails": ["1001", "2000"]}', encoding="utf-8")
    c.reload_lexicon(p)
    try:
        assert c.fix_mmk("19021-2000") == "19020-2000"          # голова на расстоянии 1
        assert c.fix_mmk("19020-2010") == "19020-2000"          # хвост на расстоянии 1
        assert c.fix_mmk("19099-2000") == "19099-2000"          # далеко - не трогаем
    finally:
        c.reload_lexicon(Path("nonexistent.json"))


class Fake:
    """Видит текст, только если маркер (яркий пиксель) лежит вверху, правее штампа камеры."""
    def __init__(self, text): self.text = text
    def readtext(self, img, **kw):
        return [([], self.text, 0.9)] if img[0, 99] == 255 else []


def test_rotation_180():
    img = np.zeros((200, 400, 3), np.uint8)
    img[-1, 300] = 255                       # после поворота на 180 окажется в (0, 99)
    res = c.recognize(img, Fake("19080-1001"), variants=("A",))
    assert res.number == "19080-1001" and res.angle == 180


def test_not_found_all_angles():
    assert not c.recognize(np.zeros((200, 400, 3), np.uint8), Fake("19080-1001"), variants=("A",)).found


def test_closing_and_dilation():
    g = np.zeros((20, 20), np.uint8)
    g[8:13, 3:6] = 255
    g[8:13, 8:11] = 255
    assert c.close_dots(g, kernel=5)[10, 6] == 255 and c.close_dots(g, kernel=5)[10, 7] == 255
    assert c.close_dots(g, kernel=1)[10, 6] == 0
    assert c.dilate_dots(g, 3)[10, 6] == 255


def test_rotate_any():
    img = np.zeros((20, 40, 3), np.uint8)
    img[-1, -1] = 255
    assert c.rotate_any(img, 180)[0, 0, 0] == 255
    assert c.rotate_any(img, 30).shape[0] > 20


def test_decode_bad():
    assert c.decode_image(b"not an image") is None
    assert c.decode_image(b"") is None


def test_paddle_adapter():
    class P:
        def predict(self, img):
            assert img.ndim == 3
            return [{"rec_polys": [[[0, 0], [1, 0], [1, 1], [0, 1]]], "rec_texts": ["19280 1002"],
                     "rec_scores": [0.91]}]
    eng = c.PaddleEngine(P())
    items = c.read_items(eng, np.zeros((10, 10), np.uint8))
    assert items == [("19280 1002", 0.91)]
    assert c.recognize(np.zeros((30, 60, 3), np.uint8), eng, angles=(0,)).number == "19280-1002"


def test_strict_lines():
    for raw, expected in [('Z32251277416', 'Z32251-2774-16'), ('V31397 3402 4', 'V31397-3402-4'),
                          ('192801002', '19280-1002'), ('19280 - 1002', '19280-1002')]:
        assert c.extract_numbers([(raw, .9)])[0][0] == expected
    for raw in ['171L0-1011', '047134*121', '41129 2448 26', '17010-2000', 'Z31397-3402']:
        assert not c.extract_numbers([(raw, .9)])
    assert not c.extract_numbers([('19280', .9), ('1002', .9)])


def test_ccw_and_overlay():
    img = np.zeros((720, 1280), np.uint8)
    img[3, 5] = img[-4, -6] = 255
    for angle in (90, -90, 270):
        assert np.array_equal(c.rotate_any(img, angle), np.rot90(img, angle // 90))

    class Capture:
        def readtext(self, frame, **kw):
            assert frame[3, 5] == 255 and frame[-4, -6] == 0
            return [([], "19280-1002", .9)]
    assert c.recognize(img, Capture(), angles=[180], variants=["A"]).found
