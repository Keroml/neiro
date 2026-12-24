"""Одностраничный интерфейс. Запуск: streamlit run app.py"""
import cv2
import streamlit as st
import sys
from pathlib import Path

import ocr_core as core

from interface import heading

heading("Номер стального листа", "Загрузите фото в JPEG или PNG. Сверьте номер со снимком и скопируйте его.", 1)

@st.cache_resource(show_spinner="Подготовка моделей…")
def get_reader():
    scripts = str(Path(__file__).resolve().parent / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from dual_cnn import DualReader
    from site_hybrid import Hybrid
    return Hybrid(DualReader())


file = st.file_uploader("Фото маркировки", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
if file is None:
    st.caption("Для точного чтения снимите строку целиком, без бликов и обрезанных цифр.")
    st.stop()

img = core.decode_image(file.getvalue())
if img is None:
    st.error(core.OPEN_ERROR)
    st.stop()

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("**Исходное фото**")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=file.name, width="stretch")

with right:
    st.markdown("**Результат проверки**")
    try:
        with st.spinner("Распознавание..."):
            res = get_reader().recognize_bytes(file.getvalue())
    except Exception as e:
        st.error(f"Ошибка обработки изображения: {e}")
        st.stop()

    if not res.found:
        st.warning(core.NOT_RECOGNIZED)
        if res.variant == "conflict":
            st.caption("Модели разных поставщиков выдали номера. Нужна ручная проверка.")
        if res.preview is not None:
            st.image(res.preview, caption="Возможная область маркировки после выравнивания",
                     width="stretch", clamp=True)
            st.caption("Проверьте, видны ли начало плавки и последние цифры листа. "
                       "Если край строки обрезан, нужен другой снимок.")
        st.caption(f"Время: {res.seconds:.1f} с. Введите номер вручную или переснимите кадр.")
    else:
        st.code(res.number, language=None)
        st.caption(f"{res.vendor} · {res.seconds:.1f} с")
        if res.vendor == "Уральская Сталь":
            st.warning("Сверьте с фото четыре цифры партии между дефисами. Их точность пока неизвестна.")
        elif res.vendor == "Северсталь":
            st.warning("Проверьте номер вручную. Для этого поставщика нет контрольных фотографий.")
        else:
            st.caption("Перед копированием сверьте номер с фото.")
        if res.preview is not None:
            with st.expander("Как программа увидела кадр"):
                st.image(res.preview, width="stretch", clamp=True)
