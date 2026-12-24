"""Local blind annotation of held-out test photographs. Run from the project root."""
import os
import re
import tempfile
from pathlib import Path
from threading import Lock

import cv2
import pandas as pd
import streamlit as st
from ocr_core import decode_image

ROOT = Path(__file__).resolve().parent
IMAGES = Path(os.getenv('MARKING_IMAGES', str(Path.home()/'Desktop'/'нейронки'/'1')))
CSV = Path(os.getenv('MARKING_LABELS', str(ROOT/'data/test_review.csv')))
FIELDS = ['filename','readability','batch','x1','y1','x2','y2']
OPTIONS = {'readable':'Читается целиком', 'partial':'Читается частично',
           'unreadable':'Не читается или отсутствует'}


@st.cache_resource
def lock():
    return Lock()


def labels():
    if not CSV.exists():
        return pd.DataFrame(columns=FIELDS)
    df = pd.read_csv(CSV, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    if list(df.columns)!=FIELDS or not df.filename.is_unique:
        raise ValueError('Неожиданные столбцы или повторяющиеся имена файлов в разметке')
    return df


def save(record,previous):
    with lock():
        df = labels()
        match = df.filename==record['filename']
        if df[match].to_dict('records')!=previous:
            raise ValueError('Запись уже изменена в другой вкладке. Обновите страницу.')
        df = pd.concat([df[~match],pd.DataFrame([record],columns=FIELDS)],ignore_index=True)
        with tempfile.NamedTemporaryFile(dir=CSV.parent,delete=False,suffix='.tmp') as tmp:
            path = Path(tmp.name)
        try:
            df.to_csv(path,index=False,encoding='utf-8-sig')
            path.replace(CSV)
        finally:
            path.unlink(missing_ok=True)


def main():
    st.set_page_config(page_title='Разметка листов',layout='wide')
    st.title('Проверка читаемости тестовых кадров')
    st.caption('Оцените все символы номера до просмотра ответа системы. Пропущенные кадры не засчитываются автоматически.')
    df = pd.read_csv(ROOT/'data/test.csv',dtype=str).sample(frac=1,random_state=692).reset_index(drop=True)
    records = labels()
    done = df.file.isin(records.filename)
    st.progress(float(done.mean()),text=f'Размечено {done.sum()} из {len(df)} тестовых кадров')
    if 'pos' not in st.session_state:
        st.session_state.pos = int((~done).idxmax())+1
    if 'next_pos' in st.session_state:
        st.session_state.pos = st.session_state.pop('next_pos')
    if 'notice' in st.session_state:
        st.success(st.session_state.pop('notice'))
    pos = st.sidebar.number_input('Кадр',1,len(df),key='pos')
    idx = pos-1
    row = df.iloc[idx]
    previous = records[records.filename==row.file].to_dict('records')
    old = previous[0] if previous else {}
    key = str(idx)
    def advance():
        for offset in range(1,len(df)):
            j=(idx+offset)%len(df)
            if not done.iloc[j]:
                st.session_state.next_pos=j+1
                break
        st.rerun()
    if st.sidebar.button('Пропустить без сохранения'):
        advance()
    st.sidebar.caption('Оцените видимость номера по снимку. Если часть строки за краем кадра, выберите «Читается частично».')
    image = decode_image((IMAGES/row.file).read_bytes())
    if image is None:
        st.error('Не удалось прочитать снимок')
        return
    h,w=image.shape[:2]
    region=st.sidebar.checkbox('Выделить область номера',value=bool(old.get('x1')),key='roi'+key)
    box=['']*4
    view=image.copy()
    if region:
        x1,x2=st.sidebar.slider('По горизонтали',0,w,(int(old.get('x1') or 0),int(old.get('x2') or w)),key='x'+key)
        y1,y2=st.sidebar.slider('По вертикали',0,h,(int(old.get('y1') or 0),int(old.get('y2') or h)),key='y'+key)
        box=[x1,y1,x2,y2]
        cv2.rectangle(view,(x1,y1),(x2-1,y2-1),(0,210,255),3)
    st.image(view,channels='BGR',width='stretch')
    if region and x2>x1 and y2>y1:
        st.image(image[y1:y2,x1:x2],channels='BGR',caption='Область номера')
    keys=list(OPTIONS)
    rating=st.sidebar.radio('Видимость номера',keys,format_func=OPTIONS.get,
                            index=keys.index(old['readability']) if old else None,key='r'+key)
    batch=''
    if row.vendor=='Уральская Сталь':
        batch=st.sidebar.text_input('Партия, если видны все 4 цифры',old.get('batch',''),max_chars=4,key='b'+key).strip()
    if st.sidebar.button('Обновить и продолжить' if old else 'Сохранить и продолжить',type='primary'):
        if not rating:
            st.sidebar.error('Укажите видимость номера.')
        elif row.vendor=='Уральская Сталь' and rating=='readable' and not batch:
            st.sidebar.error('Укажите все четыре цифры партии для читаемого кадра.')
        elif batch and (not re.fullmatch('[0-9]{4}',batch) or rating=='unreadable'):
            st.sidebar.error('Проверьте партию и видимость либо оставьте поле пустым.')
        elif region and (x2<=x1 or y2<=y1):
            st.sidebar.error('Область должна иметь ненулевые ширину и высоту.')
        else:
            save(dict(zip(FIELDS,[row.file,rating,batch,*box])),previous)
            st.session_state.notice=f'Кадр {pos} сохранён.'
            advance()
    if CSV.exists():
        st.sidebar.download_button('Скачать разметку CSV',CSV.read_bytes(),'test_review.csv','text/csv')


if __name__=='__main__':
    main()
