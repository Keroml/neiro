import sys
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from report_site import validate, summarize


def test_single_upload_without_mode():
    app = AppTest.from_file(str(ROOT / 'app.py')).run()
    assert not app.exception
    assert len(app.get('file_uploader')) == 1
    assert not app.radio and not app.checkbox and not app.selectbox


def test_partial_is_not_full_match():
    df = pd.DataFrame(dict(vendor=['Уральская Сталь']*3, seconds=[1, 2, 12],
                           truth=['V12345-?-1']*3,
                           pred=['V12345-1223-1', 'V12345-1223-2', '']))
    ref = df.rename(columns={'truth': 'number'})
    stats = summarize(validate(df, ref), 'Урал')
    assert stats['correct'] == stats['wrong'] == stats['rejected'] == 1
    assert stats['precision_pct'] == 50 and 'cer_pct' not in stats
    assert stats['over_10'] == 1
    with pytest.raises(ValueError):
        validate(df.iloc[:2], ref)


def test_refusals_count_towards_cer():
    df = pd.DataFrame(dict(vendor=['ММК'], truth=['19010-1002'], pred=[''], seconds=[2]))
    stats = summarize(validate(df, df.rename(columns={'truth': 'number'})), 'ММК')
    assert stats['precision_pct'] is None
    assert stats['cer_pct'] == 100


def test_blind_scoring():
    from acceptance import score
    df = pd.DataFrame(dict(truth=["V12345-?-1","19010-1002","19010-1003"],
                           pred=["V12345-0111-1","","19010-1003"]))
    review = pd.DataFrame(dict(readability=["readable","readable","partial"],
                               batch=["0112","",""]))
    assert score(df, review).exact.tolist() == [False,False]
    with pytest.raises(ValueError):
        score(df, review.iloc[:2])
    review.loc[0,"batch"] = ""
    with pytest.raises(ValueError):
        score(df, review)
    review.loc[0,"batch"] = "0111"
    assert score(df, review).exact.tolist() == [True,False]
