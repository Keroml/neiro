from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from ural_cells import segment, ALPHABET
from ural_data import manifest
from ural_suffix import confirmed_suffix
from ural_review import decision
from ural_groups import confirmed, groups


def test_group_consensus():
    a=('Z32217229021',.95,.87)
    b=('Z32217229121',.95,.83)
    assert confirmed([a],[])[0]==''
    assert confirmed([a,a],[])[0]=='Z32217-2290-21'
    assert confirmed([a,a,b,b],[])[0]==''
    assert confirmed([a,a],[('gray','',.9,'Z32217-2291-21')])[0]==''
    assert confirmed([('232217229021',.99,.99)]*4,[])[0]==''
    assert groups(np.zeros((135,500),np.uint8)) is None


def test_review_only_resolves_unique_supported_candidate():
    a=('raw','',.9,'V31966-2180-15')
    b=('joined','',.85,'V21966-2180-15')
    cnn=dict(raw='V31966299V15',pred='',partial_pred='')
    assert decision(cnn,[a,b])[0]==''
    assert decision(cnn,[a,b],[a])==(a[-1],'supported')
    assert decision(cnn,[a,b],[a,('alt','',.9,'V31966-2190-15')])[0]==''
    assert decision(dict(cnn,raw='V31966218015'),[a,b])[0]==a[-1]
    assert decision(dict(cnn,raw=''),[a,b],[a,a])[0]==''
    assert decision(dict(cnn,pred=b[-1]),[a])[0]==b[-1]


def test_suffix_needs_three_supported_reads():
    a=('raw','',.9,'V31966-2180-15')
    b=('raw','',.9,'V31966-2180-16')
    assert confirmed_suffix([], [a,a])==''
    assert confirmed_suffix([a], [a,a])==a[-1]
    assert confirmed_suffix([a], [a,a,b,b])==''
    assert segment(np.zeros((135,600),np.uint8),suffix=True) is None


def test_blank_and_short():
    assert segment(np.zeros((135,600),np.uint8)) is None
    assert segment(np.zeros((135,220),np.uint8)) is None


def test_ural_split_and_alphabet():
    assert set(ALPHABET)==set('0123456789ZV')
    df=manifest()
    assert df.file.is_unique
    assert not set(df[df.part=='fit'].heat)&set(df[df.part=='val'].heat)
    for part in ('fit','val'):
        assert set(df[df.part==part].heat.str[0])=={'Z','V'}
