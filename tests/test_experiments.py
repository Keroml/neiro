import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from hybrid_mmk import decide
from ural_lines import parse, locate, consensus


def test_conflict_precedes_confidence():
    a,b = '19280-1001','19280-1002'
    assert decide(a,.99,b,.99)==('','conflict')
    assert decide(a,.7,a,.8)==(a,'agreement')
    assert decide('',0,b,.94)[0]==''
    assert decide(a,.90,'',0)[0]==a
    assert decide('',0,'4522-25',.99)[0]==''


def test_ural_complete_suffix():
    assert parse('48014 1 Z32168 2017 9')=='Z32168-2017-9'
    assert parse('V31959216521')=='V31959-2165-21'
    for text in ['31959 2165 21','Z32168 2017','U31959 2165 21','V31959 2165 210']:
        assert not parse(text)


def test_no_dots():
    assert locate(np.zeros((720,1280),dtype=np.uint8)) is None


def test_ural_vote_requires_repeated_full_number():
    a = ('raw','',.9,'V31062-2915-11')
    b = ('joined','',.9,'V31062-2815-11')
    assert consensus([a,b])==''
    assert consensus([a,a,b])==a[-1]
    assert consensus([a,a,b,b])==''
